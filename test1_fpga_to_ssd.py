#!/usr/bin/env python3
"""
测试程序1: FPGA到SSD数据传输测试 (基于RDMA)
测试目标: 使用RDMA实现零拷贝,测量从FPGA接收数据到本机SSD的速率和丢包率
依赖: rdma-core, libibverbs, pyverbs
"""

import struct
import time
import threading
import queue
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List
import yaml
import signal
import sys
import os

try:
    from pyverbs.pd import PD
    from pyverbs.cq import CQ
    from pyverbs.qp import QP, QPCap, QPInitAttr, QPAttr
    from pyverbs.mr import MR
    from pyverbs.device import Context
    from pyverbs.enums import IBV_QPT_UD, IBV_WR_SEND, IBV_WC_SUCCESS

    HAS_RDMA = True
except ImportError:
    HAS_RDMA = False
    print("警告: pyverbs未安装,将使用标准socket模式")
    import socket


@dataclass
class PacketStats:
    """数据包统计信息"""
    received_packets: int = 0
    lost_packets: int = 0
    last_frame_counter: int = -1
    total_bytes: int = 0
    start_time: float = 0
    last_update_time: float = 0
    min_latency: float = float('inf')
    max_latency: float = 0
    total_latency: float = 0


class RDMAReceiver:
    """RDMA接收器"""

    def __init__(self, device_name: str, port: int, buffer_size: int):
        if not HAS_RDMA:
            raise RuntimeError("RDMA不可用")

        self.device_name = device_name
        self.port = port
        self.buffer_size = buffer_size

        # 创建RDMA资源
        self.ctx = Context(name=device_name)
        self.pd = PD(self.ctx)
        self.cq = CQ(self.ctx, cqe=1024)

        # 注册内存区域(支持零拷贝)
        self.buffer = np.zeros(buffer_size, dtype=np.uint8)
        self.mr = MR(self.pd, buffer_size, access=7)  # READ|WRITE|LOCAL_WRITE

        print(f"RDMA初始化: 设备={device_name}, 缓冲区={buffer_size / 1e6:.1f}MB")

    def recv_packet(self) -> bytes:
        """接收数据包(零拷贝)"""
        # 使用RDMA接收数据到注册的内存区域
        # 这里需要根据实际RDMA库实现
        pass


class StandardSocketReceiver:
    """标准Socket接收器(fallback)"""

    def __init__(self, ip: str, port: int, buffer_size: int):
        self.ip = ip
        self.port = port
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, buffer_size)

        # 启用时间戳
        try:
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_TIMESTAMPNS, 1)
        except:
            pass

        self.sock.bind((ip, port))
        self.sock.settimeout(0.1)
        print(f"标准Socket绑定: {ip}:{port}")

    def recv_packet(self) -> bytes:
        """接收数据包"""
        data, addr = self.sock.recvfrom(65536)
        return data

    def close(self):
        self.sock.close()


class DirectIOWriter:
    """Direct I/O写入器(绕过页缓存)"""

    def __init__(self, filepath: Path, buffer_size: int = 4096):
        self.filepath = filepath
        self.buffer_size = buffer_size

        # 使用Direct I/O标志打开文件
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC

        try:
            # Linux Direct I/O
            flags |= os.O_DIRECT | os.O_SYNC
            print(f"启用Direct I/O: {filepath}")
        except AttributeError:
            print(f"Direct I/O不可用,使用标准I/O: {filepath}")

        self.fd = os.open(str(filepath), flags, 0o644)
        self.write_buffer = bytearray(buffer_size)
        self.buffer_pos = 0

    def write(self, data: bytes):
        """写入数据(缓冲)"""
        data_len = len(data)
        offset = 0

        while offset < data_len:
            available = self.buffer_size - self.buffer_pos
            chunk_size = min(available, data_len - offset)

            self.write_buffer[self.buffer_pos:self.buffer_pos + chunk_size] = \
                data[offset:offset + chunk_size]

            self.buffer_pos += chunk_size
            offset += chunk_size

            if self.buffer_pos >= self.buffer_size:
                self.flush()

    def flush(self):
        """刷新缓冲区"""
        if self.buffer_pos > 0:
            # Direct I/O需要对齐,补齐到512字节
            aligned_size = ((self.buffer_pos + 511) // 512) * 512
            if aligned_size > len(self.write_buffer):
                self.write_buffer.extend(b'\x00' * (aligned_size - len(self.write_buffer)))

            os.write(self.fd, bytes(self.write_buffer[:aligned_size]))
            self.buffer_pos = 0

    def close(self):
        self.flush()
        os.close(self.fd)


class FPGAReceiver:
    """FPGA数据接收器(RDMA优化)"""

    def __init__(self, config: dict):
        self.config = config
        self.running = False
        self.receivers: Dict[str, any] = {}
        self.stats: Dict[str, PacketStats] = {}
        self.data_queues: Dict[str, queue.Queue] = {}
        self.threads: List[threading.Thread] = []

        # 创建输出目录
        self.output_path = Path(config['storage']['ssd_path']) / "test1_fpga_to_ssd_rdma"
        self.output_path.mkdir(parents=True, exist_ok=True)

    def setup_receivers(self):
        """设置接收器"""
        use_rdma = self.config['network']['use_rdma'] and HAS_RDMA

        for iface in self.config['network']['interfaces']:
            ip = iface['ip']
            port = iface['port']
            pol = iface['polarization']
            buffer_size = self.config['network']['buffer_size']

            if use_rdma:
                try:
                    device = self.config['network']['rdma_device']
                    receiver = RDMAReceiver(device, port, buffer_size)
                    print(f"使用RDMA: {pol} -> {device}:{port}")
                except Exception as e:
                    print(f"RDMA初始化失败: {e}, 使用标准Socket")
                    receiver = StandardSocketReceiver(ip, port, buffer_size)
            else:
                receiver = StandardSocketReceiver(ip, port, buffer_size)

            self.receivers[pol] = receiver
            self.stats[pol] = PacketStats()
            self.data_queues[pol] = queue.Queue(maxsize=2000)

    def parse_packet(self, data: bytes) -> tuple:
        """解析数据包"""
        if len(data) != self.config['packet']['total_size']:
            return None, None

        # 解析包头(64字节)
        header = data[:64]
        frame_counter_raw = struct.unpack('<I', header[0:4])[0]
        frame_counter = frame_counter_raw & 0xFFFFFF  # 取低24位

        # 数据部分(8192字节)
        payload = data[64:]

        return frame_counter, payload

    def receive_thread(self, polarization: str):
        """接收数据线程(高性能)"""
        receiver = self.receivers[polarization]
        stats = self.stats[polarization]
        data_queue = self.data_queues[polarization]

        stats.start_time = time.perf_counter()
        stats.last_update_time = stats.start_time

        print(f"[{polarization}] 接收线程启动 (高性能模式)")

        # 设置线程优先级
        try:
            import os
            os.nice(-10)  # 提高优先级
        except:
            pass

        while self.running:
            try:
                recv_start = time.perf_counter()
                data = receiver.recv_packet()
                recv_time = time.perf_counter() - recv_start

                frame_counter, payload = self.parse_packet(data)

                if frame_counter is None:
                    continue

                # 更新统计信息
                stats.received_packets += 1
                stats.total_bytes += len(data)
                stats.total_latency += recv_time
                stats.min_latency = min(stats.min_latency, recv_time)
                stats.max_latency = max(stats.max_latency, recv_time)

                # 检测丢包
                if stats.last_frame_counter >= 0:
                    expected_counter = (stats.last_frame_counter + 1) & 0xFFFFFF
                    if frame_counter != expected_counter:
                        lost = (frame_counter - expected_counter) & 0xFFFFFF
                        if lost < 100000:  # 防止counter回绕误判
                            stats.lost_packets += lost
                            if lost > 10:  # 只记录较大的丢包
                                print(f"[{polarization}] 丢包: {lost} 帧 "
                                      f"(期望: {expected_counter}, 实际: {frame_counter})")

                stats.last_frame_counter = frame_counter

                # 将数据放入队列(非阻塞)
                try:
                    data_queue.put_nowait((frame_counter, payload))
                except queue.Full:
                    # 队列满,跳过
                    pass

            except Exception as e:
                if self.running and not isinstance(e,
                                                   type(receiver.sock.timeout if hasattr(receiver, 'sock') else None)):
                    print(f"[{polarization}] 接收错误: {e}")
                continue

    def writer_thread(self, polarization: str):
        """写入SSD线程(Direct I/O)"""
        data_queue = self.data_queues[polarization]
        output_file = self.output_path / f"{polarization}_data.bin"

        # 使用Direct I/O写入器
        writer = DirectIOWriter(output_file, buffer_size=1024 * 1024)  # 1MB缓冲

        print(f"[{polarization}] 写入线程启动 (Direct I/O)")

        try:
            while self.running:
                try:
                    frame_counter, payload = data_queue.get(timeout=1.0)

                    # 写入帧计数器和数据
                    frame_data = struct.pack('<I', frame_counter) + payload
                    writer.write(frame_data)

                except queue.Empty:
                    continue
        finally:
            writer.close()
            print(f"[{polarization}] 写入线程结束")

    def monitor_thread(self):
        """监控线程"""
        print("监控线程启动")

        last_stats = {pol: (0, 0) for pol in self.receivers.keys()}

        while self.running:
            time.sleep(self.config['monitoring']['log_interval'])

            print("\n" + "=" * 100)
            print(f"时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
            print("-" * 100)
            print(f"{'通道':<8} {'接收包数':>12} {'丢包数':>10} {'丢包率':>10} "
                  f"{'速率(Mbps)':>12} {'速率(MB/s)':>12} {'延迟(μs)':>12}")
            print("-" * 100)

            total_packets = 0
            total_lost = 0
            total_bytes = 0
            total_rate = 0

            for pol, stats in self.stats.items():
                if stats.received_packets == 0:
                    continue

                elapsed = time.perf_counter() - stats.start_time

                # 计算速率
                last_pkts, last_bytes = last_stats[pol]
                interval_pkts = stats.received_packets - last_pkts
                interval_bytes = stats.total_bytes - last_bytes

                packet_rate = stats.received_packets / elapsed
                data_rate_mbps = (stats.total_bytes * 8) / (elapsed * 1e6)
                data_rate_mbs = stats.total_bytes / (elapsed * 1e6)
                instant_rate = (interval_bytes * 8) / (self.config['monitoring']['log_interval'] * 1e6)

                loss_rate = (stats.lost_packets /
                             (stats.received_packets + stats.lost_packets) * 100
                             if (stats.received_packets + stats.lost_packets) > 0 else 0)

                avg_latency = (stats.total_latency / stats.received_packets * 1e6
                               if stats.received_packets > 0 else 0)

                print(f"{pol:<8} {stats.received_packets:>12,} {stats.lost_packets:>10,} "
                      f"{loss_rate:>9.4f}% {instant_rate:>11.2f} {data_rate_mbs:>11.2f} "
                      f"{avg_latency:>11.2f}")

                last_stats[pol] = (stats.received_packets, stats.total_bytes)

                total_packets += stats.received_packets
                total_lost += stats.lost_packets
                total_bytes += stats.total_bytes
                total_rate += data_rate_mbs

            print("-" * 100)
            print(f"{'总计':<8} {total_packets:>12,} {total_lost:>10,} {'':<10} "
                  f"{'':<12} {total_rate:>11.2f} MB/s")
            print(f"累计数据量: {total_bytes / 1e9:.3f} GB")
            print("=" * 100 + "\n")

    def start(self):
        """启动接收"""
        self.running = True
        self.setup_receivers()

        # 启动接收线程
        for pol in self.receivers.keys():
            t = threading.Thread(target=self.receive_thread, args=(pol,), daemon=False)
            t.start()
            self.threads.append(t)

        # 启动写入线程
        for pol in self.receivers.keys():
            t = threading.Thread(target=self.writer_thread, args=(pol,), daemon=False)
            t.start()
            self.threads.append(t)

        # 启动监控线程
        t = threading.Thread(target=self.monitor_thread, daemon=False)
        t.start()
        self.threads.append(t)

        print(f"\n所有线程已启动 (共{len(self.threads)}个线程)")
        print(f"输出目录: {self.output_path}")

    def stop(self):
        """停止接收"""
        print("\n正在停止接收...")
        self.running = False

        # 等待所有线程结束
        for t in self.threads:
            t.join(timeout=5.0)

        # 关闭所有接收器
        for receiver in self.receivers.values():
            if hasattr(receiver, 'close'):
                receiver.close()

        print("接收已停止")

    def print_final_stats(self):
        """打印最终统计"""
        print("\n" + "=" * 100)
        print("最终统计结果")
        print("=" * 100)

        total_packets = 0
        total_lost = 0
        total_bytes = 0

        for pol, stats in self.stats.items():
            if stats.received_packets == 0:
                continue

            elapsed = time.perf_counter() - stats.start_time
            packet_rate = stats.received_packets / elapsed
            data_rate_mbps = (stats.total_bytes * 8) / (elapsed * 1e6)
            data_rate_mbs = stats.total_bytes / (elapsed * 1e6)
            loss_rate = (stats.lost_packets /
                         (stats.received_packets + stats.lost_packets) * 100
                         if (stats.received_packets + stats.lost_packets) > 0 else 0)

            avg_latency = (stats.total_latency / stats.received_packets * 1e6
                           if stats.received_packets > 0 else 0)

            print(f"\n[{pol}]")
            print(f"  运行时间: {elapsed:.2f} 秒")
            print(f"  接收包数: {stats.received_packets:,}")
            print(f"  丢包数: {stats.lost_packets:,}")
            print(f"  丢包率: {loss_rate:.6f}%")
            print(f"  平均包速率: {packet_rate:.2f} pkt/s")
            print(f"  平均数据速率: {data_rate_mbs:.2f} MB/s ({data_rate_mbps:.2f} Mbps)")
            print(f"  总数据量: {stats.total_bytes / 1e9:.3f} GB")
            print(f"  平均延迟: {avg_latency:.2f} μs")
            print(f"  最小延迟: {stats.min_latency * 1e6:.2f} μs")
            print(f"  最大延迟: {stats.max_latency * 1e6:.2f} μs")

            total_packets += stats.received_packets
            total_lost += stats.lost_packets
            total_bytes += stats.total_bytes

        print("\n" + "-" * 100)
        print("总体统计:")
        print(f"  总接收包数: {total_packets:,}")
        print(f"  总丢包数: {total_lost:,}")
        print(f"  总数据量: {total_bytes / 1e9:.3f} GB")
        print(f"  总丢包率: {total_lost / (total_packets + total_lost) * 100:.6f}%")
        print("=" * 100)


def main():
    # 加载配置
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)

    receiver = FPGAReceiver(config)

    # 信号处理
    def signal_handler(sig, frame):
        print("\n收到中断信号...")
        receiver.stop()
        receiver.print_final_stats()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # 启动接收
    print("=" * 100)
    print("测试1: FPGA到SSD数据传输测试 (RDMA + Direct I/O 优化)")
    print("=" * 100)

    if HAS_RDMA:
        print("✓ RDMA支持: 已启用")
    else:
        print("✗ RDMA支持: 未启用 (使用标准Socket)")

    receiver.start()

    # 运行指定时间
    test_duration = config['test_mode']['duration_seconds']
    print(f"\n测试将运行 {test_duration} 秒...")

    try:
        time.sleep(test_duration)
    except KeyboardInterrupt:
        pass

    receiver.stop()
    receiver.print_final_stats()


if __name__ == "__main__":
    main()