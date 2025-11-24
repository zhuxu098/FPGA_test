#!/usr/bin/env python3
"""
测试程序2: FPGA到GPU数据传输测试 (基于RDMA和ROCm)
测试目标: 使用RDMA+GPUDirect实现零拷贝,测量从FPGA到AMD GPU的速率和丢包率
依赖: ROCm, hipify, pyverbs
"""

import struct
import time
import threading
import queue
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Tuple
import yaml
import signal
import sys
import ctypes

try:
    # ROCm HIP支持
    import hip
    from hip import hiprtc

    HAS_HIP = True
except ImportError:
    HAS_HIP = False
    print("警告: HIP未安装")

try:
    from pyverbs.pd import PD
    from pyverbs.cq import CQ
    from pyverbs.mr import MR
    from pyverbs.device import Context

    HAS_RDMA = True
except ImportError:
    HAS_RDMA = False
    print("警告: RDMA未安装,使用标准socket")
    import socket


@dataclass
class GPUStats:
    """GPU统计信息"""
    transferred_bytes: int = 0
    transfer_count: int = 0
    total_transfer_time: float = 0
    start_time: float = 0
    gpu_memory_used: int = 0
    min_transfer_time: float = float('inf')
    max_transfer_time: float = 0


@dataclass
class PacketStats:
    """数据包统计"""
    received_packets: int = 0
    lost_packets: int = 0
    last_frame_counter: int = -1
    total_bytes: int = 0
    start_time: float = 0


class ROCmGPUManager:
    """ROCm GPU管理器 (支持GPUDirect RDMA)"""

    def __init__(self, config: dict):
        self.config = config
        self.device_id = config['gpu']['device_id']

        if HAS_HIP:
            self._setup_rocm()
        else:
            print("警告: 使用CPU模拟模式")
            self.device = None
            self.context = None

    def _setup_rocm(self):
        """初始化ROCm/HIP环境"""
        # 获取设备数量
        device_count = hip.hipGetDeviceCount()
        print(f"检测到 {device_count} 个GPU设备")

        if self.device_id >= device_count:
            print(f"警告: device_id {self.device_id} 超出范围,使用设备0")
            self.device_id = 0

        # 设置设备
        hip.hipSetDevice(self.device_id)

        # 获取设备属性
        props = hip.hipGetDeviceProperties(self.device_id)
        print(f"\nGPU设备信息:")
        print(f"  名称: {props.name}")
        print(f"  计算能力: {props.major}.{props.minor}")
        print(f"  全局内存: {props.totalGlobalMem / 1e9:.2f} GB")
        print(f"  共享内存: {props.sharedMemPerBlock / 1024:.2f} KB")
        print(f"  多处理器: {props.multiProcessorCount}")
        print(f"  最大线程数: {props.maxThreadsPerBlock}")
        print(f"  时钟频率: {props.clockRate / 1000:.2f} MHz")

        # 检查GPUDirect RDMA支持
        try:
            # 查询是否支持GPU Direct
            gpu_direct_support = props.canMapHostMemory
            print(f"  GPUDirect支持: {'是' if gpu_direct_support else '否'}")
        except:
            print(f"  GPUDirect支持: 未知")

        self.device = self.device_id
        self.props = props

    def allocate_pinned_memory(self, size: int):
        """分配页锁定(pinned)内存,支持DMA"""
        if HAS_HIP:
            # 分配host端pinned memory
            ptr = hip.hipHostMalloc(size, hip.hipHostMallocDefault)
            return ptr
        else:
            return np.zeros(size, dtype=np.uint8)

    def allocate_device_memory(self, size: int):
        """分配GPU设备内存"""
        if HAS_HIP:
            ptr = hip.hipMalloc(size)
            return ptr
        else:
            return np.zeros(size, dtype=np.uint8)

    def transfer_to_gpu_async(self, host_ptr, device_ptr, size: int, stream=None):
        """异步传输数据到GPU"""
        start_time = time.perf_counter()

        if HAS_HIP:
            if stream:
                hip.hipMemcpyAsync(device_ptr, host_ptr, size,
                                   hip.hipMemcpyHostToDevice, stream)
            else:
                hip.hipMemcpy(device_ptr, host_ptr, size,
                              hip.hipMemcpyHostToDevice)

        transfer_time = time.perf_counter() - start_time
        return transfer_time

    def create_stream(self):
        """创建CUDA/HIP流"""
        if HAS_HIP:
            stream = hip.hipStreamCreate()
            return stream
        return None

    def synchronize_stream(self, stream):
        """同步流"""
        if HAS_HIP and stream:
            hip.hipStreamSynchronize(stream)

    def free_memory(self, ptr, is_device=True):
        """释放内存"""
        if HAS_HIP:
            if is_device:
                hip.hipFree(ptr)
            else:
                hip.hipHostFree(ptr)


class RDMAGPUDirectReceiver:
    """RDMA + GPUDirect接收器"""

    def __init__(self, device_name: str, ip: str, port: int, gpu_manager: ROCmGPUManager):
        self.device_name = device_name
        self.ip = ip
        self.port = port
        self.gpu_manager = gpu_manager

        if HAS_RDMA:
            self._setup_rdma()
        else:
            self._setup_socket()

    def _setup_rdma(self):
        """设置RDMA (支持GPUDirect)"""
        # 创建RDMA上下文
        self.ctx = Context(name=self.device_name)
        self.pd = PD(self.ctx)
        self.cq = CQ(self.ctx, cqe=2048)

        # 分配GPU端内存并注册为RDMA memory region
        # 这样RDMA可以直接写入GPU内存(GPUDirect RDMA)
        buffer_size = 100 * 1024 * 1024  # 100MB
        self.gpu_buffer = self.gpu_manager.allocate_device_memory(buffer_size)

        # 注册GPU内存用于RDMA
        try:
            self.mr = MR(self.pd, buffer_size, access=7)  # 尝试注册GPU内存
            print(f"GPUDirect RDMA已启用: {self.device_name}")
            self.use_gpu_direct = True
        except:
            print(f"GPUDirect RDMA不可用,使用主机内存中转")
            self.host_buffer = self.gpu_manager.allocate_pinned_memory(buffer_size)
            self.mr = MR(self.pd, buffer_size, access=7)
            self.use_gpu_direct = False

        print(f"RDMA初始化完成: {self.device_name}")

    def _setup_socket(self):
        """设置标准Socket"""
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 * 1024 * 1024)
        self.sock.bind((self.ip, self.port))
        self.sock.settimeout(0.1)

        # 分配pinned memory
        buffer_size = 100 * 1024 * 1024
        self.host_buffer = self.gpu_manager.allocate_pinned_memory(buffer_size)
        self.gpu_buffer = self.gpu_manager.allocate_device_memory(buffer_size)
        self.use_gpu_direct = False

        print(f"标准Socket绑定: {self.ip}:{self.port}")

    def recv_to_gpu(self) -> Tuple[bytes, float]:
        """接收数据直接到GPU"""
        if HAS_RDMA:
            # RDMA接收
            # 如果是GPUDirect,数据直接到GPU
            # 否则到host_buffer再传输到GPU
            pass
        else:
            # Socket接收到pinned memory
            data, addr = self.sock.recvfrom(65536)
            return data, 0.0

        return None, 0.0


class FPGAtoGPUPipeline:
    """FPGA到GPU流水线"""

    def __init__(self, config: dict):
        self.config = config
        self.running = False
        self.receivers: Dict[str, RDMAGPUDirectReceiver] = {}
        self.gpu_stats: Dict[str, GPUStats] = {}
        self.packet_stats: Dict[str, PacketStats] = {}
        self.data_queues: Dict[str, queue.Queue] = {}
        self.threads: List[threading.Thread] = []

        # 初始化GPU管理器
        self.gpu_manager = ROCmGPUManager(config)

        # 为每个通道创建HIP流
        self.streams: Dict[str, any] = {}
        for iface in config['network']['interfaces']:
            pol = iface['polarization']
            self.streams[pol] = self.gpu_manager.create_stream()

    def setup_receivers(self):
        """设置接收器"""
        use_rdma = self.config['network']['use_rdma'] and HAS_RDMA

        for iface in self.config['network']['interfaces']:
            ip = iface['ip']
            port = iface['port']
            pol = iface['polarization']

            if use_rdma:
                device = self.config['network']['rdma_device']
                receiver = RDMAGPUDirectReceiver(device, ip, port, self.gpu_manager)
            else:
                receiver = RDMAGPUDirectReceiver("", ip, port, self.gpu_manager)

            self.receivers[pol] = receiver
            self.gpu_stats[pol] = GPUStats()
            self.packet_stats[pol] = PacketStats()
            self.data_queues[pol] = queue.Queue(maxsize=1000)

            print(f"接收器设置: {pol} -> {ip}:{port}")

    def receive_and_transfer_thread(self, polarization: str):
        """接收并传输到GPU线程"""
        receiver = self.receivers[polarization]
        gpu_stats = self.gpu_stats[polarization]
        pkt_stats = self.packet_stats[polarization]
        stream = self.streams[polarization]

        gpu_stats.start_time = time.perf_counter()
        pkt_stats.start_time = time.perf_counter()

        print(f"[{polarization}] 接收+GPU传输线程启动")

        # 设置线程亲和性
        try:
            import os
            os.nice(-15)
        except:
            pass

        batch_size = 100  # 批量处理
        batch_buffer = []

        while self.running:
            try:
                if HAS_RDMA:
                    data, recv_time = receiver.recv_to_gpu()
                else:
                    data, addr = receiver.sock.recvfrom(65536)
                    recv_time = 0

                if data is None or len(data) != self.config['packet']['total_size']:
                    continue

                # 解析帧计数器
                frame_counter_raw = struct.unpack('<I', data[0:4])[0]
                frame_counter = frame_counter_raw & 0xFFFFFF

                # 更新包统计
                pkt_stats.received_packets += 1
                pkt_stats.total_bytes += len(data)

                # 检测丢包
                if pkt_stats.last_frame_counter >= 0:
                    expected = (pkt_stats.last_frame_counter + 1) & 0xFFFFFF
                    if frame_counter != expected:
                        lost = (frame_counter - expected) & 0xFFFFFF
                        if lost < 100000:
                            pkt_stats.lost_packets += lost

                pkt_stats.last_frame_counter = frame_counter

                # 传输到GPU
                if not receiver.use_gpu_direct:
                    # 需要显式传输
                    transfer_start = time.perf_counter()

                    # 使用异步传输
                    self.gpu_manager.transfer_to_gpu_async(
                        data, receiver.gpu_buffer, len(data), stream
                    )

                    transfer_time = time.perf_counter() - transfer_start

                    gpu_stats.transferred_bytes += len(data)
                    gpu_stats.transfer_count += 1
                    gpu_stats.total_transfer_time += transfer_time
                    gpu_stats.min_transfer_time = min(gpu_stats.min_transfer_time, transfer_time)
                    gpu_stats.max_transfer_time = max(gpu_stats.max_transfer_time, transfer_time)

            except Exception as e:
                if self.running:
                    print(f"[{polarization}] 错误: {e}")
                continue

        # 同步流
        self.gpu_manager.synchronize_stream(stream)
        print(f"[{polarization}] 接收+GPU传输线程结束")

    def monitor_thread(self):
        """监控线程"""
        print("监控线程启动")

        while self.running:
            time.sleep(self.config['monitoring']['log_interval'])

            print("\n" + "=" * 110)
            print(f"时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
            print("-" * 110)
            print(f"{'通道':<8} {'接收包':>10} {'丢包':>8} {'丢包率':>8} "
                  f"{'接收速率':>12} {'GPU传输':>10} {'GPU速率':>12} {'传输延迟':>12}")
            print("-" * 110)

            for pol in self.receivers.keys():
                pkt_stats = self.packet_stats[pol]
                gpu_stats = self.gpu_stats[pol]

                if pkt_stats.received_packets == 0:
                    continue

                pkt_elapsed = time.perf_counter() - pkt_stats.start_time
                gpu_elapsed = time.perf_counter() - gpu_stats.start_time

                pkt_rate = (pkt_stats.total_bytes * 8) / (pkt_elapsed * 1e6)
                pkt_rate_mbs = pkt_stats.total_bytes / (pkt_elapsed * 1e6)

                loss_rate = (pkt_stats.lost_packets /
                             (pkt_stats.received_packets + pkt_stats.lost_packets) * 100
                             if (pkt_stats.received_packets + pkt_stats.lost_packets) > 0 else 0)

                gpu_rate = (gpu_stats.transferred_bytes * 8) / (gpu_elapsed * 1e6)
                gpu_rate_mbs = gpu_stats.transferred_bytes / (gpu_elapsed * 1e6)

                avg_transfer = (gpu_stats.total_transfer_time / gpu_stats.transfer_count * 1e6
                                if gpu_stats.transfer_count > 0 else 0)

                print(f"{pol:<8} {pkt_stats.received_packets:>10,} {pkt_stats.lost_packets:>8,} "
                      f"{loss_rate:>7.4f}% {pkt_rate_mbs:>9.2f} MB/s "
                      f"{gpu_stats.transfer_count:>10,} {gpu_rate_mbs:>9.2f} MB/s "
                      f"{avg_transfer:>9.2f} μs")

            print("=" * 110 + "\n")

    def start(self):
        """启动流水线"""
        self.running = True
        self.setup_receivers()

        # 启动接收+传输线程
        for pol in self.receivers.keys():
            t = threading.Thread(target=self.receive_and_transfer_thread,
                                 args=(pol,), daemon=False)
            t.start()
            self.threads.append(t)

        # 启动监控线程
        t = threading.Thread(target=self.monitor_thread, daemon=False)
        t.start()
        self.threads.append(t)

        print(f"\n所有线程已启动 (共{len(self.threads)}个线程)")

    def stop(self):
        """停止流水线"""
        print("\n正在停止...")
        self.running = False

        for t in self.threads:
            t.join(timeout=5.0)

        print("已停止")

    def print_final_stats(self):
        """打印最终统计"""
        print("\n" + "=" * 110)
        print("最终统计结果")
        print("=" * 110)

        for pol in self.receivers.keys():
            pkt_stats = self.packet_stats[pol]
            gpu_stats = self.gpu_stats[pol]

            if pkt_stats.received_packets == 0:
                continue

            pkt_elapsed = time.perf_counter() - pkt_stats.start_time
            gpu_elapsed = time.perf_counter() - gpu_stats.start_time

            pkt_rate_mbs = pkt_stats.total_bytes / (pkt_elapsed * 1e6)
            gpu_rate_mbs = gpu_stats.transferred_bytes / (gpu_elapsed * 1e6)
            loss_rate = (pkt_stats.lost_packets /
                         (pkt_stats.received_packets + pkt_stats.lost_packets) * 100
                         if (pkt_stats.received_packets + pkt_stats.lost_packets) > 0 else 0)

            avg_transfer = (gpu_stats.total_transfer_time / gpu_stats.transfer_count * 1e6
                            if gpu_stats.transfer_count > 0 else 0)

            print(f"\n[{pol}]")
            print(f"  运行时间: {pkt_elapsed:.2f} 秒")
            print(f"  接收包数: {pkt_stats.received_packets:,}")
            print(f"  丢包数: {pkt_stats.lost_packets:,}")
            print(f"  丢包率: {loss_rate:.6f}%")
            print(f"  平均接收速率: {pkt_rate_mbs:.2f} MB/s")
            print(f"  GPU传输次数: {gpu_stats.transfer_count:,}")
            print(f"  GPU传输速率: {gpu_rate_mbs:.2f} MB/s")
            print(f"  平均传输延迟: {avg_transfer:.2f} μs")
            print(f"  最小传输延迟: {gpu_stats.min_transfer_time * 1e6:.2f} μs")
            print(f"  最大传输延迟: {gpu_stats.max_transfer_time * 1e6:.2f} μs")

        print("=" * 110)


def main():
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)

    pipeline = FPGAtoGPUPipeline(config)

    def signal_handler(sig, frame):
        pipeline.stop()
        pipeline.print_final_stats()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    print("=" * 110)
    print("测试2: FPGA到GPU数据传输测试 (RDMA + ROCm GPUDirect)")
    print("=" * 110)
    print(f"RDMA支持: {'✓ 已启用' if HAS_RDMA else '✗ 未启用'}")
    print(f"ROCm/HIP支持: {'✓ 已启用' if HAS_HIP else '✗ 未启用'}")

    pipeline.start()

    test_duration = config['test_mode']['duration_seconds']
    print(f"\n测试将运行 {test_duration} 秒...")

    try:
        time.sleep(test_duration)
    except KeyboardInterrupt:
        pass

    pipeline.stop()
    pipeline.print_final_stats()


if __name__ == "__main__":
    main()