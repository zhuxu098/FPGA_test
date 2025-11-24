#!/bin/bash
# FPGA数据处理系统 - 运行脚本集合

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# 检查环境
check_environment() {
    echo -e "${GREEN}=== 检查运行环境 ===${NC}"

    # 检查Python环境
    if ! command -v python &> /dev/null; then
        echo -e "${RED}错误: Python未安装${NC}"
        exit 1
    fi
    echo -e "${GREEN}✓ Python: $(python --version)${NC}"

    # 检查必要的Python包
    for pkg in yaml numpy; do
        if ! python -c "import $pkg" 2>/dev/null; then
            echo -e "${RED}错误: Python包 '$pkg' 未安装${NC}"
            echo "请运行: pip install $pkg"
            exit 1
        fi
    done
    echo -e "${GREEN}✓ Python包检查通过${NC}"

    # 检查ROCm
    if command -v rocm-smi &> /dev/null; then
        echo -e "${GREEN}✓ ROCm已安装${NC}"
        rocm-smi --showproductname | head -5
    else
        echo -e "${YELLOW}⚠ ROCm未检测到,将使用CPU模式${NC}"
    fi

    # 检查RDMA
    if command -v ibv_devices &> /dev/null; then
        echo -e "${GREEN}✓ RDMA支持已安装${NC}"
        ibv_devices 2>/dev/null || echo -e "${YELLOW}⚠ 未检测到RDMA设备${NC}"
    else
        echo -e "${YELLOW}⚠ RDMA未安装,将使用标准Socket${NC}"
    fi

    # 检查配置文件
    if [ ! -f "config.yaml" ]; then
        echo -e "${RED}错误: config.yaml 不存在${NC}"
        echo "正在创建默认配置文件..."
        python -c "from config import create_default_config; create_default_config()" 2>/dev/null
        if [ -f "config.yaml" ]; then
            echo -e "${GREEN}✓ 配置文件已创建${NC}"
        else
            echo -e "${RED}无法创建配置文件${NC}"
            exit 1
        fi
    else
        echo -e "${GREEN}✓ 配置文件存在${NC}"
    fi

    echo ""
}

# 显示菜单
show_menu() {
    echo -e "${GREEN}╔══════════════════════════════════════════════════════╗${NC}"
    echo -e "${GREEN}║    FPGA数据处理系统 - 运行菜单                      ║${NC}"
    echo -e "${GREEN}╚══════════════════════════════════════════════════════╝${NC}"
    echo ""
    echo "  测试程序:"
    echo "  1) 测试1: FPGA → SSD (RDMA + Direct I/O)"
    echo "  2) 测试2: FPGA → GPU (RDMA + ROCm GPUDirect)"
    echo "  3) 测试3: FPGA → GPU → SSD (零拷贝完整流水线)"
    echo ""
    echo "  主程序:"
    echo "  4) 主处理程序 (完整功能: FFT + AABBCRCI + FITS + 瀑布图)"
    echo ""
    echo "  工具:"
    echo "  5) 查看系统状态"
    echo "  6) 性能监控"
    echo "  7) 编辑配置文件"
    echo "  8) 清理输出数据"
    echo ""
    echo "  0) 退出"
    echo ""
}

# 运行测试1
run_test1() {
    echo -e "${GREEN}=== 启动测试1: FPGA → SSD ===${NC}"
    echo "测试目标: 网络接收到SSD存储,测量速率和丢包率"
    echo ""

    if [ ! -f "test1_fpga_to_ssd.py" ]; then
        echo -e "${RED}错误: test1_fpga_to_ssd.py 不存在${NC}"
        return
    fi

    # 提示用户
    read -p "测试时长(秒,默认60): " duration
    duration=${duration:-60}

    # 修改配置文件中的测试时长
    python -c "
import yaml
with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)
config['test_mode']['duration_seconds'] = $duration
with open('config.yaml', 'w') as f:
    yaml.dump(config, f)
"

    echo "开始测试,持续 $duration 秒..."
    python test1_fpga_to_ssd.py

    echo ""
    echo -e "${GREEN}测试1完成${NC}"
    read -p "按回车键继续..."
}

# 运行测试2
run_test2() {
    echo -e "${GREEN}=== 启动测试2: FPGA → GPU ===${NC}"
    echo "测试目标: 网络接收到GPU传输,测量速率和传输延迟"
    echo ""

    if [ ! -f "test2_fpga_to_gpu.py" ]; then
        echo -e "${RED}错误: test2_fpga_to_gpu.py 不存在${NC}"
        return
    fi

    read -p "测试时长(秒,默认60): " duration
    duration=${duration:-60}

    python -c "
import yaml
with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)
config['test_mode']['duration_seconds'] = $duration
with open('config.yaml', 'w') as f:
    yaml.dump(config, f)
"

    echo "开始测试,持续 $duration 秒..."
    python test2_fpga_to_gpu.py

    echo ""
    echo -e "${GREEN}测试2完成${NC}"
    read -p "按回车键继续..."
}

# 运行测试3
run_test3() {
    echo -e "${GREEN}=== 启动测试3: FPGA → GPU → SSD ===${NC}"
    echo "测试目标: 完整零拷贝流水线,端到端性能测试"
    echo ""

    if [ ! -f "test3_fpga_gpu_ssd.py" ]; then
        echo -e "${RED}错误: test3_fpga_gpu_ssd.py 不存在${NC}"
        return
    fi

    read -p "测试时长(秒,默认60): " duration
    duration=${duration:-60}

    python -c "
import yaml
with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)
config['test_mode']['duration_seconds'] = $duration
with open('config.yaml', 'w') as f:
    yaml.dump(config, f)
"

    echo "开始测试,持续 $duration 秒..."
    python test3_fpga_gpu_ssd.py

    echo ""
    echo -e "${GREEN}测试3完成${NC}"
    read -p "按回车键继续..."
}

# 运行主处理程序
run_main() {
    echo -e "${GREEN}=== 启动主处理程序 ===${NC}"
    echo "功能: 接收 → FFT → AABBCRCI → 累加 → FITS → 瀑布图"
    echo ""

    if [ ! -f "main_processor.py" ]; then
        echo -e "${RED}错误: main_processor.py 不存在${NC}"
        return
    fi

    echo "主处理程序将持续运行,按 Ctrl+C 停止"
    echo ""
    read -p "按回车键开始..."

    python main_processor.py

    echo ""
    echo -e "${GREEN}主处理程序已停止${NC}"
    read -p "按回车键继续..."
}

# 查看系统状态
show_system_status() {
    echo -e "${GREEN}=== 系统状态 ===${NC}"
    echo ""

    # GPU状态
    echo -e "${YELLOW}[GPU状态]${NC}"
    if command -v rocm-smi &> /dev/null; then
        rocm-smi
    else
        echo "ROCm未安装"
    fi
    echo ""

    # 网络接口
    echo -e "${YELLOW}[网络接口]${NC}"
    ip -br addr show | grep "192.168.1"
    echo ""

    # RDMA设备
    echo -e "${YELLOW}[RDMA设备]${NC}"
    if command -v ibv_devices &> /dev/null; then
        ibv_devices
    else
        echo "RDMA未安装"
    fi
    echo ""

    # 磁盘空间
    echo -e "${YELLOW}[磁盘空间]${NC}"
    df -h | grep -E "Filesystem|/mnt/ssd|/data"
    echo ""

    # 内存
    echo -e "${YELLOW}[内存使用]${NC}"
    free -h
    echo ""

    read -p "按回车键继续..."
}

# 性能监控
performance_monitor() {
    echo -e "${GREEN}=== 实时性能监控 ===${NC}"
    echo "按 Ctrl+C 退出监控"
    echo ""
    sleep 2

    while true; do
        clear
        echo -e "${GREEN}=== 实时性能监控 (每5秒刷新) ===${NC}"
        echo ""

        # GPU
        echo -e "${YELLOW}[GPU状态]${NC}"
        if command -v rocm-smi &> /dev/null; then
            rocm-smi --showuse --showmemuse --showtemp 2>/dev/null | head -10
        else
            echo "GPU信息不可用"
        fi
        echo ""

        # 网络流量
        echo -e "${YELLOW}[网络流量]${NC}"
        if command -v ifstat &> /dev/null; then
            ifstat -i enp1s0f0 1 1 2>/dev/null
        else
            echo "安装ifstat查看网络流量: sudo apt install ifstat"
        fi
        echo ""

        # 磁盘I/O
        echo -e "${YELLOW}[磁盘I/O]${NC}"
        if command -v iostat &> /dev/null; then
            iostat -x nvme0n1 1 1 2>/dev/null | tail -5
        else
            echo "安装sysstat查看磁盘I/O: sudo apt install sysstat"
        fi
        echo ""

        # CPU和内存
        echo -e "${YELLOW}[系统资源]${NC}"
        echo "CPU: $(top -bn1 | grep "Cpu(s)" | sed "s/.*, *\([0-9.]*\)%* id.*/\1/" | awk '{print 100 - $1"%"}')"
        echo "内存: $(free | grep Mem | awk '{printf "%.1f%%", $3/$2 * 100.0}')"
        echo ""

        sleep 5
    done
}

# 编辑配置文件
edit_config() {
    echo -e "${GREEN}=== 编辑配置文件 ===${NC}"
    echo ""

    if [ ! -f "config.yaml" ]; then
        echo -e "${RED}config.yaml 不存在${NC}"
        read -p "按回车键继续..."
        return
    fi

    # 尝试使用不同的编辑器
    if command -v nano &> /dev/null; then
        nano config.yaml
    elif command -v vim &> /dev/null; then
        vim config.yaml
    elif command -v vi &> /dev/null; then
        vi config.yaml
    else
        echo -e "${RED}未找到文本编辑器${NC}"
        echo "请手动编辑 config.yaml"
    fi
}

# 清理输出数据
clean_output() {
    echo -e "${YELLOW}=== 清理输出数据 ===${NC}"
    echo ""
    echo "这将删除以下目录的所有数据:"

    python -c "
import yaml
with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)
print(f\"  - {config['storage']['ssd_path']}/test1_fpga_to_ssd_rdma\")
print(f\"  - {config['storage']['ssd_path']}/test3_zero_copy_pipeline\")
print(f\"  - {config['storage']['output_path']}\")
print(f\"  - {config['visualization']['output_path']}\")
" 2>/dev/null || echo "  - 无法读取配置文件"

    echo ""
    read -p "确认删除? (yes/no): " confirm

    if [ "$confirm" = "yes" ]; then
        python -c "
import yaml
import shutil
from pathlib import Path

try:
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)

    paths = [
        Path(config['storage']['ssd_path']) / 'test1_fpga_to_ssd_rdma',
        Path(config['storage']['ssd_path']) / 'test3_zero_copy_pipeline',
        Path(config['storage']['output_path']),
        Path(config['visualization']['output_path'])
    ]

    for p in paths:
        if p.exists():
            shutil.rmtree(p)
            print(f'已删除: {p}')
except Exception as e:
    print(f'清理失败: {e}')
"
        echo -e "${GREEN}清理完成${NC}"
    else
        echo "已取消"
    fi

    echo ""
    read -p "按回车键继续..."
}

# 主循环
main() {
    # 首先检查环境
    check_environment

    while true; do
        clear
        show_menu

        read -p "请选择操作 [0-8]: " choice

        case $choice in
            1)
                run_test1
                ;;
            2)
                run_test2
                ;;
            3)
                run_test3
                ;;
            4)
                run_main
                ;;
            5)
                show_system_status
                ;;
            6)
                performance_monitor
                ;;
            7)
                edit_config
                ;;
            8)
                clean_output
                ;;
            0)
                echo -e "${GREEN}退出程序${NC}"
                exit 0
                ;;
            *)
                echo -e "${RED}无效选择${NC}"
                sleep 1
                ;;
        esac
    done
}

# 运行主程序
main