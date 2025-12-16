#!/usr/bin/env python3
"""
GPU支持检查脚本
"""
import sys
import os

# 检查PyTorch CUDA支持
def check_pytorch_cuda():
    try:
        import torch
        print(f"✅ PyTorch版本: {torch.__version__}")
        
        if torch.cuda.is_available():
            print("✅ CUDA支持: 可用")
            print(f"✅ CUDA版本: {torch.version.cuda}")
            print(f"✅ GPU数量: {torch.cuda.device_count()}")
            
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                print(f"\n📊 GPU {i}:")
                print(f"  - 名称: {torch.cuda.get_device_name(i)}")
                print(f"  - 显存: {props.total_memory / 1024**3:.1f}GB")
                print(f"  - 计算能力: {props.major}.{props.minor}")
                print(f"  - 多处理器数量: {props.multi_processor_count}")
                
            # 测试CUDA操作
            print(f"\n🧪 测试CUDA操作...")
            device = torch.device("cuda:0")
            x = torch.randn(1000, 1000).to(device)
            y = torch.randn(1000, 1000).to(device)
            z = torch.matmul(x, y)
            print("✅ CUDA矩阵乘法测试成功")
            return True
        else:
            print("❌ CUDA支持: 不可用")
            return False
            
    except ImportError as e:
        print(f"❌ PyTorch未安装: {e}")
        return False
    except Exception as e:
        print(f"❌ 检查过程中出错: {e}")
        return False

# 检查系统CUDA环境
def check_system_cuda():
    print("🔍 检查系统CUDA环境...")
    
    import subprocess
    try:
        result = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
        if result.returncode == 0:
            print("✅ nvidia-smi可用")
            # 解析GPU信息
            lines = result.stdout.split('\n')
            for line in lines:
                if "NVIDIA" in line and "Driver" in line:
                    print(f"  - {line.strip()}")
                elif "GPU" in line and "GeForce" in line:
                    print(f"  - {line.strip()}")
        else:
            print("❌ nvidia-smi不可用")
    except FileNotFoundError:
        print("❌ nvidia-smi未找到")
    
    try:
        result = subprocess.run(["nvcc", "--version"], capture_output=True, text=True)
        if result.returncode == 0:
            print("✅ nvcc可用")
            for line in result.stdout.split('\n'):
                if "release" in line.lower():
                    print(f"  - {line.strip()}")
        else:
            print("❌ nvcc不可用")
    except FileNotFoundError:
        print("❌ nvcc未找到")

if __name__ == "__main__":
    print("=" * 50)
    print("🚀 GPU支持检查")
    print("=" * 50)
    
    check_system_cuda()
    print("\n" + "-" * 30)
    gpu_available = check_pytorch_cuda()
    
    print("\n" + "=" * 50)
    if gpu_available:
        print("✅ GPU环境配置完成，可以使用GPU加速训练！")
    else:
        print("❌ GPU环境配置失败，将使用CPU训练")
        print("💡 建议:")
        print("  1. 确认NVIDIA驱动已正确安装")
        print("  2. 安装支持CUDA的PyTorch版本")
        print("  3. 检查CUDA与PyTorch版本兼容性")