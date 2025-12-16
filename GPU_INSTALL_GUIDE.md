# GPU训练支持指南

> **注意**: 本项目使用 [`uv`](https://github.com/astral-sh/uv) 进行依赖管理。所有安装命令都基于uv环境。

## 🚀 快速开始

如果只是想快速切换到GPU训练，运行以下命令：

```bash
# 1. 安装CUDA版本的PyTorch (选择一个CUDA版本)
uv remove torch torchvision torchaudio
uv add torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 2. 验证GPU支持
uv run python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPUs: {torch.cuda.device_count()}')"

# 3. 更新config.yaml中的GPU配置（参考下方配置示例）

# 4. 开始训练
uv run python main.py train --config config.yaml
```

## 🔧 GPU环境配置 (uv)

### 1. 使用uv安装CUDA版本的PyTorch

#### **针对当前项目的快速方法**

根据你的 `pyproject.toml`，执行以下命令：

```bash
# 1. 移除当前的CPU版本torch
uv remove torch

# 2. 安装CUDA版本的torch (根据你的CUDA版本选择)
# CUDA 11.8 (推荐，兼容性好)
uv add torch --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1 (较新的GPU驱动)
uv add torch --index-url https://download.pytorch.org/whl/cu121

# CUDA 12.4 (最新的GPU驱动) 
uv add torch --index-url https://download.pytorch.org/whl/cu124
```

当前环境安装的是CPU版本PyTorch，要使用GPU训练需要重新安装：

#### **方法一：修改pyproject.toml (推荐)**

编辑项目根目录的 `pyproject.toml` 文件，将PyTorch依赖改为：

```toml
[project]
dependencies = [
    # CPU版本改为CUDA版本
    "torch>=2.0.0",
    "torchvision>=0.15.0", 
    "torchaudio>=2.0.0",
    # 其他依赖保持不变
    "transformers>=4.30.0",
    "datasets>=2.10.0",
    "peft>=0.4.0",
    "bitsandbytes>=0.39.0",
    "accelerate>=0.20.0",
    "trl>=0.4.0",
]
```

然后重新安装：

```bash
# 重新安装所有依赖（CUDA版本）
uv sync

# 或者只重新安装PyTorch相关
uv sync --reinstall torch torchvision torchaudio
```

#### **方法二：直接指定CUDA索引**

```bash
# 卸载当前PyTorch
uv remove torch torchvision torchaudio

# 安装CUDA 11.8版本 (推荐)
uv add torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 或安装CUDA 12.1版本 (较新的GPU)
uv add torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

#### **方法三：使用额外索引**

在 `pyproject.toml` 中添加：

```toml
[project]
dependencies = [
    "torch>=2.0.0",
    "torchvision>=0.15.0",
    "torchaudio>=2.0.0",
    # ... 其他依赖
]

[[tool.uv.index]]
name = "pytorch-cu118"
url = "https://download.pytorch.org/whl/cu118"
explicit = true
```

然后运行：
```bash
uv sync --index pytorch-cu118
```

#### **完整的uv GPU安装流程示例**

```bash
# 步骤1: 检查当前环境
uv run python -c "import torch; print('Current torch version:', torch.__version__, 'CUDA:', torch.cuda.is_available())"

# 步骤2: 卸载CPU版本
uv remove torch

# 步骤3: 安装CUDA版本 (根据你的CUDA版本)
uv add torch --index-url https://download.pytorch.org/whl/cu118

# 步骤4: 验证安装
uv run python -c "
import torch
print('Torch version:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
print('CUDA version:', torch.version.cuda)
print('GPU count:', torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(f'GPU {i}: {torch.cuda.get_device_name(i)}')
"

# 步骤5: 更新依赖锁文件
uv lock

# 步骤6: 测试训练
uv run python main.py train --config config.yaml --dry-run  # 如果支持
```

### 2. 验证GPU安装

```bash
# 使用uv运行Python脚本
uv run python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU count: {torch.cuda.device_count()}')"

# 或创建检查脚本
uv run python check_gpu_support.py
```

检查输出应该显示 `CUDA available: True` 和对应的GPU数量。

### 3. GPU配置优化

根据你的GPU显存大小，修改 `config.yaml` 中的训练配置：

#### **NVIDIA GPU配置示例**

**8GB显存 (RTX 2070/3070):**
```yaml
training:
  device_map: auto
  n_gpu: 1
  dataloader_pin_memory: true
  per_device_train_batch_size: 4
  per_device_eval_batch_size: 8
  gradient_accumulation_steps: 2
  dataloader_num_workers: 4
  fp16: true
```

**16GB显存 (RTX 3080/4080):**
```yaml
training:
  device_map: auto
  n_gpu: 1
  dataloader_pin_memory: true
  per_device_train_batch_size: 8
  per_device_eval_batch_size: 16
  gradient_accumulation_steps: 1
  dataloader_num_workers: 6
  fp16: true
```

**24GB+显存 (RTX 3090/4090/A100):**
```yaml
training:
  device_map: auto
  n_gpu: 1
  dataloader_pin_memory: true
  per_device_train_batch_size: 16
  per_device_eval_batch_size: 32
  gradient_accumulation_steps: 1
  dataloader_num_workers: 8
  fp16: true
```

#### **多GPU训练配置**
```yaml
training:
  device_map: auto
  n_gpu: 2  # 使用2个GPU
  dataloader_pin_memory: true
  per_device_train_batch_size: 8  # 每个GPU的批次大小
  gradient_accumulation_steps: 1
```

### 4. CPU配置 (当前环境)

如果没有GPU，使用以下配置：

```yaml
training:
  device_map: cpu
  n_gpu: 0
  dataloader_pin_memory: false
  per_device_train_batch_size: 1
  per_device_eval_batch_size: 2
  gradient_accumulation_steps: 4
  dataloader_num_workers: 2
  fp16: false  # CPU不支持FP16
```

## 🚀 性能对比

| 硬件 | 训练速度 | 内存使用 | 推荐配置 |
|------|----------|----------|----------|
| CPU (8核) | ~1x | 低 | batch=1, accum=4 |
| GTX 1660 (6GB) | ~5-8x | 中 | batch=2, accum=4 |
| RTX 3070 (8GB) | ~10-15x | 中 | batch=4, accum=2 |
| RTX 3080 (10GB) | ~15-20x | 中高 | batch=6, accum=2 |
| RTX 3090 (24GB) | ~25-30x | 高 | batch=16, accum=1 |

## 🛠️ 故障排除

### 常见问题

1. **CUDA out of memory**
   - 减小批次大小
   - 增加梯度累积步数
   - 启用4bit量化

2. **GPU未被检测到**
   ```bash
   nvidia-smi  # 检查驱动
   uv run python -c "import torch; print(torch.cuda.is_available())"
   ```

3. **PyTorch版本不匹配**
   - 确保CUDA版本匹配
   - 使用uv重新安装正确版本：
     ```bash
     uv sync --reinstall torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
     ```

4. **uv依赖冲突**
   ```bash
   # 清理缓存重新安装
   uv cache clean
   uv sync --reinstall
   ```

5. **Windows下的uv问题**
   - 确保使用Windows版本的uv
   - 在PowerShell或Git Bash中运行
   - 检查环境变量PATH是否包含uv路径

### 性能优化建议

1. **启用混合精度训练** (`fp16: true`) - 减少显存使用，加速训练
2. **使用梯度累积** - 模拟更大的批次大小而不增加显存
3. **调整数据加载器工作进程** - GPU: 4-8, CPU: 1-2
4. **启用内存固定** (`dataloader_pin_memory: true`) - GPU训练加速数据传输

## 📋 检查清单

- [ ] 使用uv安装CUDA版本的PyTorch
- [ ] 运行GPU支持检查: `uv run python -c "import torch; print(torch.cuda.is_available())"`
- [ ] 根据显存调整config.yaml中的批次大小
- [ ] 配置合适的训练参数
- [ ] 使用uv测试训练: `uv run python main.py train --config config.yaml`
- [ ] 检查训练日志确认GPU使用情况