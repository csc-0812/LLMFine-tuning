# LLM Fine-tuning Toolkit

一个功能完整的LLM微调工具包，支持多种模型和数据格式的训练、推理和评估。

## 功能特性

- 🚀 支持多种预训练模型（GPT-2, LLaMA, DeepSeek等）
- 🎯 支持LoRA和量化技术进行高效微调
- 📊 支持对话和指令格式数据
- 🔧 灵活的配置系统
- 📈 完整的训练、推理、评估流程
- 💾 支持模型检查点保存和恢复
- ⚡ 性能优化和参数调优建议
- 🔍 模型质量评估和指标分析

## 安装

使用uv进行依赖管理：

```bash
# 安装依赖
uv sync

# 或开发模式安装
uv sync --dev
```

## 快速开始

### 1. 创建配置文件

```bash
uv run python main.py create-config --output config.yaml
```

### 2. 准备数据

支持JSON和CSV格式数据：

#### 对话格式数据 (JSON)
```json
[
  {"input": "你好", "output": "你好！有什么可以帮助你的吗？"},
  {"input": "今天天气怎么样？", "output": "抱歉，我无法获取实时天气信息。"}
]
```

#### 指令格式数据 (JSON)
```json
[
  {
    "instruction": "翻译以下文本",
    "input": "Hello, world!",
    "output": "你好，世界！"
  }
]
```

### 3. 训练模型

```bash
uv run python main.py train --config config.yaml
```

### 4. 模型推理

#### 单次推理
```bash
uv run python main.py infer --model ./outputs --prompt "你好"
```

#### 交互式对话
```bash
uv run python main.py infer --model ./outputs --interactive
```

### 5. 模型评估

```bash
uv run python main.py eval --model ./outputs --data test_data.json
```

## 配置说明

主要配置项：

```yaml
model:
  name: "microsoft/DialoGPT-medium"  # 模型名称
  max_length: 512                    # 最大序列长度
  use_lora: true                     # 使用LoRA
  use_quantization: true             # 使用量化
  lora_r: 16                         # LoRA rank
  lora_alpha: 32                     # LoRA alpha
  load_in_4bit: true                 # 4bit量化

training:
  num_train_epochs: 3                # 训练轮数
  per_device_train_batch_size: 4    # 批次大小
  learning_rate: 2e-4               # 学习率
  
data:
  train_file: "data/train.json"     # 训练数据文件
  data_format: "conversation"       # 数据格式: conversation/instruction
  test_size: 0.1                    # 测试集比例
```

## 项目结构

```
LLMFine-tuning/
├── src/
│   ├── __init__.py          # 包初始化
│   ├── data_processor.py     # 数据预处理
│   ├── model_loader.py       # 模型加载和配置
│   ├── trainer.py           # 训练核心功能
│   ├── inference.py         # 推理和评估
│   └── utils.py             # 工具函数
├── main.py                  # 主程序入口
├── pyproject.toml           # 项目配置
└── README.md               # 项目说明
```

## API使用

### 数据处理

```python
from src import DataProcessor

processor = DataProcessor(model_name="microsoft/DialoGPT-medium")
data = processor.load_json_data("train.json")
formatted_data = processor.format_conversation_data(data)
dataset = processor.create_dataset(formatted_data)
```

### 模型训练

```python
from src import FineTuner, ModelConfig, TrainingConfig

model_config = ModelConfig(
    model_name="microsoft/DialoGPT-medium",
    use_lora=True,
    use_quantization=True
)

training_config = TrainingConfig(
    num_train_epochs=3,
    learning_rate=2e-4
)

fine_tuner = FineTuner(model_config)
result = fine_tuner.train(dataset["train"], dataset["test"])
```

### 模型推理

```python
from src import InferenceEngine

engine = InferenceEngine("./outputs")
response = engine.generate_text("你好")
print(response)
```

## 支持的模型

- GPT-2 系列 (如: microsoft/DialoGPT-medium)
- LLaMA 系列 (如: meta-llama/Llama-2-7b-hf)
- DeepSeek 系列 (如: deepseek-ai/deepseek-llm-7b-chat)
- 其他HuggingFace支持的Causal LM模型

### DeepSeek模型使用

DeepSeek模型专门针对中文和多语言场景优化：

```bash
# 使用DeepSeek专用配置
uv run python main.py train --config config_deepseek.yaml

# 或手动修改config.yaml中的模型名
model:
  name: deepseek-ai/deepseek-llm-7b-chat
```

### 本地模型使用（推荐）

为了避免每次训练都重新下载模型，建议先将模型下载到本地：

#### 1. 下载模型到本地
```bash
# 下载DeepSeek模型
uv run python main.py download --model deepseek-ai/deepseek-llm-7b-chat --dir ./models/deepseek-7b

# 下载其他模型
uv run python main.py download --model microsoft/DialoGPT-medium --dir ./models/dialogpt
```

#### 2. 使用本地模型训练
```bash
# 使用本地模型配置
uv run python main.py train --config config_local_model.yaml

# 或在现有配置中修改模型路径
model:
  name: ./models/deepseek-7b  # 使用本地路径
```

#### 本地模型的优势
- 🚀 **加载速度快**: 无需重复下载，节省时间
- 💾 **离线使用**: 不需要网络连接
- 🔒 **版本稳定**: 不会因模型更新影响训练
- 📦 **便于管理**: 统一管理多个模型

## 性能优化指南

### 推理参数优化

为了解决常见的问题（如重复率高、生成质量低），建议调整以下参数：

```yaml
inference:
  temperature: 0.7          # 生成随机性，0.8-1.0增加多样性
  top_p: 0.9              # 核采样，0.8-0.95平衡质量和多样性
  top_k: 50               # 候选token数量，避免低概率token
  repetition_penalty: 1.2 # 重复惩罚，1.1-1.3减少重复
  max_new_tokens: 150     # 最大生成长度
  do_sample: true         # 启用采样生成
```

### 常见问题解决方案

#### 1. 重复率过高 (repetition_rate > 0.4)
```yaml
training:
  learning_rate: 1e-4      # 降低学习率
  num_train_epochs: 5      # 增加训练轮数
  
inference:
  repetition_penalty: 1.3  # 提高重复惩罚
  temperature: 0.8         # 增加随机性
```

#### 2. BLEU分数过低 (bleu_score < 0.05)
- 增加训练数据量和质量
- 使用更长、更多样化的训练数据
- 调整数据预处理参数
- 考虑使用更大的基础模型

#### 3. 推理速度过慢 (tokens_per_second < 2.0)
```yaml
model:
  use_quantization: true   # 启用量化
  load_in_4bit: true       # 使用4bit量化
  
training:
  per_device_train_batch_size: 8  # 增加批次大小
  dataloader_num_workers: 4        # 增加数据加载进程
```

### 评估指标解释

| 指标 | 理想范围 | 说明 |
|------|----------|------|
| `repetition_rate` | < 0.3 | 重复率，越低越好 |
| `bleu_score` | > 0.1 | 与参考文本匹配度，越高越好 |
| `avg_generation_length` | 50-200 | 生成长度，适中为宜 |
| `tokens_per_second` | > 2.0 | 推理速度，越快越好 |
| `avg_inference_time` | < 200ms | 推理延迟，越低越好 |

### 性能调优最佳实践

1. **数据质量优先**
   - 使用高质量、多样化的训练数据
   - 确保数据格式一致性
   - 移除重复和低质量样本

2. **渐进式训练**
   - 从小学习率开始，逐步调整
   - 使用早停机制防止过拟合
   - 定期验证模型效果

3. **参数调优顺序**
   ```
   1. 学习率 → 2. 批次大小 → 3. 训练轮数
   4. LoRA参数 → 5. 推理参数 → 6. 量化设置
   ```

4. **监控训练过程**
   - 观察损失曲线变化
   - 定期评估验证集性能
   - 记录最佳检查点

#### 推荐的DeepSeek模型：
- `deepseek-ai/deepseek-llm-7b-chat` - 对话模型
- `deepseek-ai/deepseek-coder-6.7b-base` - 代码生成模型

#### DeepSeek模型特点：
- 🌏 中文和多语言支持优秀
- 🧠 模型参数量大，需要更多显存
- ⚡ 建议使用LoRA进行高效微调
- 📚 支持长上下文 (4K+ tokens)

## 高级配置示例

### 针对不同场景的优化配置

#### 1. 高质量对话生成配置
```yaml
model:
  name: "deepseek-ai/deepseek-llm-7b-chat"
  use_lora: true
  lora_r: 32
  lora_alpha: 64

training:
  num_train_epochs: 5
  learning_rate: 1e-4
  per_device_train_batch_size: 2
  gradient_accumulation_steps: 8
  
inference:
  temperature: 0.8
  top_p: 0.95
  repetition_penalty: 1.2
  max_new_tokens: 200
```

#### 2. 快速推理配置
```yaml
model:
  name: "microsoft/DialoGPT-medium"
  use_quantization: true
  load_in_4bit: true

training:
  per_device_train_batch_size: 16
  dataloader_num_workers: 8
  fp16: true

inference:
  temperature: 0.6
  top_k: 40
  max_new_tokens: 100
  do_sample: true
```

#### 3. 低资源环境配置
```yaml
model:
  name: "microsoft/DialoGPT-small"
  use_lora: true
  use_quantization: true
  load_in_4bit: true

training:
  per_device_train_batch_size: 1
  gradient_accumulation_steps: 32
  num_train_epochs: 3
  learning_rate: 5e-5

inference:
  temperature: 0.7
  max_new_tokens: 80
```

## 故障排除

### 常见错误及解决方案

#### 1. CUDA内存不足
```bash
# 解决方案：使用更小的批次大小
# 或启用量化
model:
  use_quantization: true
  load_in_4bit: true

training:
  per_device_train_batch_size: 1
  gradient_accumulation_steps: 16
```

#### 2. 模型生成重复内容
```yaml
# 解决方案：调整推理参数
inference:
  temperature: 0.9
  top_p: 0.95
  top_k: 50
  repetition_penalty: 1.3
  do_sample: true
```

#### 3. 训练收敛缓慢
```yaml
# 解决方案：调整学习率和批次大小
training:
  learning_rate: 2e-4
  warmup_ratio: 0.1
  per_device_train_batch_size: 4
  gradient_accumulation_steps: 4
```

## 技术特性

- **LoRA微调**: 使用Low-Rank Adaptation技术进行参数高效微调
- **量化支持**: 支持8bit和4bit量化，减少内存使用
- **梯度累积**: 支持大批次训练
- **混合精度**: 使用FP16加速训练
- **早停机制**: 防止过拟合
- **检查点**: 支持训练中断恢复
- **性能监控**: 实时训练指标和GPU使用率监控
- **自动优化**: 根据硬件自动调整最佳配置参数

## 许可证

MIT License