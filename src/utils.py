"""
工具模块
提供日志配置、配置文件加载等通用功能
"""

import logging
import yaml
import json
from pathlib import Path
from typing import Dict, Any, Union, Optional


def setup_logging(log_level: str = "INFO",
                 log_file: Optional[Union[str, Path]] = None,
                 format_string: Optional[str] = None) -> logging.Logger:
    """
    设置日志配置
    
    Args:
        log_level: 日志级别
        log_file: 日志文件路径
        format_string: 日志格式字符串
        
    Returns:
        配置好的logger
    """
    if format_string is None:
        format_string = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    # 创建logger
    logger = logging.getLogger()
    logger.setLevel(getattr(logging, log_level.upper()))
    
    # 清除现有的handlers
    logger.handlers.clear()
    
    # 创建formatter
    formatter = logging.Formatter(format_string)
    
    # 添加console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # 添加文件handler（如果指定了文件路径）
    if log_file:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def load_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """
    加载配置文件
    
    Args:
        config_path: 配置文件路径
        
    Returns:
        配置字典
    """
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    
    if config_path.suffix.lower() == '.yaml' or config_path.suffix.lower() == '.yml':
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
    elif config_path.suffix.lower() == '.json':
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
    else:
        raise ValueError(f"不支持的配置文件格式: {config_path.suffix}")
    
    return config


def save_config(config: Dict[str, Any], config_path: Union[str, Path]):
    """
    保存配置文件
    
    Args:
        config: 配置字典
        config_path: 配置文件路径
    """
    config_path = Path(config_path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    
    if config_path.suffix.lower() == '.yaml' or config_path.suffix.lower() == '.yml':
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, allow_unicode=True, indent=2)
    elif config_path.suffix.lower() == '.json':
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config, f, ensure_ascii=False, indent=2)
    else:
        raise ValueError(f"不支持的配置文件格式: {config_path.suffix}")


def create_sample_config(save_path: Union[str, Path] = "config.yaml"):
    """
    创建示例配置文件
    
    Args:
        save_path: 保存路径
    """
    sample_config = {
        "model": {
            "model_name": "microsoft/DialoGPT-medium",
            "max_length": 512,
            "use_lora": True,
            "use_quantization": True,
            "lora_r": 16,
            "lora_alpha": 32,
            "lora_dropout": 0.1,
            "load_in_4bit": True,
            "load_in_8bit": False,
        },
        "training": {
            "num_train_epochs": 3,
            "per_device_train_batch_size": 4,
            "per_device_eval_batch_size": 4,
            "gradient_accumulation_steps": 4,
            "learning_rate": 2e-4,
            "weight_decay": 0.01,
            "warmup_ratio": 0.03,
            "logging_steps": 10,
            "save_steps": 500,
            "eval_steps": 500,
            "fp16": True,
            "dataloader_num_workers": 4,
        },
        "data": {
            "train_file": "data/train.json",
            "test_file": "data/test.json",
            "data_format": "conversation",  # conversation, instruction
            "input_field": "input",
            "output_field": "output",
            "test_size": 0.1,
        },
        "output": {
            "output_dir": "./outputs",
            "logging_dir": "./logs",
        },
        "generation": {
            "max_new_tokens": 512,
            "temperature": 0.7,
            "top_p": 0.9,
            "top_k": 50,
            "repetition_penalty": 1.1,
            "do_sample": True,
        }
    }
    
    save_config(sample_config, save_path)
    print(f"示例配置文件已创建: {save_path}")


def validate_config(config: Dict[str, Any]) -> bool:
    """
    验证配置文件格式
    
    Args:
        config: 配置字典
        
    Returns:
        是否有效
    """
    required_sections = ["model", "training", "data", "output"]
    
    for section in required_sections:
        if section not in config:
            logging.error(f"缺少必需的配置节: {section}")
            return False
    
    # 验证模型配置
    model_config = config["model"]
    required_model_fields = ["model_name", "max_length"]
    for field in required_model_fields:
        if field not in model_config:
            logging.error(f"缺少必需的模型配置字段: {field}")
            return False
    
    # 验证训练配置
    training_config = config["training"]
    required_training_fields = ["num_train_epochs", "per_device_train_batch_size", "learning_rate"]
    for field in required_training_fields:
        if field not in training_config:
            logging.error(f"缺少必需的训练配置字段: {field}")
            return False
    
    # 验证数据配置
    data_config = config["data"]
    if "train_file" not in data_config:
        logging.error("缺少训练文件路径配置")
        return False
    
    return True


def get_device() -> str:
    """
    获取可用设备
    
    Returns:
        设备字符串
    """
    try:
        import torch
        
        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"
    except ImportError:
        return "cpu"


def format_time(seconds: float) -> str:
    """
    格式化时间
    
    Args:
        seconds: 秒数
        
    Returns:
        格式化的时间字符串
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = int(seconds % 60)
    
    if hours > 0:
        return f"{hours}h {minutes}m {seconds}s"
    elif minutes > 0:
        return f"{minutes}m {seconds}s"
    else:
        return f"{seconds}s"


def calculate_model_size(model) -> Dict[str, Any]:
    """
    计算模型大小
    
    Args:
        model: 模型对象
        
    Returns:
        模型大小信息
    """
    try:
        import torch
        
        param_count = sum(p.numel() for p in model.parameters())
        trainable_param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        # 计算模型大小（MB）
        param_size = 0
        buffer_size = 0
        
        for param in model.parameters():
            param_size += param.nelement() * param.element_size()
        
        for buffer in model.buffers():
            buffer_size += buffer.nelement() * buffer.element_size()
        
        model_size_mb = (param_size + buffer_size) / 1024 / 1024
        
        return {
            "total_parameters": param_count,
            "trainable_parameters": trainable_param_count,
            "model_size_mb": model_size_mb,
            "trainable_percentage": (trainable_param_count / param_count) * 100 if param_count > 0 else 0
        }
        
    except Exception as e:
        logging.error(f"计算模型大小失败: {e}")
        return {
            "total_parameters": 0,
            "trainable_parameters": 0,
            "model_size_mb": 0,
            "trainable_percentage": 0
        }


def set_seed(seed: int = 42):
    """
    设置随机种子
    
    Args:
        seed: 随机种子
    """
    import random
    import numpy as np
    
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    
    random.seed(seed)
    np.random.seed(seed)


def download_model(model_name: str, local_dir: str, token: Optional[str] = None):
    """
    下载模型到本地
    
    Args:
        model_name: HuggingFace模型名称
        local_dir: 本地保存目录
        token: HuggingFace访问token（可选）
    """
    try:
        from huggingface_hub import snapshot_download
        from pathlib import Path
        
        print(f"正在下载模型: {model_name}")
        print(f"保存到: {local_dir}")
        
        # 创建本地目录
        local_path = Path(local_dir)
        local_path.mkdir(parents=True, exist_ok=True)
        
        # 下载模型
        downloaded_path = snapshot_download(
            repo_id=model_name,
            local_dir=local_path,
            local_dir_use_symlinks=False,
            token=token
        )
        
        print(f"模型下载完成: {downloaded_path}")
        print(f"本地模型路径: {local_path}")
        print(f"可以在配置文件中使用: name: {local_path}")
        
    except ImportError:
        print("错误: 需要安装huggingface-hub包")
        print("请运行: uv add huggingface-hub")
    except Exception as e:
        print(f"下载失败: {e}")