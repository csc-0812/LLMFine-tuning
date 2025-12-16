"""
模型加载和配置模块
支持多种预训练模型的加载和配置
"""

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple, Any, Union
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    AutoConfig,
    BitsAndBytesConfig,
    GPT2LMHeadModel,
    GPT2Config,
    LlamaConfig,
    LlamaForCausalLM,
)
from peft import LoraConfig, get_peft_model, TaskType


class ModelLoader:
    """模型加载器，支持多种模型和配置选项"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.supported_models = {
            "gpt2": (GPT2LMHeadModel, GPT2Config),
            "llama": (LlamaForCausalLM, LlamaConfig),
            "deepseek": (AutoModelForCausalLM, AutoConfig),
            "qwen": (AutoModelForCausalLM, AutoConfig),
            "auto": (AutoModelForCausalLM, AutoConfig),
        }
    
    def create_quantization_config(self, 
                                 load_in_8bit: bool = False,
                                 load_in_4bit: bool = True,
                                 bnb_4bit_compute_dtype: torch.dtype = torch.float16,
                                 bnb_4bit_use_double_quant: bool = True,
                                 bnb_4bit_quant_type: str = "nf4") -> Optional[BitsAndBytesConfig]:
        """
        创建量化配置
        
        Args:
            load_in_8bit: 是否使用8bit量化
            load_in_4bit: 是否使用4bit量化
            bnb_4bit_compute_dtype: 4bit量化的计算数据类型
            bnb_4bit_use_double_quant: 是否使用双重量化
            bnb_4bit_quant_type: 4bit量化类型
            
        Returns:
            量化配置对象
        """
        if not (load_in_8bit or load_in_4bit):
            return None
        
        return BitsAndBytesConfig(
            load_in_8bit=load_in_8bit,
            load_in_4bit=load_in_4bit,
            bnb_4bit_compute_dtype=bnb_4bit_compute_dtype,
            bnb_4bit_use_double_quant=bnb_4bit_use_double_quant,
            bnb_4bit_quant_type=bnb_4bit_quant_type,
        )
    
    def create_lora_config(self,
                          r: int = 16,
                          lora_alpha: int = 32,
                          target_modules: Optional[list] = None,
                          lora_dropout: float = 0.1,
                          bias: str = "none",
                          task_type: TaskType = TaskType.CAUSAL_LM) -> LoraConfig:
        """
        创建LoRA配置
        
        Args:
            r: LoRA的rank
            lora_alpha: LoRA的alpha参数
            target_modules: 目标模块列表
            lora_dropout: LoRA的dropout率
            bias: bias设置
            task_type: 任务类型
            
        Returns:
            LoRA配置对象
        """
        return LoraConfig(
            r=r,
            lora_alpha=lora_alpha,
            target_modules=target_modules,
            lora_dropout=lora_dropout,
            bias=bias,
            task_type=task_type,
        )
    
    def get_default_target_modules(self, model_name: str) -> list:
        """
        获取模型的默认target_modules
        
        Args:
            model_name: 模型名称
            
        Returns:
            默认的target_modules列表
        """
        model_name_lower = model_name.lower()
        
        if "llama" in model_name_lower:
            return ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        elif "gpt2" in model_name_lower or "gpt-j" in model_name_lower:
            return ["c_attn", "c_proj", "c_fc"]
        elif "mistral" in model_name_lower:
            return ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        elif "deepseek" in model_name_lower:
            # DeepSeek模型基于LLaMA架构，使用相似的LoRA target modules
            return ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "w1", "w2", "w3"]
        elif "qwen" in model_name_lower:
            # 千问模型基于类似的架构，使用合适的LoRA target modules
            return ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "c_attn", "c_proj"]
        else:
            # 通用配置
            return ["query", "value", "key", "dense", "c_proj", "c_attn", "c_fc"]
    
    def load_model_and_tokenizer(self,
                               model_name: str,
                               use_quantization: bool = True,
                               quantization_config: Optional[BitsAndBytesConfig] = None,
                               device_map: str = "auto",
                               torch_dtype: torch.dtype = torch.float16,
                               trust_remote_code: bool = True) -> Tuple[Any, Any]:
        """
        加载模型和tokenizer
        
        Args:
            model_name: 模型名称或本地路径
            use_quantization: 是否使用量化
            quantization_config: 量化配置
            device_map: 设备映射
            torch_dtype: torch数据类型
            trust_remote_code: 是否信任远程代码
            
        Returns:
            (model, tokenizer) 元组
        """
        # 检查是否为本地路径
        model_path = Path(model_name)
        if model_path.exists() and model_path.is_dir():
            self.logger.info(f"正在加载本地模型: {model_path}")
            is_local_model = True
        else:
            self.logger.info(f"正在加载在线模型: {model_name}")
            is_local_model = False
        
        # 加载tokenizer
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                trust_remote_code=trust_remote_code,
                padding_side="right",
                local_files_only=is_local_model  # 如果是本地模型，只使用本地文件
            )
            
            # 设置pad_token
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
                
        except Exception as e:
            self.logger.error(f"加载tokenizer失败: {e}")
            raise
        
        # 加载模型
        try:
            model_kwargs = {
                "torch_dtype": torch_dtype,
                "device_map": device_map,
                "trust_remote_code": trust_remote_code,
            }
            
            if use_quantization and quantization_config is not None:
                model_kwargs["quantization_config"] = quantization_config
                self.logger.info("使用量化配置加载模型")
            
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                local_files_only=is_local_model,  # 如果是本地模型，只使用本地文件
                **model_kwargs
            )
            
            # 设置模型为推理模式
            model.eval()
            
            self.logger.info(f"模型加载成功，参数量: {model.num_parameters():,}")
            
        except Exception as e:
            self.logger.error(f"加载模型失败: {e}")
            raise
        
        return model, tokenizer
    
    def apply_lora(self,
                   model: Any,
                   lora_config: LoraConfig) -> Any:
        """
        为模型应用LoRA
        
        Args:
            model: 原始模型
            lora_config: LoRA配置
            
        Returns:
            应用LoRA后的模型
        """
        self.logger.info("正在应用LoRA配置...")
        
        try:
            lora_model = get_peft_model(model, lora_config)
            
            # 打印可训练参数信息
            lora_model.print_trainable_parameters()
            
            return lora_model
            
        except Exception as e:
            self.logger.error(f"应用LoRA失败: {e}")
            raise
    
    def prepare_model_for_training(self, model: Any) -> Any:
        """
        为训练准备模型
        
        Args:
            model: 待训练的模型
            
        Returns:
            准备好的模型
        """
        # 如果是量化模型，不需要额外准备
        if hasattr(model, 'is_loaded_in_8bit') or hasattr(model, 'is_loaded_in_4bit'):
            return model
        
        # 对于非量化模型，设置梯度检查点等
        model.gradient_checkpointing_enable()
        model.config.use_cache = False  # 训练时不使用cache
        
        return model
    
    def get_model_info(self, model: Any) -> Dict[str, Any]:
        """
        获取模型信息
        
        Args:
            model: 模型对象
            
        Returns:
            模型信息字典
        """
        info = {
            "model_type": type(model).__name__,
            "num_parameters": model.num_parameters(),
            "num_trainable_parameters": None,
            "is_quantized": False,
            "device": next(model.parameters()).device if hasattr(model, 'parameters') else None,
        }
        
        # 检查是否为量化模型
        if hasattr(model, 'is_loaded_in_8bit'):
            info["is_quantized"] = model.is_loaded_in_8bit
            info["quantization_type"] = "8bit"
        elif hasattr(model, 'is_loaded_in_4bit'):
            info["is_quantized"] = model.is_loaded_in_4bit
            info["quantization_type"] = "4bit"
        
        # 检查是否为PEFT模型
        if hasattr(model, 'print_trainable_parameters'):
            try:
                # 通过计算获得可训练参数数量
                total_params = sum(p.numel() for p in model.parameters())
                trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
                info["num_trainable_parameters"] = trainable_params
                info["trainable_percentage"] = (trainable_params / total_params) * 100
            except:
                pass
        
        return info


class ModelConfig:
    """模型配置类"""
    
    def __init__(self,
                 model_name: str = "microsoft/DialoGPT-medium",
                 max_length: int = 512,
                 use_lora: bool = True,
                 use_quantization: bool = True,
                 lora_r: int = 16,
                 lora_alpha: int = 32,
                 lora_dropout: float = 0.1,
                 load_in_4bit: bool = True,
                 load_in_8bit: bool = False):
        """
        初始化模型配置
        
        Args:
            model_name: 模型名称
            max_length: 最大序列长度
            use_lora: 是否使用LoRA
            use_quantization: 是否使用量化
            lora_r: LoRA rank
            lora_alpha: LoRA alpha
            lora_dropout: LoRA dropout
            load_in_4bit: 是否4bit量化
            load_in_8bit: 是否8bit量化
        """
        self.model_name = model_name
        self.max_length = max_length
        self.use_lora = use_lora
        self.use_quantization = use_quantization
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.load_in_4bit = load_in_4bit
        self.load_in_8bit = load_in_8bit
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "model_name": self.model_name,
            "max_length": self.max_length,
            "use_lora": self.use_lora,
            "use_quantization": self.use_quantization,
            "lora_r": self.lora_r,
            "lora_alpha": self.lora_alpha,
            "lora_dropout": self.lora_dropout,
            "load_in_4bit": self.load_in_4bit,
            "load_in_8bit": self.load_in_8bit,
        }