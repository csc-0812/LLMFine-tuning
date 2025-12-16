"""
微调训练核心模块
实现LLM的fine-tuning训练功能
"""

import logging
import os
from typing import Dict, Any, Optional, Union, List
from pathlib import Path

import torch
from datasets import DatasetDict
from transformers import (
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    EarlyStoppingCallback,
    get_linear_schedule_with_warmup,
)
from transformers.trainer_utils import EvalPrediction

from .model_loader import ModelLoader, ModelConfig


class FineTuner:
    """LLM微调训练器"""
    
    def __init__(self,
                 model_config: ModelConfig,
                 output_dir: Union[str, Path] = "./outputs",
                 logging_dir: Union[str, Path] = "./logs"):
        """
        初始化微调训练器
        
        Args:
            model_config: 模型配置
            output_dir: 输出目录
            logging_dir: 日志目录
        """
        self.model_config = model_config
        self.output_dir = Path(output_dir)
        self.logging_dir = Path(logging_dir)
        
        # 确保目录存在
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logging_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger = logging.getLogger(__name__)
        self.model_loader = ModelLoader()
        
        # 初始化模型和tokenizer
        self.model = None
        self.tokenizer = None
        self.trainer = None
        
    def setup_model(self):
        """设置模型"""
        self.logger.info("正在设置模型...")
        
        # 创建量化配置
        quantization_config = None
        if self.model_config.use_quantization:
            quantization_config = self.model_loader.create_quantization_config(
                load_in_8bit=self.model_config.load_in_8bit,
                load_in_4bit=self.model_config.load_in_4bit,
            )
        
        # 加载模型和tokenizer
        self.model, self.tokenizer = self.model_loader.load_model_and_tokenizer(
            model_name=self.model_config.model_name,
            use_quantization=self.model_config.use_quantization,
            quantization_config=quantization_config,
        )
        
        # 应用LoRA
        if self.model_config.use_lora:
            target_modules = self.model_loader.get_default_target_modules(
                self.model_config.model_name
            )
            
            lora_config = self.model_loader.create_lora_config(
                r=self.model_config.lora_r,
                lora_alpha=self.model_config.lora_alpha,
                target_modules=target_modules,
                lora_dropout=self.model_config.lora_dropout,
            )
            
            self.model = self.model_loader.apply_lora(self.model, lora_config)
        
        # 为训练准备模型
        self.model = self.model_loader.prepare_model_for_training(self.model)
        
        self.logger.info("模型设置完成")
        
        # 打印模型信息
        model_info = self.model_loader.get_model_info(self.model)
        self.logger.info(f"模型信息: {model_info}")
    
    def create_data_collator(self) -> DataCollatorForLanguageModeling:
        """
        创建数据收集器
        
        Returns:
            数据收集器
        """
        return DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False,  # 使用Causal LM，不是masked language modeling
        )
    
    def create_training_arguments(self,
                                 num_train_epochs: int = 3,
                                 per_device_train_batch_size: int = 4,
                                 per_device_eval_batch_size: int = 4,
                                 gradient_accumulation_steps: int = 4,
                                 learning_rate: float = 2e-4,
                                 weight_decay: float = 0.01,
                                 warmup_ratio: float = 0.03,
                                 logging_steps: int = 10,
                                 save_steps: int = 500,
                                 eval_steps: int = 500,
                                 eval_strategy: str = "steps",
                                 save_strategy: str = "steps",
                                 load_best_model_at_end: bool = True,
                                 metric_for_best_model: str = "eval_loss",
                                 greater_is_better: bool = False,
                                 fp16: bool = True,
                                 bf16: bool = False,
                                 device_map: str = "auto",
                                 n_gpu: int = 1,
                                 dataloader_pin_memory: bool = True,
                                 dataloader_num_workers: int = 4,
                                 report_to: Optional[List[str]] = None) -> TrainingArguments:
        """
        创建训练参数
        
        Args:
            num_train_epochs: 训练轮数
            per_device_train_batch_size: 每设备训练批次大小
            per_device_eval_batch_size: 每设备评估批次大小
            gradient_accumulation_steps: 梯度累积步数
            learning_rate: 学习率
            weight_decay: 权重衰减
            warmup_ratio: 预热比例
            logging_steps: 日志记录步数
            save_steps: 保存步数
            eval_steps: 评估步数
            eval_strategy: 评估策略
            save_strategy: 保存策略
            load_best_model_at_end: 是否在最后加载最佳模型
            metric_for_best_model: 最佳模型指标
            greater_is_better: 是否指标越大越好
            fp16: 是否使用FP16混合精度训练
            bf16: 是否使用BF16混合精度训练
            device_map: 设备映射策略
            n_gpu: GPU数量
            dataloader_pin_memory: 是否固定内存(GPU训练建议开启)
            dataloader_num_workers: 数据加载器工作进程数
            report_to: 报告目标
            
        Returns:
            训练参数对象
        """
        return TrainingArguments(
            output_dir=str(self.output_dir),
            logging_dir=str(self.logging_dir),
            num_train_epochs=num_train_epochs,
            per_device_train_batch_size=per_device_train_batch_size,
            per_device_eval_batch_size=per_device_eval_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            warmup_ratio=warmup_ratio,
            logging_steps=logging_steps,
            save_steps=save_steps,
            eval_steps=eval_steps,
            eval_strategy=eval_strategy,
            save_strategy=save_strategy,
            load_best_model_at_end=load_best_model_at_end,
            metric_for_best_model=metric_for_best_model,
            greater_is_better=greater_is_better,
            fp16=fp16,
            bf16=bf16,
            dataloader_pin_memory=dataloader_pin_memory,
            dataloader_num_workers=dataloader_num_workers,
            report_to=report_to,
            save_total_limit=3,  # 只保存最新的3个检查点
        )
    
    def compute_metrics(self, eval_pred: EvalPrediction) -> Dict[str, float]:
        """
        计算评估指标
        
        Args:
            eval_pred: 评估预测结果
            
        Returns:
            评估指标字典
        """
        predictions, labels = eval_pred
        
        # 计算perplexity
        loss = torch.nn.functional.cross_entropy(
            torch.tensor(predictions).view(-1, predictions.shape[-1]),
            torch.tensor(labels).view(-1),
            reduction='mean'
        )
        perplexity = torch.exp(loss).item()
        
        return {
            "perplexity": perplexity,
            "loss": loss.item(),
        }
    
    def setup_trainer(self,
                     train_dataset: DatasetDict,
                     eval_dataset: Optional[DatasetDict] = None,
                     training_args: Optional[TrainingArguments] = None) -> Trainer:
        """
        设置训练器
        
        Args:
            train_dataset: 训练数据集
            eval_dataset: 评估数据集
            training_args: 训练参数
            
        Returns:
            训练器对象
        """
        if self.model is None or self.tokenizer is None:
            raise ValueError("请先调用setup_model()方法")
        
        # 如果没有提供训练参数，使用默认参数
        if training_args is None:
            training_args = self.create_training_arguments()
        
        # 创建数据收集器
        data_collator = self.create_data_collator()
        
        # 创建训练器
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            compute_metrics=self.compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
        )
        
        self.trainer = trainer
        return trainer
    
    def train(self,
             train_dataset: DatasetDict,
             eval_dataset: Optional[DatasetDict] = None,
             training_args: Optional[TrainingArguments] = None) -> Dict[str, Any]:
        """
        开始训练
        
        Args:
            train_dataset: 训练数据集
            eval_dataset: 评估数据集
            training_args: 训练参数
            
        Returns:
            训练结果
        """
        # 设置模型
        if self.model is None:
            self.setup_model()
        
        # 设置训练器
        self.setup_trainer(train_dataset, eval_dataset, training_args)
        
        self.logger.info("开始训练...")
        
        # 开始训练
        train_result = self.trainer.train()
        
        # 保存模型
        self.trainer.save_model()
        
        # 保存tokenizer
        self.tokenizer.save_pretrained(self.output_dir)
        
        # 记录训练结果
        self.logger.info(f"训练完成! 最终损失: {train_result.training_loss:.4f}")
        
        return {
            "training_loss": train_result.training_loss,
            "global_step": train_result.global_step,
            "metrics": train_result.metrics,
        }
    
    def evaluate(self, eval_dataset: DatasetDict) -> Dict[str, Any]:
        """
        评估模型
        
        Args:
            eval_dataset: 评估数据集
            
        Returns:
            评估结果
        """
        if self.trainer is None:
            raise ValueError("请先调用train()方法或setup_trainer()方法")
        
        self.logger.info("开始评估...")
        
        eval_result = self.trainer.evaluate(eval_dataset)
        
        self.logger.info(f"评估完成! 评估损失: {eval_result['eval_loss']:.4f}")
        
        return eval_result
    
    def save_checkpoint(self, checkpoint_name: str):
        """
        保存检查点
        
        Args:
            checkpoint_name: 检查点名称
        """
        if self.trainer is None:
            raise ValueError("训练器未初始化")
        
        checkpoint_path = self.output_dir / checkpoint_name
        self.trainer.save_model(str(checkpoint_path))
        self.tokenizer.save_pretrained(str(checkpoint_path))
        
        self.logger.info(f"检查点已保存到: {checkpoint_path}")
    
    def load_checkpoint(self, checkpoint_path: Union[str, Path]):
        """
        加载检查点
        
        Args:
            checkpoint_path: 检查点路径
        """
        checkpoint_path = Path(checkpoint_path)
        
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"检查点不存在: {checkpoint_path}")
        
        if self.trainer is None:
            raise ValueError("训练器未初始化")
        
        # 加载模型
        self.trainer.model = self.trainer.model.from_pretrained(
            str(checkpoint_path),
            device_map="auto"
        )
        
        # 加载tokenizer
        self.tokenizer = self.trainer.tokenizer.from_pretrained(str(checkpoint_path))
        
        self.logger.info(f"检查点已加载: {checkpoint_path}")
    
    def resume_training(self,
                      train_dataset: DatasetDict,
                      eval_dataset: Optional[DatasetDict] = None,
                      checkpoint_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
        """
        恢复训练
        
        Args:
            train_dataset: 训练数据集
            eval_dataset: 评估数据集
            checkpoint_path: 检查点路径
            
        Returns:
            训练结果
        """
        if checkpoint_path:
            self.load_checkpoint(checkpoint_path)
        
        return self.train(train_dataset, eval_dataset)


class TrainingConfig:
    """训练配置类"""
    
    def __init__(self,
                 num_train_epochs: int = 3,
                 per_device_train_batch_size: int = 4,
                 per_device_eval_batch_size: int = 4,
                 gradient_accumulation_steps: int = 4,
                 learning_rate: float = 2e-4,
                 weight_decay: float = 0.01,
                 warmup_ratio: float = 0.03,
                 logging_steps: int = 10,
                 save_steps: int = 500,
                 eval_steps: int = 500,
                 fp16: bool = True,
                 bf16: bool = False,
                 device_map: str = "auto",
                 n_gpu: int = 1,
                 dataloader_pin_memory: bool = True,
                 dataloader_num_workers: int = 4,
                 report_to: Optional[List[str]] = None):
        """
        初始化训练配置
        
        Args:
            num_train_epochs: 训练轮数
            per_device_train_batch_size: 每设备训练批次大小
            per_device_eval_batch_size: 每设备评估批次大小
            gradient_accumulation_steps: 梯度累积步数
            learning_rate: 学习率
            weight_decay: 权重衰减
            warmup_ratio: 预热比例
            logging_steps: 日志记录步数
            save_steps: 保存步数
            eval_steps: 评估步数
            fp16: 是否使用FP16混合精度训练
            bf16: 是否使用BF16混合精度训练
            device_map: 设备映射策略
            n_gpu: GPU数量
            dataloader_pin_memory: 是否固定内存(GPU训练建议开启)
            dataloader_num_workers: 数据加载器工作进程数
            report_to: 报告目标
        """
        self.num_train_epochs = num_train_epochs
        self.per_device_train_batch_size = per_device_train_batch_size
        self.per_device_eval_batch_size = per_device_eval_batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.warmup_ratio = warmup_ratio
        self.logging_steps = logging_steps
        self.save_steps = save_steps
        self.eval_steps = eval_steps
        self.fp16 = fp16
        self.bf16 = bf16
        self.device_map = device_map
        self.n_gpu = n_gpu
        self.dataloader_pin_memory = dataloader_pin_memory
        self.dataloader_num_workers = dataloader_num_workers
        self.report_to = report_to
        self.dataloader_num_workers = dataloader_num_workers
        self.report_to = report_to
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "num_train_epochs": self.num_train_epochs,
            "per_device_train_batch_size": self.per_device_train_batch_size,
            "per_device_eval_batch_size": self.per_device_eval_batch_size,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "warmup_ratio": self.warmup_ratio,
            "logging_steps": self.logging_steps,
            "save_steps": self.save_steps,
            "eval_steps": self.eval_steps,
            "fp16": self.fp16,
            "dataloader_num_workers": self.dataloader_num_workers,
            "report_to": self.report_to,
        }