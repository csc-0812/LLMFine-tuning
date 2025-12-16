"""
数据预处理模块
支持多种数据格式的加载和预处理
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Union, Any

import pandas as pd
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer


class DataProcessor:
    """数据处理器，用于加载和预处理训练数据"""
    
    def __init__(self, model_name: str = "microsoft/DialoGPT-medium", max_length: int = 512):
        """
        初始化数据处理器
        
        Args:
            model_name: 模型名称，用于加载对应的tokenizer
            max_length: 最大序列长度
        """
        self.model_name = model_name
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # 设置padding token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        self.logger = logging.getLogger(__name__)
    
    def load_json_data(self, file_path: Union[str, Path]) -> List[Dict[str, Any]]:
        """
        加载JSON格式的数据
        
        Args:
            file_path: JSON文件路径
            
        Returns:
            数据列表
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"数据文件不存在: {file_path}")
        
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        self.logger.info(f"成功加载 {len(data)} 条数据从 {file_path}")
        return data
    
    def load_csv_data(self, file_path: Union[str, Path]) -> List[Dict[str, Any]]:
        """
        加载CSV格式的数据
        
        Args:
            file_path: CSV文件路径
            
        Returns:
            数据列表
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"数据文件不存在: {file_path}")
        
        df = pd.read_csv(file_path)
        data = df.to_dict('records')
        
        self.logger.info(f"成功加载 {len(data)} 条数据从 {file_path}")
        return data
    
    def format_conversation_data(self, data: List[Dict[str, Any]], 
                                input_field: str = "input", 
                                output_field: str = "output") -> List[Dict[str, str]]:
        """
        格式化对话数据
        
        Args:
            data: 原始数据
            input_field: 输入字段名
            output_field: 输出字段名
            
        Returns:
            格式化后的对话数据
        """
        formatted_data = []
        
        for item in data:
            if input_field in item and output_field in item:
                formatted_data.append({
                    "text": f"{item[input_field]}{self.tokenizer.eos_token}{item[output_field]}{self.tokenizer.eos_token}"
                })
        
        self.logger.info(f"格式化了 {len(formatted_data)} 条对话数据")
        return formatted_data
    
    def format_instruction_data(self, data: List[Dict[str, Any]],
                               instruction_field: str = "instruction",
                               input_field: str = "input", 
                               output_field: str = "output") -> List[Dict[str, str]]:
        """
        格式化指令数据
        
        Args:
            data: 原始数据
            instruction_field: 指令字段名
            input_field: 输入字段名
            output_field: 输出字段名
            
        Returns:
            格式化后的指令数据
        """
        formatted_data = []
        
        for item in data:
            instruction = item.get(instruction_field, "")
            input_text = item.get(input_field, "")
            output_text = item.get(output_field, "")
            
            if instruction and output_text:
                if input_text:
                    prompt = f"{instruction}\n\n{input_text}"
                else:
                    prompt = instruction
                
                formatted_data.append({
                    "text": f"{prompt}{self.tokenizer.eos_token}{output_text}{self.tokenizer.eos_token}"
                })
        
        self.logger.info(f"格式化了 {len(formatted_data)} 条指令数据")
        return formatted_data
    
    def tokenize_function(self, examples: Dict[str, List[str]]) -> Dict[str, List[Any]]:
        """
        对文本进行tokenization
        
        Args:
            examples: 包含文本的字典
            
        Returns:
            Tokenization后的结果
        """
        return self.tokenizer(
            examples["text"],
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_overflowing_tokens=False,
        )
    
    def create_dataset(self, data: List[Dict[str, str]], 
                      test_size: Union[float, int] = 0.2,
                      shuffle: bool = True) -> DatasetDict:
        """
        创建训练和测试数据集
        
        Args:
            data: 格式化后的数据
            test_size: 测试集比例
            shuffle: 是否打乱数据
            
        Returns:
            数据集字典
        """
        if not data:
            raise ValueError("数据为空，无法创建数据集")
        
        # 创建Dataset对象
        dataset = Dataset.from_list(data)
        
        # 如果需要打乱
        if shuffle:
            dataset = dataset.shuffle(seed=42)
        
        # 分割训练集和测试集
        # 参数 test_size 可以是 float 或 int
        dataset_dict = dataset.train_test_split(test_size=test_size, seed=42)
        
        # 对数据集进行tokenization
        tokenized_datasets = dataset_dict.map(
            self.tokenize_function,
            batched=True,
            remove_columns=dataset_dict["train"].column_names
        )
        
        self.logger.info(f"创建数据集完成 - 训练集: {len(tokenized_datasets['train'])}, "
                        f"测试集: {len(tokenized_datasets['test'])}")
        
        return tokenized_datasets
    
    def save_processed_data(self, dataset: DatasetDict, save_path: Union[str, Path]):
        """
        保存处理后的数据集
        
        Args:
            dataset: 处理后的数据集
            save_path: 保存路径
        """
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        dataset.save_to_disk(str(save_path))
        self.logger.info(f"数据集已保存到: {save_path}")


class ConversationDataLoader:
    """对话数据加载器"""
    
    @staticmethod
    def load_conversation_pairs(conversations: List[List[str]]) -> List[Dict[str, str]]:
        """
        加载对话对数据
        
        Args:
            conversations: 对话列表，每个元素是一个对话的轮次列表
            
        Returns:
            对话对数据列表
        """
        data = []
        
        for conv in conversations:
            for i in range(len(conv) - 1):
                data.append({
                    "input": conv[i],
                    "output": conv[i + 1]
                })
        
        return data
    
    @staticmethod
    def load_multi_turn_data(conversations: List[List[str]], 
                           max_turns: int = 3) -> List[Dict[str, str]]:
        """
        加载多轮对话数据
        
        Args:
            conversations: 对话列表
            max_turns: 最大轮次数
            
        Returns:
            多轮对话数据
        """
        data = []
        
        for conv in conversations:
            if len(conv) < 2:
                continue
            
            # 创建不同长度的对话上下文
            for turn_count in range(1, min(max_turns, len(conv))):
                context = conv[:turn_count + 1]
                input_text = "\n".join(context[:-1])
                output_text = context[-1]
                
                data.append({
                    "input": input_text,
                    "output": output_text,
                    "turns": turn_count
                })
        
        return data