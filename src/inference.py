"""
推理和评估模块
实现模型推理和性能评估功能
"""

import logging
import time
from typing import Dict, List, Optional, Union, Any, Tuple
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from datasets import Dataset
import numpy as np
from tqdm import tqdm

from .model_loader import ModelLoader


class InferenceEngine:
    """推理引擎，用于模型推理和生成"""
    
    def __init__(self,
                 model_path: Union[str, Path],
                 device: str = "auto",
                 torch_dtype: torch.dtype = torch.float16):
        """
        初始化推理引擎
        
        Args:
            model_path: 模型路径
            device: 设备
            torch_dtype: torch数据类型
        """
        self.model_path = Path(model_path)
        self.device = device
        self.torch_dtype = torch_dtype
        self.logger = logging.getLogger(__name__)
        
        self.model = None
        self.tokenizer = None
        self.generation_config = None
        
        # 加载模型和tokenizer
        self.load_model()
    
    def load_model(self):
        """加载模型和tokenizer"""
        try:
            self.logger.info(f"正在加载模型: {self.model_path}")
            
            # 加载tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                trust_remote_code=True,
                padding_side="right"
            )
            
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # 加载模型
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                torch_dtype=self.torch_dtype,
                device_map=self.device,
                trust_remote_code=True
            )
            
            # 设置为推理模式
            self.model.eval()
            
            # 创建默认生成配置
            self.create_generation_config()
            
            self.logger.info("模型加载完成")
            
        except Exception as e:
            self.logger.error(f"模型加载失败: {e}")
            raise
    
    def create_generation_config(self,
                               max_new_tokens: int = 512,
                               min_new_tokens: int = 1,
                               temperature: float = 0.7,
                               top_p: float = 0.9,
                               top_k: int = 50,
                               repetition_penalty: float = 1.1,
                               do_sample: bool = True,
                               pad_token_id: Optional[int] = None,
                               eos_token_id: Optional[int] = None):
        """
        创建生成配置
        
        Args:
            max_new_tokens: 最大生成token数
            min_new_tokens: 最小生成token数
            temperature: 温度参数
            top_p: top-p采样参数
            top_k: top-k采样参数
            repetition_penalty: 重复惩罚
            do_sample: 是否采样
            pad_token_id: pad token ID
            eos_token_id: eos token ID
        """
        if pad_token_id is None:
            pad_token_id = self.tokenizer.pad_token_id
        if eos_token_id is None:
            eos_token_id = self.tokenizer.eos_token_id
            
        self.generation_config = GenerationConfig(
            max_new_tokens=max_new_tokens,
            min_new_tokens=min_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            do_sample=do_sample,
            pad_token_id=pad_token_id,
            eos_token_id=eos_token_id,
        )
    
    def generate_text(self,
                     prompt: str,
                     generation_config: Optional[GenerationConfig] = None,
                     return_full_text: bool = False) -> str:
        """
        生成文本
        
        Args:
            prompt: 输入提示
            generation_config: 生成配置
            return_full_text: 是否返回完整文本（包含输入）
            
        Returns:
            生成的文本
        """
        if generation_config is None:
            generation_config = self.generation_config
        
        # 编码输入
        inputs = self.tokenizer(prompt, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        
        # 生成
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                generation_config=generation_config,
                return_dict_in_generate=True,
            )
        
        # 解码输出
        generated_tokens = outputs.sequences[0]
        
        if return_full_text:
            return self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
        else:
            # 只返回生成的部分
            response_tokens = generated_tokens[inputs["input_ids"].shape[1]:]
            return self.tokenizer.decode(response_tokens, skip_special_tokens=True)
    
    def batch_generate(self,
                      prompts: List[str],
                      generation_config: Optional[GenerationConfig] = None,
                      batch_size: int = 4) -> List[str]:
        """
        批量生成文本
        
        Args:
            prompts: 输入提示列表
            generation_config: 生成配置
            batch_size: 批次大小
            
        Returns:
            生成的文本列表
        """
        if generation_config is None:
            generation_config = self.generation_config
        
        results = []
        
        for i in tqdm(range(0, len(prompts), batch_size), desc="生成中"):
            batch_prompts = prompts[i:i + batch_size]
            
            # 编码批次
            inputs = self.tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1024
            )
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
            
            # 生成
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    generation_config=generation_config,
                    return_dict_in_generate=True,
                )
            
            # 解码输出
            for j, generated_tokens in enumerate(outputs.sequences):
                response_tokens = generated_tokens[inputs["input_ids"][j].shape[0]:]
                result = self.tokenizer.decode(response_tokens, skip_special_tokens=True)
                results.append(result)
        
        return results
    
    def chat(self,
            messages: List[Dict[str, str]],
            generation_config: Optional[GenerationConfig] = None) -> str:
        """
        对话生成
        
        Args:
            messages: 对话历史，格式为[{"role": "user", "content": "..."}, ...]
            generation_config: 生成配置
            
        Returns:
            回复文本
        """
        # 构建对话提示
        prompt = self.build_chat_prompt(messages)
        
        # 生成回复
        response = self.generate_text(prompt, generation_config)
        
        return response
    
    def build_chat_prompt(self, messages: List[Dict[str, str]]) -> str:
        """
        构建对话提示
        
        Args:
            messages: 对话历史
            
        Returns:
            格式化的提示
        """
        prompt_parts = []
        
        for message in messages:
            role = message.get("role", "user")
            content = message.get("content", "")
            
            if role == "user":
                prompt_parts.append(f"用户: {content}")
            elif role == "assistant":
                prompt_parts.append(f"助手: {content}")
            else:
                prompt_parts.append(f"{role}: {content}")
        
        # 添加助手回复的提示
        prompt_parts.append("助手: ")
        
        return "\n".join(prompt_parts)


class ModelEvaluator:
    """模型评估器"""
    
    def __init__(self, inference_engine: InferenceEngine):
        """
        初始化评估器
        
        Args:
            inference_engine: 推理引擎
        """
        self.inference_engine = inference_engine
        self.logger = logging.getLogger(__name__)
    
    def evaluate_perplexity(self, test_dataset: Dataset) -> float:
        """
        计算困惑度
        
        Args:
            test_dataset: 测试数据集
            
        Returns:
            困惑度
        """
        self.logger.info("正在计算困惑度...")
        
        total_loss = 0.0
        total_tokens = 0
        
        model = self.inference_engine.model
        tokenizer = self.inference_engine.tokenizer
        
        for batch in tqdm(test_dataset, desc="计算困惑度"):
            # 准备输入
            inputs = tokenizer(
                batch["text"],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1024
            )
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
            
            # 计算损失
            with torch.no_grad():
                outputs = model(**inputs, labels=inputs["input_ids"])
                loss = outputs.loss
                
                batch_size = inputs["input_ids"].shape[0]
                total_loss += loss.item() * batch_size
                total_tokens += torch.sum(inputs["attention_mask"]).item()
        
        # 计算平均困惑度
        avg_loss = total_loss / total_tokens
        perplexity = np.exp(avg_loss)
        
        self.logger.info(f"困惑度: {perplexity:.4f}")
        return perplexity
    
    def evaluate_generation_quality(self,
                                 test_prompts: List[str],
                                 reference_responses: List[str],
                                 generation_config: Optional[GenerationConfig] = None) -> Dict[str, float]:
        """
        评估生成质量
        
        Args:
            test_prompts: 测试提示列表
            reference_responses: 参考回复列表
            generation_config: 生成配置
            
        Returns:
            评估指标字典
        """
        if len(test_prompts) != len(reference_responses):
            raise ValueError("测试提示和参考回复数量不匹配")
        
        self.logger.info("正在评估生成质量...")
        
        # 生成回复
        generated_responses = self.inference_engine.batch_generate(
            test_prompts, generation_config, batch_size=4
        )
        
        # 计算基本指标
        metrics = {}
        
        # 平均长度
        avg_gen_length = np.mean([len(resp.split()) for resp in generated_responses])
        metrics["avg_generation_length"] = avg_gen_length
        
        # 重复率（简单的基于n-gram的重复检测）
        repetition_rate = self._calculate_repetition_rate(generated_responses)
        metrics["repetition_rate"] = repetition_rate
        
        # 与参考回复的BLEU分数（简单版本）
        bleu_score = self._calculate_simple_bleu(generated_responses, reference_responses)
        metrics["bleu_score"] = bleu_score
        
        self.logger.info(f"生成质量评估完成: {metrics}")
        return metrics
    
    def _calculate_repetition_rate(self, responses: List[str]) -> float:
        """计算重复率"""
        total_repetitions = 0
        total_ngrams = 0
        
        for response in responses:
            words = response.split()
            if len(words) < 2:
                continue
            
            # 计算bigram重复
            bigrams = [(words[i], words[i+1]) for i in range(len(words)-1)]
            unique_bigrams = set(bigrams)
            
            total_ngrams += len(bigrams)
            total_repetitions += len(bigrams) - len(unique_bigrams)
        
        return total_repetitions / total_ngrams if total_ngrams > 0 else 0.0
    
    def _calculate_simple_bleu(self, 
                             generated_responses: List[str], 
                             reference_responses: List[str]) -> float:
        """计算简单的BLEU分数"""
        total_bleu = 0.0
        count = 0
        
        for gen_resp, ref_resp in zip(generated_responses, reference_responses):
            gen_words = set(gen_resp.split())
            ref_words = set(ref_resp.split())
            
            if len(ref_words) == 0:
                continue
            
            # 简单的精确率作为BLEU的近似
            intersection = gen_words.intersection(ref_words)
            precision = len(intersection) / len(gen_words) if len(gen_words) > 0 else 0.0
            
            total_bleu += precision
            count += 1
        
        return total_bleu / count if count > 0 else 0.0
    
    def evaluate_speed(self,
                      test_prompts: List[str],
                      num_runs: int = 3) -> Dict[str, float]:
        """
        评估推理速度
        
        Args:
            test_prompts: 测试提示列表
            num_runs: 运行次数
            
        Returns:
            速度指标字典
        """
        self.logger.info("正在评估推理速度...")
        
        times = []
        tokens_generated = []
        
        for run in range(num_runs):
            start_time = time.time()
            
            generated_texts = self.inference_engine.batch_generate(
                test_prompts, batch_size=1
            )
            
            end_time = time.time()
            run_time = end_time - start_time
            times.append(run_time)
            
            # 计算生成的token数
            run_tokens = sum(len(text.split()) for text in generated_texts)
            tokens_generated.append(run_tokens)
        
        # 计算平均指标
        avg_time = np.mean(times)
        total_tokens = sum(tokens_generated)
        
        metrics = {
            "avg_inference_time": avg_time,
            "tokens_per_second": total_tokens / sum(times),
            "time_per_prompt": avg_time / len(test_prompts),
        }
        
        self.logger.info(f"速度评估完成: {metrics}")
        return metrics
    
    def comprehensive_evaluation(self,
                               test_dataset: Optional[Dataset],
                               test_prompts: List[str],
                               reference_responses: List[str],
                               generation_config: Optional[GenerationConfig] = None) -> Dict[str, Any]:
        """
        综合评估
        
        Args:
            test_dataset: 测试数据集（可选）
            test_prompts: 测试提示列表
            reference_responses: 参考回复列表
            generation_config: 生成配置
            
        Returns:
            综合评估结果
        """
        results = {}
        
        # 困惑度评估（仅在有数据集时进行）
        if test_dataset is not None:
            try:
                perplexity = self.evaluate_perplexity(test_dataset)
                results["perplexity"] = perplexity
            except Exception as e:
                self.logger.warning(f"困惑度评估失败: {e}")
        
        # 生成质量评估
        try:
            quality_metrics = self.evaluate_generation_quality(
                test_prompts, reference_responses, generation_config
            )
            results.update(quality_metrics)
        except Exception as e:
            self.logger.warning(f"生成质量评估失败: {e}")
        
        # 速度评估
        try:
            speed_metrics = self.evaluate_speed(test_prompts[:10])  # 使用前10个提示测试速度
            results.update(speed_metrics)
        except Exception as e:
            self.logger.warning(f"速度评估失败: {e}")
        
        return results