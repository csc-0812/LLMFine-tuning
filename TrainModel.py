import argparse
import sys
from pathlib import Path

from src.data_processor import DataProcessor
from src.model_loader import ModelLoader, ModelConfig
from src.trainer import FineTuner, TrainingConfig
from src.inference import InferenceEngine, ModelEvaluator
from src.utils import setup_logging, load_config, validate_config, create_sample_config



if __name__ == "__main__":
    # 加载配置
    config = load_config("config.yaml")
    if not validate_config(config):
        print("配置文件验证失败")
        sys.exit(1)
    
    # 设置日志
    setup_logging(
        log_level="INFO",
        log_file=config["output"].get("logging_dir", "./logs") + "/training.log"
    )
    
    print("配置加载成功!")
    print("模型:", config["model"]["model_name"])
    
    # 创建模型配置
    model_config = ModelConfig(**config["model"])
    training_config = TrainingConfig(**config["training"])
    
    # 加载数据
    data_processor = DataProcessor(
        model_name=model_config.model_name,
        max_length=model_config.max_length
    )
    
    print("正在加载数据...")
    train_file = config["data"]["train_file"]
    
    if train_file.endswith('.json'):
        raw_data = data_processor.load_json_data(train_file)
    else:
        raw_data = data_processor.load_csv_data(train_file)
    
    # 格式化数据
    data_format = config["data"].get("data_format", "conversation")
    if data_format == "conversation":
        formatted_data = data_processor.format_conversation_data(
            raw_data,
            input_field=config["data"].get("input_field", "input"),
            output_field=config["data"].get("output_field", "output")
        )
    else:  # instruction
        formatted_data = data_processor.format_instruction_data(
            raw_data,
            instruction_field=config["data"].get("instruction_field", "instruction"),
            input_field=config["data"].get("input_field", "input"),
            output_field=config["data"].get("output_field", "output")
        )
    
    # 创建数据集
    dataset = data_processor.create_dataset(
        formatted_data,
        test_size=config["data"].get("test_size", 0.1)
    )
    
    # 创建训练器
    fine_tuner = FineTuner(
        model_config=model_config,
        output_dir=config["output"]["output_dir"],
        logging_dir=config["output"]["logging_dir"]
    )
    
    # 创建训练参数
    training_args = fine_tuner.create_training_arguments(
        num_train_epochs=training_config.num_train_epochs,
        per_device_train_batch_size=training_config.per_device_train_batch_size,
        per_device_eval_batch_size=training_config.per_device_eval_batch_size,
        gradient_accumulation_steps=training_config.gradient_accumulation_steps,
        learning_rate=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
        warmup_ratio=training_config.warmup_ratio,
        logging_steps=training_config.logging_steps,
        save_steps=training_config.save_steps,
        eval_steps=training_config.eval_steps,
        fp16=training_config.fp16,
        bf16=getattr(training_config, 'bf16', False),
        device_map=getattr(training_config, 'device_map', 'auto'),
        n_gpu=getattr(training_config, 'n_gpu', 1),
        dataloader_pin_memory=getattr(training_config, 'dataloader_pin_memory', True),
        dataloader_num_workers=training_config.dataloader_num_workers,
        report_to=training_config.report_to,
    )
    
    print("开始训练...")
    # 开始训练
    try:
        train_result = fine_tuner.train(dataset["train"], dataset["test"], training_args)
        
        print("训练完成!")
        print(f"最终损失: {train_result['training_loss']:.4f}")
        print(f"训练步数: {train_result['global_step']}")
        print(f"训练时间: {train_result['metrics'].train_runtime}")
        print(f"训练样本/秒: {train_result['metrics'].train_samples_per_second}")
        print(f"训练步数/秒: {train_result['metrics'].train_steps_per_second}")
        print(f"训练总FLOPS: {train_result['metrics'].total_flos}")
        
    except Exception as e:
        print(f"训练过程中出现错误: {e}")
        import traceback
        traceback.print_exc()