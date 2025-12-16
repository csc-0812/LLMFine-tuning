"""
LLM微调主程序入口
支持训练、推理、评估等多种模式
"""

import argparse
import sys
from pathlib import Path

# 添加src目录到Python路径
sys.path.append(str(Path(__file__).parent / "src"))

from src.data_processor import DataProcessor
from src.model_loader import ModelLoader, ModelConfig
from src.trainer import FineTuner, TrainingConfig
from src.inference import InferenceEngine, ModelEvaluator
from src.utils import setup_logging, load_config, validate_config, create_sample_config


def create_parser() -> argparse.ArgumentParser:
    """创建命令行参数解析器"""
    parser = argparse.ArgumentParser(description="LLM Fine-tuning Toolkit")
    
    subparsers = parser.add_subparsers(dest="command", help="可用命令")
    
    # 训练命令
    train_parser = subparsers.add_parser("train", help="训练模型")
    train_parser.add_argument("--config", "-c", required=True, help="配置文件路径")
    train_parser.add_argument("--data", "-d", help="数据文件路径（覆盖配置文件）")
    
    # 推理命令
    infer_parser = subparsers.add_parser("infer", help="模型推理")
    infer_parser.add_argument("--model", "-m", required=True, help="模型路径")
    infer_parser.add_argument("--prompt", "-p", required=False, help="输入提示")
    infer_parser.add_argument("--interactive", "-i", action="store_true", help="交互式对话")
    
    # 评估命令
    eval_parser = subparsers.add_parser("eval", help="评估模型")
    eval_parser.add_argument("--model", "-m", required=True, help="模型路径")
    eval_parser.add_argument("--data", "-d", required=True, help="测试数据路径")
    
    # 配置生成命令
    config_parser = subparsers.add_parser("create-config", help="创建示例配置文件")
    config_parser.add_argument("--output", "-o", default="config.yaml", help="输出路径")
    
    # 模型下载命令
    download_parser = subparsers.add_parser("download", help="下载模型到本地")
    download_parser.add_argument("--model", "-m", required=True, help="模型名称，如: deepseek-ai/deepseek-llm-7b-chat")
    download_parser.add_argument("--dir", "-d", required=True, help="本地保存目录")
    download_parser.add_argument("--token", "-t", help="HuggingFace访问token")
    
    return parser


def train_model(args):
    """训练模型"""
    # 加载配置
    config = load_config(args.config)
    
    if not validate_config(config):
        print("配置文件验证失败")
        return
    
    # 设置日志
    setup_logging(
        log_level="INFO",
        log_file=config["output"].get("logging_dir", "./logs") + "/training.log"
    )
    
    # 创建模型配置
    model_config = ModelConfig(**config["model"])
    
    # 创建训练配置
    training_config = TrainingConfig(**config["training"])
    
    # 加载数据
    data_processor = DataProcessor(
        model_name=model_config.model_name,
        max_length=model_config.max_length
    )
    
    # 使用命令行参数的数据路径（如果提供）
    train_file = args.data if args.data else config["data"]["train_file"]
    
    print(f"正在加载数据: {train_file}")
    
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
        bf16=training_config.bf16,
        device_map=training_config.device_map,
        n_gpu=training_config.n_gpu,
        dataloader_pin_memory=training_config.dataloader_pin_memory,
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


def inference_model(args):
    """模型推理"""
    # 设置日志
    setup_logging(log_level="INFO")
    
    # 创建推理引擎
    print(f"正在加载模型: {args.model}")
    inference_engine = InferenceEngine(args.model)
    
    if args.interactive:
        # 交互式对话
        print("进入交互式对话模式（输入'quit'退出）")
        messages = []
        
        while True:
            user_input = input("\n用户: ")
            if user_input.lower() == 'quit':
                break
            
            messages.append({"role": "user", "content": user_input})
            
            response = inference_engine.chat(messages)
            
            print(f"助手: {response}")
            
            messages.append({"role": "assistant", "content": response})
    else:
        # 单次推理
        print(f"提示: {args.prompt}")
        print("生成中...")
        
        response = inference_engine.generate_text(args.prompt)
        print(f"助手: {response}")


def evaluate_model(args):
    """评估模型"""
    # 设置日志
    setup_logging(log_level="INFO")
    
    # 创建推理引擎
    print(f"正在加载模型: {args.model}")
    inference_engine = InferenceEngine(args.model)
    
    # 创建评估器
    evaluator = ModelEvaluator(inference_engine)
    
    # 加载测试数据
    data_processor = DataProcessor(model_name=args.model)
    
    print(f"正在加载测试数据: {args.data}")
    if args.data.endswith('.json'):
        test_data = data_processor.load_json_data(args.data)
    else:
        test_data = data_processor.load_csv_data(args.data)
    
    # 格式化数据
    formatted_data = data_processor.format_conversation_data(test_data)
    
    # 评估
    print("开始评估...")
    
    # 准备测试提示和参考回复
    test_prompts = [item["input"] for item in test_data[:50]]  # 使用前50条数据
    reference_responses = [item["output"] for item in test_data[:50]]
    
    # 综合评估
    results = evaluator.comprehensive_evaluation(
        test_dataset=None,  # 使用完整数据集
        test_prompts=test_prompts,
        reference_responses=reference_responses
    )
    
    print("\n评估结果:")
    for metric, value in results.items():
        print(f"{metric}: {value}")


def main():
    """主函数"""
    parser = create_parser()
    args = parser.parse_args()
    
    if args.command == "train":
        train_model(args)
    elif args.command == "infer":
        inference_model(args)
    elif args.command == "eval":
        evaluate_model(args)
    elif args.command == "create-config":
        create_sample_config(args.output)
        print(f"示例配置文件已创建: {args.output}")
    elif args.command == "download":
        from src.utils import download_model
        download_model(args.model, args.dir, args.token)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
