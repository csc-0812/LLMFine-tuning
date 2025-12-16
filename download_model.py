"""
模型下载脚本
用于将HuggingFace模型下载到本地，避免每次训练时重新下载
"""

import os
import sys
from pathlib import Path
from typing import Optional
import argparse
from huggingface_hub import snapshot_download


def download_model(model_name: str, local_dir: str, token: Optional[str] = None):
    """
    下载模型到本地
    
    Args:
        model_name: HuggingFace模型名称
        local_dir: 本地保存目录
        token: HuggingFace访问token（可选）
    """
    try:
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
            token=token,
            ignore_patterns=["*.bin", "*.safetensors"]  # 先跳过大文件，只下载配置
        )
        
        print(f"模型配置下载完成: {downloaded_path}")
        
        # 再次下载模型权重文件
        print("正在下载模型权重文件...")
        snapshot_download(
            repo_id=model_name,
            local_dir=local_path,
            local_dir_use_symlinks=False,
            token=token,
            allow_patterns=["*.bin", "*.safetensors"]  # 只下载权重文件
        )
        
        print(f"模型下载完成: {local_path}")
        print(f"模型大小: {sum(f.stat().st_size for f in local_path.rglob('*') if f.is_file()) / 1024 / 1024:.2f} MB")
        
    except Exception as e:
        print(f"下载失败: {e}")
        sys.exit(1)


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="下载HuggingFace模型到本地")
    parser.add_argument("--model", "-m", required=True, help="模型名称，如: deepseek-ai/deepseek-llm-7b-chat")
    parser.add_argument("--dir", "-d", required=True, help="本地保存目录")
    parser.add_argument("--token", "-t", help="HuggingFace访问token")
    
    args = parser.parse_args()
    
    download_model(args.model, args.dir, args.token)


if __name__ == "__main__":
    main()