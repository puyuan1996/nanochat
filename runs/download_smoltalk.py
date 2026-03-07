#!/usr/bin/env python3
"""
下载 HuggingFaceTB/smol-smoltalk 数据集到本地

在有网络的 CPU worker 上运行:
    python runs/download_smoltalk.py

或指定自定义路径:
    python runs/download_smoltalk.py --output-dir /path/to/datasets
"""

import argparse
import os
from datasets import load_dataset

def main():
    parser = argparse.ArgumentParser(description='下载 smol-smoltalk 数据集')
    parser.add_argument('--output-dir', type=str,
                       default=None,
                       help='数据集保存路径 (默认: $HOME/.cache/huggingface/datasets)')
    parser.add_argument('--dataset-name', type=str,
                       default='HuggingFaceTB/smol-smoltalk',
                       help='数据集名称 (默认: HuggingFaceTB/smol-smoltalk)')
    args = parser.parse_args()

    print("="*80)
    print("下载 HuggingFaceTB/smol-smoltalk 数据集")
    print("="*80)
    print(f"\n数据集: {args.dataset_name}")

    if args.output_dir:
        cache_dir = args.output_dir
        print(f"保存路径: {cache_dir}")
    else:
        cache_dir = None  # 使用默认缓存路径
        print(f"保存路径: 使用默认缓存 (~/.cache/huggingface/datasets)")

    print("\n正在下载数据集...")
    print("注意: 首次下载可能需要较长时间")
    print()

    try:
        # 下载训练集
        print("[1/2] 下载训练集 (train split)...")
        train_ds = load_dataset(
            args.dataset_name,
            split="train",
            cache_dir=cache_dir
        )
        print(f"✓ 训练集下载完成: {len(train_ds):,} 条对话")

        # 下载测试集
        print("\n[2/2] 下载测试集 (test split)...")
        test_ds = load_dataset(
            args.dataset_name,
            split="test",
            cache_dir=cache_dir
        )
        print(f"✓ 测试集下载完成: {len(test_ds):,} 条对话")

        print("\n" + "="*80)
        print("✓ 数据集下载完成!")
        print("="*80)

        # 显示数据集存储位置
        if cache_dir:
            dataset_path = os.path.join(cache_dir, "HuggingFaceTB___smol-smoltalk")
        else:
            dataset_path = os.path.expanduser("~/.cache/huggingface/datasets/HuggingFaceTB___smol-smoltalk")

        print(f"\n数据集位置: {dataset_path}")
        print("\n现在可以在离线环境中使用此数据集了")
        print("\n重要提示:")
        print("  如果要在另一台机器上使用，请复制整个 HuggingFace 缓存目录:")
        if cache_dir:
            print(f"    {cache_dir}")
        else:
            print(f"    ~/.cache/huggingface/datasets/")
        print("\n  到目标机器的相同路径，或设置环境变量:")
        print("    export HF_DATASETS_CACHE=/path/to/datasets")

        # 显示一个示例
        print("\n" + "="*80)
        print("数据集示例:")
        print("="*80)
        example = train_ds[0]
        print(f"\n第一条对话包含 {len(example['messages'])} 条消息:")
        for i, msg in enumerate(example['messages'][:3]):  # 只显示前3条
            print(f"\n消息 {i+1} ({msg['role']}):")
            content = msg['content']
            if len(content) > 200:
                content = content[:200] + "..."
            print(f"  {content}")
        if len(example['messages']) > 3:
            print(f"\n  ... (还有 {len(example['messages']) - 3} 条消息)")

    except Exception as e:
        print(f"\n✗ 错误: 下载失败")
        print(f"  {str(e)}")
        print("\n可能的解决方案:")
        print("  1. 检查网络连接")
        print("  2. 检查是否需要 HuggingFace 访问令牌")
        print("  3. 尝试设置代理: export HF_ENDPOINT=https://hf-mirror.com")
        return 1

    return 0

if __name__ == "__main__":
    exit(main())
