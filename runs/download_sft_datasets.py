#!/usr/bin/env python3
"""
下载 chat_sft.py 需要的所有数据集到本地

在有网络的 CPU worker 上运行:
    python runs/download_sft_datasets.py

或指定自定义路径:
    python runs/download_sft_datasets.py --output-dir /path/to/datasets
"""

import argparse
import os
import urllib.request
from datasets import load_dataset


def download_file(url, filepath):
    """下载文件到指定路径"""
    print(f"下载 {url}...")
    with urllib.request.urlopen(url) as response:
        content = response.read()
    with open(filepath, 'wb') as f:
        f.write(content)
    print(f"✓ 已保存到 {filepath}")


def main():
    parser = argparse.ArgumentParser(description='下载 chat_sft.py 所需的所有数据集')
    parser.add_argument('--output-dir', type=str,
                       default='/mnt/shared-storage-user/puyuan/code/nanochat/.cache/nanochat/sft_data',
                       help='数据集保存路径')
    args = parser.parse_args()

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 80)
    print("下载 chat_sft.py 所需的所有数据集")
    print("=" * 80)
    print(f"保存路径: {output_dir}\n")

    # -------------------------------------------------------------------------
    # 1. SmolTalk - HuggingFaceTB/smol-smoltalk
    # -------------------------------------------------------------------------
    print("\n[1/5] 下载 SmolTalk 数据集...")
    print("-" * 80)
    smoltalk_dir = os.path.join(output_dir, "smol-smoltalk")
    try:
        print("  下载训练集 (train)...")
        train_ds = load_dataset(
            "HuggingFaceTB/smol-smoltalk",
            split="train",
            cache_dir=smoltalk_dir
        )
        print(f"  ✓ 训练集: {len(train_ds):,} 条对话")

        print("  下载测试集 (test)...")
        test_ds = load_dataset(
            "HuggingFaceTB/smol-smoltalk",
            split="test",
            cache_dir=smoltalk_dir
        )
        print(f"  ✓ 测试集: {len(test_ds):,} 条对话")
    except Exception as e:
        print(f"  ✗ 错误: {e}")
        return 1

    # -------------------------------------------------------------------------
    # 2. MMLU - cais/mmlu
    # -------------------------------------------------------------------------
    print("\n[2/5] 下载 MMLU 数据集...")
    print("-" * 80)
    mmlu_dir = os.path.join(output_dir, "mmlu")
    try:
        # auxiliary_train subset (用于训练)
        print("  下载 auxiliary_train/train...")
        aux_train_ds = load_dataset(
            "cais/mmlu",
            "auxiliary_train",
            split="train",
            cache_dir=mmlu_dir
        )
        print(f"  ✓ auxiliary_train: {len(aux_train_ds):,} 条")

        # all subset (用于验证) - 只需要 test split
        print("  下载 all/test...")
        all_test_ds = load_dataset(
            "cais/mmlu",
            "all",
            split="test",
            cache_dir=mmlu_dir
        )
        print(f"  ✓ all/test: {len(all_test_ds):,} 条")
    except Exception as e:
        print(f"  ✗ 错误: {e}")
        return 1

    # -------------------------------------------------------------------------
    # 3. GSM8K - openai/gsm8k
    # -------------------------------------------------------------------------
    print("\n[3/5] 下载 GSM8K 数据集...")
    print("-" * 80)
    gsm8k_dir = os.path.join(output_dir, "gsm8k")
    try:
        # main subset (训练和测试都需要)
        print("  下载 main/train...")
        gsm_train_ds = load_dataset(
            "openai/gsm8k",
            "main",
            split="train",
            cache_dir=gsm8k_dir
        )
        print(f"  ✓ main/train: {len(gsm_train_ds):,} 条")

        print("  下载 main/test...")
        gsm_test_ds = load_dataset(
            "openai/gsm8k",
            "main",
            split="test",
            cache_dir=gsm8k_dir
        )
        print(f"  ✓ main/test: {len(gsm_test_ds):,} 条")
    except Exception as e:
        print(f"  ✗ 错误: {e}")
        return 1

    # -------------------------------------------------------------------------
    # 4. CustomJSON - identity_conversations.jsonl
    # -------------------------------------------------------------------------
    print("\n[4/5] 检查 identity_conversations.jsonl...")
    print("-" * 80)
    identity_file = "/mnt/shared-storage-user/puyuan/code/nanochat/.cache/nanochat/identity_conversations.jsonl"
    if os.path.exists(identity_file):
        print(f"  ✓ 文件已存在: {identity_file}")
    else:
        print(f"  ⚠ 警告: 文件不存在: {identity_file}")
        print("  请手动下载或运行:")
        print(f"    curl -L -o {identity_file} https://karpathy-public.s3.us-west-2.amazonaws.com/identity_conversations.jsonl")

    # -------------------------------------------------------------------------
    # 5. SpellingBee - words_alpha.txt
    # -------------------------------------------------------------------------
    print("\n[5/5] 下载 SpellingBee 词表...")
    print("-" * 80)
    words_url = "https://raw.githubusercontent.com/dwyl/english-words/refs/heads/master/words_alpha.txt"
    words_file = os.path.join(output_dir, "words_alpha.txt")
    try:
        download_file(words_url, words_file)
    except Exception as e:
        print(f"  ✗ 错误: {e}")
        return 1

    # -------------------------------------------------------------------------
    # 总结
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("✓ 所有数据集下载完成!")
    print("=" * 80)
    print(f"\n数据集位置: {output_dir}")
    print("\n数据集列表:")
    print(f"  1. SmolTalk:               {smoltalk_dir}")
    print(f"  2. MMLU:                   {mmlu_dir}")
    print(f"  3. GSM8K:                  {gsm8k_dir}")
    print(f"  4. identity_conversations: {identity_file}")
    print(f"  5. words_alpha.txt:        {words_file}")

    print("\n下一步:")
    print("  1. 将整个 sft_data 目录复制到 GPU worker")
    print("  2. 在 GPU worker 上设置环境变量:")
    print(f"     export NANOCHAT_SFT_DATA_DIR={output_dir}")
    print("  3. 或修改任务文件使用离线缓存路径")
    print("  4. 运行 chat_sft.py")

    return 0


if __name__ == "__main__":
    exit(main())
