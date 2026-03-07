#!/bin/bash
# ============================================================================
# download_eval_bundle.sh - 在联网 CPU worker 上下载评估数据集
# ============================================================================
# 功能: 下载 eval_bundle.zip 并解压到指定目录
# 用法: bash runs/download_eval_bundle.sh
# ============================================================================

set -e

HOME="/mnt/shared-storage-user/puyuan/code/nanochat"
export NANOCHAT_BASE_DIR="$HOME/.cache/nanochat"
EVAL_BUNDLE_URL="https://karpathy-public.s3.us-west-2.amazonaws.com/eval_bundle.zip"
DOWNLOAD_DIR="$NANOCHAT_BASE_DIR"
EVAL_BUNDLE_ZIP="$DOWNLOAD_DIR/eval_bundle.zip"
EVAL_BUNDLE_DIR="$DOWNLOAD_DIR/eval_bundle"

echo "=================================================="
echo "下载评估数据集 (eval_bundle)"
echo "=================================================="
echo "下载地址: $EVAL_BUNDLE_URL"
echo "保存目录: $DOWNLOAD_DIR"
echo "=================================================="

# 创建目录
mkdir -p "$DOWNLOAD_DIR"

# 检查是否已下载
if [ -d "$EVAL_BUNDLE_DIR" ]; then
    echo "✓ eval_bundle 已存在: $EVAL_BUNDLE_DIR"
    echo "如需重新下载，请先删除该目录: rm -rf $EVAL_BUNDLE_DIR"
    exit 0
fi

# 下载文件
echo "正在下载 eval_bundle.zip ..."
if command -v wget &> /dev/null; then
    wget -O "$EVAL_BUNDLE_ZIP" "$EVAL_BUNDLE_URL"
elif command -v curl &> /dev/null; then
    curl -L -o "$EVAL_BUNDLE_ZIP" "$EVAL_BUNDLE_URL"
else
    echo "错误: 需要 wget 或 curl 工具"
    exit 1
fi

echo "✓ 下载完成"

# 解压文件
echo "正在解压 eval_bundle.zip ..."
unzip -q "$EVAL_BUNDLE_ZIP" -d "$DOWNLOAD_DIR"
echo "✓ 解压完成"

# 清理 zip 文件
rm -f "$EVAL_BUNDLE_ZIP"
echo "✓ 清理临时文件"

echo "=================================================="
echo "✓ eval_bundle 下载成功"
echo "=================================================="
echo "位置: $EVAL_BUNDLE_DIR"
echo ""
echo "现在可以在离线 GPU worker 上运行训练脚本"
echo "=================================================="
