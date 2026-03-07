#!/bin/bash

# ============================================================================
# setup_env_pip.sh - 使用 pip 的环境准备脚本 (推荐)
# ============================================================================
# 完全使用 pip 而不是 uv，避免 uv 的依赖解析和下载超时问题
# ============================================================================

set -e

# -----------------------------------------------------------------------------
# 配置参数
# -----------------------------------------------------------------------------
CONDA_ENV_NAME="nanochat"
CONDA_ENV_PATH="/mnt/shared-storage-user/puyuan/conda_envs/nanochat"
PYTHON_VERSION="3.10"
HOME="/mnt/shared-storage-user/puyuan/code/nanochat"
export NANOCHAT_BASE_DIR="$HOME/.cache/nanochat"

echo "=================================================="
echo "NanoChat 环境准备脚本 (使用 pip)"
echo "=================================================="
echo "Conda 环境名: $CONDA_ENV_NAME"
echo "Conda 环境路径: $CONDA_ENV_PATH (共享存储)"
echo "Python 版本: $PYTHON_VERSION"
echo "工作目录: $NANOCHAT_BASE_DIR"
echo "包管理器: pip (不使用 uv)"
echo "=================================================="

# -----------------------------------------------------------------------------
# 1. 创建工作目录
# -----------------------------------------------------------------------------
echo "[1/7] 创建工作目录..."
mkdir -p $NANOCHAT_BASE_DIR
echo "✓ 工作目录已创建: $NANOCHAT_BASE_DIR"

# -----------------------------------------------------------------------------
# 2. 创建 Conda 环境
# -----------------------------------------------------------------------------
echo "[2/7] 创建 Conda 环境..."

# 创建共享存储目录
mkdir -p $(dirname "$CONDA_ENV_PATH")

if [ -d "$CONDA_ENV_PATH" ]; then
    echo "! Conda 环境已存在: $CONDA_ENV_PATH"
    read -p "是否删除并重新创建? (y/N): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        rm -rf "$CONDA_ENV_PATH"
        echo "✓ 已删除旧环境"
    else
        echo "! 跳过环境创建，使用现有环境"
    fi
fi

if [ ! -d "$CONDA_ENV_PATH" ]; then
    conda create -p "$CONDA_ENV_PATH" python=$PYTHON_VERSION -y
    echo "✓ Conda 环境创建完成: $CONDA_ENV_PATH"
else
    echo "✓ 使用现有 Conda 环境: $CONDA_ENV_PATH"
fi

# -----------------------------------------------------------------------------
# 3. 激活环境
# -----------------------------------------------------------------------------
echo "[3/7] 激活 Conda 环境..."
source $(conda info --base)/etc/profile.d/conda.sh
conda activate "$CONDA_ENV_PATH"

if [ "$CONDA_PREFIX" != "$CONDA_ENV_PATH" ]; then
    echo "✗ 错误: 无法激活 Conda 环境: $CONDA_ENV_PATH"
    echo "当前激活的环境: $CONDA_PREFIX"
    exit 1
fi

echo "✓ Conda 环境已激活: $CONDA_PREFIX"
echo "Python 版本: $(python --version)"
echo "pip 版本: $(pip --version)"

# 升级 pip 到最新版本
echo "升级 pip..."
pip install --upgrade pip setuptools wheel
echo "✓ pip 已升级"

# -----------------------------------------------------------------------------
# 4. 安装 PyTorch (GPU 版本)
# -----------------------------------------------------------------------------
echo "[4/7] 安装 PyTorch 和相关依赖..."
echo "这一步会下载约 2-3GB 的数据，可能需要较长时间..."

# 使用 PyTorch 官方源安装 CUDA 12.8 版本
# --index-url 指定主索引为 PyTorch 官方源
# --extra-index-url 添加 PyPI 作为备用源（用于其他依赖）
# pip install torch==2.9.1 \
#     --index-url https://download.pytorch.org/whl/cu128 \
#     --extra-index-url https://pypi.org/simple \
#     --timeout 300

pip install torch==2.9.1

echo "✓ PyTorch 安装完成"

# 验证 PyTorch 安装
python -c "import torch; print(f'PyTorch 版本: {torch.__version__}')"
python -c "import torch; print(f'CUDA 可用: {torch.cuda.is_available()}')"
python -c "import torch; print(f'CUDA 版本: {torch.version.cuda}')" 2>/dev/null || true

# -----------------------------------------------------------------------------
# 5. 安装项目依赖
# -----------------------------------------------------------------------------
echo "[5/7] 安装项目其他依赖..."
cd "$(dirname "$0")/.."

# 从 pyproject.toml 读取依赖并安装
# 由于 pyproject.toml 中已经包含 torch，我们需要跳过它（已经安装）
# 使用 pip install -e . 会安装项目和所有依赖

echo "安装项目依赖（可编辑模式）..."

# 先安装 torchao（它依赖 torch）
pip install torchao==0.15.0 --timeout 300

# 然后安装其他核心依赖
echo "安装其他核心依赖..."
pip install --timeout 300 \
    "datasets>=4.0.0" \
    "fastapi>=0.117.1" \
    "ipykernel>=7.1.0" \
    "kernels>=0.11.7" \
    "matplotlib>=3.10.8" \
    "psutil>=7.1.0" \
    "python-dotenv>=1.2.1" \
    "regex>=2025.9.1" \
    "rustbpe>=0.1.0" \
    "scipy>=1.15.3" \
    "setuptools>=80.9.0" \
    "tabulate>=0.9.0" \
    "tiktoken>=0.11.0" \
    "tokenizers>=0.22.0" \
    "transformers>=4.57.3" \
    "uvicorn>=0.36.0" \
    "wandb>=0.21.3" \
    "zstandard>=0.25.0"

echo "✓ 项目依赖安装完成"

# 将当前项目安装为可编辑模式
echo "安装 nanochat 项目..."
pip install -e . --no-deps  # --no-deps 避免重新安装依赖

echo "✓ nanochat 项目安装完成"

# 验证关键包
echo ""
echo "验证已安装的关键包:"
pip list | grep -E "torch|torchao|transformers|wandb|tiktoken" || true

# -----------------------------------------------------------------------------
# 6. 下载预训练数据集（分阶段，模仿 speedrun.sh）
# -----------------------------------------------------------------------------
echo "[6/8] 下载预训练数据集..."

# 下载前 8 个数据分片用于训练分词器 (~800MB, ~2B 字符)
# 每个分片约 250M 字符，所以 8 个分片 = 2B 字符
echo "下载前 8 个数据分片 (~800MB，用于分词器训练)..."
python -m nanochat.dataset -n 8
echo "✓ 初始 8 个分片下载完成"

# 立即在后台启动完整数据集下载（370 个分片，~37GB）
# 这样分词器训练时数据下载同时进行，节省时间
echo ""
echo "启动后台下载完整数据集（370 个分片，~37GB）..."
echo "后台下载将与分词器训练并行进行"
nohup python -m nanochat.dataset -n 370 > $NANOCHAT_BASE_DIR/dataset_download.log 2>&1 &
DATASET_DOWNLOAD_PID=$!
echo "✓ 后台下载已启动 (PID: $DATASET_DOWNLOAD_PID)"
echo "  日志: $NANOCHAT_BASE_DIR/dataset_download.log"
echo "  监控: tail -f $NANOCHAT_BASE_DIR/dataset_download.log"

# -----------------------------------------------------------------------------
# 7. 训练和评估分词器（在数据下载时进行）
# -----------------------------------------------------------------------------
echo ""
echo "[7/8] 训练分词器（在后台下载数据时进行）..."
echo "使用前 8 个分片训练 BPE 分词器（词汇量: 2^15 = 32768）"
echo "训练使用 CPU，预计需要 2-5 分钟..."

# 训练分词器（使用约 2B 字符，词汇量 32768）
python -m scripts.tok_train
echo "✓ 分词器训练完成"

# 评估分词器（报告压缩率等）
echo ""
echo "评估分词器..."
python -m scripts.tok_eval
echo "✓ 分词器评估完成"

# -----------------------------------------------------------------------------
# 8. 下载 SFT 对话数据
# -----------------------------------------------------------------------------
echo ""
echo "[8/8] 下载 SFT 对话数据..."
curl -L -o $NANOCHAT_BASE_DIR/identity_conversations.jsonl \
    https://karpathy-public.s3.us-west-2.amazonaws.com/identity_conversations.jsonl
echo "✓ SFT 对话数据下载完成 (2.3MB)"



# -----------------------------------------------------------------------------
# 完成 - 等待后台下载
# -----------------------------------------------------------------------------
echo ""
echo "=================================================="
echo "✓ 环境准备基本完成!"
echo "=================================================="
echo "包管理器: pip"
echo "数据目录: $NANOCHAT_BASE_DIR"
echo "Conda 环境: $CONDA_ENV_PATH (共享存储)"
echo ""
echo "已安装的关键包:"
pip list | grep -E "torch|torchao|transformers|wandb" | head -5
echo ""
echo "⚠️  注意："
echo "  完整数据集仍在后台下载中 (PID: $DATASET_DOWNLOAD_PID)"
echo "  日志: $NANOCHAT_BASE_DIR/dataset_download.log"
echo ""
echo "检查下载状态："
echo "  tail -f $NANOCHAT_BASE_DIR/dataset_download.log"
echo ""
echo "等待下载完成："
echo "  wait $DATASET_DOWNLOAD_PID && echo '✓ 数据下载完成'"
echo ""
echo "或者在 GPU worker 上训练前自动等待下载完成："
echo "  bash runs/train_offline.sh"
echo "  (该脚本会自动检查并等待数据下载完成)"
echo "=================================================="

# 保存环境信息和后台任务 PID
cat > $NANOCHAT_BASE_DIR/env_info.txt <<EOF
CONDA_ENV_NAME=$CONDA_ENV_NAME
CONDA_ENV_PATH=$CONDA_ENV_PATH
NANOCHAT_BASE_DIR=$NANOCHAT_BASE_DIR
SETUP_DATE=$(date)
PYTHON_VERSION=$(python --version)
PIP_VERSION=$(pip --version)
PACKAGE_MANAGER=pip
TORCH_VERSION=$(python -c "import torch; print(torch.__version__)" 2>/dev/null || echo "unknown")
CUDA_AVAILABLE=$(python -c "import torch; print(torch.cuda.is_available())" 2>/dev/null || echo "unknown")
DATASET_DOWNLOAD_PID=$DATASET_DOWNLOAD_PID
DATASET_DOWNLOAD_LOG=$NANOCHAT_BASE_DIR/dataset_download.log
EOF

echo "环境信息已保存到: $NANOCHAT_BASE_DIR/env_info.txt"
