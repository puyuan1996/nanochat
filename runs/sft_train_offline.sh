#!/bin/bash

# ============================================================================
# sft_train_offline.sh - 仅执行 SFT 训练和评估 (在 GPU worker 上执行)
# ============================================================================
# 功能:
# 1. 加载已训练好的基础模型 (base_train)
# 2. 执行监督微调 (SFT)
# 3. 评估 SFT 模型
# ============================================================================
# 前置要求:
# - 基础模型已训练完成 (存在于 $NANOCHAT_BASE_DIR/base_checkpoints)
# - 已在联网 CPU worker 上下载 smol-smoltalk 数据集
# - 确保有足够 GPU 可用
# ============================================================================

set -e  # 遇到错误立即退出

# -----------------------------------------------------------------------------
# 配置参数
# -----------------------------------------------------------------------------
HOME="/mnt/shared-storage-user/puyuan/code/nanochat"
export NANOCHAT_BASE_DIR="$HOME/.cache/nanochat"
export OMP_NUM_THREADS=1  # 避免多线程竞争
export NANOCHAT_OFFLINE_MODE=1  # 离线模式

current_time=$(date +"%Y%m%d_%H%M%S")

# W&B 配置
export WANDB_MODE="offline"
export WANDB_API_KEY="968275bc822c87ac741ecce2f06cdfb54dbc1608"

if [ -z "$WANDB_RUN" ]; then
    WANDB_RUN=sft_only_$(date +%Y%m%d_%H%M%S)
fi

# GPU 数量配置
NUM_GPUS=${NUM_GPUS:-8}  # 默认8个GPU，可通过环境变量覆盖

# 模型加载配置
MODEL_TAG=${MODEL_TAG:-}  # 留空则自动检测最新模型
MODEL_STEP=${MODEL_STEP:-}  # 留空则使用最新 checkpoint

echo "=================================================="
echo "NanoChat SFT 离线训练脚本"
echo "=================================================="
echo "工作目录: $NANOCHAT_BASE_DIR"
echo "GPU 数量: $NUM_GPUS"
echo "WandB Run: $WANDB_RUN"
echo "模型标签: ${MODEL_TAG:-自动检测}"
echo "模型步数: ${MODEL_STEP:-最新}"
echo "=================================================="

# -----------------------------------------------------------------------------
# 1. 检查环境准备
# -----------------------------------------------------------------------------
echo "[检查] 验证环境准备状态..."

# 检查基础模型是否存在
if [ ! -d "$NANOCHAT_BASE_DIR/base_checkpoints" ]; then
    echo "✗ 错误: 基础模型目录不存在: $NANOCHAT_BASE_DIR/base_checkpoints"
    echo "请先运行基础模型训练"
    exit 1
fi

# 检查是否有模型文件
CHECKPOINT_COUNT=$(find $NANOCHAT_BASE_DIR/base_checkpoints -name "*.pt" 2>/dev/null | wc -l)
if [ $CHECKPOINT_COUNT -eq 0 ]; then
    echo "✗ 错误: 未找到基础模型 checkpoint"
    echo "请先运行基础模型训练"
    exit 1
fi

echo "✓ 找到 $CHECKPOINT_COUNT 个基础模型 checkpoint"

# 检查 SFT 数据
if [ ! -f "$NANOCHAT_BASE_DIR/identity_conversations.jsonl" ]; then
    echo "✗ 错误: SFT 对话数据不存在"
    echo "请先在联网 CPU worker 上运行数据准备脚本"
    exit 1
fi

echo "✓ SFT 对话数据已就绪"

# 检查 HuggingFace 数据集缓存
HF_CACHE_DIR="${HF_DATASETS_CACHE:-$HOME/.cache/huggingface/datasets}"
SMOLTALK_DIR="$HF_CACHE_DIR/HuggingFaceTB___smol-smoltalk"

if [ ! -d "$SMOLTALK_DIR" ]; then
    echo "✗ 错误: smol-smoltalk 数据集未找到"
    echo "  期望位置: $SMOLTALK_DIR"
    echo ""
    echo "请在联网 CPU worker 上运行:"
    echo "  python runs/download_smoltalk.py"
    echo ""
    echo "或设置 HF_DATASETS_CACHE 环境变量指向数据集位置"
    exit 1
fi

echo "✓ smol-smoltalk 数据集已就绪"
echo "  位置: $SMOLTALK_DIR"

echo "✓ 环境检查通过"

# -----------------------------------------------------------------------------
# 2. 激活环境
# -----------------------------------------------------------------------------
echo ""
echo "[1/3] 激活环境..."

# 检查是否使用 conda
if command -v conda &> /dev/null; then
    CONDA_ENV_PATH="/mnt/shared-storage-user/puyuan/conda_envs/nanochat"
    if [ -d "$CONDA_ENV_PATH" ]; then
        echo "使用 Conda 环境..."
        source $(conda info --base)/etc/profile.d/conda.sh
        conda activate "$CONDA_ENV_PATH"
        echo "✓ Conda 环境已激活: $CONDA_PREFIX"
    fi
fi

# 切换到项目根目录
cd "$(dirname "$0")/.."

# 检查 GPU 可用性
echo "检查 GPU 状态..."
python -c "import torch; print(f'CUDA 可用: {torch.cuda.is_available()}'); print(f'GPU 数量: {torch.cuda.device_count()}')"

# -----------------------------------------------------------------------------
# 3. 监督微调 (SFT)
# -----------------------------------------------------------------------------
echo ""
echo "[2/3] 开始监督微调 (SFT)..."
echo "使用对话数据: $NANOCHAT_BASE_DIR/identity_conversations.jsonl"
echo "使用 smol-smoltalk 数据集: $SMOLTALK_DIR"
echo ""

START_TIME=$(date +%s)

# 构建命令参数
SFT_ARGS="--device-batch-size=16 --run=$WANDB_RUN"

# 如果指定了模型标签或步数，添加参数
if [ ! -z "$MODEL_TAG" ]; then
    SFT_ARGS="$SFT_ARGS --model-tag=$MODEL_TAG"
fi

if [ ! -z "$MODEL_STEP" ]; then
    SFT_ARGS="$SFT_ARGS --model-step=$MODEL_STEP"
fi

echo "训练参数: $SFT_ARGS"
echo ""

torchrun --standalone --nproc_per_node=$NUM_GPUS \
    -m scripts.chat_sft -- \
    $SFT_ARGS \
    2>&1 | tee "logs/${current_time}_chat_sft.log"

END_TIME=$(date +%s)
SFT_DURATION=$((END_TIME - START_TIME))
echo "✓ SFT 训练完成 (耗时: ${SFT_DURATION}s)"

# -----------------------------------------------------------------------------
# 4. 评估 SFT 模型
# -----------------------------------------------------------------------------
echo ""
echo "[3/3] 评估 SFT 模型..."

torchrun --standalone --nproc_per_node=$NUM_GPUS \
    -m scripts.chat_eval -- \
    -i sft \
    2>&1 | tee "logs/${current_time}_chat_eval.log"

echo "✓ SFT 模型评估完成"

# -----------------------------------------------------------------------------
# 完成
# -----------------------------------------------------------------------------
HOURS=$((SFT_DURATION / 3600))
MINUTES=$(((SFT_DURATION % 3600) / 60))

echo ""
echo "=================================================="
echo "✓ SFT 训练完成!"
echo "=================================================="
echo "总耗时: ${HOURS}h ${MINUTES}m (${SFT_DURATION}s)"
echo ""
echo "模型保存位置: $NANOCHAT_BASE_DIR/chatsft_checkpoints"
echo "训练日志: logs/${current_time}_chat_sft.log"
echo "评估日志: logs/${current_time}_chat_eval.log"
echo "=================================================="
echo ""
echo "接下来可以:"
echo "  1. 测试模型 (CLI):"
echo "     python -m scripts.chat_cli -i sft -p \"Why is the sky blue?\""
echo ""
echo "  2. 启动 Web 界面:"
echo "     python -m scripts.chat_web -i sft"
echo ""
echo "  3. 交互式命令行对话:"
echo "     bash runs/chat_terminal.sh"
echo "=================================================="

# 保存训练信息
cat > $NANOCHAT_BASE_DIR/sft_training_info.txt <<EOF
TRAINING_DATE=$(date)
NUM_GPUS=$NUM_GPUS
WANDB_RUN=$WANDB_RUN
MODEL_TAG=${MODEL_TAG:-auto-detected}
MODEL_STEP=${MODEL_STEP:-latest}
SFT_DURATION=${SFT_DURATION}s
EOF

echo ""
echo "训练信息已保存到: $NANOCHAT_BASE_DIR/sft_training_info.txt"
