#!/bin/bash

# ============================================================================
# train_offline.sh - 离线训练脚本 (在 GPU worker 上执行)
# ============================================================================
# 功能:
# 1. 激活已准备好的 conda 环境
# 2. 执行基础模型预训练
# 3. 执行监督微调 (SFT)
# 4. 模型评估
# 5. 生成训练报告
# ============================================================================
# 前置要求:
# - 必须先在联网 CPU worker 上运行 setup_env.sh
# - 确保数据目录 $NANOCHAT_BASE_DIR 可访问
# - 确保有 8 个 GPU 可用 (或修改 nproc_per_node 参数)
# ============================================================================

set -e  # 遇到错误立即退出

# -----------------------------------------------------------------------------
# 配置参数
# -----------------------------------------------------------------------------
CONDA_ENV_NAME="nanochat"
CONDA_ENV_PATH="/mnt/shared-storage-user/puyuan/conda_envs/nanochat"
HOME="/mnt/shared-storage-user/puyuan/code/nanochat"
export NANOCHAT_BASE_DIR="$HOME/.cache/nanochat"
export OMP_NUM_THREADS=1  # 避免多线程竞争
export NANOCHAT_OFFLINE_MODE=1  # 离线模式，不尝试下载文件

current_time=$(date +"%Y%m%d_%H%M%S")

export WANDB_MODE="offline"  # Set to "online" if you want real-time logging
# W&B configuration (optional)
export WANDB_API_KEY="968275bc822c87ac741ecce2f06cdfb54dbc1608"  # Replace with your key

# wandb 配置 (可选)
# 如果要使用 wandb 记录日志，设置环境变量:
#   export WANDB_RUN=my_experiment_name
# 然后运行此脚本
if [ -z "$WANDB_RUN" ]; then
    WANDB_RUN=dummy  # 默认不上传到 wandb
fi

# GPU 数量配置
NUM_GPUS=8  # 根据实际可用 GPU 数量调整

echo "=================================================="
echo "NanoChat 离线训练脚本"
echo "=================================================="
echo "Conda 环境: $CONDA_ENV_NAME"
echo "工作目录: $NANOCHAT_BASE_DIR"
echo "GPU 数量: $NUM_GPUS"
echo "WandB Run: $WANDB_RUN"
echo "=================================================="

# -----------------------------------------------------------------------------
# 1. 检查环境准备
# -----------------------------------------------------------------------------
echo "[检查] 验证环境准备状态..."
if [ ! -d "$NANOCHAT_BASE_DIR" ]; then
    echo "✗ 错误: 工作目录不存在: $NANOCHAT_BASE_DIR"
    echo "请先在联网 CPU worker 上运行: bash runs/setup_env.sh"
    exit 1
fi

if [ ! -f "$NANOCHAT_BASE_DIR/env_info.txt" ]; then
    echo "! 警告: 未找到环境信息文件"
else
    echo "环境信息:"
    cat $NANOCHAT_BASE_DIR/env_info.txt
    echo ""
fi

# 检查数据是否存在
if [ ! -d "$NANOCHAT_BASE_DIR/base_data" ]; then
    echo "✗ 错误: 训练数据不存在"
    echo "请先在联网 CPU worker 上运行: bash runs/setup_env.sh"
    exit 1
fi

# 检查 SFT 数据
if [ ! -f "$NANOCHAT_BASE_DIR/identity_conversations.jsonl" ]; then
    echo "✗ 错误: SFT 对话数据不存在"
    echo "请先在联网 CPU worker 上运行: bash runs/setup_env.sh"
    exit 1
fi

# 检查评估数据集（可选，如果不存在会禁用 CORE 评估）
if [ ! -d "$NANOCHAT_BASE_DIR/eval_bundle" ]; then
    echo "⚠️  警告: 评估数据集 (eval_bundle) 不存在"
    echo "  CORE 评估将被禁用 (--core-metric-every=-1)"
    echo "  如需启用 CORE 评估，请先在联网 CPU worker 上运行:"
    echo "    bash runs/download_eval_bundle.sh"
    echo ""
    CORE_METRIC_EVERY=-1
else
    echo "✓ 评估数据集已就绪"
    CORE_METRIC_EVERY=2000
fi

echo "✓ 环境检查通过"

# 检查并等待数据下载完成
echo ""
echo "[检查] 验证数据集下载状态..."

# 检查是否有后台下载任务
if [ -f "$NANOCHAT_BASE_DIR/env_info.txt" ]; then
    DATASET_DOWNLOAD_PID=$(grep "DATASET_DOWNLOAD_PID=" "$NANOCHAT_BASE_DIR/env_info.txt" | cut -d= -f2)
    DATASET_DOWNLOAD_LOG=$(grep "DATASET_DOWNLOAD_LOG=" "$NANOCHAT_BASE_DIR/env_info.txt" | cut -d= -f2)

    if [ ! -z "$DATASET_DOWNLOAD_PID" ] && [ "$DATASET_DOWNLOAD_PID" != "0" ]; then
        # 检查进程是否还在运行
        if ps -p $DATASET_DOWNLOAD_PID > /dev/null 2>&1; then
            echo "! 检测到数据集仍在下载中 (PID: $DATASET_DOWNLOAD_PID)"
            echo "  日志文件: $DATASET_DOWNLOAD_LOG"
            echo ""
            echo "等待数据下载完成..."
            echo "可以另开终端使用 'tail -f $DATASET_DOWNLOAD_LOG' 查看进度"
            echo ""

            # 等待下载进程完成
            wait $DATASET_DOWNLOAD_PID 2>/dev/null || true

            echo "✓ 数据下载完成"
        else
            echo "✓ 数据下载已完成（进程已结束）"
        fi
    fi
fi

# 验证数据完整性（检查是否有足够的数据分片）
SHARD_COUNT=$(ls -1 $NANOCHAT_BASE_DIR/base_data/shard_*.parquet 2>/dev/null | wc -l)
echo "当前数据分片数量: $SHARD_COUNT"

if [ $SHARD_COUNT -lt 370 ]; then
    echo "⚠️  警告: 数据分片数量不足 ($SHARD_COUNT < 370)"
    echo "  训练可能无法使用完整数据集"
    echo "  如需完整数据集，请等待下载完成"
    read -p "是否继续训练? (y/N): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "已取消训练"
        exit 0
    fi
else
    echo "✓ 数据集完整 ($SHARD_COUNT 个分片)"
fi

# -----------------------------------------------------------------------------
# 2. 激活 Conda 环境（不使用 uv）
# -----------------------------------------------------------------------------
echo "[1/5] 激活 Conda 环境..."
source $(conda info --base)/etc/profile.d/conda.sh
conda activate "$CONDA_ENV_PATH"

if [ "$CONDA_PREFIX" != "$CONDA_ENV_PATH" ]; then
    echo "✗ 错误: 无法激活 Conda 环境: $CONDA_ENV_PATH"
    echo "当前激活的环境: $CONDA_PREFIX"
    echo "请先在联网 CPU worker 上运行: bash runs/setup_env_pip.sh"
    exit 1
fi

echo "✓ Conda 环境已激活: $CONDA_PREFIX"

# 切换到项目根目录
cd "$(dirname "$0")/.."

# 检查 GPU 可用性
echo "检查 GPU 状态..."
python -c "import torch; print(f'CUDA 可用: {torch.cuda.is_available()}'); print(f'GPU 数量: {torch.cuda.device_count()}')"

# -----------------------------------------------------------------------------
# 3. 初始化训练报告
# -----------------------------------------------------------------------------
echo "[2/5] 初始化训练报告..."
python -m nanochat.report reset
echo "✓ 报告已重置"

# -----------------------------------------------------------------------------
# 4. 基础模型预训练
# -----------------------------------------------------------------------------
echo "[3/5] 开始基础模型预训练..."
echo "模型配置:"
echo "  - 深度: 26 层"
echo "  - 数据参数比: 8.25"
echo "  - 设备批量大小: 16"
echo "  - 精度: FP8"
echo ""

START_TIME=$(date +%s)

torchrun --standalone --nproc_per_node=$NUM_GPUS \
    -m scripts.base_train -- \
    --depth=26 \
    --target-param-data-ratio=8.25 \
    --device-batch-size=16 \
    --fp8 \
    --core-metric-every=$CORE_METRIC_EVERY \
    --run=$WANDB_RUN \
    2>&1 | tee "logs/${current_time}_base_train.log"


END_TIME=$(date +%s)
TRAIN_DURATION=$((END_TIME - START_TIME))
echo "✓ 基础模型预训练完成 (耗时: ${TRAIN_DURATION}s)"

# 评估基础模型
echo "评估基础模型..."
torchrun --standalone --nproc_per_node=$NUM_GPUS \
    -m scripts.base_eval -- \
    --device-batch-size=16 \
    2>&1 | tee "logs/${current_time}_base_eval.log"

echo "✓ 基础模型评估完成"

# -----------------------------------------------------------------------------
# 5. 监督微调 (SFT)
# -----------------------------------------------------------------------------
echo "[4/5] 开始监督微调 (SFT)..."
echo "使用对话数据: $NANOCHAT_BASE_DIR/identity_conversations.jsonl"
echo ""

START_TIME=$(date +%s)

torchrun --standalone --nproc_per_node=$NUM_GPUS \
    -m scripts.chat_sft -- \
    --device-batch-size=16 \
    --run=$WANDB_RUN  \
    2>&1 | tee "logs/${current_time}_chat_sft.log"


END_TIME=$(date +%s)
SFT_DURATION=$((END_TIME - START_TIME))
echo "✓ SFT 训练完成 (耗时: ${SFT_DURATION}s)"

# 评估 SFT 模型
echo "评估 SFT 模型..."
torchrun --standalone --nproc_per_node=$NUM_GPUS \
    -m scripts.chat_eval -- \
    -i sft \
    2>&1 | tee "logs/${current_time}_chat_eval.log"


echo "✓ SFT 模型评估完成"

# -----------------------------------------------------------------------------
# 6. 生成训练报告
# -----------------------------------------------------------------------------
echo "[5/5] 生成训练报告..."
python -m nanochat.report generate

# 复制报告到当前目录
if [ -f "$NANOCHAT_BASE_DIR/report/report.md" ]; then
    cp $NANOCHAT_BASE_DIR/report/report.md ./training_report.md
    echo "✓ 训练报告已生成: ./training_report.md"
else
    echo "! 警告: 未找到报告文件"
fi

# -----------------------------------------------------------------------------
# 完成
# -----------------------------------------------------------------------------
TOTAL_DURATION=$((TRAIN_DURATION + SFT_DURATION))
HOURS=$((TOTAL_DURATION / 3600))
MINUTES=$(((TOTAL_DURATION % 3600) / 60))

echo "=================================================="
echo "✓ 训练完成!"
echo "=================================================="
echo "总耗时: ${HOURS}h ${MINUTES}m"
echo "  - 预训练: ${TRAIN_DURATION}s"
echo "  - SFT: ${SFT_DURATION}s"
echo ""
echo "模型保存位置: $NANOCHAT_BASE_DIR"
echo "训练报告: ./training_report.md"
echo "=================================================="
echo ""
echo "接下来可以:"
echo "  1. 测试模型 (CLI):"
echo "     python -m scripts.chat_cli -p \"Why is the sky blue?\""
echo ""
echo "  2. 启动 Web 界面:"
echo "     python -m scripts.chat_web"
echo ""
echo "  3. 交互式对话:"
echo "     python -m scripts.chat_cli"
echo "=================================================="

# 保存训练信息
cat > $NANOCHAT_BASE_DIR/training_info.txt <<EOF
TRAINING_DATE=$(date)
CONDA_ENV=$CONDA_DEFAULT_ENV
NUM_GPUS=$NUM_GPUS
WANDB_RUN=$WANDB_RUN
TOTAL_DURATION=${TOTAL_DURATION}s
PRETRAIN_DURATION=${TRAIN_DURATION}s
SFT_DURATION=${SFT_DURATION}s
EOF

echo "训练信息已保存到: $NANOCHAT_BASE_DIR/training_info.txt"
