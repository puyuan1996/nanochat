#!/bin/bash

# ============================================================================
# chat_terminal.sh - 命令行终端对话脚本（简化版）
# ============================================================================
# 使用方法:
#   bash runs/chat_terminal.sh              # 使用 SFT 模型
#   bash runs/chat_terminal.sh base         # 使用基础模型
#   bash runs/chat_terminal.sh sft          # 使用 SFT 模型
#
# 环境变量:
#   MODEL_TAG    - 指定模型标签 (例如: d26)
#   MODEL_STEP   - 指定模型步数 (例如: 7226)
#   TEMPERATURE  - 生成温度 (默认: 0.8)
#   TOP_K        - Top-K 采样 (默认: 50)
#   MAX_TOKENS   - 最大生成 token 数 (默认: 512)
# ============================================================================

set -e

# 模型源：base|sft|rl (默认: sft)
MODEL_SOURCE=${1:-sft}

# 从环境变量读取参数
MODEL_TAG=${MODEL_TAG:-}
MODEL_STEP=${MODEL_STEP:-}
TEMPERATURE=${TEMPERATURE:-0.8}
TOP_K=${TOP_K:-50}
MAX_TOKENS=${MAX_TOKENS:-512}

# 设置离线模式环境变量（避免 flash_attention 尝试网络下载）
export NANOCHAT_OFFLINE_MODE=1
export HF_HUB_OFFLINE=1

# 清除分布式训练环境变量（避免脚本卡在 dist.barrier()）
unset RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT

# 激活环境（如果需要）
if command -v conda &> /dev/null; then
    CONDA_ENV_PATH="/mnt/shared-storage-user/puyuan/conda_envs/nanochat"
    if [ -d "$CONDA_ENV_PATH" ]; then
        source $(conda info --base)/etc/profile.d/conda.sh
        conda activate "$CONDA_ENV_PATH" 2>/dev/null || true
    fi
fi

# 切换到项目根目录
cd "$(dirname "$0")/.."

# 构建 Python 命令参数
PYTHON_ARGS="-i $MODEL_SOURCE -t $TEMPERATURE -k $TOP_K -m $MAX_TOKENS"

if [ ! -z "$MODEL_TAG" ]; then
    PYTHON_ARGS="$PYTHON_ARGS -g $MODEL_TAG"
fi

if [ ! -z "$MODEL_STEP" ]; then
    PYTHON_ARGS="$PYTHON_ARGS -s $MODEL_STEP"
fi

# 运行 Python 脚本
python -m scripts.chat_terminal $PYTHON_ARGS
