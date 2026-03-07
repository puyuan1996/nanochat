#!/bin/bash

# ============================================================================
# download_dataset.sh - Nanochat 数据集下载专用脚本
# ============================================================================
# 功能：下载 370 个训练分片 (~37GB)
# 特性：支持断点续传检查（如果文件数满足则跳过），健壮的日志记录
# ============================================================================

set -e

# -----------------------------------------------------------------------------
# 1. 配置参数
# -----------------------------------------------------------------------------
# 目标分片总数
TARGET_SHARD_COUNT=370

# 默认基础目录 (如果环境变量未设置，则使用此默认值)
# 注意：这里保留了原脚本的逻辑，优先使用环境变量，否则回退到默认路径
DEFAULT_BASE_DIR="/mnt/shared-storage-user/puyuan/code/nanochat/.cache/nanochat/base_data"

export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$DEFAULT_BASE_DIR}"

# 日志文件路径（放在数据目录中）
LOG_FILE="$NANOCHAT_BASE_DIR/dataset_download_standalone.log"

# 颜色定义
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# -----------------------------------------------------------------------------
# 2. 辅助函数
# -----------------------------------------------------------------------------
log() {
    echo -e "[$(date '+%Y-%m-%d %H:%M:%S')] $1"
}

check_existing_shards() {
    # 查找目录下名为 shard_*.parquet 的完整文件数量（排除 .tmp 临时文件）
    if [ -d "$NANOCHAT_BASE_DIR" ]; then
        count=$(find "$NANOCHAT_BASE_DIR" -type f -name "shard_*.parquet" ! -name "*.tmp" | wc -l)
        echo $count
    else
        echo 0
    fi
}

clean_temp_files() {
    # 清理所有临时文件，这些通常是之前下载中断留下的
    if [ -d "$NANOCHAT_BASE_DIR" ]; then
        temp_count=$(find "$NANOCHAT_BASE_DIR" -type f -name "*.tmp" | wc -l)
        if [ "$temp_count" -gt 0 ]; then
            log "${YELLOW}发现 $temp_count 个临时文件，正在清理...${NC}"
            find "$NANOCHAT_BASE_DIR" -type f -name "*.tmp" -delete
            log "${GREEN}✓ 已清理临时文件${NC}"
        fi
    fi
}

# 错误捕获
trap 'log "${RED}❌ 脚本被中断或发生错误${NC}"; exit 1' INT TERM

# -----------------------------------------------------------------------------
# 3. 主逻辑
# -----------------------------------------------------------------------------

echo -e "${GREEN}==================================================${NC}"
echo -e "${GREEN}   Nanochat 数据集下载工具 (Target: $TARGET_SHARD_COUNT shards)${NC}"
echo -e "${GREEN}==================================================${NC}"
echo "数据目录: $NANOCHAT_BASE_DIR"
echo "日志文件: $LOG_FILE"

# 3.1 检查环境
if ! command -v python &> /dev/null; then
    log "${RED}错误: 未找到 python 命令。请先激活 Conda 环境。${NC}"
    exit 1
fi

# 确保目录存在
mkdir -p "$NANOCHAT_BASE_DIR"

# 3.2 清理临时文件（断点续传前的准备）
clean_temp_files

# 3.3 检查是否已完成下载
log "正在检查现有数据..."
CURRENT_COUNT=$(check_existing_shards)

if [ "$CURRENT_COUNT" -ge "$TARGET_SHARD_COUNT" ]; then
    log "${GREEN}✓ 检测到 $CURRENT_COUNT 个分片，满足目标 ($TARGET_SHARD_COUNT)。${NC}"
    log "${GREEN}跳过下载步骤。${NC}"
    exit 0
else
    log "${YELLOW}当前存在 $CURRENT_COUNT/$TARGET_SHARD_COUNT 个分片。准备开始下载...${NC}"
fi

# 3.4 执行下载
log "启动下载进程..."
log "提示: Python 下载脚本会自动跳过已存在的文件，实现断点续传"
START_TIME=$(date +%s)

# 使用 tee 同时输出到屏幕和日志文件
# 注意：python -m nanochat.dataset 内部通常会有断点续传逻辑（跳过已存在文件），
# 但如果没有，这行命令会重新下载。外层的 bash check 保证了全量完成时不重复运行。
set +e # 允许 python 命令返回非零值以便我们自己处理错误
python -m nanochat.dataset -n "$TARGET_SHARD_COUNT" 2>&1 | tee -a "$LOG_FILE"
PYTHON_EXIT_CODE=${PIPESTATUS[0]}
set -e

END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))

# 3.5 结果校验
echo ""
if [ $PYTHON_EXIT_CODE -eq 0 ]; then
    FINAL_COUNT=$(check_existing_shards)
    if [ "$FINAL_COUNT" -ge "$TARGET_SHARD_COUNT" ]; then
        log "${GREEN}✓ 下载成功完成!${NC}"
        log "耗时: ${DURATION} 秒"
        log "最终文件数: $FINAL_COUNT"
    else
        log "${YELLOW}⚠️ 下载命令执行完毕，但文件数量 ($FINAL_COUNT) 似乎仍少于目标 ($TARGET_SHARD_COUNT)。${NC}"
        log "请检查日志: $LOG_FILE"
    fi
else
    log "${RED}❌ 下载过程中发生错误 (Exit Code: $PYTHON_EXIT_CODE)${NC}"
    log "请检查日志: $LOG_FILE"
    exit $PYTHON_EXIT_CODE
fi