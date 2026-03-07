#!/usr/bin/env python3
"""
命令行终端对话脚本 - 与训练好的模型进行交互式对话

该脚本会自动检测模型类型并使用相应的生成方式：
- SFT 模型：对话模式（支持 <|user_start|>, <|assistant_start|> 等特殊 token）
- Base 模型：文本补全模式（仅支持 <|bos|> token）

使用方法:
    python -m scripts.chat_terminal                    # 使用 SFT 模型（对话模式）
    python -m scripts.chat_terminal -i base            # 使用基础模型（文本补全模式）
    python -m scripts.chat_terminal -i sft             # 使用 SFT 模型（对话模式）
    python -m scripts.chat_terminal -g d26 -s 7226     # 指定模型标签和步数

参数:
    -i, --source          模型源: base|sft|rl (默认: sft)
    -g, --model-tag       模型标签 (例如: d26)
    -s, --step            模型步数 (例如: 7226)
    -t, --temperature     生成温度 (默认: 0.8)
    -k, --top-k           Top-K 采样 (默认: 50)
    -m, --max-tokens      最大生成 tokens (默认: 512)
    -d, --dtype           数据类型: float32|bfloat16 (默认: bfloat16)
    --device-type         设备类型: cuda|cpu|mps (默认: 自动检测)
"""

import argparse
import sys
import os
import torch
from contextlib import nullcontext

# CRITICAL: 清除分布式训练的环境变量，避免脚本卡在 dist.barrier()
for var in ['RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT']:
    if var in os.environ:
        del os.environ[var]

# 设置离线模式，避免 flash_attention 尝试从 HuggingFace 下载 FA3 kernel
# 这样会直接使用 SDPA fallback（和训练脚本一样的行为）
os.environ['NANOCHAT_OFFLINE_MODE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'

os.environ['NANOCHAT_BASE_DIR']="/mnt/shared-storage-user/puyuan/code/nanochat/.cache/nanochat"


from nanochat.common import compute_init, autodetect_device_type
from nanochat.checkpoint_manager import load_model
from nanochat.engine import Engine

# 颜色代码
BLUE = '\033[1;34m'
GREEN = '\033[1;32m'
YELLOW = '\033[1;33m'
RED = '\033[1;31m'
RESET = '\033[0m'

def print_colored(text, color):
    """打印带颜色的文本"""
    print(f"{color}{text}{RESET}")

def print_help_commands():
    """显示可用命令"""
    print()
    print("可用命令:")
    print("  /quit, /exit     - 退出对话")
    print("  /clear           - 清空对话历史")
    print("  /temp <值>       - 设置温度 (0.0-2.0)")
    print("  /topk <值>       - 设置 top-k (0-200)")
    print("  /tokens <值>     - 设置最大 tokens (1-4096)")
    print("  /status          - 显示当前设置")
    print("  /help            - 显示此帮助")
    print()

def print_status(temperature, top_k, max_tokens, conversation, is_sft_model):
    """显示当前状态"""
    print()
    print("当前设置:")
    print(f"  温度: {temperature}")
    print(f"  Top-K: {top_k}")
    print(f"  最大 Tokens: {max_tokens}")
    if is_sft_model:
        print(f"  对话历史: {len(conversation['messages'])} 条消息")
    print()

def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='NanoChat 命令行终端对话')
    parser.add_argument('-i', '--source', type=str, default='sft',
                       help='模型源: base|sft|rl (默认: sft)')
    parser.add_argument('-g', '--model-tag', type=str, default=None,
                       help='模型标签 (例如: d26)')
    parser.add_argument('-s', '--step', type=int, default=None,
                       help='模型步数 (例如: 7226)')
    parser.add_argument('-t', '--temperature', type=float, default=0.8,
                       help='生成温度 (默认: 0.8)')
    parser.add_argument('-k', '--top-k', type=int, default=50,
                       help='Top-K 采样 (默认: 50)')
    parser.add_argument('-m', '--max-tokens', type=int, default=512,
                       help='最大生成 tokens (默认: 512)')
    parser.add_argument('-d', '--dtype', type=str, default='bfloat16',
                       choices=['float32', 'bfloat16'],
                       help='数据类型 (默认: bfloat16)')
    parser.add_argument('--device-type', type=str, default='',
                       choices=['cuda', 'cpu', 'mps', ''],
                       help='设备类型: cuda|cpu|mps (默认: 自动检测)')
    args = parser.parse_args()

    # 显示配置
    print("=" * 70)
    print("NanoChat 命令行终端对话")
    print("=" * 70)
    print(f"模型源: {args.source}")
    print(f"模型标签: {args.model_tag if args.model_tag else '自动检测'}")
    print(f"模型步数: {args.step if args.step else '最新'}")
    print(f"温度: {args.temperature}")
    print(f"Top-K: {args.top_k}")
    print(f"最大 Tokens: {args.max_tokens}")
    print("=" * 70)
    print()

    # 初始化设备
    device_type = autodetect_device_type() if args.device_type == '' else args.device_type
    ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
    ptdtype = torch.float32 if args.dtype == 'float32' else torch.bfloat16
    autocast_ctx = torch.amp.autocast(device_type=device_type, dtype=ptdtype) if device_type == 'cuda' else nullcontext()

    # 加载模型
    print_colored("正在加载模型...", YELLOW)
    try:
        model, tokenizer, meta = load_model(
            args.source,
            device,
            phase='eval',
            model_tag=args.model_tag,
            step=args.step
        )
        engine = Engine(model, tokenizer)

        print_colored("✓ 模型加载完成", GREEN)
        print(f"  配置: {meta['model_config']['n_layer']} 层, {meta['model_config']['n_embd']} 维度")
        if 'step' in meta:
            print(f"  训练步数: {meta['step']:,}")

        # 检测模型类型：base 或 sft
        is_sft_model = False
        try:
            user_start_id = tokenizer.encode_special("<|user_start|>")
            assistant_start_id = tokenizer.encode_special("<|assistant_start|>")
            # 如果能成功编码这些特殊 token，说明是 SFT 模型
            if user_start_id is not None and assistant_start_id is not None:
                is_sft_model = True
        except:
            is_sft_model = False
        
        # TODO
        is_sft_model = False


        model_type = "SFT 模型 (支持对话)" if is_sft_model else "Base 模型 (文本补全)"
        print(f"  模型类型: {model_type}")
        print()
    except Exception as e:
        print_colored(f"✗ 错误: 加载模型失败", RED)
        print(f"  {str(e)}")
        import traceback
        traceback.print_exc()
        return 1

    # 显示使用说明
    print("=" * 70)
    print_colored("命令行对话已就绪!", GREEN)
    print("=" * 70)
    if is_sft_model:
        print("模式: 对话模式")
        print("  - 输入您的问题，模型会以对话方式回复")
    else:
        print("模式: 文本补全模式")
        print("  - 输入文本开头，模型会继续补全")
        print("  - 示例: 输入 'The capital of France is'")
    print()
    print("使用说明:")
    print("  - 输入您的文本，按 Enter 发送")
    print("  - 输入 /quit 或 /exit 退出")
    print("  - 输入 /help 查看所有命令")
    print("=" * 70)
    print()

    # 对话循环
    conversation = {'messages': []}
    temperature = args.temperature
    top_k = args.top_k
    max_tokens = args.max_tokens

    while True:
        try:
            # 获取用户输入
            user_input = input(f'{BLUE}你:{RESET} ')

            # 处理特殊命令
            if user_input.strip().lower() in ['/quit', '/exit']:
                print_colored('\n再见!', GREEN)
                break

            if user_input.strip().lower() == '/clear':
                if is_sft_model:
                    conversation = {'messages': []}
                    print_colored('\n✓ 对话历史已清空\n', GREEN)
                else:
                    print_colored('\n✓ Base 模型无对话历史，无需清空\n', YELLOW)
                continue

            if user_input.strip().lower() == '/help':
                print_help_commands()
                continue

            if user_input.strip().lower() == '/status':
                print_status(temperature, top_k, max_tokens, conversation, is_sft_model)
                continue

            if user_input.strip().lower().startswith('/temp '):
                try:
                    new_temp = float(user_input.split()[1])
                    if 0.0 <= new_temp <= 2.0:
                        temperature = new_temp
                        print_colored(f'\n✓ 温度已设置为: {temperature}\n', GREEN)
                    else:
                        print_colored('\n✗ 温度必须在 0.0-2.0 之间\n', RED)
                except:
                    print_colored('\n✗ 无效的温度值\n', RED)
                continue

            if user_input.strip().lower().startswith('/topk '):
                try:
                    new_topk = int(user_input.split()[1])
                    if 0 <= new_topk <= 200:
                        top_k = new_topk
                        print_colored(f'\n✓ Top-K 已设置为: {top_k}\n', GREEN)
                    else:
                        print_colored('\n✗ Top-K 必须在 0-200 之间\n', RED)
                except:
                    print_colored('\n✗ 无效的 Top-K 值\n', RED)
                continue

            if user_input.strip().lower().startswith('/tokens '):
                try:
                    new_tokens = int(user_input.split()[1])
                    if 1 <= new_tokens <= 4096:
                        max_tokens = new_tokens
                        print_colored(f'\n✓ 最大 Tokens 已设置为: {max_tokens}\n', GREEN)
                    else:
                        print_colored('\n✗ 最大 Tokens 必须在 1-4096 之间\n', RED)
                except:
                    print_colored('\n✗ 无效的 Tokens 值\n', RED)
                continue

            # 空输入
            if not user_input.strip():
                continue

            # 根据模型类型使用不同的生成方式
            if is_sft_model:
                # SFT 模型：对话模式
                # 添加用户消息到对话历史
                conversation['messages'].append({
                    'role': 'user',
                    'content': user_input
                })

                # 生成回复
                print(f'{GREEN}助手:{RESET} ', end='', flush=True)

                try:
                    # 将对话转换为 tokens
                    conversation_tokens, mask = tokenizer.render_conversation(conversation)

                    # 添加 assistant_start token 以开始生成
                    assistant_start = tokenizer.encode_special("<|assistant_start|>")
                    conversation_tokens.append(assistant_start)

                    # 生成参数
                    generate_kwargs = {
                        "num_samples": 1,
                        "max_tokens": max_tokens,
                        "temperature": temperature,
                        "top_k": top_k,
                    }

                    # 收集生成的 tokens
                    response_tokens = []
                    assistant_end = tokenizer.encode_special("<|assistant_end|>")

                    with autocast_ctx:
                        for token_column, token_masks in engine.generate(conversation_tokens, **generate_kwargs):
                            token = token_column[0]  # 移除 batch 维度
                            response_tokens.append(token)

                            # 解码并打印当前 token
                            token_text = tokenizer.decode([token])
                            print(token_text, end="", flush=True)

                    print()  # 换行

                    # 如果生成因 max_tokens 结束，确保添加 assistant_end
                    if response_tokens and response_tokens[-1] != assistant_end:
                        response_tokens.append(assistant_end)

                    # 解码完整回复（不包括 assistant_end）
                    if response_tokens and response_tokens[-1] == assistant_end:
                        response_tokens_without_end = response_tokens[:-1]
                    else:
                        response_tokens_without_end = response_tokens

                    response = tokenizer.decode(response_tokens_without_end)

                    # 添加助手回复到对话历史
                    conversation['messages'].append({
                        'role': 'assistant',
                        'content': response
                    })

                except Exception as e:
                    print()
                    print_colored(f'✗ 生成错误: {str(e)}', RED)
                    print()
                    # 移除刚添加的用户消息
                    conversation['messages'].pop()

            else:
                # Base 模型：文本补全模式
                print(f'{GREEN}补全:{RESET} ', end='', flush=True)

                try:
                    # 编码输入文本，添加 BOS token
                    bos = tokenizer.get_bos_token_id()
                    prompt_tokens = [bos] + tokenizer.encode(user_input)

                    # 生成参数
                    generate_kwargs = {
                        "num_samples": 1,
                        "max_tokens": max_tokens,
                        "temperature": temperature,
                        "top_k": top_k,
                    }

                    # 收集生成的 tokens
                    generated_tokens = []

                    with autocast_ctx:
                        for token_column, token_masks in engine.generate(prompt_tokens, **generate_kwargs):
                            token = token_column[0]
                            generated_tokens.append(token)

                            # 解码并打印当前 token
                            token_text = tokenizer.decode([token])
                            print(token_text, end="", flush=True)

                    print()  # 换行
                    print()

                except Exception as e:
                    print()
                    print_colored(f'✗ 生成错误: {str(e)}', RED)
                    print()

        except KeyboardInterrupt:
            print_colored('\n\n检测到 Ctrl+C，退出...', YELLOW)
            break
        except EOFError:
            print_colored('\n\n检测到 EOF，退出...', YELLOW)
            break
        except Exception as e:
            print_colored(f'\n✗ 错误: {str(e)}\n', RED)
            import traceback
            traceback.print_exc()

    print_colored('\n对话已结束。', GREEN)
    return 0

if __name__ == "__main__":
    sys.exit(main())
