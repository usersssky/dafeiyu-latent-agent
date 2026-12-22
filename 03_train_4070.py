#!/usr/bin/env python3
"""
03_train_4070.py
专为 RTX 4070 Laptop (8GB VRAM + 32GB RAM) 调优的 Coconut 课程微调脚本，
同时自动兼容 Apple Silicon (MPS) 与 CPU 调试。

课程阶段（自动把文字 CoT 一步步“抽干”塞进隐空间）：
  Stage 0: 0 步隐空间 + 保留全部 4 条短思考步骤 + 最终大肥鱼回复（热身）
  Stage 1: 1 步隐空间 + 保留后 3 条短思考步骤 + 最终大肥鱼回复
  Stage 2: 2 步隐空间 + 保留后 2 条短思考步骤 + 最终大肥鱼回复
  Stage 3: 3 步隐空间 + 保留最后 1 条短思考步骤 + 最终大肥鱼回复
  Stage 4: 4 步隐空间 + 0 条文字思考 + 仅监督最终大肥鱼回复（纯隐空间思考达成！）

用法示例（4070 Win）：
  python 03_train_4070.py --data data/dafeiyu_train.jsonl --model Qwen/Qwen2.5-1.5B-Instruct
"""

import argparse
import importlib.util
import json
import math
import random
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# 加载同目录 02_latent_agent.py
_mod_path = Path(__file__).parent / "02_latent_agent.py"
_spec = importlib.util.spec_from_file_location("latent_agent", _mod_path)
latent_agent_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(latent_agent_mod)

LatentThoughtAgent = latent_agent_mod.LatentThoughtAgent
build_prompt_text = latent_agent_mod.build_prompt_text


def detect_device():
    if torch.cuda.is_available():
        return torch.device("cuda"), "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps"), "mps"
    return torch.device("cpu"), "cpu"


def load_dataset(path: str):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "input" in obj and "steps" in obj and "output" in obj:
                data.append(obj)
    if not data:
        raise ValueError(f"数据集为空或格式错误: {path}")
    return data


def format_stage_target(sample: dict, stage: int, total_stages: int) -> str:
    """
    根据当前课程阶段构造目标输出文本：
      stage = 0: 全部 steps + output
      stage = k: 丢弃前 k 个 steps（它们由 k 个连续隐向量接管），监督剩余 steps + output
      stage >= len(steps): 纯净的最终大肥鱼回复（零显式思考文本！）
    """
    steps = sample["steps"]
    remaining = steps[stage:] if stage < len(steps) else []
    if remaining:
        cot_block = "\n".join(f"· {s}" for s in remaining)
        return f"【内心戏】\n{cot_block}\n【发表】\n{sample['output']}"
    return sample["output"]


def build_base_model(model_name: str, device_kind: str, use_4bit: bool):
    compute_dtype = torch.bfloat16 if device_kind in ("cuda", "mps") else torch.float32
    if device_kind == "cuda" and not torch.cuda.is_bf16_supported():
        compute_dtype = torch.float16

    quant_config = None
    if use_4bit and device_kind == "cuda":
        try:
            from transformers import BitsAndBytesConfig

            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )
            print("[配置] 已启用 4-bit NF4 QLoRA（专为 8GB 显存 4070 优化）")
        except Exception as e:
            print(f"[提示] bitsandbytes 未就绪 ({e})，回退为 {compute_dtype} LoRA")
            quant_config = None

    kwargs = {
        "torch_dtype": compute_dtype,
        "trust_remote_code": True,
    }
    if quant_config is not None:
        kwargs["quantization_config"] = quant_config
        kwargs["device_map"] = {"": 0}

    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    model.config.use_cache = False

    if quant_config is not None:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        if device_kind != "cpu":
            model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    return model, compute_dtype


def main():
    parser = argparse.ArgumentParser(description="RTX 4070 (8GB) 大肥鱼隐空间原生 Agent 课程训练")
    parser.add_argument("--data", type=str, default="data/dafeiyu_train.jsonl", help="DeepSeek 生成的数据集")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct", help="基座模型名或本地路径")
    parser.add_argument("--save-dir", type=str, default="checkpoints/dafeiyu_1.5b", help="模型保存目录")
    parser.add_argument("--latent-per-step", type=int, default=1, help="每替换 1 条文字思考步骤使用几个隐向量步（默认 1，最终 4 步）")
    parser.add_argument("--epochs-per-stage", type=int, default=1, help="中间过渡阶段(Stage 0~3)的轮数")
    parser.add_argument("--final-epochs", type=int, default=2, help="最终纯隐空间阶段(Stage 4)的轮数")
    parser.add_argument("--grad-accum", type=int, default=8, help="梯度累积步数（等效 batch_size）")
    parser.add_argument("--lr-lora", type=float, default=2e-4, help="LoRA 学习率")
    parser.add_argument("--lr-latent", type=float, default=8e-4, help="LatentBridge 与 bot/eot 的学习率")
    parser.add_argument("--no-4bit", action="store_true", help="关闭 4-bit QLoRA（显存够大或 Mac 上自动关闭）")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device, device_kind = detect_device()
    print(f"[设备] 使用 {device} ({device_kind})")

    samples = load_dataset(args.data)
    print(f"[数据] 加载 {len(samples)} 条样本 <- {args.data}")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model, compute_dtype = build_base_model(
        args.model, device_kind=device_kind, use_4bit=(not args.no_4bit)
    )
    agent = LatentThoughtAgent(base_model)
    if device_kind != "cuda" or args.no_4bit:
        agent.to(device)
    else:
        # 4-bit 模型的 base_model 已在 cuda:0，把新增的隐空间模块移到 cuda:0
        agent.latent_bridge.to(device=device, dtype=torch.float32)
        agent.bot_embed.data = agent.bot_embed.data.to(device=device, dtype=torch.float32)
        agent.eot_embed.data = agent.eot_embed.data.to(device=device, dtype=torch.float32)

    # 分组优化器：LatentBridge + bot/eot 给稍高学习率，加快对齐隐空间
    latent_params = [
        agent.bot_embed,
        agent.eot_embed,
        *list(agent.latent_bridge.parameters()),
    ]
    latent_ids = {id(p) for p in latent_params}
    lora_params = [p for p in agent.parameters() if p.requires_grad and id(p) not in latent_ids]

    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": args.lr_lora, "weight_decay": 0.01},
            {"params": latent_params, "lr": args.lr_latent, "weight_decay": 0.0},
        ]
    )

    total_stages = 4  # 对应 4 条短思考步骤：Stage 0, 1, 2, 3, 4
    eos_token = tokenizer.eos_token or ""
    save_root = Path(args.save_dir)
    save_root.mkdir(parents=True, exist_ok=True)

    for stage in range(0, total_stages + 1):
        num_latent = stage * args.latent_per_step
        epochs = args.final_epochs if stage == total_stages else args.epochs_per_stage
        print(
            f"\n================ Stage {stage}/{total_stages} | "
            f"隐空间步数 K={num_latent} | 保留文字思考={max(0, total_stages - stage)} 条 | Epochs={epochs} ================"
        )
        agent.train()

        for ep in range(1, epochs + 1):
            random.shuffle(samples)
            optimizer.zero_grad(set_to_none=True)
            running_loss = 0.0
            valid_steps = 0

            pbar = tqdm(samples, desc=f"Stage {stage} Ep {ep}/{epochs}")
            for idx, sample in enumerate(pbar, start=1):
                prompt_text = build_prompt_text(tokenizer, sample["input"])
                target_text = format_stage_target(sample, stage, total_stages) + eos_token

                prompt_ids = tokenizer(
                    prompt_text, return_tensors="pt", truncation=True, max_length=256
                ).input_ids.to(device)
                target_ids = tokenizer(
                    target_text,
                    return_tensors="pt",
                    add_special_tokens=False,
                    truncation=True,
                    max_length=256,
                ).input_ids.to(device)

                if target_ids.size(1) == 0:
                    continue

                loss = agent.forward_curriculum(
                    prompt_ids=prompt_ids,
                    target_ids=target_ids,
                    num_latent_steps=num_latent,
                )
                if not torch.isfinite(loss):
                    optimizer.zero_grad(set_to_none=True)
                    continue

                (loss / args.grad_accum).backward()
                running_loss += float(loss.item())
                valid_steps += 1

                if idx % args.grad_accum == 0 or idx == len(samples):
                    torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                if valid_steps > 0:
                    pbar.set_postfix(loss=f"{running_loss / valid_steps:.3f}")

            avg_loss = running_loss / max(1, valid_steps)
            print(f"[Stage {stage} Ep {ep}] avg_loss = {avg_loss:.4f}")

        # 每个 Stage 保存一次权重，方便对比 Stage 0 vs Stage 4 行为差异
        stage_dir = save_root / f"stage_{stage}"
        agent.save_latent_modules(
            stage_dir,
            meta={
                "base_model": args.model,
                "stage": stage,
                "num_latent_steps": num_latent,
                "latent_per_step": args.latent_per_step,
            },
        )
        print(f"[保存] Checkpoint 已写入 -> {stage_dir}")

        if device_kind == "cuda":
            torch.cuda.empty_cache()

    final_dir = save_root / "final"
    agent.save_latent_modules(
        final_dir,
        meta={
            "base_model": args.model,
            "stage": total_stages,
            "num_latent_steps": total_stages * args.latent_per_step,
            "latent_per_step": args.latent_per_step,
        },
    )
    print(f"\n全部训练完成！最终纯隐空间大肥鱼 Agent 已保存至：{final_dir}")
    print(f"运行体验：python 04_play_and_probe.py --ckpt {final_dir}")


if __name__ == "__main__":
    main()
