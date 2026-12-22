#!/usr/bin/env python3
"""
play_qwen35_9b.py
开箱即用：加载随包附带的 Qwen/Qwen3.5-9B 半原生隐空间大肥鱼权重，
支持 4-bit 量化推理（8GB 显存如 RTX 4070 可离线运行）以及实时 Logit Lens / 分裂旁路截面探针。

用法：
  python play_qwen35_9b.py --ckpt checkpoints/qwen35_9b_latent --probe --split
"""

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoTokenizer

from colab_run_qwen35 import LatentThoughtAgent, load_hf_backbone


def main():
    parser = argparse.ArgumentParser(description="Qwen3.5-9B 半原生隐空间大肥鱼交互试玩")
    parser.add_argument("--ckpt", type=str, default="checkpoints/qwen35_9b_latent", help="已训练好的权重目录")
    parser.add_argument("--model", type=str, default=None, help="基座模型 ID 或本地路径（默认读取 agent_meta.json）")
    parser.add_argument("--no-4bit", action="store_true", help="关闭 4-bit 量化（需 >=20GB 显存/内存）")
    parser.add_argument("--steps", type=int, default=4, help="隐空间迭代步数 K（默认 4）")
    parser.add_argument("--probe", action="store_true", help="开启 Logit Lens 隐空间 Top-5 词截面")
    parser.add_argument("--split", action="store_true", help="开启分裂旁路强行开口截面")
    args = parser.parse_args()

    ckpt_path = Path(args.ckpt)
    meta = json.loads((ckpt_path / "agent_meta.json").read_text(encoding="utf-8")) if (ckpt_path / "agent_meta.json").exists() else {}
    model_id = args.model or meta.get("base_model") or "Qwen/Qwen3.5-9B"

    use_cuda = torch.cuda.is_available()
    compute_dtype = torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else torch.float16
    use_4bit = (not args.no_4bit) and use_cuda

    print(f"[加载] 模型={model_id} | 4-bit={use_4bit} | dtype={compute_dtype}")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    base = load_hf_backbone(model_id, use_4bit=use_4bit, compute_dtype=compute_dtype)

    lora_dir = ckpt_path / "lora_adapter"
    if lora_dir.exists():
        base = PeftModel.from_pretrained(base, lora_dir)

    agent = LatentThoughtAgent(base, tokenizer=tokenizer)
    device = "cuda" if use_cuda else ("mps" if torch.backends.mps.is_available() else "cpu")
    agent.latent_bridge.to(device=device, dtype=torch.float32)
    agent.bot_embed.data = agent.bot_embed.data.to(device=device, dtype=torch.float32)
    agent.eot_embed.data = agent.eot_embed.data.to(device=device, dtype=torch.float32)
    agent.load_latent_state(ckpt_path, map_location=device)
    agent.eval()

    num_steps = args.steps
    show_probe = args.probe
    show_split = args.split
    temperature = 0.7

    print("\n" + "=" * 64)
    print(f"  DeepSeek 大肥鱼 · {model_id} 半原生隐空间 Agent 已就绪")
    print(f"  K={num_steps} | LogitLens={'开' if show_probe else '关'} | 分裂旁路={'开' if show_split else '关'}")
    print("  指令: /probe  /split  /steps N  /temp T  /quit")
    print("=" * 64)

    while True:
        try:
            text = input("\n[输入一段评论] > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text or text == "/quit":
            if text == "/quit":
                break
            continue
        if text == "/probe":
            show_probe = not show_probe
            print(f"[设置] Logit Lens -> {'开' if show_probe else '关'}")
            continue
        if text == "/split":
            show_split = not show_split
            print(f"[设置] 分裂旁路截面 -> {'开' if show_split else '关'}")
            continue
        if text.startswith("/steps"):
            parts = text.split()
            if len(parts) == 2 and parts[1].isdigit():
                num_steps = int(parts[1])
                print(f"[设置] 隐空间迭代步数 K -> {num_steps}")
            continue
        if text.startswith("/temp"):
            parts = text.split()
            if len(parts) == 2:
                try:
                    temperature = float(parts[1])
                    print(f"[设置] temperature -> {temperature}")
                except ValueError:
                    pass
            continue

        res = agent.generate_with_probe(
            tokenizer=tokenizer,
            user_comment=text,
            num_latent_steps=num_steps,
            temperature=temperature,
            split_rollout=show_split,
        )
        if (show_probe or show_split) and res["probes"]:
            print("\n--- [隐空间截面观测] ---")
            for p in res["probes"]:
                if show_probe:
                    top_s = ", ".join(f"'{t}'({v:.2f})" for t, v in p["logit_lens"])
                    print(f"  Step {p['step']} Top词: [{top_s}]")
                if show_split and "split_text" in p:
                    print(f"    ↳ 分裂强行开口: {p['split_text']}")

        print(f"\n[大肥鱼发表] ({res['latency']:.2f}s, {res['num_tokens']} tok, 隐空间静默思考 {num_steps} 步):")
        print(res["output"])


if __name__ == "__main__":
    main()
