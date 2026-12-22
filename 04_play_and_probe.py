#!/usr/bin/env python3
"""
04_play_and_probe.py
“DeepSeek 大肥鱼”隐空间原生 Agent 交互式终端 + 分裂旁路截面探针。

功能：
- 输入任意一段中文评论 -> 隐空间静默思考 K 步 -> 直接发表大肥鱼版本回复（零中间 CoT 冗余）
- 内置指令：
    /probe     开关 Logit Lens（查看每一步隐向量在词表上的 Top-K 截面投影）
    /split     开关“分裂旁路续写”（在每一步隐空间演化瞬间将模型分裂成两半，
               一半强行切回语言吐出截面，另一半不受干扰继续隐空间迭代！）
    /steps N   临时修改隐空间思考步数 K（比如对比 K=0 vs K=4 vs K=8 的区别）
    /temp T    修改采样温度（默认 0.75，设 0 为确定性贪婪解码）
    /quit      退出
"""

import argparse
import importlib.util
import json
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

_mod_path = Path(__file__).parent / "02_latent_agent.py"
_spec = importlib.util.spec_from_file_location("latent_agent", _mod_path)
latent_agent_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(latent_agent_mod)

LatentThoughtAgent = latent_agent_mod.LatentThoughtAgent


def detect_device():
    if torch.cuda.is_available():
        return torch.device("cuda"), "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps"), "mps"
    return torch.device("cpu"), "cpu"


def load_agent(ckpt_dir: str, base_model_override: str | None = None):
    ckpt_path = Path(ckpt_dir)
    meta_path = ckpt_path / "agent_meta.json"
    meta = {}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    model_name = base_model_override or meta.get("base_model") or "Qwen/Qwen2.5-1.5B-Instruct"
    default_steps = int(meta.get("num_latent_steps", 4))

    device, device_kind = detect_device()
    dtype = torch.bfloat16 if device_kind in ("cuda", "mps") else torch.float32
    if device_kind == "cuda" and not torch.cuda.is_bf16_supported():
        dtype = torch.float16

    print(f"[加载] 设备: {device} | 精度: {dtype} | 基座: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        trust_remote_code=True,
    ).to(device)

    lora_dir = ckpt_path / "lora_adapter"
    if lora_dir.exists():
        print(f"[加载] 挂载 LoRA -> {lora_dir}")
        base_model = PeftModel.from_pretrained(base_model, lora_dir)
        base_model = base_model.merge_and_unload()  # 合并 LoRA，推理零额外开销！

    agent = LatentThoughtAgent(base_model).to(device)
    if (ckpt_path / "latent_state.pt").exists():
        agent.load_latent_state(ckpt_path, map_location=device)
        print(f"[加载] 已恢复隐空间桥接层与 <bot>/<eot> 状态 <- {ckpt_path}")
    else:
        print("[警告] 未找到 latent_state.pt，当前处于未训练初始化状态。")

    agent.eval()
    return agent, tokenizer, default_steps


def main():
    parser = argparse.ArgumentParser(description="大肥鱼隐空间原生 Agent 交互与截面探针")
    parser.add_argument("--ckpt", type=str, default="checkpoints/dafeiyu_1.5b/final", help="训练保存的目录")
    parser.add_argument("--base-model", type=str, default=None, help="覆盖基座模型路径（可选）")
    parser.add_argument("--steps", type=int, default=None, help="隐空间迭代步数 K")
    parser.add_argument("--probe", action="store_true", help="默认开启 Logit Lens 截面观察")
    parser.add_argument("--split", action="store_true", help="默认开启分裂旁路续写观察")
    args = parser.parse_args()

    agent, tokenizer, default_steps = load_agent(args.ckpt, args.base_model)
    num_steps = args.steps if args.steps is not None else default_steps
    show_probe = args.probe
    show_split = args.split
    temperature = 0.75

    print("\n" + "=" * 62)
    print("  DeepSeek 大肥鱼 · 本地隐空间原生 Agent 已就绪！")
    print(f"  当前隐空间步数 K={num_steps} | LogitLens={'开' if show_probe else '关'} | 分裂旁路={'开' if show_split else '关'}")
    print("  指令: /probe  /split  /steps N  /temp T  /quit")
    print("=" * 62)

    while True:
        try:
            text = input("\n[贴一段评论] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n大肥鱼下班游走啦~")
            break

        if not text:
            continue
        if text == "/quit":
            print("大肥鱼下班游走啦~")
            break
        if text == "/probe":
            show_probe = not show_probe
            print(f"[设置] Logit Lens 截面探针 -> {'开启' if show_probe else '关闭'}")
            continue
        if text == "/split":
            show_split = not show_split
            print(f"[设置] 分裂旁路续写探针 -> {'开启' if show_split else '关闭'}")
            continue
        if text.startswith("/steps"):
            parts = text.split()
            if len(parts) == 2 and parts[1].isdigit():
                num_steps = int(parts[1])
                print(f"[设置] 隐空间思考步数 K -> {num_steps}")
            else:
                print("用法: /steps 4")
            continue
        if text.startswith("/temp"):
            parts = text.split()
            if len(parts) == 2:
                try:
                    temperature = float(parts[1])
                    print(f"[设置] 采样温度 -> {temperature}")
                except ValueError:
                    print("用法: /temp 0.75")
            continue

        t0 = time.perf_counter()
        res = agent.generate_with_probe(
            tokenizer=tokenizer,
            user_comment=text,
            num_latent_steps=num_steps,
            temperature=temperature,
            split_rollout=show_split,
        )
        dt = time.perf_counter() - t0

        if (show_probe or show_split) and res["probes"]:
            print("\n--- [隐空间截面观测（不干扰主干演化）] ---")
            for p in res["probes"]:
                line = f"  Latent Step {p['step']}: "
                if show_probe:
                    top_str = ", ".join(f"'{tok}'({prob:.2f})" for tok, prob in p["logit_lens"])
                    line += f"Top词截面=[{top_str}]"
                print(line)
                if show_split and "split_text" in p:
                    print(f"    ↳ [分裂一半强行开口]: {p['split_text']}")

        print(f"\n[大肥鱼发表] ({dt:.2f}s, 隐空间静默思考 {num_steps} 步, 中间 0 文字 CoT):")
        print(res["output"])


if __name__ == "__main__":
    main()
