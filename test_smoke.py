#!/usr/bin/env python3
"""
test_smoke.py
零模型下载的本地冒烟测试：构造一个微型 2 层 Qwen2 模型，
验证 LatentThoughtAgent 的：
  1. Stage 0 ~ Stage 4 全阶段 forward_curriculum + Gradient Checkpointing
  2. 连续隐空间 BPTT 梯度是否真正回传到 latent_bridge / bot_embed / eot_embed
  3. Checkpoint 保存与重新加载一致性
  4. generate_with_probe 的 Logit Lens 与 Split-Branch Rollout 分裂截面探针
"""

import importlib.util
import tempfile
from pathlib import Path

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

_mod_path = Path(__file__).parent / "02_latent_agent.py"
_spec = importlib.util.spec_from_file_location("latent_agent", _mod_path)
latent_agent_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(latent_agent_mod)

LatentThoughtAgent = latent_agent_mod.LatentThoughtAgent


class DummyTokenizer:
    eos_token_id = 2
    eos_token = "</s>"
    chat_template = None

    def __call__(self, text, return_tensors="pt", **kwargs):
        ids = [1] + [((ord(c) % 100) + 5) for c in text[:20]]
        t = torch.tensor([ids], dtype=torch.long)

        class Obj:
            input_ids = t

        return Obj()

    def decode(self, ids, skip_special_tokens=True):
        return "".join(f"w{i}" for i in ids)

    def convert_tokens_to_ids(self, tok):
        return -1


def run_smoke():
    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    base = Qwen2ForCausalLM(cfg)
    base.config.use_cache = False
    base.gradient_checkpointing_enable()
    if hasattr(base, "enable_input_require_grads"):
        base.enable_input_require_grads()

    agent = LatentThoughtAgent(base)
    prompt_ids = torch.randint(5, 100, (1, 12))
    target_ids = torch.randint(5, 100, (1, 10))

    # 1. 测试 Stage 0 ~ Stage 4 隐空间前向 + 梯度反传
    for k in (0, 1, 4):
        agent.zero_grad(set_to_none=True)
        loss = agent.forward_curriculum(prompt_ids, target_ids, num_latent_steps=k)
        assert torch.isfinite(loss), f"Stage K={k} loss 非法: {loss}"
        loss.backward()
        assert agent.bot_embed.grad is not None and agent.bot_embed.grad.abs().sum() > 0
        assert agent.eot_embed.grad is not None and agent.eot_embed.grad.abs().sum() > 0
        if k > 0:
            bridge_grad = sum(
                p.grad.abs().sum().item()
                for p in agent.latent_bridge.parameters()
                if p.grad is not None
            )
            assert bridge_grad > 0, f"K={k} 时 latent_bridge 未收到梯度！"
        print(f"[PASS] forward_curriculum + BPTT (K={k}): loss={loss.item():.4f}")

    # 2. 测试保存 & 加载一致性
    with tempfile.TemporaryDirectory() as tmp:
        agent.save_latent_modules(tmp, meta={"num_latent_steps": 4})
        agent2 = LatentThoughtAgent(Qwen2ForCausalLM(cfg))
        agent2.load_latent_state(tmp)
        assert torch.allclose(agent.bot_embed, agent2.bot_embed)
        assert torch.allclose(agent.eot_embed, agent2.eot_embed)
        print("[PASS] save_latent_modules & load_latent_state 一致性校验通过")

    # 3. 测试推理 + Logit Lens + Split-Branch Rollout 分裂截面探针
    tok = DummyTokenizer()
    res = agent.generate_with_probe(
        tokenizer=tok,
        user_comment="今天又开了三个小时对齐会",
        num_latent_steps=3,
        max_new_tokens=8,
        temperature=0.0,
        split_rollout=True,
        split_rollout_tokens=5,
    )
    assert len(res["probes"]) == 3
    for p in res["probes"]:
        assert len(p["logit_lens"]) > 0
        assert "split_text" in p
    print(f"[PASS] generate_with_probe + Split-Branch Rollout 通过 | 输出='{res['output']}'")
    print("\n全部冒烟测试通过！")


if __name__ == "__main__":
    run_smoke()
