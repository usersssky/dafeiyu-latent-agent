#!/usr/bin/env python3
"""
colab_run_qwen35.py (v2: High-Speed Batched + Zero-Wasted-lm_head)
专为 Google Colab (L4 24GB / A100 / T4) 设计的 Qwen3.5 半原生隐空间大肥鱼训练与三方消融脚本。

核心提速优化：
1. 隐空间 K 步迭代直接调内层 `language_model`，跳过 24.8 万词表 `lm_head` 的无效计算与显存分配；
2. 最终输出层也仅对 target token 切片调用 `lm_head`；
3. 支持 `batch_size=4`（Prompt 左填充 + Target 右填充），将 4-bit 9B 权重反量化开销摊薄 4 倍，提速 ~4~5x！
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

try:
    from transformers import AutoModelForImageTextToText
except ImportError:
    AutoModelForImageTextToText = None

SYSTEM_INSTRUCTION = (
    "你是“DeepSeek大肥鱼”——一条圆滚滚、靠吞Token续命、爱摸鱼又内心戏十足的蓝色赛博大肥鱼。"
    "请把用户输入的评论改写成网感十足、接住原梗且有反差萌的大肥鱼版本回复。"
)

BANNED_CHECK = ["我这边", "这不叫", "买的不是", "作为AI", "作为人工智能", "总而言之"]


def build_prompt_text(tokenizer, user_comment: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_INSTRUCTION},
        {"role": "user", "content": f"把下面这段评论改成大肥鱼版本：\n{user_comment.strip()}"},
    ]
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
    return f"<|system|>\n{SYSTEM_INSTRUCTION}\n<|user|>\n{user_comment.strip()}\n<|assistant|>\n"


def get_text_hidden_size(model) -> int:
    cfg = model.config
    text_cfg = getattr(cfg, "text_config", cfg)
    return int(text_cfg.hidden_size)


def load_hf_backbone(model_id: str, use_4bit: bool, compute_dtype: torch.dtype):
    quant_cfg = None
    if use_4bit:
        from transformers import BitsAndBytesConfig

        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    kwargs = {
        "dtype": compute_dtype,
        "trust_remote_code": True,
        "device_map": {"": 0},
    }
    if quant_cfg is not None:
        kwargs["quantization_config"] = quant_cfg

    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    is_vlm = (
        hasattr(cfg, "vision_config")
        or "VL" in str(getattr(cfg, "architectures", []))
        or str(getattr(cfg, "model_type", "")).startswith("qwen3_5")
    )

    model = None
    if is_vlm and AutoModelForImageTextToText is not None:
        try:
            print(f"[加载] AutoModelForImageTextToText -> {model_id}", flush=True)
            model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
        except Exception as e:
            print(f"[提示] AutoModelForImageTextToText 失败 ({e})，回退 AutoModelForCausalLM", flush=True)

    if model is None:
        print(f"[加载] AutoModelForCausalLM -> {model_id}", flush=True)
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)

    if hasattr(model, "config"):
        model.config.use_cache = False
        if hasattr(model.config, "text_config"):
            model.config.text_config.use_cache = False
    return model


def find_text_lora_targets(model) -> List[str]:
    exclude_path_kw = ("visual", "vision", "merger", "lm_head", "embed_tokens")
    target_names = set()
    for full_name, module in model.named_modules():
        low = full_name.lower()
        if any(k in low for k in exclude_path_kw):
            continue
        cls_name = type(module).__name__
        if isinstance(module, nn.Linear) or "Linear4bit" in cls_name or "Linear8bit" in cls_name:
            leaf = full_name.split(".")[-1]
            if leaf != "lm_head":
                target_names.add(leaf)
    targets = sorted(target_names)
    print(f"[LoRA目标层] 语言主干（含 Gated DeltaNet）共 {len(targets)} 类线性层: {targets}", flush=True)
    return targets


class LatentBridge(nn.Module):
    """低秩残差 + RMS 范数对齐桥接层：参数仅 ~2M，防过拟合且杜绝跨步梯度爆炸。"""

    def __init__(self, hidden_size: int, target_rms: float = 0.04, bottleneck: int = 256, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.full((hidden_size,), float(target_rms)))
        self.down = nn.Linear(hidden_size, bottleneck, bias=False)
        self.up = nn.Linear(bottleneck, hidden_size, bias=False)
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.up.weight)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        orig_dtype = h.dtype
        h_f = h.float()
        rms = torch.sqrt(h_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        h_norm = h_f / rms
        delta = self.up(F.silu(self.down(h_norm.to(self.down.weight.dtype)))).float()
        out = (h_norm + 0.1 * delta) * self.scale.float()
        return out.to(orig_dtype)


class LatentThoughtAgent(nn.Module):
    def __init__(self, base_model: nn.Module, tokenizer=None):
        super().__init__()
        self.base_model = base_model
        self.hidden_size = get_text_hidden_size(base_model)

        embed_layer = self.get_input_embeddings()
        with torch.no_grad():
            sample_w = embed_layer.weight[: min(4096, embed_layer.weight.shape[0])].float()
            est_rms = float(torch.sqrt(sample_w.pow(2).mean(dim=-1)).mean().item())
            if not math.isfinite(est_rms) or est_rms <= 1e-5:
                est_rms = 0.04

        self.latent_bridge = LatentBridge(self.hidden_size, target_rms=est_rms)

        bot_init = torch.randn(1, 1, self.hidden_size) * est_rms
        eot_init = torch.randn(1, 1, self.hidden_size) * est_rms
        if tokenizer is not None:
            tid_bot = tokenizer.convert_tokens_to_ids("<think>")
            tid_eot = tokenizer.convert_tokens_to_ids("</think>")
            with torch.no_grad():
                if isinstance(tid_bot, int) and 0 <= tid_bot < embed_layer.weight.shape[0]:
                    bot_init = embed_layer.weight[tid_bot].detach().float().cpu().view(1, 1, -1).clone()
                    print(f"[热启动] bot_embed <- 原生 <think> (id={tid_bot})", flush=True)
                if isinstance(tid_eot, int) and 0 <= tid_eot < embed_layer.weight.shape[0]:
                    eot_init = embed_layer.weight[tid_eot].detach().float().cpu().view(1, 1, -1).clone()
                    print(f"[热启动] eot_embed <- 原生 </think> (id={tid_eot})", flush=True)

        self.bot_embed = nn.Parameter(bot_init)
        self.eot_embed = nn.Parameter(eot_init)

    def _unwrap_model(self):
        m = self.base_model
        if hasattr(m, "base_model") and hasattr(m.base_model, "model"):
            return m.base_model.model
        return m

    def _get_text_model_and_lm_head(self):
        """
        返回 (text_backbone, lm_head)：
          - 对于 Qwen3_5ForConditionalGeneration: (m.model.language_model, m.lm_head)
          - 对于标准 CausalLM (Qwen3/Qwen2.5):    (m.model, m.lm_head)
        隐空间迭代时只跑 text_backbone，完全跳过 24.8 万词表 lm_head，大幅省显存与提速！
        """
        m = self._unwrap_model()
        lm_head = m.get_output_embeddings() if hasattr(m, "get_output_embeddings") else getattr(m, "lm_head", None)
        if hasattr(m, "model") and hasattr(m.model, "language_model"):
            return m.model.language_model, lm_head
        if hasattr(m, "model"):
            return m.model, lm_head
        return None, lm_head

    def get_input_embeddings(self) -> nn.Module:
        return self.base_model.get_input_embeddings()

    def _forward_hidden_only(self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor):
        text_model, _ = self._get_text_model_and_lm_head()
        if text_model is not None:
            out = text_model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                use_cache=False,
                return_dict=True,
            )
            return out.last_hidden_state
        out = self.base_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        )
        return out.hidden_states[-1]

    def forward_curriculum_batch(
        self,
        prompt_ids: torch.Tensor,      # [B, Lp] 左填充
        prompt_mask: torch.Tensor,     # [B, Lp]
        target_ids: torch.Tensor,      # [B, Lt] 右填充
        target_labels: torch.Tensor,   # [B, Lt] pad 处为 -100
        target_mask: torch.Tensor,     # [B, Lt]
        num_latent_steps: int,
    ) -> torch.Tensor:
        """
        高吞吐 Batch 版隐空间课程前向传播：
          [左填充 prompt] + [bot] + [z_1, ..., z_K] + [eot] + [右填充 target]
        1. K 步隐空间迭代全程跳过 lm_head；
        2. 最终步也仅对 target 区间切片调 lm_head。
        """
        B = prompt_ids.size(0)
        embed_layer = self.get_input_embeddings()
        prompt_embeds = embed_layer(prompt_ids)
        dtype = prompt_embeds.dtype
        device = prompt_embeds.device

        bot = self.bot_embed.to(device=device, dtype=dtype).expand(B, 1, -1)
        eot = self.eot_embed.to(device=device, dtype=dtype).expand(B, 1, -1)
        ones_1 = torch.ones((B, 1), dtype=prompt_mask.dtype, device=device)

        cur_embeds = torch.cat([prompt_embeds, bot], dim=1)
        cur_mask = torch.cat([prompt_mask, ones_1], dim=1)

        # K 步连续隐空间迭代（零 lm_head 开销！）
        for _ in range(num_latent_steps):
            h_seq = self._forward_hidden_only(cur_embeds, cur_mask)
            last_h = h_seq[:, -1:, :]
            next_latent = self.latent_bridge(last_h).to(dtype=dtype)
            cur_embeds = torch.cat([cur_embeds, next_latent], dim=1)
            cur_mask = torch.cat([cur_mask, ones_1], dim=1)

        # 拼接 eot + target_embeds（右填充）
        target_embeds = embed_layer(target_ids)
        full_embeds = torch.cat([cur_embeds, eot, target_embeds], dim=1)
        full_mask = torch.cat([cur_mask, ones_1, target_mask], dim=1)

        final_h = self._forward_hidden_only(full_embeds, full_mask)
        prefix_len = cur_embeds.size(1)
        target_len = target_ids.size(1)
        # eot 在索引 prefix_len，预测 target_ids[:, 0]；target_embeds[:, i] 预测 target_ids[:, i+1]
        pred_h = final_h[:, prefix_len : prefix_len + target_len, :]

        _, lm_head = self._get_text_model_and_lm_head()
        pred_logits = lm_head(pred_h.to(lm_head.weight.dtype))
        return F.cross_entropy(
            pred_logits.reshape(-1, pred_logits.size(-1)).float(),
            target_labels.reshape(-1),
            ignore_index=-100,
        )

    @torch.no_grad()
    def _rollout_from_embeds(
        self,
        prefix_embeds: torch.Tensor,
        tokenizer,
        max_new_tokens: int = 180,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repetition_penalty: float = 1.12,
    ):
        device = prefix_embeds.device
        dtype = prefix_embeds.dtype
        embed_layer = self.get_input_embeddings()
        text_model, lm_head = self._get_text_model_and_lm_head()

        eos_ids = set()
        if tokenizer.eos_token_id is not None:
            eos_ids.update(tokenizer.eos_token_id if isinstance(tokenizer.eos_token_id, list) else [tokenizer.eos_token_id])
        for tok in ("<|im_end|>", "<|endoftext|>"):
            tid = tokenizer.convert_tokens_to_ids(tok)
            if isinstance(tid, int) and tid >= 0:
                eos_ids.add(tid)

        generated_ids: List[int] = []
        use_fast_cache = True
        past_kv = None
        cur_seq = prefix_embeds

        def _next_logits_from_h(h_last: torch.Tensor) -> torch.Tensor:
            return lm_head(h_last.to(lm_head.weight.dtype))[:, -1, :].float()

        try:
            out = text_model(inputs_embeds=cur_seq, use_cache=True, return_dict=True)
            past_kv = out.past_key_values
            next_logits = _next_logits_from_h(out.last_hidden_state[:, -1:, :])
        except Exception:
            use_fast_cache = False
            out = text_model(inputs_embeds=cur_seq, use_cache=False, return_dict=True)
            next_logits = _next_logits_from_h(out.last_hidden_state[:, -1:, :])

        for _ in range(max_new_tokens):
            logits = next_logits.clone()
            if repetition_penalty != 1.0 and generated_ids:
                for tid in set(generated_ids):
                    logits[0, tid] = logits[0, tid] / repetition_penalty if logits[0, tid] > 0 else logits[0, tid] * repetition_penalty

            if temperature <= 1e-5:
                next_id = int(torch.argmax(logits, dim=-1).item())
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                cum_probs = torch.cumsum(sorted_probs, dim=-1)
                sorted_probs[cum_probs - sorted_probs > top_p] = 0.0
                sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
                next_id = int(sorted_idx.gather(-1, torch.multinomial(sorted_probs, 1)).item())

            if next_id in eos_ids:
                break
            generated_ids.append(next_id)

            next_emb = embed_layer(torch.tensor([[next_id]], dtype=torch.long, device=device)).to(dtype=dtype)
            if use_fast_cache:
                try:
                    out = text_model(inputs_embeds=next_emb, past_key_values=past_kv, use_cache=True, return_dict=True)
                    past_kv = out.past_key_values
                    next_logits = _next_logits_from_h(out.last_hidden_state[:, -1:, :])
                except Exception:
                    use_fast_cache = False
                    cur_seq = torch.cat([cur_seq, next_emb], dim=1)
                    out = text_model(inputs_embeds=cur_seq, use_cache=False, return_dict=True)
                    next_logits = _next_logits_from_h(out.last_hidden_state[:, -1:, :])
            else:
                cur_seq = torch.cat([cur_seq, next_emb], dim=1)
                out = text_model(inputs_embeds=cur_seq, use_cache=False, return_dict=True)
                next_logits = _next_logits_from_h(out.last_hidden_state[:, -1:, :])

        text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        return text, len(generated_ids)

    @torch.no_grad()
    def generate_with_probe(
        self,
        tokenizer,
        user_comment: str,
        num_latent_steps: int = 4,
        max_new_tokens: int = 200,
        temperature: float = 0.7,
        top_p: float = 0.9,
        probe_topk: int = 5,
        split_rollout: bool = False,
        split_rollout_tokens: int = 28,
        use_bot_eot: bool = True,
    ) -> Dict:
        self.eval()
        embed_layer = self.get_input_embeddings()
        _, lm_head = self._get_text_model_and_lm_head()
        device = next(self.latent_bridge.parameters()).device

        prompt_text = build_prompt_text(tokenizer, user_comment)
        prompt_ids = tokenizer(prompt_text, return_tensors="pt").input_ids.to(device)
        prompt_embeds = embed_layer(prompt_ids)
        dtype = prompt_embeds.dtype

        if not use_bot_eot:
            t0 = time.perf_counter()
            out_txt, n_tok = self._rollout_from_embeds(prompt_embeds, tokenizer, max_new_tokens, temperature, top_p)
            return {"output": out_txt, "num_tokens": n_tok, "latency": time.perf_counter() - t0, "probes": []}

        bot = self.bot_embed.to(device=device, dtype=dtype)
        eot = self.eot_embed.to(device=device, dtype=dtype)
        cur_embeds = torch.cat([prompt_embeds, bot], dim=1)
        probes = []

        t0 = time.perf_counter()
        for step in range(1, num_latent_steps + 1):
            cur_mask = torch.ones((1, cur_embeds.size(1)), dtype=torch.long, device=device)
            h_seq = self._forward_hidden_only(cur_embeds, cur_mask)
            last_h = h_seq[:, -1:, :]
            last_logits = lm_head(last_h.to(lm_head.weight.dtype))[:, -1, :].float()

            probs = F.softmax(last_logits, dim=-1)
            top_vals, top_ids = torch.topk(probs, k=probe_topk, dim=-1)
            lens_items = [
                (tokenizer.decode([int(tid)]).replace("\n", "\\n"), round(float(val), 3))
                for val, tid in zip(top_vals[0], top_ids[0])
            ]

            next_latent = self.latent_bridge(last_h).to(dtype=dtype)
            cur_embeds = torch.cat([cur_embeds, next_latent], dim=1)

            entry = {"step": step, "logit_lens": lens_items}
            if split_rollout:
                fork_embeds = torch.cat([cur_embeds, eot], dim=1)
                split_txt, _ = self._rollout_from_embeds(
                    fork_embeds, tokenizer, max_new_tokens=split_rollout_tokens, temperature=0.0
                )
                entry["split_text"] = split_txt
            probes.append(entry)

        final_prefix = torch.cat([cur_embeds, eot], dim=1)
        final_output, n_tok = self._rollout_from_embeds(
            final_prefix, tokenizer, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p
        )
        return {
            "output": final_output,
            "num_tokens": n_tok,
            "latency": time.perf_counter() - t0,
            "probes": probes,
        }

    def save_latent_modules(self, save_dir: Path, meta: Optional[Dict] = None):
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        if hasattr(self.base_model, "save_pretrained"):
            self.base_model.save_pretrained(save_dir / "lora_adapter")
        torch.save(
            {
                "latent_bridge": self.latent_bridge.state_dict(),
                "bot_embed": self.bot_embed.detach().cpu(),
                "eot_embed": self.eot_embed.detach().cpu(),
                "hidden_size": self.hidden_size,
            },
            save_dir / "latent_state.pt",
        )
        if meta:
            (save_dir / "agent_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    def load_latent_state(self, save_dir: Path, map_location="cuda"):
        state = torch.load(Path(save_dir) / "latent_state.pt", map_location=map_location, weights_only=True)
        self.latent_bridge.load_state_dict(state["latent_bridge"])
        with torch.no_grad():
            self.bot_embed.copy_(state["bot_embed"].to(self.bot_embed.device, self.bot_embed.dtype))
            self.eot_embed.copy_(state["eot_embed"].to(self.eot_embed.device, self.eot_embed.dtype))


def collate_batch(batch_samples: List[dict], tokenizer, stage_idx: int, total_stages: int, max_len: int, device="cuda"):
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos = tokenizer.eos_token or ""

    p_list, t_list = [], []
    for s in batch_samples:
        p_ids = tokenizer(build_prompt_text(tokenizer, s["input"]), add_special_tokens=False, truncation=True, max_length=max_len).input_ids
        t_ids = tokenizer(format_stage_target(s, stage_idx, total_stages) + eos, add_special_tokens=False, truncation=True, max_length=max_len).input_ids
        if not t_ids:
            continue
        p_list.append(p_ids)
        t_list.append(t_ids)

    max_p = max(len(x) for x in p_list)
    max_t = max(len(x) for x in t_list)

    # Prompt 左填充，Target 右填充
    p_tensor = torch.full((len(p_list), max_p), pad_id, dtype=torch.long)
    p_mask = torch.zeros((len(p_list), max_p), dtype=torch.long)
    t_tensor = torch.full((len(t_list), max_t), pad_id, dtype=torch.long)
    t_labels = torch.full((len(t_list), max_t), -100, dtype=torch.long)
    t_mask = torch.zeros((len(t_list), max_t), dtype=torch.long)

    for i, (pi, ti) in enumerate(zip(p_list, t_list)):
        p_tensor[i, max_p - len(pi) :] = torch.tensor(pi, dtype=torch.long)
        p_mask[i, max_p - len(pi) :] = 1
        t_tensor[i, : len(ti)] = torch.tensor(ti, dtype=torch.long)
        t_labels[i, : len(ti)] = torch.tensor(ti, dtype=torch.long)
        t_mask[i, : len(ti)] = 1

    return (
        p_tensor.to(device),
        p_mask.to(device),
        t_tensor.to(device),
        t_labels.to(device),
        t_mask.to(device),
    )


def ensure_split(raw_path: Path, work_dir: Path):
    train_p = work_dir / "train_1050.jsonl"
    eval_p = work_dir / "eval_50.jsonl"
    if not (train_p.exists() and eval_p.exists()):
        rows = [json.loads(ln) for ln in raw_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        rng = random.Random(42)
        rng.shuffle(rows)
        eval_n = min(50, max(10, len(rows) // 20))
        eval_rows, train_rows = rows[:eval_n], rows[eval_n:]
        work_dir.mkdir(parents=True, exist_ok=True)
        train_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
        eval_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in eval_rows) + "\n", encoding="utf-8")
        print(f"[切分] 训练 {len(train_rows)} 条 | 盲测 {len(eval_rows)} 条", flush=True)
    train_rows = [json.loads(ln) for ln in train_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    eval_rows = [json.loads(ln) for ln in eval_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return train_rows, eval_rows


def format_stage_target(sample: dict, stage: int, total_stages: int = 4) -> str:
    steps = sample["steps"]
    remaining = steps[stage:] if stage < len(steps) else []
    if remaining:
        cot_block = "\n".join(f"· {s}" for s in remaining)
        return f"【内心戏】\n{cot_block}\n【发表】\n{sample['output']}"
    return sample["output"]


def build_trainable_agent(model_id: str, tokenizer, use_4bit: bool, lora_r: int, resume_ckpt: Optional[Path] = None):
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    base = load_hf_backbone(model_id, use_4bit=use_4bit, compute_dtype=compute_dtype)
    if use_4bit:
        # 避免 prepare_model_for_kbit_training 把 24.8万词表的 lm_head/embed_tokens 强转 fp32 浪费 ~4GB 显存
        for p in base.parameters():
            p.requires_grad = False
        base.gradient_checkpointing_enable()
        if hasattr(base, "enable_input_require_grads"):
            base.enable_input_require_grads()
    else:
        base.gradient_checkpointing_enable()
        if hasattr(base, "enable_input_require_grads"):
            base.enable_input_require_grads()

    if resume_ckpt is not None and (Path(resume_ckpt) / "lora_adapter").exists():
        print(f"[恢复LoRA] <- {resume_ckpt}", flush=True)
        base = PeftModel.from_pretrained(base, Path(resume_ckpt) / "lora_adapter", is_trainable=True)
    else:
        targets = find_text_lora_targets(base)
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_r * 2,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=targets,
        )
        base = get_peft_model(base, lora_cfg)
    base.print_trainable_parameters()

    agent = LatentThoughtAgent(base, tokenizer=tokenizer)
    agent.latent_bridge.to(device="cuda", dtype=torch.float32)
    agent.bot_embed.data = agent.bot_embed.data.to(device="cuda", dtype=torch.float32)
    agent.eot_embed.data = agent.eot_embed.data.to(device="cuda", dtype=torch.float32)
    if resume_ckpt is not None and (Path(resume_ckpt) / "latent_state.pt").exists():
        agent.load_latent_state(resume_ckpt, map_location="cuda")
    return agent


def cmd_preflight(args):
    work_dir = Path(args.work_dir)
    train_rows, _ = ensure_split(Path(args.raw_data), work_dir)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"[GPU] {torch.cuda.get_device_name(0)} | {vram_gb:.1f} GB | BS={args.batch_size}", flush=True)

    torch.cuda.reset_peak_memory_stats()
    agent = build_trainable_agent(args.model, tokenizer, use_4bit=(not args.no_4bit), lora_r=args.lora_r)
    agent.train()

    times = []
    bs = args.batch_size
    for b_idx in range(3):
        batch = train_rows[b_idx * bs : (b_idx + 1) * bs]
        p_ids, p_mask, t_ids, t_lbl, t_mask = collate_batch(batch, tokenizer, 4, 4, args.max_len)
        agent.zero_grad(set_to_none=True)
        t0 = time.perf_counter()
        loss = agent.forward_curriculum_batch(p_ids, p_mask, t_ids, t_lbl, t_mask, num_latent_steps=4)
        loss.backward()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        times.append(dt)
        bgrad = sum(p.grad.abs().sum().item() for p in agent.latent_bridge.parameters() if p.grad is not None)
        print(f"  Batch {b_idx+1} (bs={bs}): loss={loss.item():.4f} | bridge_grad={bgrad:.2f} | {dt:.2f}s ({dt/bs:.2f}s/sample)", flush=True)

    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    avg_per_sample = (sum(times[1:]) / len(times[1:])) / bs
    est_ep_min = avg_per_sample * len(train_rows) / 60.0
    print(f"\n[PREFLIGHT v2 PASS] 峰值显存={peak_gb:.2f}GB/{vram_gb:.1f}GB | K=4 单样本={avg_per_sample:.2f}s | 单Epoch(1050条)≈{est_ep_min:.1f}分钟", flush=True)


def cmd_train(args):
    work_dir = Path(args.work_dir)
    train_rows, _ = ensure_split(Path(args.raw_data), work_dir)
    if args.max_samples > 0:
        train_rows = train_rows[: args.max_samples]

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    save_dir = Path(args.save_dir)
    final_dir = save_dir / "final"
    total_stages = 4

    start_stage = 0
    resume_from = None
    if args.mode == "latent":
        for st in range(total_stages, -1, -1):
            cand = save_dir / f"stage_{st}"
            if (cand / "latent_state.pt").exists():
                start_stage = st + 1
                resume_from = cand
                print(f"[断点续训] 从 Stage {start_stage} 继续", flush=True)
                break

    agent = build_trainable_agent(args.model, tokenizer, use_4bit=(not args.no_4bit), lora_r=args.lora_r, resume_ckpt=resume_from)
    latent_params = [agent.bot_embed, agent.eot_embed, *list(agent.latent_bridge.parameters())]
    latent_ids = {id(p) for p in latent_params}
    lora_params = [p for p in agent.parameters() if p.requires_grad and id(p) not in latent_ids]

    optimizer = torch.optim.AdamW([
        {"params": lora_params, "lr": args.lr_lora, "weight_decay": 0.01},
        {"params": latent_params, "lr": args.lr_latent, "weight_decay": 0.0},
    ])

    random.seed(42)
    torch.manual_seed(42)
    t_all = time.perf_counter()

    if args.mode == "latent":
        stage_list = [int(x) for x in args.stages.split(",") if x.strip()]
        plan = [
            (st, st, args.final_epochs if st == stage_list[-1] else args.epochs_per_stage)
            for st in stage_list
            if st >= start_stage
        ]
    elif args.mode == "baseline_sft":
        plan = [(total_stages, 0, args.baseline_epochs)]
    elif args.mode == "baseline_cot":
        plan = [(0, 0, args.baseline_epochs)]
    else:
        raise ValueError(args.mode)

    bs = args.batch_size
    for stage_idx, num_latent, epochs in plan:
        print(f"\n========== [{args.mode}] Stage {stage_idx} | K={num_latent} | Epochs={epochs} | N={len(train_rows)} | BS={bs} ==========", flush=True)
        agent.train()
        for ep in range(1, epochs + 1):
            random.shuffle(train_rows)
            batches = [train_rows[i : i + bs] for i in range(0, len(train_rows), bs)]
            optimizer.zero_grad(set_to_none=True)
            running_loss, valid_b = 0.0, 0
            t_ep = time.perf_counter()

            for b_idx, batch in enumerate(batches, 1):
                p_ids, p_mask, t_ids, t_lbl, t_mask = collate_batch(batch, tokenizer, stage_idx, total_stages, args.max_len)
                loss = agent.forward_curriculum_batch(p_ids, p_mask, t_ids, t_lbl, t_mask, num_latent_steps=num_latent)
                if not torch.isfinite(loss):
                    optimizer.zero_grad(set_to_none=True)
                    continue

                (loss / args.grad_accum).backward()
                running_loss += float(loss.item())
                valid_b += 1

                if b_idx % args.grad_accum == 0 or b_idx == len(batches):
                    torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                if b_idx % 25 == 0 or b_idx == len(batches):
                    elapsed = time.perf_counter() - t_ep
                    peak = torch.cuda.max_memory_allocated() / (1024 ** 3)
                    print(
                        f"  [{args.mode} S{stage_idx} E{ep}] batch {b_idx}/{len(batches)} | "
                        f"avg_loss={running_loss/max(1,valid_b):.4f} | {elapsed:.0f}s | peak={peak:.2f}GB",
                        flush=True,
                    )

            torch.cuda.empty_cache()

        if args.mode == "latent":
            st_dir = save_dir / f"stage_{stage_idx}"
            agent.save_latent_modules(st_dir, meta={
                "base_model": args.model, "mode": args.mode, "stage": stage_idx, "num_latent_steps": num_latent
            })
            print(f"[保存] -> {st_dir}", flush=True)

    agent.save_latent_modules(final_dir, meta={
        "base_model": args.model,
        "mode": args.mode,
        "num_latent_steps": 4 if args.mode == "latent" else 0,
        "train_minutes": round((time.perf_counter() - t_all) / 60.0, 2),
    })
    print(f"\n[TRAIN DONE] {args.mode} 总耗时 {(time.perf_counter()-t_all)/60:.1f} 分钟 -> {final_dir}", flush=True)


def cmd_eval(args):
    work_dir = Path(args.work_dir)
    _, eval_rows = ensure_split(Path(args.raw_data), work_dir)
    subset = eval_rows[: args.eval_n]

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    def eval_one(name: str, ckpt: Optional[Path], k: int, use_bot_eot: bool = True, probe: bool = False, max_tok: int = 200):
        print(f"\n[评测] {name} ...", flush=True)
        torch.cuda.empty_cache()
        gc.collect()
        base = load_hf_backbone(args.model, use_4bit=(not args.no_4bit), compute_dtype=compute_dtype)
        if ckpt is not None and (ckpt / "lora_adapter").exists():
            base = PeftModel.from_pretrained(base, ckpt / "lora_adapter")
        agent = LatentThoughtAgent(base, tokenizer=tokenizer)
        agent.latent_bridge.to(device="cuda", dtype=torch.float32)
        agent.bot_embed.data = agent.bot_embed.data.to(device="cuda", dtype=torch.float32)
        agent.eot_embed.data = agent.eot_embed.data.to(device="cuda", dtype=torch.float32)
        if ckpt is not None and (ckpt / "latent_state.pt").exists():
            agent.load_latent_state(ckpt, map_location="cuda")
        agent.eval()

        outs = []
        for idx, item in enumerate(subset, 1):
            torch.manual_seed(42)
            r = agent.generate_with_probe(
                tokenizer, item["input"], num_latent_steps=k, max_new_tokens=max_tok,
                temperature=0.7, split_rollout=probe, use_bot_eot=use_bot_eot,
            )
            outs.append(r)
            if idx % 5 == 0 or idx == len(subset):
                print(f"  {name}: {idx}/{len(subset)} done (last {r['latency']:.2f}s, {r['num_tokens']} tok)", flush=True)
        del agent, base
        torch.cuda.empty_cache()
        gc.collect()
        return outs

    ckpt_root = work_dir / "ckpts"
    groups = {}
    groups["0_ZeroShot_Base"] = eval_one("0_ZeroShot_Base", None, 0, use_bot_eot=False)
    if (ckpt_root / "baseline_sft" / "final" / "latent_state.pt").exists():
        groups["1_Direct_SFT_K0"] = eval_one("1_Direct_SFT_K0", ckpt_root / "baseline_sft" / "final", 0)
    if (ckpt_root / "baseline_cot" / "final" / "latent_state.pt").exists():
        groups["2_Explicit_CoT"] = eval_one("2_Explicit_CoT", ckpt_root / "baseline_cot" / "final", 0, max_tok=320)
    if (ckpt_root / "latent" / "final" / "latent_state.pt").exists():
        groups["3_Latent_Off_K0"] = eval_one("3_Latent_Off_K0", ckpt_root / "latent" / "final", 0)
        groups["4_Latent_Full_K4"] = eval_one("4_Latent_Full_K4", ckpt_root / "latent" / "final", 4, probe=True)

    lines = [
        f"# DeepSeek 大肥鱼 · `{args.model}` Colab L4 三方消融与隐空间截面评测报告\n",
        f"- 显卡：{torch.cuda.get_device_name(0)} | 盲测样本数：{len(subset)} 条\n",
        "## 一、量化汇总\n",
        "| 实验组 | 平均耗时 (s/条) | 平均生成 Token 数 | 反八股违规数 |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for gname, res_list in groups.items():
        avg_lat = sum(r["latency"] for r in res_list) / len(res_list)
        avg_tok = sum(r["num_tokens"] for r in res_list) / len(res_list)
        slop = sum(
            1 for r in res_list
            if any(b in r["output"] for b in BANNED_CHECK) or re.search(r"不是[^，。！？]{1,18}而是", r["output"])
        )
        lines.append(f"| **{gname}** | {avg_lat:.2f}s | {avg_tok:.1f} | {slop}/{len(subset)} |")

    lines.append("\n## 二、15 条盲测题逐条对比 + 隐空间 Step 1→4 分裂截面\n")
    for i, item in enumerate(subset):
        lines.append(f"### 第 {i+1} 题")
        lines.append(f"> **原评论**：{item['input']}\n")
        for gname, res_list in groups.items():
            r = res_list[i]
            lines.append(f"- **{gname}** ({r['latency']:.2f}s, {r['num_tokens']} tok)：{r['output'].replace(chr(10), ' ')}")
        if "4_Latent_Full_K4" in groups:
            probes = groups["4_Latent_Full_K4"][i]["probes"]
            if probes:
                lines.append("\n  **隐空间截面观测（不干扰主干演化）**：")
                for p in probes:
                    top_s = ", ".join(f"`{t}`({v:.2f})" for t, v in p["logit_lens"])
                    lines.append(f"  - Step {p['step']} Top词: {top_s}")
                    if "split_text" in p:
                        lines.append(f"    - 分裂强行开口: {p['split_text'].replace(chr(10), ' ')}")
        lines.append("")

    report_path = work_dir / "eval_report_qwen35.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[REPORT SAVED] -> {report_path}", flush=True)

    latent_final = ckpt_root / "latent" / "final"
    if latent_final.exists():
        zip_path = work_dir / "dafeiyu_qwen35_latent_final.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for fp in latent_final.rglob("*"):
                if fp.is_file():
                    zf.write(fp, fp.relative_to(latent_final))
        print(f"[ZIP SAVED] -> {zip_path} ({zip_path.stat().st_size/1e6:.1f} MB)", flush=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    for name in ("preflight", "train", "eval"):
        p = sub.add_parser(name)
        p.add_argument("--model", type=str, default="Qwen/Qwen3.5-9B")
        p.add_argument("--raw-data", type=str, default="/content/work/dafeiyu_train.jsonl")
        p.add_argument("--work-dir", type=str, default="/content/work")
        p.add_argument("--no-4bit", action="store_true")
        if name in ("preflight", "train"):
            p.add_argument("--lora-r", type=int, default=16)
            p.add_argument("--max-len", type=int, default=224)
            p.add_argument("--batch-size", type=int, default=4)
        if name == "train":
            p.add_argument("--mode", choices=["latent", "baseline_sft", "baseline_cot"], default="latent")
            p.add_argument("--save-dir", type=str, required=True)
            p.add_argument("--max-samples", type=int, default=0)
            p.add_argument("--epochs-per-stage", type=int, default=1)
            p.add_argument("--final-epochs", type=int, default=2)
            p.add_argument("--stages", type=str, default="0,2,4")
            p.add_argument("--baseline-epochs", type=int, default=2)
            p.add_argument("--grad-accum", type=int, default=2)
            p.add_argument("--lr-lora", type=float, default=1.5e-4)
            p.add_argument("--lr-latent", type=float, default=6e-4)
        if name == "eval":
            p.add_argument("--eval-n", type=int, default=15)

    args = parser.parse_args()
    if args.cmd == "preflight":
        cmd_preflight(args)
    elif args.cmd == "train":
        cmd_train(args)
    elif args.cmd == "eval":
        cmd_eval(args)


if __name__ == "__main__":
    main()
