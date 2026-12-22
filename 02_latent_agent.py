#!/usr/bin/env python3
"""
02_latent_agent.py
基于 Coconut (Chain of Continuous Thought) 思想的极简语义级隐空间原生 Agent。

核心设计：
1. 不扩容词表、不解冻庞大的 embed_tokens（为 8GB 显存 4070 省下 ~1.5GB 显存），
   直接用两个可学习的连续向量 `bot_embed` / `eot_embed` 标记隐空间思考起止。
2. 隐空间迭代阶段跳过 `lm_head -> 词表采样 -> embedding`，
   将 Transformer 最后一层的 `last_hidden_state` 通过 `LatentBridge`（带目标 RMS 范数对齐的残差映射）
   直接回喂为下一步的 `inputs_embeds`。
3. 训练阶段支持端到端跨步反向传播（BPTT）且完全兼容 Gradient Checkpointing + 4-bit QLoRA。
4. 推理阶段内置“分裂旁路截面探针”：
   - Logit Lens：零开销查看每一步隐向量在词表上的 Top-K 投影；
   - Split-Branch Rollout：在隐空间迭代的第 t 步将状态分裂成两半，
     一半直接加 eot_embed 吐出语言“截面”，另一半不受干扰继续隐空间演化。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SYSTEM_INSTRUCTION = (
    "你是“DeepSeek大肥鱼”——一条圆滚滚、靠吞Token续命、爱摸鱼又内心戏十足的蓝色赛博大肥鱼。"
    "请把用户输入的评论改写成网感十足、接住原梗且有反差萌的大肥鱼版本回复。"
)


def build_prompt_text(tokenizer, user_comment: str) -> str:
    """构造统一的对话提示词（末尾停在 assistant 开口处，紧接进入隐空间思考）。"""
    messages = [
        {"role": "system", "content": SYSTEM_INSTRUCTION},
        {"role": "user", "content": f"把下面这段评论改成大肥鱼版本：\n{user_comment.strip()}"},
    ]
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    return f"<|system|>\n{SYSTEM_INSTRUCTION}\n<|user|>\n{user_comment.strip()}\n<|assistant|>\n"


class LatentBridge(nn.Module):
    """
    将 Transformer 最后一层的连续隐向量 h_t 映射到输入 Embedding 空间的轻量桥接层。

    关键细节：
    LLM 最后一层的 hidden_state 范数通常远大于 token embedding 范数。
    我们先做 RMSNorm 再缩放到与词嵌入匹配的 target_rms，并叠加小残差线性映射，
    保证训练初期不会破坏预训练模型的激活分布，收敛更稳更快。
    """

    def __init__(self, hidden_size: int, target_rms: float = 0.04, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.full((hidden_size,), float(target_rms)))
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False)
        # 零初始化残差分支：初始状态等价于“纯范数对齐后的恒等回喂”
        nn.init.zeros_(self.proj.weight)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        orig_dtype = h.dtype
        h_f = h.float()
        rms = torch.sqrt(h_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        h_norm = h_f / rms
        out = h_norm * self.scale.float() + self.proj(h_norm.to(self.proj.weight.dtype)).float()
        return out.to(orig_dtype)


class LatentThoughtAgent(nn.Module):
    """
    包裹任意 HuggingFace CausalLM (如 Qwen2.5-1.5B + LoRA) 的隐空间思考 Agent。
    """

    def __init__(
        self,
        base_model: nn.Module,
        hidden_size: Optional[int] = None,
        latent_dim_rms: Optional[float] = None,
    ):
        super().__init__()
        self.base_model = base_model
        if hidden_size is None:
            hidden_size = base_model.config.hidden_size
        self.hidden_size = hidden_size

        # 估算原模型词嵌入的平均 RMS，用于初始化 bot/eot 和 LatentBridge
        embed_layer = self.get_input_embeddings()
        with torch.no_grad():
            sample_w = embed_layer.weight[: min(4096, embed_layer.weight.shape[0])].float()
            est_rms = float(torch.sqrt(sample_w.pow(2).mean(dim=-1)).mean().item())
            if not math.isfinite(est_rms) or est_rms <= 1e-5:
                est_rms = 0.04
        target_rms = latent_dim_rms if latent_dim_rms is not None else est_rms

        self.latent_bridge = LatentBridge(hidden_size, target_rms=target_rms)
        self.bot_embed = nn.Parameter(torch.randn(1, 1, hidden_size) * target_rms)
        self.eot_embed = nn.Parameter(torch.randn(1, 1, hidden_size) * target_rms)

    def get_input_embeddings(self) -> nn.Module:
        return self.base_model.get_input_embeddings()

    def get_lm_head(self) -> nn.Module:
        if hasattr(self.base_model, "get_output_embeddings"):
            head = self.base_model.get_output_embeddings()
            if head is not None:
                return head
        if hasattr(self.base_model, "lm_head"):
            return self.base_model.lm_head
        raise AttributeError("无法在 base_model 中找到 lm_head / output embeddings")

    def _run_backbone(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        use_cache: bool = False,
        past_key_values=None,
    ):
        """
        调用底层 Transformer 并返回最后一个位置的 hidden_state（以及完整输出）。
        注意：只开启 output_hidden_states=True（或直接调内层 model）以避免不必要的全序列 lm_head 显存开销。
        """
        out = self.base_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_hidden_states=True,
            return_dict=True,
        )
        return out

    def forward_curriculum(
        self,
        prompt_ids: torch.Tensor,
        target_ids: torch.Tensor,
        num_latent_steps: int,
    ) -> torch.Tensor:
        """
        单样本（batch_size=1，配合梯度累积，省显存且无 padding 噪声）的课程学习前向传播。

        序列结构：
          [prompt_embeds] + [bot_embed] + [z_1, ..., z_K] + [eot_embed] + [target_embeds]

        仅对 [target_ids] 计算交叉熵损失（从 eot_embed 位置预测 target_ids[0] 开始）。
        梯度会沿着 target_loss -> eot/z_K -> ... -> z_1 -> bot_embed 完整反传（BPTT），
        且全程 use_cache=False，100% 兼容 Gradient Checkpointing 和 4-bit QLoRA。
        """
        assert prompt_ids.dim() == 2 and prompt_ids.size(0) == 1
        assert target_ids.dim() == 2 and target_ids.size(0) == 1

        embed_layer = self.get_input_embeddings()
        prompt_embeds = embed_layer(prompt_ids)
        dtype = prompt_embeds.dtype
        device = prompt_embeds.device

        bot = self.bot_embed.to(device=device, dtype=dtype)
        eot = self.eot_embed.to(device=device, dtype=dtype)

        # 拼接 [prompt, <bot>]
        cur_embeds = torch.cat([prompt_embeds, bot], dim=1)

        # 连续隐空间迭代 K 步（每步跳过词表，直接把 last_hidden_state 经桥接层回喂）
        for _ in range(num_latent_steps):
            attn_mask = torch.ones(
                (1, cur_embeds.size(1)), dtype=torch.long, device=device
            )
            step_out = self._run_backbone(
                inputs_embeds=cur_embeds,
                attention_mask=attn_mask,
                use_cache=False,
            )
            last_h = step_out.hidden_states[-1][:, -1:, :]  # [1, 1, H]
            next_latent = self.latent_bridge(last_h).to(dtype=dtype)
            cur_embeds = torch.cat([cur_embeds, next_latent], dim=1)

        # 拼接 <eot> + target_embeds（去掉最后一个 token 只需预测；为了对齐方便直接拼完整 target_embeds）
        target_embeds = embed_layer(target_ids)
        full_embeds = torch.cat([cur_embeds, eot, target_embeds], dim=1)
        full_mask = torch.ones((1, full_embeds.size(1)), dtype=torch.long, device=device)

        final_out = self._run_backbone(
            inputs_embeds=full_embeds,
            attention_mask=full_mask,
            use_cache=False,
        )
        logits = final_out.logits  # [1, L_prefix + 1 + L_target, V]

        # 预测对齐：eot 在索引 prefix_len，它预测 target_ids[0]；
        # target_embeds[i] 在索引 prefix_len + 1 + i，它预测 target_ids[i + 1]。
        prefix_len = cur_embeds.size(1)
        target_len = target_ids.size(1)
        pred_logits = logits[:, prefix_len : prefix_len + target_len, :]  # [1, L_target, V]

        loss = F.cross_entropy(
            pred_logits.reshape(-1, pred_logits.size(-1)).float(),
            target_ids.reshape(-1),
        )
        return loss

    @torch.no_grad()
    def _greedy_rollout_from_embeds(
        self,
        prefix_embeds: torch.Tensor,
        tokenizer,
        max_new_tokens: int = 28,
        temperature: float = 0.0,
        top_p: float = 0.9,
        repetition_penalty: float = 1.12,
    ) -> str:
        """从给定的 prefix_embeds 出发，用 KV-Cache 高速自回归解码文本。"""
        device = prefix_embeds.device
        dtype = prefix_embeds.dtype
        embed_layer = self.get_input_embeddings()

        out = self.base_model(
            inputs_embeds=prefix_embeds,
            use_cache=True,
            return_dict=True,
        )
        past_kv = out.past_key_values
        next_logits = out.logits[:, -1, :].float()

        generated_ids: List[int] = []
        eos_ids = set()
        if tokenizer.eos_token_id is not None:
            if isinstance(tokenizer.eos_token_id, list):
                eos_ids.update(tokenizer.eos_token_id)
            else:
                eos_ids.add(tokenizer.eos_token_id)
        im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            eos_ids.add(im_end)

        for _ in range(max_new_tokens):
            logits = next_logits.clone()
            if repetition_penalty != 1.0 and generated_ids:
                for tid in set(generated_ids):
                    if logits[0, tid] > 0:
                        logits[0, tid] /= repetition_penalty
                    else:
                        logits[0, tid] *= repetition_penalty

            if temperature <= 1e-5:
                next_id = int(torch.argmax(logits, dim=-1).item())
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                cum_probs = torch.cumsum(sorted_probs, dim=-1)
                mask = cum_probs - sorted_probs > top_p
                sorted_probs[mask] = 0.0
                sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
                sampled = torch.multinomial(sorted_probs, num_samples=1)
                next_id = int(sorted_idx.gather(-1, sampled).item())

            if next_id in eos_ids:
                break
            generated_ids.append(next_id)

            next_tok = torch.tensor([[next_id]], dtype=torch.long, device=device)
            next_emb = embed_layer(next_tok).to(dtype=dtype)
            out = self.base_model(
                inputs_embeds=next_emb,
                past_key_values=past_kv,
                use_cache=True,
                return_dict=True,
            )
            past_kv = out.past_key_values
            next_logits = out.logits[:, -1, :].float()

        return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    @torch.no_grad()
    def generate_with_probe(
        self,
        tokenizer,
        user_comment: str,
        num_latent_steps: int = 4,
        max_new_tokens: int = 180,
        temperature: float = 0.75,
        top_p: float = 0.9,
        probe_topk: int = 6,
        split_rollout: bool = False,
        split_rollout_tokens: int = 28,
    ) -> Dict:
        """
        推理接口 + 隐空间“分裂旁路截面探针”。

        返回：
          {
            "output": 最终发表的大肥鱼文本,
            "probes": [
              {
                "step": 1,
                "logit_lens": [("词", 概率), ...],     # 零开销即时词表截面
                "split_text": "..." (仅 split_rollout=True 时)  # 真正分裂一半强行开口说的截面
              }, ...
            ]
          }
        """
        self.eval()
        embed_layer = self.get_input_embeddings()
        device = next(self.latent_bridge.parameters()).device

        prompt_text = build_prompt_text(tokenizer, user_comment)
        prompt_ids = tokenizer(prompt_text, return_tensors="pt").input_ids.to(device)
        prompt_embeds = embed_layer(prompt_ids)
        dtype = prompt_embeds.dtype

        bot = self.bot_embed.to(device=device, dtype=dtype)
        eot = self.eot_embed.to(device=device, dtype=dtype)

        cur_embeds = torch.cat([prompt_embeds, bot], dim=1)
        probes = []

        for step in range(1, num_latent_steps + 1):
            step_out = self._run_backbone(
                inputs_embeds=cur_embeds,
                use_cache=False,
            )
            last_h = step_out.hidden_states[-1][:, -1:, :]
            last_logits = step_out.logits[:, -1, :].float()

            # 截面探针 1：Logit Lens（直接把隐向量投影回词表看当前最像哪些词）
            probs = F.softmax(last_logits, dim=-1)
            top_vals, top_ids = torch.topk(probs, k=probe_topk, dim=-1)
            lens_items = [
                (tokenizer.decode([int(tid)]).replace("\n", "\\n"), round(float(val), 3))
                for val, tid in zip(top_vals[0], top_ids[0])
            ]

            # 主干演化：将隐向量经桥接层送入下一步，继续隐空间思考
            next_latent = self.latent_bridge(last_h).to(dtype=dtype)
            cur_embeds = torch.cat([cur_embeds, next_latent], dim=1)

            probe_entry = {
                "step": step,
                "logit_lens": lens_items,
            }

            # 截面探针 2：真正“分裂成两半”——拷贝当前演化到第 step 步的隐状态，强行切回语言输出
            if split_rollout:
                fork_embeds = torch.cat([cur_embeds, eot], dim=1)
                probe_entry["split_text"] = self._greedy_rollout_from_embeds(
                    prefix_embeds=fork_embeds,
                    tokenizer=tokenizer,
                    max_new_tokens=split_rollout_tokens,
                    temperature=0.0,
                )

            probes.append(probe_entry)

        # 隐空间思考结束，拼接 eot，发表最终的大肥鱼回复
        final_prefix = torch.cat([cur_embeds, eot], dim=1)
        final_output = self._greedy_rollout_from_embeds(
            prefix_embeds=final_prefix,
            tokenizer=tokenizer,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )
        return {"output": final_output, "probes": probes}

    def save_latent_modules(self, save_dir: str | Path, meta: Optional[Dict] = None):
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        # 1. 保存 LoRA 适配器（如果挂载了 PEFT）
        if hasattr(self.base_model, "save_pretrained"):
            self.base_model.save_pretrained(save_path / "lora_adapter")
        # 2. 保存极轻量的隐空间参数（LatentBridge + bot/eot）
        torch.save(
            {
                "latent_bridge": self.latent_bridge.state_dict(),
                "bot_embed": self.bot_embed.detach().cpu(),
                "eot_embed": self.eot_embed.detach().cpu(),
                "hidden_size": self.hidden_size,
            },
            save_path / "latent_state.pt",
        )
        if meta:
            with (save_path / "agent_meta.json").open("w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)

    def load_latent_state(self, save_dir: str | Path, map_location="cpu"):
        state = torch.load(Path(save_dir) / "latent_state.pt", map_location=map_location, weights_only=True)
        self.latent_bridge.load_state_dict(state["latent_bridge"])
        with torch.no_grad():
            self.bot_embed.copy_(state["bot_embed"].to(self.bot_embed.device, self.bot_embed.dtype))
            self.eot_embed.copy_(state["eot_embed"].to(self.eot_embed.device, self.eot_embed.dtype))
