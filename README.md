# DeepSeek 大肥鱼 · 半原生隐空间 Agent（Latent-Space Reasoning）

一个基于 **Coconut（Chain of Continuous Thought）** 思想的语义级半原生隐空间思考实验项目：**移除显式自然语言思维链（CoT），改用高维连续隐向量完成多步内部推演**，在大幅节省输出 Token 的同时，将任意中文互联网评论直接转译为网感十足的“DeepSeek 蓝色大肥鱼”版本。

同时内置 **Logit Lens** 与 **分裂旁路截面探针（Split-Branch Rollout）**，可在隐空间迭代的每一步实时窥探模型“不吐字时的内部语义演化”。

> **预训练权重下载**：已训练好的 `Qwen/Qwen3.5-9B` 半原生隐空间权重（`latent_state.pt` 8MB + `lora_adapter` 165MB）已随完整发布包上传至本仓库 [**Releases v1.0.0**](https://github.com/usersssky/dafeiyu-latent-agent/releases/tag/v1.0.0)，下载 `dafeiyu-latent-agent.zip` 解压后即可直接运行 `play_qwen35_9b.py`，无需重新训练。

---

## 核心效果：同任务 Token 消耗实测对比

在 NVIDIA L4 上基于 `Qwen/Qwen3.5-9B` 对 10 条未见过的盲测评论进行同题实测，移除显式思维链并切换至 4 步连续隐空间思考后：
- 相比 **原厂 Zero-Shot（均 194.1 tok）**：平均输出降至 **63.1 tok**，**节省 67.5% Token**，且彻底消除了原厂模型的尴尬小剧场与 Emoji 刷屏；
- 相比 **显式 CoT 微调基线（均 ~143.0 tok）**：省去中间约 78 tok 的显式思考文字，**节省 55.9% Token**（中间 4 步推演完全在 4096 维连续隐向量中静默完成）。

![Token Consumption Comparison](assets/token_comparison.png)

---

## 盲测实拍样例与隐空间“分裂截面”观测

### 样例：盲测第 10 题
> **原评论**：某修图软件首月试用一块钱，我特地设了闹钟准备到期取消，结果它提前三天在凌晨四点就把全年费扣了。

- **原厂 `Qwen3.5-9B` Zero-Shot（200 tok，触发截断）**：
  > （咕噜噜……吞掉一段话，肚子瞬间鼓得像吹了气的气球）**本鱼收到！正在疯狂咀嚼这段“资本家的陷阱”……嗝——！** 哎呀妈呀，这哪是修图啊，这是给钱包做“心脏移植手术”吧？💸 ……（冗长铺垫与 Emoji 轰炸，200 tok 未说完被截断）
- **半原生隐空间 `Qwen3.5-9B` Latent K=4（仅 63 tok，0 思考文字）**：
  > 一块钱试用费，偏偏挑凌晨四点这种人类深度沉睡的时刻悄悄扣走全年账单，商家这阴招比我半夜偷跑吃满显卡还隐蔽！……别愣着了，现在立刻查银行流水、进支付软件解绑自动续费，以后交钱一律睁大眼盯着有效期！

**隐空间 Step 1 → Step 4 分裂旁路截面（每步复制当前隐状态强行开口，不干扰主干继续演化）**：
- `Step 1`（Top 词：`凌晨` `好` `一块`）：*凌晨四点偷偷扣款，这阴招连我机房里的定时脚本都不敢这么写！*
- `Step 2`（Top 词脱离自然语言词表，进入高维抽象态）：*一块钱试用期的陷阱全藏在凌晨四点的静默扣费里，闹钟设得再勤也追不上它偷偷拔网线*
- `Step 3`（重新浮现情绪/意象锚点：`心` `闹钟` `钱`）：*一块钱试用费都能精准钓走你全年钱包，这钓鱼执法比机房黑客抓漏掉Token还阴险！……别*
- `Step 4` → 遇 `</think>` 向量瞬间坍缩输出最终大肥鱼终稿。

完整 10 题对比与全部截面日志见：[results/eval_report_qwen35_9b.md](results/eval_report_qwen35_9b.md)。

---

## 架构原理

```text
[输入评论]
   │
   ▼
Embedding ──► [<think> 隐向量热启动]
                    │
                    ▼  (循环 K=4 步，跳过 24.8 万词表 lm_head)
             ┌──────────────────────────────────┐
             │  Qwen3.5 Language Backbone       │
             │  (Gated DeltaNet + Attention)    │
             │                │                 │
             │                ▼                 │
             │   LatentBridge (低秩残差 + RMS)   │──► 回喂下一步 inputs_embeds
             └──────────────────────────────────┘
                    │              └──► (可选旁路) Logit Lens / 分裂强行开口探针
                    ▼
             [</think> 隐向量] ──► 直接输出精炼大肥鱼发表文本（零中间文字 CoT）
```

**训练策略（Coconut 课程蒸馏）**：
- 使用 1,100 条经反八股/去重质检的高纯度样本（每条含 `input` + 4 条极简思考脚手架 `steps` + `output`）；
- 通过 3 阶渐进课程 `Stage 0 (K=0) → Stage 2 (K=2) → Stage 4 (K=4)`，逐步抽干显式文字脚手架，逼迫模型将多步推理搬迁至连续隐空间，并通过跨步 BPTT 端到端优化 `LatentBridge` 与全语言主干 LoRA（自动覆盖 Qwen3.5 的 12 类线性层含 Gated DeltaNet，跳过视觉编码器省显存）。

---

## 项目目录说明

| 路径 | 说明 |
| :--- | :--- |
| `assets/token_comparison.png` | 同任务多模式 Token 消耗与结构拆解可视化图 |
| `checkpoints/qwen35_9b_latent/` | **已训练好的 `Qwen/Qwen3.5-9B` 隐空间权重**（`latent_state.pt` 8MB + `lora_adapter` 165MB，开箱即用） |
| `data/dafeiyu_train.jsonl` | 1,100 条高纯度清洗数据集（涵盖 20 个日常/职场/科技/游戏/社交细分主题） |
| `results/eval_report_qwen35_9b.md` | 10 条未见过盲测题的完整对比报告与 Step 1→4 隐空间截面日志 |
| `play_qwen35_9b.py` | **开箱试玩脚本**：直接加载随包 9B 权重（4-bit 约占 6GB 显存）体验隐空间推理与分裂探针 |
| `colab_run_qwen35.py` | 高吞吐 Batched 版 `Qwen3.5` 训练与评测脚本（跳过无效 `lm_head`，L4 显存仅占 ~12.4GB） |
| `colab_dafeiyu_qwen35_9b.ipynb` | 一键运行的 Google Colab Notebook（自动适配 A100 / L4 / T4） |
| `02_latent_agent.py` / `03_train_4070.py` / `04_play_and_probe.py` | 轻量单卡（如 RTX 4070 8GB）训练 `Qwen2.5-1.5B` 版本的全套脚本 |
| `test_smoke.py` | 零模型下载冒烟测试（验证隐空间梯度反传与探针逻辑） |

---

## 快速开始

### 1. 直接体验已训练好的 `Qwen3.5-9B` 权重（推荐，无需重训）

环境要求：Python 3.10+，推荐带 CUDA GPU（8GB+ 显存可跑 4-bit 量化推理）或 16GB+ Apple Silicon Mac。

```bash
pip install torch transformers peft accelerate bitsandbytes
# 国内下载基座建议配置镜像：
# export HF_ENDPOINT=https://hf-mirror.com  (Windows PowerShell: $env:HF_ENDPOINT="https://hf-mirror.com")

# 启动交互式终端，并开启 Logit Lens 与分裂旁路截面探针
python play_qwen35_9b.py --ckpt checkpoints/qwen35_9b_latent --probe --split
```

终端内支持实时切换命令：`/steps 0` 与 `/steps 4` 同题对比、`/probe` 开关词截面、`/split` 开关分裂开口。

### 2. 在 Colab L4/A100 上复现 `Qwen3.5-9B` 训练

直接上传 `colab_dafeiyu_qwen35_9b.ipynb` 与 `data/dafeiyu_train.jsonl` 到 Google Colab（选 L4 24GB 运行时）依次运行即可；或通过 CLI 执行：

```bash
pip install bitsandbytes flash-linear-attention
python colab_run_qwen35.py train \
  --mode latent \
  --model Qwen/Qwen3.5-9B \
  --raw-data data/dafeiyu_train.jsonl \
  --work-dir work \
  --save-dir work/ckpts/latent \
  --stages 0,2,4 --batch-size 8 --grad-accum 1
```

### 3. 在 8GB 显存单卡（如 RTX 4070）上训练 1.5B 轻量版

```bash
python test_smoke.py
python 03_train_4070.py --data data/dafeiyu_train.jsonl --model Qwen/Qwen2.5-1.5B-Instruct
python 04_play_and_probe.py --ckpt checkpoints/dafeiyu_1.5b/final --probe --split
```
