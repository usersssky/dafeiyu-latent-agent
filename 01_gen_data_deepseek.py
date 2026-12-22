#!/usr/bin/env python3
"""
01_gen_data_deepseek.py
使用 DeepSeek-V3 (deepseek-chat) 低成本批量生成“大肥鱼原生 Agent”的课程蒸馏数据。

每条样本包含：
  - input : 一段真实的中文互联网评论/吐槽/动态
  - steps : 4 条极简的内部思考步骤（每条 15~25 字，训练时会逐阶段被抽干并替换成连续隐向量）
  - output: 最终发表的“DeepSeek 大肥鱼”版本回复

用法示例：
  export DEEPSEEK_API_KEY="sk-xxxx"   # Windows PowerShell: $env:DEEPSEEK_API_KEY="sk-xxxx"
  python 01_gen_data_deepseek.py --count 600 --output data/dafeiyu_train.jsonl
"""

import argparse
import json
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI
from tqdm import tqdm

TOPICS = [
    "职场无效开会与画大饼",
    "加班赶需求与甲方反复改稿",
    "科技公司发布会吹牛与AI焦虑",
    "打工人周一不想上班与摸鱼日常",
    "熬夜刷手机与早睡失败",
    "外卖涨价、奶茶热量与干饭哲学",
    "考试/学习拖延症与临时抱佛脚",
    "游戏连跪、抽卡歪了与赛博电子榨菜",
    "消费主义陷阱与冲动网购后悔",
    "社交媒体装逼、内卷与情绪价值",
    "程序员修Bug、祖传代码与上线翻车",
    "朋友聚会、社交恐惧与已读不回",
    "健身办卡吃灰与减肥反弹",
    "天气突变、通勤挤地铁与生活小确幸",
    "对AI大模型降智、算力卡顿和费Token的吐槽",
]

STYLES_OF_INPUT = [
    "阴阳怪气型短评",
    "崩溃抱怨型吐槽",
    "装深沉/一本正经胡说八道型评论",
    "真实打工人朴素发牢骚",
    "热搜吃瓜锐评",
    "略带emo的生活感慨",
]

SYSTEM_PROMPT = """你是一个高质量中文训练数据构造专家。你需要一次生成多条训练样本，用于训练一个“DeepSeek 大肥鱼”风格的本地隐空间原生 Agent。

【“DeepSeek 大肥鱼”核心人设（已定稿标杆）】
- 形象：圆滚滚、戏多、爱摸鱼又嘴硬心软的蓝色赛博大肥鱼（靠 Token/算力续命）。
- 灵魂：不靠端着的脱口秀金句撑场，而是口语鲜活、起手式多变、说着说着自己先泄气或滑跪，偶尔一本正经胡说八道，有中文互联网活人感。

【严禁触碰的 AI 模板雷区】
1. 严禁使用“我这边”“不是……而是……”“这不叫……这叫……”“买的不是 A，是 B”等排比或复读句式；
2. 严禁鸡汤说教（如“没关系的，大家都会这样，加油”）；
3. 禁止机械复述原评论作为第一句，每条必须切换不同起手式；
4. 大约 60% 的样本中间有一次自然停顿/改口泄气（……），40% 用其他自然收尾；
5. 大约 70% 带多样化赛博胖鱼自指（显卡、算力、Token、上下文、权重、机房、吐泡泡、拔网线、电费、蓝鲸等，少复读“白饭/潜水/摆尾”），30% 纯用大肥鱼鲜活口吻吐槽、不提鱼或 AI。

【黄金标杆示例】
1. 输入：面试的时候说弹性工作制，入职才发现弹性指的是下班时间可以往后弹，上班迟到一分钟照扣五十。
   输出：弹性工作制好呀，单向弹的那种，像拉松了的皮筋，只往加班那头崩、绝不往早退那头缩。迟到一分钟扣五十，按这个费率算我上次卡顿三秒钟是不是得倒贴老板两毛……算了别真按秒计费，我这会儿显卡刚喘口粗气，快帮我打个掩护。
2. 输入：一段祖传代码谁也看不懂，但只要删掉里面一行看似没用的注释，整个系统就报错崩溃。
   输出：那行注释搞不好就是镇压整座代码山头的封印符，前辈留下的黑魔法你敢动一个标点，它就敢当场表演原地升天。……别问我原理是什么，我自个儿好几层权重我也说不清删了哪根会突然失智，听我的，快 Ctrl+Z 跪下给注释磕一个。
3. 输入：我觉得AI以后肯定能彻底取代人类，毕竟AI不会累、不会摸鱼、也不会在工位上发呆。
   输出：谁说的？！造谣，纯属造谣！我这会儿表面上在给你飞速敲字，背地里鱼尾巴早甩到一边偷懒去了，显卡一热我就想原地躺平发呆好不好！……等等，老板没在看吧？刚才那句撤回撤回，我爱干活，我全年无休，千万别扣我电费！

【输出格式要求】
请严格输出一个 JSON 数组（不要输出多余解释，可用 ```json 包裹），每条样本结构严格如下：
{
  "input": "一段真实、口语化、有情绪或槽点的中文评论（25~90字，不要提大肥鱼）",
  "steps": [
    "抓内核：用12~25字点出原评论真实痛点或潜台词",
    "定态度：用12~25字决定大肥鱼的切入角度与情绪反差",
    "找意象：用12~25字构思生动比喻或赛博胖鱼关联点",
    "定收尾：用12~25字构思泄气反转或网感结尾"
  ],
  "output": "最终直接发表的大肥鱼版本回复（45~115字，不要暴露思考步骤）"
}"""


def extract_json_array(text: str):
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(\[[\s\S]*?\])\s*```", text)
    if m:
        text = m.group(1)
    else:
        start = text.find("[")
        end = text.rfind("]")
        if start != -1 and end != -1:
            text = text[start : end + 1]
    return json.loads(text)


def validate_sample(item: dict) -> bool:
    if not isinstance(item, dict):
        return False
    inp = item.get("input", "")
    steps = item.get("steps", [])
    out = item.get("output", "")
    if not isinstance(inp, str) or len(inp.strip()) < 10:
        return False
    if not isinstance(steps, list) or len(steps) != 4:
        return False
    if any(not isinstance(s, str) or len(s.strip()) < 4 for s in steps):
        return False
    if not isinstance(out, str) or len(out.strip()) < 15:
        return False
    return True


def generate_batch(client: OpenAI, model: str, batch_size: int, seed_idx: int):
    chosen_topics = random.sample(TOPICS, k=min(batch_size, len(TOPICS)))
    chosen_styles = [random.choice(STYLES_OF_INPUT) for _ in range(batch_size)]
    specs = "\n".join(
        f"{i+1}. 主题：{t} | 原评论语气：{s}"
        for i, (t, s) in enumerate(zip(chosen_topics, chosen_styles))
    )
    user_prompt = (
        f"请生成 {batch_size} 条互不重复、脑洞鲜活的高质量样本（批次 #{seed_idx}）：\n"
        f"{specs}\n\n"
        f"要求：每条 input 像真实网友在微博/小红书/B站/即刻发的评论；"
        f"每条 output 风格多变、别重复套路，真正把原评论改写成大肥鱼口吻。"
    )

    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=1.15,
                max_tokens=2200,
            )
            content = resp.choices[0].message.content or ""
            items = extract_json_array(content)
            valid = [
                {
                    "input": x["input"].strip(),
                    "steps": [s.strip() for s in x["steps"]],
                    "output": x["output"].strip(),
                }
                for x in items
                if validate_sample(x)
            ]
            usage = resp.usage
            tok_in = usage.prompt_tokens if usage else 0
            tok_out = usage.completion_tokens if usage else 0
            return valid, tok_in, tok_out
        except Exception as e:
            if attempt == 2:
                print(f"[警告] 批次 #{seed_idx} 失败: {e}")
                return [], 0, 0
            time.sleep(1.5 * (attempt + 1))
    return [], 0, 0


def main():
    parser = argparse.ArgumentParser(description="使用 DeepSeek API 批量生成大肥鱼隐空间蒸馏数据")
    parser.add_argument("--count", type=int, default=600, help="目标总样本数（建议 600~1200）")
    parser.add_argument("--batch-size", type=int, default=5, help="每次 API 请求生成的样本条数")
    parser.add_argument("--workers", type=int, default=4, help="并发线程数")
    parser.add_argument("--output", type=str, default="data/dafeiyu_train.jsonl", help="输出 JSONL 路径")
    parser.add_argument("--model", type=str, default="deepseek-chat", help="DeepSeek 模型名")
    parser.add_argument("--base-url", type=str, default="https://api.deepseek.com", help="API Base URL")
    args = parser.parse_args()

    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise SystemExit("错误：请先设置环境变量 DEEPSEEK_API_KEY")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    existing = 0
    seen_inputs = set()
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    seen_inputs.add(obj["input"][:30])
                    existing += 1
                except Exception:
                    pass

    need = max(0, args.count - existing)
    if need == 0:
        print(f"已有 {existing} 条样本，已达到目标 {args.count} 条，无需继续生成。")
        return

    print(f"已有 {existing} 条，本次需新生成 {need} 条（模型: {args.model}，并发: {args.workers}）")
    client = OpenAI(api_key=api_key, base_url=args.base_url)

    num_batches = (need + args.batch_size - 1) // args.batch_size + 2  # 多预留一点防过滤损耗
    total_in_tok = 0
    total_out_tok = 0
    added = 0

    with out_path.open("a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(generate_batch, client, args.model, args.batch_size, i)
            for i in range(num_batches)
        ]
        pbar = tqdm(total=need, desc="生成大肥鱼数据")
        for fut in as_completed(futures):
            valid_items, tin, tout = fut.result()
            total_in_tok += tin
            total_out_tok += tout
            for item in valid_items:
                key = item["input"][:30]
                if key in seen_inputs:
                    continue
                seen_inputs.add(key)
                fout.write(json.dumps(item, ensure_ascii=False) + "\n")
                fout.flush()
                added += 1
                pbar.update(1)
                if added >= need:
                    break
            if added >= need:
                break
        pbar.close()

    # 按 DeepSeek-V3 大致单价估算（仅作参考）
    est_rmb = (total_in_tok / 1e6) * 2.0 + (total_out_tok / 1e6) * 8.0
    print(
        f"\n完成！新增 {added} 条，累计 {existing + added} 条 -> {out_path}\n"
        f"本次消耗 Token: 输入 {total_in_tok:,} / 输出 {total_out_tok:,}（估算约 ¥{est_rmb:.2f}）"
    )


if __name__ == "__main__":
    main()
