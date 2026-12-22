#!/usr/bin/env python3
"""
scripts/build_dataset.py
合并 data/shards/*.jsonl，执行严格的反八股/反模板/去重质检，
输出最终干净的 data/dafeiyu_train.jsonl 并打印详细统计报告。
"""

import json
import random
import re
from collections import Counter
from pathlib import Path

BANNED_SUBSTRINGS = [
    "我这边",
    "这不叫",
    "买的不是",
    "没关系的，大家",
    "作为AI",
    "作为人工智能",
    "总而言之",
    "加油！",
    "首先",
    "其次",
]
BANNED_REGEXES = [
    re.compile(r"不是[^，。！？\n]{1,18}而是"),
]

SELF_REF_KEYWORDS = [
    "显卡", "算力", "Token", "token", "上下文", "权重", "机房", "吐泡", "泡泡",
    "拔网线", "网线", "摸鱼", "电费", "鱼鳍", "蓝鲸", "白饭", "潜水", "摆尾",
    "鱼尾", "尾巴", "口粮", "注意力", "服务器", "模型", "显存", "CPU", "GPU",
    "大肥鱼", "胖鱼", "鱼脑", "失智", "断电", "缓存", "内存",
]

WATCH_WORDS = [
    "白饭", "潜水", "摆尾", "显卡", "算力", "Token", "上下文",
    "吐泡", "拔网线", "摸鱼", "机房", "蓝鲸", "电费", "权重", "鱼鳍",
]


def normalize_key(text: str) -> str:
    cleaned = re.sub(r"[\s，。！？、“”\"'：:；;（）()《》【】\[\]\-—…]", "", text)
    return cleaned[:22]


def check_item(obj: dict) -> tuple[bool, str]:
    if not isinstance(obj, dict):
        return False, "not_dict"
    inp = obj.get("input", "")
    steps = obj.get("steps", [])
    out = obj.get("output", "")
    if not isinstance(inp, str) or len(inp.strip()) < 10:
        return False, "bad_input"
    if not isinstance(steps, list) or len(steps) != 4:
        return False, "bad_steps_len"
    if any(not isinstance(s, str) or len(s.strip()) < 4 for s in steps):
        return False, "bad_step_item"
    if not isinstance(out, str):
        return False, "bad_output"
    out_s = out.strip()
    if len(out_s) < 35 or len(out_s) > 150:
        return False, f"out_len({len(out_s)})"
    for b in BANNED_SUBSTRINGS:
        if b in out_s:
            return False, f"banned:{b}"
    for rgx in BANNED_REGEXES:
        if rgx.search(out_s):
            return False, f"banned_regex:{rgx.pattern}"
    return True, "ok"


def main():
    root = Path(__file__).resolve().parent.parent
    shard_dir = root / "data" / "shards"
    out_path = root / "data" / "dafeiyu_train.jsonl"

    shard_files = sorted(shard_dir.glob("shard_*.jsonl"))
    if not shard_files:
        raise SystemExit(f"未找到任何分片文件: {shard_dir}")

    seen_inputs = set()
    seen_outputs = set()
    kept = []
    reject_reasons = Counter()
    shard_counts = {}
    total_raw = 0

    for sf in shard_files:
        s_valid = 0
        s_raw = 0
        with sf.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                total_raw += 1
                s_raw += 1
                try:
                    obj = json.loads(line)
                except Exception:
                    reject_reasons["json_parse_error"] += 1
                    continue
                ok, reason = check_item(obj)
                if not ok:
                    reject_reasons[reason] += 1
                    continue
                inp_key = normalize_key(obj["input"])
                out_key = normalize_key(obj["output"])
                if inp_key in seen_inputs:
                    reject_reasons["dup_input"] += 1
                    continue
                if out_key in seen_outputs:
                    reject_reasons["dup_output"] += 1
                    continue
                seen_inputs.add(inp_key)
                seen_outputs.add(out_key)
                kept.append(
                    {
                        "input": obj["input"].strip(),
                        "steps": [s.strip() for s in obj["steps"]],
                        "output": obj["output"].strip(),
                    }
                )
                s_valid += 1
        shard_counts[sf.name] = (s_valid, s_raw)

    random.seed(42)
    random.shuffle(kept)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fout:
        for item in kept:
            fout.write(json.dumps(item, ensure_ascii=False) + "\n")

    n = len(kept)
    pivot_n = sum(1 for x in kept if "……" in x["output"] or "——" in x["output"])
    self_ref_n = sum(
        1 for x in kept if any(k in x["output"] for k in SELF_REF_KEYWORDS)
    )
    avg_in = sum(len(x["input"]) for x in kept) / max(1, n)
    avg_out = sum(len(x["output"]) for x in kept) / max(1, n)

    print("========== 大肥鱼数据集质检报告 ==========")
    print(f"原始总条数: {total_raw} | 质检通过并保留: {n} | 拦截过滤: {total_raw - n}")
    print("\n各分片通过情况 (通过/原始):")
    for name, (v, r) in shard_counts.items():
        print(f"  {name}: {v}/{r}")
    if reject_reasons:
        print("\n过滤原因分布:")
        for k, v in reject_reasons.most_common():
            print(f"  {k}: {v}")
    print(f"\n风格健康度指标 (N={n}):")
    print(f"  平均输入长度: {avg_in:.1f} 字 | 平均输出长度: {avg_out:.1f} 字")
    print(f"  含改口/停顿(……/——)占比: {pivot_n}/{n} ({pivot_n/max(1,n)*100:.1f}%)")
    print(f"  含肥鱼/赛博自指占比:    {self_ref_n}/{n} ({self_ref_n/max(1,n)*100:.1f}%)")
    print("\n核心意象词出现次数（防单一梗复读检查）:")
    for w in WATCH_WORDS:
        cnt = sum(1 for x in kept if w in x["output"])
        print(f"  {w}: {cnt} ({cnt/max(1,n)*100:.1f}%)")
    print(f"\n已写入最终训练集 -> {out_path}")


if __name__ == "__main__":
    main()
