"""Grade hard-eval outputs (client.py JSONL) and compare variants against BF16 (paired by problem).

    python hard/grade.py results/hard/bf16.jsonl results/hard/nvfp4_nvidia.jsonl ... --out results/hard_summary.md
The first file is the reference. math500/aime: math_verify on the \\boxed answer; gpqa: last 'ANSWER: X'.
"""
import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

from math_verify import parse, verify


def grade_row(r):
    if r.get("error") or r.get("text") is None:
        return 0.0
    text = r["text"]
    if r["task"] == "gpqa":
        m = re.findall(r"ANSWER:\s*\(?([ABCD])\)?", text) or re.findall(r"\b([ABCD])\b", text[-50:])
        return float(bool(m) and m[-1] == r["answer"])
    gold = parse("$" + r["answer"] + "$")
    return float(verify(gold, parse(text)))


def load(path):
    rows = [json.loads(l) for l in open(path)]
    by = defaultdict(list)  # (task, id) -> scores over samples
    toks = defaultdict(list)
    trunc = defaultdict(int)
    for r in rows:
        by[(r["task"], r["id"])].append(grade_row(r))
        toks[r["task"]].append(r.get("completion_tokens") or 0)
        trunc[r["task"]] += r.get("finish") == "length"
    return by, toks, trunc, len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    ref_by, _, _, _ = load(args.files[0])
    lines = ["| variant | task | n | acc | Δ vs ref (pp) | 95% CI | mean tokens | truncated |", "|---|---|---|---|---|---|---|---|"]
    for f in args.files:
        by, toks, trunc, n = load(f)
        name = Path(f).stem
        for task in sorted({t for t, _ in by}):
            keys = [k for k in by if k[0] == task]
            acc = sum(sum(by[k]) / len(by[k]) for k in keys) / len(keys)
            delta = ci = ""
            if f != args.files[0]:
                d = [sum(by[k]) / len(by[k]) - sum(ref_by[k]) / len(ref_by[k]) for k in keys if k in ref_by]
                mu = sum(d) / len(d)
                sd = math.sqrt(sum((x - mu) ** 2 for x in d) / max(1, len(d) - 1))
                delta, ci = f"{100 * mu:+.1f}", f"±{196 * sd / math.sqrt(len(d)):.1f}"
            mt = sum(toks[task]) / max(1, len(toks[task]))
            lines.append(f"| {name} | {task} | {len(keys)} | {100 * acc:.1f} | {delta} | {ci} | {mt:.0f} | "
                         f"{trunc[task]} |")
    md = "\n".join(lines)
    print(md)
    if args.out:
        Path(args.out).write_text("# 어려운 과제 평가 (자동 생성)\n\nQwen3 thinking 모드, T=0.6, top_p 0.95, top_k 20. "
                                  "AIME는 문항당 4샘플 평균. Δ는 같은 문항 짝비교.\n\n" + md + "\n")


if __name__ == "__main__":
    main()
