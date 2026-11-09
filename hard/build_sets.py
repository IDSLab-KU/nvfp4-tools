"""Build the hard evaluation sets as JSONL (so the cluster client needs no `datasets`).

    python hard/build_sets.py   ->  hard/data/{math500,aime,gpqa}.jsonl
"""
import json
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from huggingface_hub import hf_hub_download

OUT = Path(__file__).parent / "data"
MATH_SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
GPQA_SUFFIX = ("\n\nAnswer with the letter of the correct option. The last line of your response must be "
               "of the form 'ANSWER: X' where X is one of A, B, C, D.")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [{"id": f"math500-{i}", "task": "math500", "prompt": r["problem"] + MATH_SUFFIX, "answer": r["answer"]}
            for i, r in enumerate(load_dataset("HuggingFaceH4/MATH-500", split="test"))]
    (OUT / "math500.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    a24 = pd.read_parquet(hf_hub_download("HuggingFaceH4/aime_2024", "data/train-00000-of-00001.parquet",
                                          repo_type="dataset"))
    a25 = pd.read_parquet(hf_hub_download("MathArena/aime_2025", "data/train-00000-of-00001.parquet",
                                          repo_type="dataset"))
    rows = [{"id": f"aime24-{r.id}", "task": "aime", "prompt": r.problem + MATH_SUFFIX, "answer": str(r.answer)}
            for r in a24.itertuples()]
    rows += [{"id": f"aime25-{r.problem_idx}", "task": "aime", "prompt": r.problem + MATH_SUFFIX,
              "answer": str(r.answer)} for r in a25.itertuples()]
    (OUT / "aime.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    rows = [{"id": f"gpqa-{i}", "task": "gpqa", "prompt": r["question"] + GPQA_SUFFIX, "answer": r["answer"]}
            for i, r in enumerate(load_dataset("fingertap/GPQA-Diamond", split="test"))]
    (OUT / "gpqa.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    for f in sorted(OUT.glob("*.jsonl")):
        print(f.name, sum(1 for _ in open(f)))


if __name__ == "__main__":
    main()
