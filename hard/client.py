"""Send the hard eval sets to an OpenAI-compatible server (SGLang) and save raw outputs. stdlib only.

    python hard/client.py --url http://127.0.0.1:30000 --out out.jsonl \
        --task math500:1:16384 --task aime:4:24576 --task gpqa:1:16384
task spec = name:samples:max_tokens. Qwen3 thinking-mode sampling: T=0.6, top_p=0.95, top_k=20.
"""
import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DATA = Path(__file__).parent / "data"


def post(url, body, timeout=7200):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except Exception as e:  # noqa: BLE001
            err = repr(e)
            time.sleep(5 * (attempt + 1))
    return {"error": err}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:30000")
    ap.add_argument("--model", default="default")
    ap.add_argument("--task", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--concurrency", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.6)
    args = ap.parse_args()
    jobs = []
    for spec in args.task:
        name, n, max_tok = spec.split(":")
        for line in open(DATA / f"{name}.jsonl"):
            r = json.loads(line)
            for k in range(int(n)):
                jobs.append((r, k, int(max_tok)))

    def run(job):
        r, k, max_tok = job
        body = {"model": args.model, "messages": [{"role": "user", "content": r["prompt"]}],
                "max_tokens": max_tok, "temperature": args.temperature, "top_p": 0.95, "top_k": 20,
}
        t0 = time.time()
        res = post(args.url + "/v1/chat/completions", body)
        out = {"id": r["id"], "task": r["task"], "sample": k, "answer": r["answer"], "sec": round(time.time() - t0, 1)}
        if "error" in res:
            out["error"] = res["error"]
        else:
            ch = res["choices"][0]
            msg = ch["message"]
            out.update(text=msg.get("content") or "", reasoning=msg.get("reasoning_content"),
                       finish=ch.get("finish_reason"), completion_tokens=res.get("usage", {}).get("completion_tokens"))
        return out

    t0 = time.time()
    done = 0
    with open(args.out, "w") as f, ThreadPoolExecutor(args.concurrency) as ex:
        for out in ex.map(run, jobs):
            f.write(json.dumps(out) + "\n")
            done += 1
            if done % 100 == 0:
                print(f"{done}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    print(f"done {len(jobs)} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
