"""Partially quantized NVFP4 checkpoint: chosen Linear modules go back to their BF16 originals.

Takes the ModelOpt NVFP4 checkpoint (nvidia/Qwen3-30B-A3B-NVFP4), drops the FP4 tensors of the chosen modules
(weight, weight_scale, weight_scale_2, input_scale), adds the BF16 weights from the base model in an extra shard,
and lists the modules in exclude_modules (hf_quant_config.json) and quantization_config.ignore (config.json).
SGLang then runs those modules unquantized and everything else with the real FP4 kernels. KV scales (k_scale,
v_scale) are kept.

SGLang fuses q/k/v into one qkv_proj, so q, k and v must be excluded together.

    python tools/make_partial_ckpt.py --keep attn --out /tmp/nvfp4_attnbf16        # q,k,v,o in BF16
    python tools/make_partial_ckpt.py --keep qkv  --out /tmp/nvfp4_qkvbf16
    python tools/make_partial_ckpt.py --keep o    --out /tmp/nvfp4_obf16
    python tools/make_partial_ckpt.py --keep o --layers 0-23 --out /tmp/nvfp4_obf16_l0-23
    python tools/make_partial_ckpt.py --keep qkv,o@12-23 --out /tmp/x   # qkv all layers + o_proj of layers 12-23

--keep is a comma list of groups (attn, qkv, o), each optionally with its own layer range (group@a-b);
groups without one use --layers.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

KEEP = {"attn": ("q_proj", "k_proj", "v_proj", "o_proj"), "qkv": ("q_proj", "k_proj", "v_proj"), "o": ("o_proj",)}
FP4_SUFFIX = ("weight", "weight_scale", "weight_scale_2", "input_scale")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quant", default="nvidia/Qwen3-30B-A3B-NVFP4")
    ap.add_argument("--base", default="Qwen/Qwen3-30B-A3B")
    ap.add_argument("--keep", required=True, help="comma list of attn|qkv|o, each optionally @a-b (own layer range)")
    ap.add_argument("--layers", default="all", help="'all' or a range like 0-23 (default for groups without @)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    def layer_set(spec):
        if spec == "all":
            return None
        a, b = map(int, spec.split("-"))
        return set(range(a, b + 1))

    groups = []  # (projections, layer set or None = all layers)
    for g in args.keep.split(","):
        name, _, lay = g.partition("@")
        if name not in KEEP:
            ap.error(f"--keep group {name!r} not in {sorted(KEEP)}")
        groups.append((KEEP[name], layer_set(lay or args.layers)))
    pat = re.compile(r"model\.layers\.(\d+)\.self_attn\.(\w+_proj)\.(\w+)$")

    def chosen(key):
        m = pat.match(key)
        if m and any(m.group(2) in projs and (lays is None or int(m.group(1)) in lays) for projs, lays in groups):
            return m
        return None

    qdir = Path(snapshot_download(args.quant, allow_patterns=["*.json", "*.safetensors"]))
    bdir = Path(snapshot_download(args.base, allow_patterns=["*.json", "*.safetensors"]))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    modules = set()
    qidx = json.loads((qdir / "model.safetensors.index.json").read_text())
    new_map = {}
    for shard in sorted(set(qidx["weight_map"].values())):
        tensors, dropped = {}, 0
        with safe_open(qdir / shard, "pt") as f:
            meta = f.metadata()
            for k in f.keys():
                m = chosen(k)
                if m and m.group(3) in FP4_SUFFIX:
                    modules.add(k.rsplit(".", 1)[0])
                    dropped += 1
                    continue
                tensors[k] = f.get_tensor(k)
                new_map[k] = shard
        save_file(tensors, out / shard, metadata=meta)
        print(f"{shard}: kept {len(tensors)}, dropped {dropped}", flush=True)

    bidx = json.loads((bdir / "model.safetensors.index.json").read_text())["weight_map"]
    extra, need = {}, {m + ".weight" for m in modules}
    for shard in sorted({bidx[k] for k in need}):
        with safe_open(bdir / shard, "pt") as f:
            for k in f.keys():
                if k in need:
                    extra[k] = f.get_tensor(k)
    assert set(extra) == need, f"missing BF16 weights: {sorted(need - set(extra))[:5]}"
    name = "model-bf16-" + re.sub(r"[^A-Za-z0-9_-]", "_", args.keep) + ".safetensors"
    save_file(extra, out / name, metadata={"format": "pt"})
    for k in extra:
        new_map[k] = name
    qidx["weight_map"] = new_map
    (out / "model.safetensors.index.json").write_text(json.dumps(qidx, indent=2))

    excl = sorted(modules)
    hq = json.loads((qdir / "hf_quant_config.json").read_text())
    hq["quantization"]["exclude_modules"] = sorted(set(hq["quantization"]["exclude_modules"]) | set(excl))
    (out / "hf_quant_config.json").write_text(json.dumps(hq, indent=4))
    cfg = json.loads((qdir / "config.json").read_text())
    qc = cfg.get("quantization_config", {})
    if "ignore" in qc:
        qc["ignore"] = sorted(set(qc["ignore"]) | set(excl))
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    for p in qdir.iterdir():
        if p.suffix != ".safetensors" and p.name not in ("model.safetensors.index.json", "hf_quant_config.json",
                                                          "config.json") and p.is_file():
            shutil.copy(p, out / p.name)
    print(f"wrote {out}: {len(excl)} modules back to BF16 ({args.keep}, layers {args.layers})")


if __name__ == "__main__":
    main()
