# nvfp4-tools

Small tools for studying NVFP4 (4-bit floating point) inference accuracy on NVIDIA Blackwell GPUs.

Fully W4A4 NVFP4 quantization of Qwen3-30B-A3B loses about 4.7 points on AIME. We found that the loss comes mostly from the attention `q_proj`, `k_proj` and `v_proj` layers: keeping only those three in BF16 brings AIME back to within 0.6 points of BF16, for about 0.6 GB of extra weights. This repository has the pieces needed to reproduce that:

- a bit-exact NVFP4 fake-quantizer in plain PyTorch, to study quantization error without Blackwell hardware;
- a tool that turns an NVFP4 checkpoint into one where chosen attention layers stay in BF16;
- an evaluation harness for long reasoning benchmarks (MATH-500, GPQA-Diamond, AIME 2024/2025) on an SGLang server.

## Contents

| Path | What it does |
| --- | --- |
| `common/fp4.py` | NVFP4, MXFP4 and FP8 fake-quantization. Returns the dequantized tensor in the input dtype, so it runs on CPU or any GPU. Bit-exact against NVIDIA ModelOpt (NVFP4) and Four Over Six. |
| `tools/make_partial_ckpt.py` | Builds an NVFP4 checkpoint in which chosen attention projections are restored to BF16 and listed in `exclude_modules`, so SGLang runs them unquantized and everything else with real FP4 kernels. |
| `hard/` | Evaluation harness: `build_sets.py` (download datasets), `client.py` (query an OpenAI-compatible server), `run_eval.sh` (start SGLang and run the client), `grade.py` (score and compare runs). |
| `tests/` | 17 tests, including bit-exact comparisons against reference outputs stored in `tests/*.pt`. |
| `tools/make_*_ref.py` | Regenerate the reference outputs from ModelOpt and Four Over Six. |

## Requirements

- Fake-quantization and tests: Python 3.10+, PyTorch 2.1+ (needs `torch.float8_e4m3fn`). CPU is enough.
- Building a checkpoint: `safetensors`, `huggingface_hub`, and about 100 GB of disk (both source models plus the output).
- Serving and evaluation: a Blackwell GPU (tested on one B200, sm_100) and SGLang v0.5.23 (CUDA 13.0 image).

## Install and test

```bash
cd nvfp4-tools
pip install torch pytest safetensors huggingface_hub
python -m pytest -q tests          # 17 passed, CPU only
```

## Fake-quantization

```python
import torch
from common.fp4 import fake_quant, nvfp4_fake, nvfp4_scales

w = torch.randn(4096, 4096, dtype=torch.bfloat16)
w_hat = nvfp4_fake(w)                    # NVFP4 along the last dim, same shape and dtype as w
w_hat = fake_quant(w, "nvfp4_4o6")       # Four Over Six; other formats: "nvfp4", "mxfp4", "fp8", "none"
blocks, block_scale, tensor_scale, pad = nvfp4_scales(w)   # the scales NVFP4 would store
```

NVFP4 here means E2M1 values in blocks of 16 along the last (reduction) dimension, one E4M3 scale per block and one FP32 scale per tensor, as in ModelOpt's `NVFP4QTensor`. `nvfp4_fake(..., stochastic=True)` uses stochastic rounding instead of round-to-nearest-even.

## Build the q/k/v BF16 checkpoint

```bash
python tools/make_partial_ckpt.py --keep qkv --out ./nvfp4_qkvbf16
# defaults: --quant nvidia/Qwen3-30B-A3B-NVFP4 --base Qwen/Qwen3-30B-A3B
```

The tool downloads both models from Hugging Face, drops the FP4 tensors of the chosen modules, adds their BF16 weights from the base model in an extra shard, and updates `hf_quant_config.json` and `config.json`. Other recipes:

```bash
python tools/make_partial_ckpt.py --keep attn --out ./nvfp4_attnbf16               # q, k, v and o_proj
python tools/make_partial_ckpt.py --keep o --layers 0-23 --out ./nvfp4_o_l0-23     # o_proj of layers 0-23
python tools/make_partial_ckpt.py --keep qkv,o@12-23 --out ./nvfp4_mix             # q/k/v everywhere + o_proj of 12-23
```

SGLang fuses q, k and v into one `qkv_proj`, so they can only be kept in BF16 together.

## Serve

```bash
python -m sglang.launch_server --model-path ./nvfp4_qkvbf16 --quantization modelopt_fp4 \
    --attention-backend trtllm_mha --kv-cache-dtype bf16 --reasoning-parser qwen3
```

The NVIDIA checkpoint declares an FP8 KV cache, so always pass `--kv-cache-dtype` explicitly.

## Evaluate

```bash
pip install datasets pandas math-verify
python hard/build_sets.py          # writes hard/data/{math500,gpqa,aime}.jsonl
mkdir -p out
HARD_TASKS=aime:8:28672 bash hard/run_eval.sh out qkvbf16 ./nvfp4_qkvbf16 \
    --quantization modelopt_fp4 --attention-backend trtllm_mha --kv-cache-dtype bf16
python hard/grade.py out/bf16.jsonl out/qkvbf16.jsonl    # first file is the reference
```

`HARD_TASKS` is a comma list of `name:samples:max_tokens` (default `math500:1:16384,gpqa:1:16384,aime:4:28672`). Sampling follows Qwen3's thinking mode: temperature 0.6, top_p 0.95, top_k 20. One AIME run (60 problems x 8 samples) has a 95% confidence interval of about +-3-4 points, so combine several runs before comparing.

## Results

Qwen3-30B-A3B, SGLang v0.5.23 with its real FP4 kernels, one B200, BF16 KV cache.

| Configuration | AIME (runs) | GPQA-Diamond | MATH-500 |
| --- | ---: | ---: | ---: |
| BF16 | 74.9 (4) | 62.4 | 96.0 |
| NVIDIA NVFP4, all Linear layers W4A4 | 70.2 (3) | 59.6 | 94.9 |
| NVFP4 with q/k/v_proj in BF16 | 74.4 (5) | 60.9 | 95.5 |

- AIME loss against BF16: -4.7 (all W4A4) to -0.6 (q/k/v in BF16).
- Cost: about +0.6 GB of weights; decode speed within 1-2% of the NVIDIA checkpoint.

Limitations: one model family, 60 AIME problems, thinking mode only, and only the three benchmarks above. On Qwen3-235B-A22B the same recipe recovered +1.7 +-2.1 AIME points, which is not statistically significant.

## License

The code is released under the MIT License (see `LICENSE`).

- `common/fp4.py` reimplements the Four Over Six scale search (Cook et al., [mit-han-lab/fouroversix](https://github.com/mit-han-lab/fouroversix), MIT License); no source code is copied. `tests/fouroversix_ref.pt` holds outputs of that project's reference implementation.
- `tests/modelopt_nvfp4_ref.pt` holds outputs of NVIDIA ModelOpt (Apache License 2.0).
- Checkpoints built with `tools/make_partial_ckpt.py` are derived from [Qwen/Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B) and [nvidia/Qwen3-30B-A3B-NVFP4](https://huggingface.co/nvidia/Qwen3-30B-A3B-NVFP4), both under the Apache License 2.0, and keep that license.
- Evaluation datasets are downloaded from their own sources under their own terms and are not included here.

## Acknowledgement

This work was supported by the Advanced GPU Utilization Support Program (Project No. 02-26-01-0337) using NVIDIA B200 GPUs.

Parts of the code in this repository were implemented with the help of Claude (Anthropic).
