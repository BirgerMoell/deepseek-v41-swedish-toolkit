# DeepSeek-V4.1-Flash Swedish Serving & Engram Toolkit

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

### What This Does & Why It's Useful

Serving a 763B frontier model like [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (MIT) in Swedish is compute-intensive. This repository gives Swedish and European AI operators (such as Berget AI, NAISS, and enterprise/research hosts) two immediate, production-ready wins:

1. **Lossless Swedish Inference Speedup (`2.12×` tokens/step · `336 tok/s` on `8× H200`):**
   - DeepSeek-V4.1-Flash ships 3 built-in **DSpark** speculative draft stages inside the checkpoint (`mtp.0..2`), which generate **`2.12` tokens per forward pass in Swedish** (`1.12` extra accepted draft tokens per step) with **100% mathematically identical outputs** (zero quality loss).
   - **Why this repo helps:** Most teams hit a vLLM validation error because standard `"method": "deepseek_mtp"` does **not** work on V4.1 — you must pass `"method": "dspark"` + `--reasoning-parser deepseek_r1`. We provide a copy-paste `vllm serve` script and a zero-dependency benchmark to verify Swedish vs. English acceptance rates and throughput live on your own hardware.
2. **Surgical Swedish Knowledge Injection via Engram (0-GPU Preview):**
   - Instead of expensive full fine-tuning or hosting a `765 GB` model fork, DeepSeek-V4.1 isolates its `196B`-parameter **Engram** conditional-memory tables in just 2 shards (`00047` & `00048`). We include a 0-GPU demo showing how `86–97%` of Swedish public-sector/legal $N$-gram buckets are completely disjoint from English/code — enabling tiny, drop-in Swedish knowledge patches with `46/48` backbone shards untouched.

---

## 1. Fast Lossless Swedish Serving with Native `dspark` (vLLM)

One non-obvious vLLM gotcha on `DeepSeek-V4.1-Flash-1214`: passing `"method": "deepseek_mtp"` fails validation because V4.1 ships **DSpark** stages under `mtp.*`. Use `"method": "dspark"` instead:

```bash
vllm serve deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --tensor-parallel-size 8 \
  --disable-custom-all-reduce \
  --trust-remote-code \
  --reasoning-parser deepseek_r1 \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.90 \
  --speculative-config '{"method":"dspark","num_speculative_tokens":3}'
```

*(See [`scripts/serve_vllm_dspark.sh`](scripts/serve_vllm_dspark.sh) for a ready-to-run launcher.)*

### Verified `8× H200` (`TP=8`) DSpark Baseline (`k = 3`, Stock Checkpoint)

Measured with [`scripts/bench_dspark_sv_vs_en.py`](scripts/bench_dspark_sv_vs_en.py) across 8 Swedish vs. 8 English public-sector & policy prompts (`256` completion tokens each, `temperature=0`, raw receipt in [`results/dspark_sv_vs_en_baseline.json`](results/dspark_sv_vs_en_baseline.json)):

| Language | Throughput | Draft Acceptance Rate | Mean Accepted / Step | Effective Tokens / Forward Pass |
| :--- | :---: | :---: | :---: | :---: |
| **Swedish (`sv`)** | **`336.1 tok/s`** | **`37.42%`** (`1,081 / 2,889`) | `1.123` | `2.123×` |
| **English (`en`)** | **`343.0 tok/s`** | **`39.43%`** (`1,113 / 2,823`) | `1.183` | `2.183×` |

**Key takeaway:** Stock `dspark` is **100% lossless** and Swedish is already within **`2.0 pp`** of English draft acceptance out of the box.

---

## 2. Run the Benchmark Demo Against Any vLLM Endpoint

Zero external dependencies beyond Python 3.11+:

```bash
python3 scripts/bench_dspark_sv_vs_en.py \
  --base-url http://127.0.0.1:8000 \
  --model deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --out results/my_dspark_run.json
```

The script sends matched Swedish and English prompts to `/v1/chat/completions`, reads live Prometheus counters (`vllm:spec_decode_num_draft_tokens_total`, `vllm:spec_decode_num_accepted_tokens_total`, `vllm:spec_decode_num_drafts_total`) from `/metrics`, and prints side-by-side throughput and acceptance rates.

---

## 3. Preview: Zero-Backprop Swedish Engram Knowledge Packs (`layers.{1,14}.engram`)

`DeepSeek-V4.1-Flash-1214` isolates its entire **196B-parameter Engram conditional-memory module** inside just **2 layers** (**Layer 1** in shard `00047`, **Layer 14** in shard `00048` of `00048`), keeping all 46 transformer/MoE backbone shards separate.

Because Engram's $N$-gram hashing (`2–4`-grams × `8` heads across `384M` rows) is **100% deterministic on CPU**, you can pre-hash Swedish public-sector, legal, and cultural corpora against an English/code protection set to isolate **collision-free Swedish-only Engram rows**:

- On `411K` Swedish tokens (`AstridCulture-SFT` + `swelaw`) vs. `704K` English/code tokens: **`97.05%` of Swedish buckets (`4.70M` rows) have zero collision with English/code** (`2.24 GB` BF16 sparse delta for Layer 14).
- On `52.7M` Swedish tokens (all Swedish Myndigheter + Kommuner + Hospitals/1177 + `swelaw` + `swedish-dynaword` + cultural corpora) vs. `5.3M` English/code tokens: **`85.86%` of Swedish buckets (`130.1M` rows) remain collision-free**.

Try the **0-GPU CPU Engram bucket demo** locally (downloads only the tokenizer and `inference/engram.py`, zero model weights):

```bash
uv run --with torch --with transformers --with sympy --with huggingface_hub \
  python scripts/demo_engram_swedish_buckets.py
```

---

## Roadmap
- **Lossless Swedish `dspark` (`mtp.0..2`) draft patch:** Fine-tune only the 3 DSpark draft stages on high-quality Swedish public-sector/legal prose to lift Swedish acceptance above stock `37.4%` with zero change to output distribution.
- **Layer-14 Swedish Engram Knowledge Pack:** Release a compact sparse safetensors patch (`~1–3 GB` instead of a `765 GB` fork) for Swedish statutory law, public agencies, and cultural knowledge while keeping `46/48` backbone shards bit-for-bit frozen.

## License
MIT — see [LICENSE](LICENSE).
