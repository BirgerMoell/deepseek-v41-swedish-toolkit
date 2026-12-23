#!/usr/bin/env python3
"""
0-GPU CPU Demo: Inspect how DeepSeek-V4.1-Flash-1214's Engram conditional-memory
hash tables (`layers.{1,14}.engram`) separate Swedish public-sector/legal N-grams
from English/code N-grams with minimal bucket collision.

Downloads ONLY `config.json`, the tokenizer, and `inference/engram.py` (~6 MB total;
zero model weights downloaded).
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
from types import SimpleNamespace

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1214"

SV_SAMPLES = [
    "Enligt Förvaltningslagen (SFS 2017:900) och Offentlighets- och sekretesslagen (SFS 2009:400) ska Skatteverket och Försäkringskassan handlägga ärenden skyndsamt och på klarspråk.",
    "Inspektionen för vård och omsorg (IVO) utövar tillsyn över hälso- och sjukvården samt socialtjänsten i Sveriges 21 regioner och 290 kommuner.",
    "Boverket i Karlskrona utfärdar byggreglerna (BBR) enligt Plan- och bygglagen (SFS 2010:900), medan Trafikverket i Borlänge ansvarar för statliga vägar och järnvägar.",
]

EN_SAMPLES = [
    "Under modern distributed systems architecture, speculative decoding drafts k candidate tokens per forward pass and verifies them in parallel without altering the output distribution.",
    "Python dataclasses and PyTorch tensor operations allow deterministic CPU hashing of N-gram token windows into prime-sized lookup tables.",
    "HTTP/2 multiplexing and asynchronous I/O reduce tail latency across high-concurrency inference servers running on multi-GPU clusters.",
]


def main() -> None:
    cfg = json.loads(pathlib.Path(hf_hub_download(REPO, "config.json")).read_text())
    tc = cfg["text_config"]
    engram_py = pathlib.Path(hf_hub_download(REPO, "inference/engram.py"))

    spec = importlib.util.spec_from_file_location("ds_engram", str(engram_py))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ds_engram"] = mod
    spec.loader.exec_module(mod)

    tok = AutoTokenizer.from_pretrained(REPO, trust_remote_code=True)
    ns = SimpleNamespace(
        engram_layer_ids=tc["engram_layer_ids"],
        engram_num_embeddings=tc["engram_num_embeddings"],
        engram_max_ngram_size=tc["engram_max_ngram_size"],
        engram_vocab_size=tc["engram_vocab_size"],
        engram_n_heads=tc["engram_n_heads"],
        engram_head_dim=tc["engram_head_dim"],
        engram_pad_id=tc["engram_pad_token_id"],
        engram_compressed_vocab_size=tc["engram_compressed_vocab_size"],
        max_batch_size=1,
        max_seq_len=1024,
    )
    layout = mod.EngramLayout.from_args(ns)
    hstate = mod.NgramHashState(ns, layout, tok)

    def collect_l14(texts: list[str]) -> set[int]:
        out: set[int] = set()
        for t in texts:
            ids = tok.encode(t, add_special_tokens=False)
            h = hstate(torch.tensor([ids], dtype=torch.long), start_pos=0)[0, :, 1, :].numpy()
            out.update(np.unique(h).tolist())
        return out

    sv_b = collect_l14(SV_SAMPLES)
    en_b = collect_l14(EN_SAMPLES)
    col = sv_b & en_b
    print(f"DeepSeek-V4.1-Flash Layer-14 Engram table size: {layout.num_embeddings[1]:,} rows × {layout.head_dim} dim")
    print(f"Swedish sample unique Layer-14 buckets:         {len(sv_b):,}")
    print(f"English sample unique Layer-14 buckets:         {len(en_b):,}")
    print(f"Collisions between Swedish & English samples:   {len(col):,} ({100*len(col)/max(1,len(sv_b)):.2f}%)")
    print(f"Collision-free Swedish-only buckets:            {len(sv_b - en_b):,} ({100*len(sv_b-en_b)/max(1,len(sv_b)):.2f}%)")


if __name__ == "__main__":
    main()
