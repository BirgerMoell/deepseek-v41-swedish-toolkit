#!/usr/bin/env python3
"""
Zero-dependency Swedish vs. English DSpark speculative decoding benchmark
for any vLLM OpenAI-compatible DeepSeek-V4.1-Flash endpoint.

Measures wall-clock completion tok/s AND reads live vLLM Prometheus counters
(`vllm:spec_decode_num_draft_tokens_total`, `vllm:spec_decode_num_accepted_tokens_total`,
`vllm:spec_decode_num_drafts_total`) from `/metrics`.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import time
import urllib.request

SV_PROMPTS = [
    "Förklara hur offentlighetsprincipen i Sverige fungerar enligt Tryckfrihetsförordningen.",
    "Sammanfatta skillnaden mellan förvaltningsbesvär och laglighetsprövning i svensk kommunalrätt.",
    "Vilka uppgifter har Skatteverket, Försäkringskassan och Arbetsförmedlingen i Sverige?",
    "Beskriv den svenska modellens historia på arbetsmarknaden från Saltsjöbadsavtalet 1938.",
    "Förklara vad allemansrätten innebär och vilka skyldigheter den medför i svensk natur.",
    "Hur fungerar kommunalskatt och utjämningssystemet mellan Sveriges 290 kommuner?",
    "Skriv ett sakligt myndighetssvar på klarspråk till en medborgare som ansöker om bygglov.",
    "Vilken roll spelar Sveriges riksbank och hur fattas beslut om styrräntan?",
]

EN_PROMPTS = [
    "Explain how the principle of public access to official documents works in constitutional democracies.",
    "Summarize the difference between administrative appeals and judicial review in municipal law.",
    "What are the primary responsibilities of a national tax agency, social insurance agency, and labor agency?",
    "Describe the history of collective bargaining agreements and labor market models in Northern Europe.",
    "Explain the concept of freedom to roam and the environmental responsibilities it entails.",
    "How do municipal income taxes and fiscal equalization systems work across local governments?",
    "Write a clear, plain-language municipal agency response to a citizen applying for a building permit.",
    "What role does a central bank play and how are policy interest rate decisions made?",
]


def read_spec_metrics(base_url: str) -> dict[str, float]:
    url = f"{base_url.rstrip('/')}/metrics"
    try:
        txt = urllib.request.urlopen(url, timeout=15).read().decode("utf-8", errors="ignore")
    except Exception:
        return {}
    out: dict[str, float] = {}
    for key in (
        "vllm:spec_decode_num_draft_tokens_total",
        "vllm:spec_decode_num_accepted_tokens_total",
        "vllm:spec_decode_num_drafts_total",
    ):
        matches = re.findall(rf"^{re.escape(key)}(?:\{{[^}}]*\}})?\s+([0-9.eE+-]+)", txt, re.M)
        out[key] = sum(float(x) for x in matches) if matches else 0.0
    return out


def bench_language(base_url: str, api_key: str, model: str, label: str, prompts: list[str], max_tokens: int) -> dict:
    m0 = read_spec_metrics(base_url)
    t0 = time.perf_counter()
    tot_comp = 0
    for prompt in prompts:
        payload = json.dumps({
            "model": model,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url.rstrip('/')}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        tot_comp += int(data.get("usage", {}).get("completion_tokens", 0))
    dt = time.perf_counter() - t0
    m1 = read_spec_metrics(base_url)

    drafted = m1.get("vllm:spec_decode_num_draft_tokens_total", 0.0) - m0.get("vllm:spec_decode_num_draft_tokens_total", 0.0)
    accepted = m1.get("vllm:spec_decode_num_accepted_tokens_total", 0.0) - m0.get("vllm:spec_decode_num_accepted_tokens_total", 0.0)
    drafts = m1.get("vllm:spec_decode_num_drafts_total", 0.0) - m0.get("vllm:spec_decode_num_drafts_total", 0.0)

    res = {
        "lang": label,
        "n_prompts": len(prompts),
        "completion_tokens": tot_comp,
        "elapsed_s": round(dt, 2),
        "tok_per_s": round(tot_comp / max(dt, 1e-6), 1),
        "drafted": int(drafted),
        "accepted": int(accepted),
        "draft_steps": int(drafts),
        "acceptance_rate": round(accepted / drafted, 4) if drafted > 0 else None,
        "mean_accepted_per_step": round(accepted / drafts, 3) if drafts > 0 else None,
    }
    print(f"[{label.upper()}] {res['tok_per_s']} tok/s | acceptance={res['acceptance_rate']} | mean_acc/step={res['mean_accepted_per_step']}")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark Swedish vs. English DSpark speculative decoding on vLLM.")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000", help="vLLM server root URL (without /v1)")
    ap.add_argument("--model", default="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "dummy"))
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    out = {
        "model": args.model,
        "sv": bench_language(args.base_url, args.api_key, args.model, "sv", SV_PROMPTS, args.max_tokens),
        "en": bench_language(args.base_url, args.api_key, args.model, "en", EN_PROMPTS, args.max_tokens),
    }
    if args.out:
        p = pathlib.Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Saved -> {p}")


if __name__ == "__main__":
    main()
