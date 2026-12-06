"""
eval.py — benchmark ANY OpenAI-compatible endpoint (your vLLM/Modal model, OpenAI, OpenRouter, Ollama...)
on the held-out test set. Run it for your fine-tuned model AND a frontier model -> portfolio table.

Examples:
  # your fine-tuned model on Modal/vLLM (guided JSON on)
  python eval.py --base-url https://<you>--ledger-ai-serve.modal.run/v1 --model ledger --api-key $LEDGER_KEY \
      --json-schema --price-in 0 --price-out 0 --tag finetuned-3b

  # frontier baseline
  python eval.py --base-url https://api.openai.com/v1 --model gpt-4.1 --api-key $OPENAI_API_KEY \
      --price-in 2.0 --price-out 8.0 --tag frontier

  # pipeline self-test without any model (uses gold labels)
  python eval.py --dry-run

  python eval.py --report   # print comparison table of all results/*.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ledger_core import CLASSIFICATION_SCHEMA, build_messages, score_example, summarize

RESULTS = Path("results")


def call(base_url, model, api_key, messages, json_schema, timeout=120):
    import requests

    body = {"model": model, "messages": messages, "temperature": 0, "max_tokens": 120}
    if json_schema:
        body["response_format"] = {"type": "json_schema",
                                   "json_schema": {"name": "classification", "schema": CLASSIFICATION_SCHEMA, "strict": True}}
    t0 = time.perf_counter()
    for attempt in range(3):
        try:
            r = requests.post(f"{base_url.rstrip('/')}/chat/completions", json=body, timeout=timeout,
                              headers={"Authorization": f"Bearer {api_key}"})
            r.raise_for_status()
            j = r.json()
            u = j.get("usage", {})
            return j["choices"][0]["message"]["content"], time.perf_counter() - t0, u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
        except Exception as e:  # noqa: BLE001
            if attempt == 2:
                print(f"request failed: {e}")
                return None, time.perf_counter() - t0, 0, 0
            time.sleep(2 * (attempt + 1))


def report():
    rows = [json.loads(p.read_text()) for p in sorted(RESULTS.glob("*.json"))]
    if not rows:
        print("no results yet")
        return
    keys = ["n", "json_valid_%", "balanced_%", "account_acc_%", "vat_acc_%", "exact_match_%",
            "auto_post_precision_%", "unseen_vendor_exact_%", "p50_latency_s", "cost_per_1k_txn_usd"]
    print("| model | " + " | ".join(keys) + " |")
    print("|---" * (len(keys) + 1) + "|")
    for r in rows:
        print(f"| {r['tag']} | " + " | ".join(str(r['summary'].get(k, '')) for k in keys) + " |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url")
    ap.add_argument("--model")
    ap.add_argument("--api-key", default="none")
    ap.add_argument("--test", default="data/test.jsonl")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--json-schema", action="store_true", help="send response_format json_schema (guided decoding)")
    ap.add_argument("--price-in", type=float, default=0.0, help="USD per 1M input tokens")
    ap.add_argument("--price-out", type=float, default=0.0, help="USD per 1M output tokens")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()

    if a.report:
        return report()

    data = [json.loads(l) for l in open(a.test)]
    if a.limit:
        data = data[: a.limit]

    def run(ex):
        if a.dry_run:
            return json.dumps(ex["label"]), 0.0, 0, 0
        return call(a.base_url, a.model, a.api_key, build_messages(ex["txn"]), a.json_schema)

    with ThreadPoolExecutor(a.concurrency) as pool:
        outs = list(pool.map(run, data))

    rows, preds, lat, tin, tout = [], [], [], 0, 0
    for ex, (text, secs, pi, po) in zip(data, outs):
        s = score_example(text, ex["txn"], ex["label"])
        s["holdout"] = ex["holdout"]
        rows.append(s)
        lat.append(secs)
        tin += pi
        tout += po
        preds.append({"id": ex["id"], "txn": ex["txn"], "label": ex["label"], "pred": text, **s})

    summ = summarize(rows)
    unseen = [r for r in rows if r["holdout"]]
    summ["unseen_vendor_exact_%"] = summarize(unseen)["exact_match_%"] if unseen else None
    summ["p50_latency_s"] = round(statistics.median(lat), 3) if lat else 0
    summ["p95_latency_s"] = round(sorted(lat)[int(0.95 * (len(lat) - 1))], 3) if lat else 0
    cost = (tin * a.price_in + tout * a.price_out) / 1e6
    summ["cost_per_1k_txn_usd"] = round(1000 * cost / len(data), 4)

    RESULTS.mkdir(exist_ok=True)
    tag = "dry-run" if a.dry_run else a.tag
    (RESULTS / f"{tag}.json").write_text(json.dumps({"tag": tag, "model": a.model, "summary": summ}, indent=2))
    with open(RESULTS / f"{tag}.predictions.jsonl", "w") as f:
        for p in preds:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(json.dumps(summ, indent=2))
    errs = [p for p in preds if not p["exact"]][:10]
    if errs:
        print("\nsample misses:")
        for p in errs:
            print(f"  {p['txn']['description']!r} gold={p['label']['account']}/{p['label']['vat']} pred={p['pred']!r} err={p['error']}")


if __name__ == "__main__":
    main()
