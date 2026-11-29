"""Anthropic Message Batches (half price, results within 24 h) with an on-disk cache, for every benchmark LLM call
that needn't be interactive: question generation, the query writer, the readers, answers and the judge.

- Requests are cached by a hash of their exact params, so re-running a stage only pays for what's new, and a run
  can be replayed offline.
- A submitted batch is remembered in cache/pending.json: if the process stops while waiting, the next run collects
  that batch instead of submitting again.
- Before submitting, the worst-case cost (input tokens from count_tokens-calibrated char ratios, plus max_tokens
  capped by `expect_out`) is checked against the budget (common.check_budget); the actual cost, from each result's
  usage at the batch price, goes to the spend ledger.

  results = run(label, [(custom_id, params), ...], wait_s=3600)   # {custom_id: {"message": ..., "error": ...}}
"""
from __future__ import annotations

import json
import time

import anthropic

from common import CACHE, check_budget, record_spend, sha
from pricing import BATCH_DISCOUNT, cost_usd

CACHE_FILE = CACHE / "anthropic.jsonl"
PENDING = CACHE / "pending.json"
CHARS_PER_TOKEN = 2.4  # measured with count_tokens on 60 articles (Sunbeam 2.5, YouTube 2.0, website 1.95)

_cache: dict[str, dict] | None = None


def cache() -> dict[str, dict]:
    global _cache
    if _cache is None:
        _cache = {}
        if CACHE_FILE.exists():
            for line in CACHE_FILE.open():
                if line.strip():
                    row = json.loads(line)
                    _cache[row["key"]] = row
    return _cache


def _store(key: str, row: dict) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    cache()[key] = row
    with CACHE_FILE.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def key_of(params: dict) -> str:
    return sha(params)


def usage_cost(model: str, usage: dict) -> float:
    inp = (usage.get("input_tokens") or 0) + (usage.get("cache_read_input_tokens") or 0) + (
        usage.get("cache_creation_input_tokens") or 0)
    return (cost_usd(model, inp, usage.get("output_tokens") or 0, usage.get("cache_read_input_tokens") or 0,
                     usage.get("cache_creation_input_tokens") or 0) or 0.0) * BATCH_DISCOUNT


def estimate(params: dict, expect_out: int) -> float:
    chars = len(json.dumps(params.get("messages"), ensure_ascii=False)) + len(str(params.get("system") or ""))
    out = min(params.get("max_tokens") or expect_out, expect_out)
    return usage_cost(params["model"], {"input_tokens": int(chars / CHARS_PER_TOKEN) + 50, "output_tokens": out})


def text_of(message: dict) -> str:
    return "".join(b.get("text", "") for b in message.get("content") or [] if b.get("type") == "text")


def json_of(message: dict):
    t = text_of(message).strip()
    return json.loads(t) if t else None


def _pending() -> dict:
    return json.loads(PENDING.read_text()) if PENDING.exists() else {}


def _save_pending(p: dict) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    PENDING.write_text(json.dumps(p, indent=1))


def run(label: str, requests: list[tuple[str, dict]], *, expect_out: int = 2000, wait_s: float = 3600,
        poll_s: float = 60, client: anthropic.Anthropic | None = None) -> dict[str, dict]:
    """Results for every request ({custom_id: cached row}); requests still running when wait_s passes are
    missing (run again later to collect them)."""
    client = client or anthropic.Anthropic()
    keys = {cid: key_of(p) for cid, p in requests}
    out = {cid: cache()[k] for cid, k in keys.items() if k in cache()}
    todo = [(cid, p) for cid, p in requests if cid not in out]
    pending = _pending()
    in_flight = {k for b in pending.values() for k in b["keys"].values()}
    new = [(cid, p) for cid, p in todo if keys[cid] not in in_flight]
    # one request per distinct params
    seen, unique = set(), []
    for cid, p in new:
        if keys[cid] not in seen:
            seen.add(keys[cid])
            unique.append((keys[cid], p))
    if unique:
        est = sum(estimate(p, expect_out) for _, p in unique)
        check_budget(est, f"{label}: batch of {len(unique)} requests")
        for i in range(0, len(unique), 5000):
            part = unique[i:i + 5000]
            batch = client.messages.batches.create(
                requests=[{"custom_id": k[:64], "params": p} for k, p in part])
            pending[batch.id] = {"label": label, "submitted": time.time(),
                                 "keys": {k[:64]: k for k, _ in part},
                                 "models": {k[:64]: p["model"] for k, p in part}}
            _save_pending(pending)
            print(f"[batch] {label}: submitted {batch.id} ({len(part)} requests, est ${est:.3f})", flush=True)
    t0 = time.time()
    while True:
        pending = _pending()
        mine = {bid: b for bid, b in pending.items() if set(b["keys"].values()) & set(keys.values())}
        if not mine:
            break
        for bid, b in list(mine.items()):
            batch = client.messages.batches.retrieve(bid)
            if batch.processing_status != "ended":
                continue
            usd = 0.0
            for res in client.messages.batches.results(bid):
                k = b["keys"].get(res.custom_id)
                if k is None:
                    continue
                r = res.result
                row = {"key": k, "batch": bid, "label": b["label"], "type": r.type}
                if r.type == "succeeded":
                    msg = r.message.model_dump(mode="json")
                    row["message"] = msg
                    row["cost_usd"] = usage_cost(b["models"][res.custom_id], msg.get("usage") or {})
                    usd += row["cost_usd"]
                else:
                    row["error"] = json.dumps(getattr(r, "error", None).model_dump(mode="json")
                                              if getattr(r, "error", None) is not None else r.type)[:500]
                if r.type == "succeeded":
                    _store(k, row)
                else:
                    cache()[k] = row  # not persisted: an errored request is retried next run
            record_spend(b["label"], usd, id=bid, n=len(b["keys"]), batch=True)
            print(f"[batch] {b['label']}: {bid} ended, ${usd:.4f}", flush=True)
            pending.pop(bid)
            _save_pending(pending)
        if not any(bid in _pending() for bid in mine):
            break
        if time.time() - t0 > wait_s:
            print(f"[batch] {label}: still running after {wait_s:.0f}s; run again to collect", flush=True)
            break
        time.sleep(poll_s)
    return {cid: cache()[k] for cid, k in keys.items() if k in cache()}
