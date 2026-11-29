"""Shared paths, database access, spend ledger and budget guard for the QA benchmark (eval/bench/).

The benchmark's data (sampled article ids, generated questions and reference answers, cached model outputs and run
results) contains corpus text, so it never goes into git. It lives in CGPT_BENCH_DIR (default
~/projects/dad-apps-data/cgpt-benchmark); the repo keeps only code and eval/bench/manifest.json (hashes and
metadata). See eval/README.md ("QA benchmark").
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import sys
import urllib.parse
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVAL = HERE.parent
REPO = EVAL.parent
sys.path[:0] = [str(EVAL), str(REPO)]

# Production's efforts (Render env, since 27 Oct 2026). The cached model calls are keyed by their exact params, so a
# run with other efforts silently misses the cache (and pays again): set these explicitly to change them.
os.environ.setdefault("CGPT_MAIN_EFFORT", "high")
os.environ.setdefault("CGPT_READER_EFFORT", "medium")

DATA = Path(os.environ.get("CGPT_BENCH_DIR") or Path.home() / "projects" / "dad-apps-data" / "cgpt-benchmark")
CACHE = DATA / "cache"
LEDGER = EVAL / "results" / "spend_ledger.local.jsonl"
BUDGET_USD = float(os.environ.get("CGPT_BENCH_BUDGET_USD") or 4.8)  # all spend in the ledger, every label


def local_db() -> str:
    """The local copy of the knowledge base (VECTOR_DATABASE_URL); never production."""
    dsn = os.environ.get("VECTOR_DATABASE_URL", "")
    host = urllib.parse.urlsplit(dsn).hostname
    if host not in ("localhost", "127.0.0.1", "::1"):
        sys.exit("VECTOR_DATABASE_URL must be set to a local copy of the knowledge base")
    os.environ.pop("DATABASE_URL", None)
    return dsn


def sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def spent() -> float:
    if not LEDGER.exists():
        return 0.0
    return sum(json.loads(line).get("usd") or 0 for line in LEDGER.open() if line.strip())


def record_spend(label: str, usd: float, **extra) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a") as f:
        f.write(json.dumps({"ts": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "label": label,
                            "id": extra.pop("id", "batch"), "usd": round(usd, 6), **extra}) + "\n")


def check_budget(estimate_usd: float, what: str) -> None:
    """Refuse to start anything that could take total spend over the cap."""
    total = spent()
    if total + estimate_usd > BUDGET_USD:
        sys.exit(f"BUDGET: {what} could cost up to ${estimate_usd:.3f}; spent ${total:.3f} of ${BUDGET_USD:.2f}. "
                 f"Not started.")
    print(f"[budget] {what}: up to ${estimate_usd:.3f} (spent so far ${total:.3f} of ${BUDGET_USD:.2f})", flush=True)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).open() if line.strip()] if Path(path).exists() else []


def write_jsonl(path: Path, rows) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
