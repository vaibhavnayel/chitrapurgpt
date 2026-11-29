"""Relevance gate: a cheap yes/no check on every retrieved article before a Haiku reader reads it.

Jev (TypeSafe's "System One" decision model, served by OpenRouter's Decisions API) gets the search's research query
and one article, and returns the probability that the article states information usable in an answer. Articles
under the threshold aren't read; the rest go to the readers as before, and the readers' own "no relevant
information" drop stays as a second line. Jev bills input tokens only ($0.042 per million) and checking an article
costs about a fifth of reading it with Haiku (measured: ~$0.00010 vs ~$0.00048 at list prices), so the gate saves
money only when it skips more than about one article in five; it answers in ~0.5 s, checks run in parallel.
Benchmark results: eval/README.md ("QA benchmark") and the PR that added the gate.

Fail-open: an article whose check fails (timeout, 429/5xx, bad answer) after one retry is read as before, and so is
every article still unchecked when the gate's deadline passes. A gate that is off, or a chat in the control arm,
makes no request at all.

  CGPT_RELEVANCE_GATE         off | jev                                         off
  CGPT_RELEVANCE_THRESHOLD    keep an article when Jev's probability >= this    0.08
  CGPT_RELEVANCE_MODEL        a pinned version (thresholds are tuned per model)  typesafe/jev-1.14
  CGPT_RELEVANCE_AB           share of chats in the gate arm, sticky per thread  1  (0.5: half the chats)
  CGPT_RELEVANCE_TIMEOUT      seconds per attempt                                4
  CGPT_RELEVANCE_DEADLINE     seconds for the whole gate of one search           8
  CGPT_RELEVANCE_CONCURRENCY  checks in flight, whole process                    16
  CGPT_RELEVANCE_MAX_CHARS    article characters sent (0: the whole article)     0
  CGPT_RELEVANCE_URL          the Decisions endpoint                             https://openrouter.ai/api/alpha/decisions
  CGPT_RELEVANCE_API_KEY      key; else OPENROUTER_API_KEY; else OPENAI_API_KEY when OPENAI_BASE_URL is OpenRouter

Every gated search logs one line (arm, counts, scores) and puts the same facts in the "document analysis" step's
metadata (`cgpt_relevance`); answers carry `cgpt_relevance_arm`, so an A/B test can be analysed from the database.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import time
import weakref
from dataclasses import dataclass, field

import httpx
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

OFF, JEV, CONTROL = "off", "jev", "control"
DEFAULT_MODEL = "typesafe/jev-1.14"
DEFAULT_THRESHOLD = 0.08
DEFAULT_URL = "https://openrouter.ai/api/alpha/decisions"
PRICE_PER_M_INPUT = {"typesafe/jev-1.14": 0.042}  # USD; output is free (eval/pricing.py has the same)
QUESTION_ID = "usable_evidence"

# The question asked about every (query, article) pair. Chosen on the benchmark from four phrasings asked side by
# side (eval/bench/bench.py FORMULATIONS): at the same recall it lets the most irrelevant articles go. A longer
# phrasing with criteria ("even partially", "mentions the subject only in passing") scored irrelevant articles
# higher, so it dropped far fewer at full recall; sending only the first part of long articles lost relevant ones.
QUESTION = {
    "type": "noul",
    "instructions": "Does `article` state information usable in a direct answer to `user_question`?",
}


@dataclass
class Settings:
    mode: str = OFF
    threshold: float = DEFAULT_THRESHOLD
    model: str = DEFAULT_MODEL
    ab: float = 1.0
    timeout: float = 4.0
    deadline: float = 8.0
    concurrency: int = 16
    max_chars: int = 0
    url: str = DEFAULT_URL

    @classmethod
    def from_env(cls) -> "Settings":
        env = os.environ.get
        mode = (env("CGPT_RELEVANCE_GATE") or OFF).strip().lower()
        if mode not in (OFF, JEV):
            logger.warning("CGPT_RELEVANCE_GATE=%r isn't off or jev: the gate is off", mode)
            mode = OFF
        return cls(mode=mode,
                   threshold=float(env("CGPT_RELEVANCE_THRESHOLD") or DEFAULT_THRESHOLD),
                   model=env("CGPT_RELEVANCE_MODEL") or DEFAULT_MODEL,
                   ab=min(max(float(env("CGPT_RELEVANCE_AB") or 1.0), 0.0), 1.0),
                   timeout=float(env("CGPT_RELEVANCE_TIMEOUT") or 4.0),
                   deadline=float(env("CGPT_RELEVANCE_DEADLINE") or 8.0),
                   concurrency=int(env("CGPT_RELEVANCE_CONCURRENCY") or 16),
                   max_chars=int(env("CGPT_RELEVANCE_MAX_CHARS") or 0),
                   url=env("CGPT_RELEVANCE_URL") or DEFAULT_URL)


SETTINGS = Settings.from_env()


def api_key() -> str | None:
    key = os.environ.get("CGPT_RELEVANCE_API_KEY") or os.environ.get("OPENROUTER_API_KEY")
    if not key and "openrouter.ai" in (os.environ.get("OPENAI_BASE_URL") or ""):
        key = os.environ.get("OPENAI_API_KEY")  # production keeps the OpenRouter key here (embeddings)
    return key


def arm(thread_id: str | None, settings: Settings | None = None) -> str:
    """off (gate switched off), jev or control. Sticky per chat: a hash of the thread id against CGPT_RELEVANCE_AB,
    so every search in a chat, and the chat after a restart, gets the same arm."""
    s = settings or SETTINGS
    if s.mode == OFF:
        return OFF
    if s.ab >= 1:
        return JEV
    if s.ab <= 0:
        return CONTROL
    h = int(hashlib.sha256(f"cgpt-relevance-ab:{thread_id or ''}".encode()).hexdigest()[:15], 16) / 16 ** 15
    return JEV if h < s.ab else CONTROL


def state(query: str, doc: Document, max_chars: int = 0) -> dict:
    """What Jev sees: the research query and the article (title, collection file, date, summary, text)."""
    m = doc.metadata or {}
    text = doc.page_content or ""
    if max_chars and len(text) > max_chars:
        text = text[:max_chars] + " [...]"
    article = {k: str(m[k]) for k in ("title", "source", "published_date", "summary") if m.get(k) not in (None, "")}
    article["text"] = text
    return {"user_question": query, "article": article}


def request_body(query: str, doc: Document, settings: Settings | None = None, questions: dict | None = None) -> dict:
    s = settings or SETTINGS
    return {"model": s.model, "state": state(query, doc, s.max_chars), "questions": questions or {QUESTION_ID: QUESTION}}


@dataclass
class Check:
    score: float | None = None  # None: no answer (the article is read anyway)
    error: str | None = None
    input_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    answers: dict = field(default_factory=dict)


class GateError(Exception):
    pass


async def decide(client: httpx.AsyncClient, url: str, body: dict, key: str, timeout: float, retries: int = 1) -> dict:
    """POST one Decisions request; one retry on timeouts, connection errors, 429 and 5xx. Returns the JSON."""
    last = None
    for attempt in range(retries + 1):
        try:
            r = await asyncio.wait_for(client.post(url, json=body, headers={"Authorization": f"Bearer {key}"},
                                                   timeout=timeout), timeout)
            if r.status_code == 429 or r.status_code >= 500:
                last = GateError(f"HTTP {r.status_code}")
                wait = min(float(r.headers.get("retry-after") or 0.5), 2.0)
            elif r.status_code != 200:
                raise GateError(f"HTTP {r.status_code}: {r.text[:200]}")
            else:
                return r.json()
        except (asyncio.TimeoutError, httpx.TimeoutException, httpx.TransportError) as e:
            last, wait = GateError(f"{type(e).__name__}"), 0.3
        if attempt < retries:
            await asyncio.sleep(wait)
    raise last or GateError("no response")


def new_client() -> httpx.AsyncClient:
    return httpx.AsyncClient()


_semaphores: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]" = weakref.WeakKeyDictionary()


def _semaphore(n: int) -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    sem = _semaphores.get(loop)
    if sem is None:
        sem = _semaphores[loop] = asyncio.Semaphore(n)
    return sem


async def check(client: httpx.AsyncClient, query: str, doc: Document, settings: Settings, key: str) -> Check:
    out = Check()
    body = request_body(query, doc, settings)
    t = time.perf_counter()
    async with _semaphore(settings.concurrency):
        try:
            data = await decide(client, settings.url, body, key, settings.timeout)
            answer = (data.get("answers") or {}).get(QUESTION_ID) or {}
            score = answer.get("noul")
            if not isinstance(score, (int, float)):
                raise GateError(f"no noul in the answer ({answer.get('type')})")
            usage = data.get("usage") or {}
            out.score = float(score)
            out.input_tokens = int(usage.get("input_tokens") or 0)
            out.cost_usd = float(usage.get("cost") or out.input_tokens * PRICE_PER_M_INPUT.get(settings.model, 0) / 1e6)
            out.answers = data.get("answers") or {}
        except Exception as e:  # noqa: BLE001  (fail open: the article is read)
            out.error = str(e)[:200] or type(e).__name__
    out.latency_s = time.perf_counter() - t
    return out


@dataclass
class GateResult:
    arm: str
    docs: list[Document]
    scores: list[float | None] = field(default_factory=list)  # one per input doc, in order
    errors: int = 0
    cost_usd: float = 0.0
    input_tokens: int = 0
    wall_s: float = 0.0
    model: str | None = None
    threshold: float | None = None

    def summary(self, n_in: int) -> dict:
        return {"arm": self.arm, "model": self.model, "threshold": self.threshold, "docs_in": n_in,
                "docs_kept": len(self.docs), "docs_dropped": n_in - len(self.docs), "errors": self.errors,
                "input_tokens": self.input_tokens, "cost_usd": round(self.cost_usd, 7),
                "wall_s": round(self.wall_s, 3),
                "scores": [None if s is None else round(s, 4) for s in self.scores]}


async def filter_docs(docs: list[Document], query: str, thread_id: str | None = None,
                      settings: Settings | None = None, client: httpx.AsyncClient | None = None) -> GateResult:
    """The docs worth reading, in their original order. Off / control arm: all of them, with no request made."""
    s = settings or SETTINGS
    a = arm(thread_id, s)
    if a != JEV or not docs:
        return GateResult(arm=a, docs=list(docs))
    key = api_key()
    if not key:
        logger.warning("relevance gate: no API key (CGPT_RELEVANCE_API_KEY / OPENROUTER_API_KEY); reading every doc")
        return GateResult(arm=a, docs=list(docs), scores=[None] * len(docs), errors=len(docs), model=s.model,
                          threshold=s.threshold)
    t = time.perf_counter()
    own = client is None
    client = client or new_client()
    try:
        tasks = [asyncio.ensure_future(check(client, query, d, s, key)) for d in docs]
        done, pending = await asyncio.wait(tasks, timeout=s.deadline)
        for p in pending:
            p.cancel()
        results = [task.result() if task in done else Check(error="deadline") for task in tasks]
    finally:
        if own:
            await client.aclose()
    kept = [d for d, r in zip(docs, results) if r.score is None or r.score >= s.threshold]
    res = GateResult(arm=a, docs=kept, scores=[r.score for r in results], errors=sum(r.score is None for r in results),
                     cost_usd=sum(r.cost_usd for r in results), input_tokens=sum(r.input_tokens for r in results),
                     wall_s=time.perf_counter() - t, model=s.model, threshold=s.threshold)
    logger.info("relevance gate: %d of %d docs kept (%d unchecked), %d tokens, $%.6f, %.2fs",
                len(kept), len(docs), res.errors, res.input_tokens, res.cost_usd, res.wall_s)
    return res
