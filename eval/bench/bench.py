"""The QA benchmark runner: component-level stages that cache everything, so a run costs only what changed and can
be replayed offline. Every LLM call goes through the Message Batches API (eval/bench/batch.py, half price).

  python eval/bench/bench.py queries                  # query writer (the app's prompt and model) per question
  python eval/bench/bench.py retrieve                 # fuzzy + vector retrieval at each K setting (no LLM)
  python eval/bench/bench.py gate                     # Jev scores for every (research query, retrieved doc)
  python eval/bench/bench.py read --variant base      # Haiku readers (the app's prompt) on the docs a variant reads
  python eval/bench/bench.py label                    # Sonnet re-judges reader/Jev disagreements
  python eval/bench/bench.py gate-report              # precision/recall/AUC vs threshold, drop rate, gold recall
  python eval/bench/bench.py agent --variant base --ids ...   # the agent loop in batch mode (see below)
  python eval/bench/bench.py judge --variant base     # answer correctness vs the reference answers
  python eval/bench/bench.py report base gate         # paired comparison of two variants (bootstrap CIs)

Variants (VARIANTS below): retrieval breadth (fuzzy k, vector k / fetch_k, chunk extras) x gate (off or a Jev
threshold). The research query of a benchmark question is the question itself (the follow-up's standalone
rewrite for two-turn items); the agent stage lets Sonnet write its own.

The agent stage replays the production agent's model request (captured from steps.build_agent: system prompt, the
search tool, thinking effort) through the batch API: round 1 the model calls the tool, the tool pipeline runs
offline (query writer -> retrieval -> gate -> readers, all cached), round 2 it answers or searches again; at most
MAX_ROUNDS model calls, the last one with tools off. It is the production prompt, model and tool but not the Deep
Agents harness itself; eval/run_eval.py remains the end-to-end check of the live code path.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import pickle
import random
import re
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

from common import CACHE, DATA, EVAL, check_budget, local_db, read_jsonl, record_spend, sha, write_jsonl

RUNS = DATA / "runs"
QUERIES = RUNS / "queries.jsonl"
KB_IDS = ["sunbeam", "scm-website", "youtube"]  # what most people search (production kb_user_access, 30 Nov)
JEV_CACHE = CACHE / "jev.jsonl"
EMB_CACHE = CACHE / "query_embeddings.pkl"
REAL_SKIP = {"meta", "rewrite-pasted-text", "transliteration"}  # real questions that don't need a search

VARIANTS = {
    # name: retrieval (fuzzy_k, vector_k, fetch_k, chunk_extra), gate threshold or None
    "base": {"fuzzy_k": 5, "vector_k": 5, "fetch_k": 15, "chunk_extra": 2, "gate": None},
    "gate": {"fuzzy_k": 5, "vector_k": 5, "fetch_k": 15, "chunk_extra": 2, "gate": "THRESHOLD"},
    "bigk": {"fuzzy_k": 8, "vector_k": 8, "fetch_k": 25, "chunk_extra": 4, "gate": None},
    "gate_bigk": {"fuzzy_k": 8, "vector_k": 8, "fetch_k": 25, "chunk_extra": 4, "gate": "THRESHOLD"},
    # base again, with every model call after the first sampled afresh: the run-to-run noise of the answers
    "base2": {"fuzzy_k": 5, "vector_k": 5, "fetch_k": 15, "chunk_extra": 2, "gate": None, "resample": 2},
}
RETRIEVALS = {"k5": (5, 5, 15, 2), "k8": (8, 8, 25, 4)}


def retrieval_of(variant: str) -> str:
    v = VARIANTS[variant]
    return next(name for name, r in RETRIEVALS.items() if r == (v["fuzzy_k"], v["vector_k"], v["fetch_k"], v["chunk_extra"]))


def threshold_of(variant: str) -> float | None:
    g = VARIANTS[variant]["gate"]
    if g is None:
        return None
    return float(os.environ.get("CGPT_RELEVANCE_THRESHOLD") or __import__("relevance_gate").DEFAULT_THRESHOLD) \
        if g == "THRESHOLD" else float(g)


# ---------------- questions ----------------

def questions(include_real: bool = True) -> list[dict]:
    """The benchmark items plus the real user questions that need a search (eval/questions.local.jsonl)."""
    items = read_jsonl(DATA / "benchmark_v1.jsonl")
    if include_real:
        for q in read_jsonl(EVAL / "questions.local.jsonl"):
            if q.get("source") == "real" and q.get("category") not in REAL_SKIP:
                items.append({"id": q["id"], "source": "real", "category": q["category"], "turns": q["turns"],
                              "research_query": q["turns"][-1]["content"], "gold_keys": [], "expect_refusal": False})
    return items


# ---------------- the app's payloads (exact request params, built by the app's own model objects) ----------------

def _payload(llm, messages, schema_model=None) -> dict:
    kw = {}
    if schema_model is not None:
        bound = llm.with_structured_output(schema_model, method="json_schema")
        kw = {k: v for k, v in bound.first.kwargs.items() if k != "ls_structured_output_format"}
    p = llm._get_request_payload(messages, **kw)
    p.pop("stream", None)
    return p


def query_payload(research_query: str) -> dict:
    import models
    import steps
    from langchain_core.messages import HumanMessage, SystemMessage
    return _payload(models.query_llm(), [SystemMessage(content=steps.QUERY_PROMPT),
                                         HumanMessage(content=f"here is the question: {research_query}")], steps.Queries)


def reader_payload(query: str, doc) -> dict:
    import models
    import steps
    from langchain_core.messages import HumanMessage, SystemMessage
    from retrievers import format_docs
    return _payload(models.reader_llm(), [SystemMessage(content=steps.READER_PROMPT.replace("{query}", query)),
                                          HumanMessage(content=f"Here is the document: {format_docs([doc])}")],
                    steps.RelevantPassages)


def kept_by_reader(parsed: dict | None) -> bool:
    """steps.contextualize_docs's keep rule."""
    p = (parsed or {}).get("passages_in_context") or []
    return bool(p) and "no relevant information" not in p[0]


# ---------------- stage: queries ----------------

def cmd_queries(args) -> None:
    import batch
    qs = questions()
    reqs = [(q["id"], query_payload(q["research_query"])) for q in qs]
    res = batch.run("bench-queries", reqs, expect_out=600, wait_s=args.wait)
    rows = []
    for q in qs:
        r = res.get(q["id"])
        if r and "message" in r:
            parsed = batch.json_of(r["message"])
            rows.append({"id": q["id"], "research_query": q["research_query"], "queries": parsed["queries"],
                         "usage": r["message"]["usage"], "cost_usd": r.get("cost_usd")})
    write_jsonl(QUERIES, rows)
    print(f"{len(rows)}/{len(qs)} questions have queries; mean {statistics.mean(len(r['queries']) for r in rows):.1f}"
          f" per question; ${sum(r['cost_usd'] or 0 for r in rows):.4f}")


# ---------------- retrieval (the app's retrievers) ----------------

_app = None


def app_modules():
    """Import the app's retrieval stack once (loads the articles from the local copy and builds the fuzzy index)."""
    global _app
    if _app is None:
        local_db()
        os.environ.setdefault("LANGCHAIN_TRACING", "false")
        t = time.time()
        import kb_index
        import retrievers
        import vector_store
        if not kb_index.INDEX.loaded:
            kb_index.INDEX.load()
        store = retrievers.load_vector_store()
        print(f"[retrieval] index loaded in {time.time() - t:.0f}s", flush=True)
        _app = (kb_index, retrievers, vector_store, store)
    return _app


def embed_queries(texts: list[str]) -> dict[str, list[float]]:
    cache = pickle.loads(EMB_CACHE.read_bytes()) if EMB_CACHE.exists() else {}
    todo = sorted({t for t in texts if t not in cache})
    if todo:
        _, _, _, store = app_modules()
        tokens = sum(len(t) for t in todo) / 3.5
        check_budget(tokens * 0.13 / 1e6 + 0.001, f"embeddings for {len(todo)} queries")
        for i in range(0, len(todo), 256):
            part = todo[i:i + 256]
            for t, v in zip(part, store.embeddings.embed_documents(part)):
                cache[t] = v
        record_spend("bench-embeddings", tokens * 0.13 / 1e6, n=len(todo))
        CACHE.mkdir(parents=True, exist_ok=True)
        EMB_CACHE.write_bytes(pickle.dumps(cache))
    return {t: cache[t] for t in texts}


def doc_key(meta: dict) -> str:
    from build_benchmark import doc_key as k
    return k(meta)


def doc_id(doc) -> str:
    """One retrieved Document exactly (deduplicate_docs keys on page_content and str(metadata))."""
    return sha([doc.page_content, str(doc.metadata)])[:20]


def retrieve_one(queries: list[str], embs: dict, fuzzy_k: int, vector_k: int, fetch_k: int, chunk_extra: int):
    """steps.search_knowledge_base's retrieval: per query fuzzy k + vector MMR k of fetch_k + chunk extras,
    concatenated, then retrievers.deduplicate_docs. Returns (docs, [(query index, retriever)] per doc)."""
    kb_index, retrievers, vector_store, store = app_modules()
    fuzzy = kb_index.INDEX.fuzzy_retriever(KB_IDS).model_copy(update={"k": fuzzy_k})
    filt = None if kb_index.INDEX.covers_all(KB_IDS) else {"kb_id": list(KB_IDS)}
    old_extra = vector_store.CHUNK_EXTRA
    vector_store.CHUNK_EXTRA = chunk_extra
    try:
        per_query, origin = [], {}
        for qi, q in enumerate(queries):
            f = fuzzy.invoke(q)
            v = store.max_marginal_relevance_search_by_vector(embs[q], k=vector_k, fetch_k=fetch_k, filter=filt)
            per_query.append(f + v)
            for d in f:
                origin.setdefault(doc_id(d), []).append((qi, "fuzzy"))
            for j, d in enumerate(v):
                origin.setdefault(doc_id(d), []).append((qi, "vector" if j < vector_k else "chunk"))
    finally:
        vector_store.CHUNK_EXTRA = old_extra
    docs = retrievers.deduplicate_docs(per_query)
    return docs, [origin.get(doc_id(d), []) for d in docs]


def doc_record(doc, origin) -> dict:
    m = doc.metadata
    return {"doc_id": doc_id(doc), "key": doc_key(m), "title": m.get("title"), "source": m.get("source"),
            "start_page": m.get("start_page"), "chars": len(doc.page_content), "origin": origin}


_doc_store: dict[str, object] = {}


def remember(doc) -> None:
    _doc_store[doc_id(doc)] = doc


def docs_file(retrieval: str) -> Path:
    return RUNS / f"retrieval_{retrieval}.jsonl"


def cmd_retrieve(args) -> None:
    qrows = {r["id"]: r for r in read_jsonl(QUERIES)}
    qs = [q for q in questions() if q["id"] in qrows]
    embs = embed_queries([x for r in qrows.values() for x in r["queries"]])
    store_rows = {}
    for name, (fk, vk, fetch, extra) in RETRIEVALS.items():
        t = time.time()
        rows = []
        for q in qs:
            docs, origins = retrieve_one(qrows[q["id"]]["queries"], embs, fk, vk, fetch, extra)
            for d in docs:
                store_rows[doc_id(d)] = {"doc_id": doc_id(d), "page_content": d.page_content, "metadata": d.metadata}
            recs = [doc_record(d, o) for d, o in zip(docs, origins)]
            gold = set(q.get("gold_keys") or [])
            rows.append({"id": q["id"], "research_query": q["research_query"], "docs": recs,
                         "gold_keys": sorted(gold), "gold_found": sorted(gold.intersection(r["key"] for r in recs))})
        write_jsonl(docs_file(name), rows)
        print(f"[{name}] {len(rows)} questions in {time.time() - t:.0f}s; docs/question mean "
              f"{statistics.mean(len(r['docs']) for r in rows):.1f}", flush=True)
    write_jsonl(RUNS / "docs.jsonl", store_rows.values())


def load_docs() -> dict:
    from langchain_core.documents import Document
    return {r["doc_id"]: Document(page_content=r["page_content"], metadata=r["metadata"])
            for r in read_jsonl(RUNS / "docs.jsonl")}


# ---------------- stage: Jev ----------------

# Several phrasings asked in ONE request per (query, doc): Jev reads the state once and answers each question
# independently, so comparing them costs no more than asking one.
FORMULATIONS = {
    "helps_answer": {"type": "noul",
                     "instructions": "Does `article` contain information that helps answer `user_question`, even partially?",
                     "criteria": {
                         "true": "The article states at least one fact, name, date, number, quotation or description "
                                 "that someone answering the question would use, even if it answers only part of it "
                                 "or mentions the subject only in passing.",
                         "false": "Nothing in the article would be used in an answer: it is about a different person, "
                                  "place, event or topic, or shares only general words or themes with the question."}},
    "plain": {"type": "noul", "instructions": "Does the article contain information that helps answer the "
                                              "user_question?"},
    "about_subject": {"type": "noul", "instructions": "Is `article` about the subject of `user_question`: the same "
                                                      "person, place, event, festival, ritual or topic?"},
    "usable_evidence": {"type": "noul", "instructions": "Does `article` state information usable in a direct "
                                                        "answer to `user_question`?"},
}


CHOSEN = "usable_evidence"  # the phrasing relevance_gate.QUESTION ships (same text)


def jev_questions() -> dict:
    return dict(FORMULATIONS)


def _jev_cache() -> dict:
    out = {}
    for r in read_jsonl(JEV_CACHE):
        out[r["key"]] = r
    return out


async def _jev_run(bodies: dict[str, dict], concurrency: int = 12) -> dict[str, dict]:
    import httpx
    import relevance_gate as rg
    cache = _jev_cache()
    todo = {k: b for k, b in bodies.items() if k not in cache}
    if todo:
        est = sum(len(json.dumps(b, ensure_ascii=False)) for b in todo.values()) / 2.2 * 0.042 / 1e6
        check_budget(est * 1.3, f"Jev: {len(todo)} requests")
    key = rg.api_key()
    sem = asyncio.Semaphore(concurrency)
    spent = 0.0
    CACHE.mkdir(parents=True, exist_ok=True)
    f = JEV_CACHE.open("a")

    async def one(client, k, body):
        nonlocal spent
        async with sem:
            t = time.perf_counter()
            try:
                data = await rg.decide(client, rg.DEFAULT_URL, body, key, timeout=30, retries=3)
            except Exception as e:  # noqa: BLE001
                return k, {"key": k, "error": str(e)[:200]}
            row = {"key": k, "answers": data.get("answers"), "usage": data.get("usage"), "model": data.get("model"),
                   "latency_s": round(time.perf_counter() - t, 3)}
            spent += float((data.get("usage") or {}).get("cost") or 0)
            f.write(json.dumps(row) + "\n")
            return k, row

    async with httpx.AsyncClient() as client:
        results = await asyncio.gather(*(one(client, k, b) for k, b in todo.items()))
    f.close()
    if todo:
        record_spend("bench-jev", spent, n=len(todo))
        errs = [r["error"] for _, r in results if "error" in r]
        print(f"[jev] {len(todo)} requests, ${spent:.4f}, errors {len(errs)}"
              + (f" (e.g. {Counter(errs).most_common(3)})" if errs else ""))
    cache.update({k: r for k, r in results if "error" not in r})
    return {k: cache[k] for k in bodies if k in cache}


def jev_body(query: str, doc, max_chars: int = 0, questions: dict | None = None) -> dict:
    import relevance_gate as rg
    s = rg.Settings(mode=rg.JEV, max_chars=max_chars)
    return rg.request_body(query, doc, s, questions or jev_questions())


def gate_pairs(retrievals=("k5", "k8"), ids=None) -> list[tuple[str, str, str]]:
    """(question id, research query, doc id) for every retrieved doc, deduplicated."""
    seen, out = set(), []
    for name in retrievals:
        for r in read_jsonl(docs_file(name)):
            if ids and r["id"] not in ids:
                continue
            for d in r["docs"]:
                k = (r["research_query"], d["doc_id"])
                if k not in seen:
                    seen.add(k)
                    out.append((r["id"], r["research_query"], d["doc_id"]))
    return out


def parse_ids(arg: str | None) -> set[str] | None:
    """--ids a,b,c or --ids @subset (DATA/subset.json: the questions whose retrievals are fully read)."""
    if not arg:
        return None
    if arg.startswith("@"):
        return set(json.loads((DATA / f"{arg[1:]}.json").read_text())["gate_subset"])
    return set(arg.split(","))


def gold_pairs(retrievals=("k5", "k8")) -> list[tuple[str, str, str]]:
    seen, out = set(), []
    for name in retrievals:
        for r in read_jsonl(docs_file(name)):
            for d in r["docs"]:
                if d["key"] in r["gold_keys"] and (r["research_query"], d["doc_id"]) not in seen:
                    seen.add((r["research_query"], d["doc_id"]))
                    out.append((r["id"], r["research_query"], d["doc_id"]))
    return out


def cmd_gate(args) -> None:
    docs = load_docs()
    pairs = gold_pairs(tuple(args.retrievals.split(","))) if args.gold_only else gate_pairs(
        tuple(args.retrievals.split(",")), parse_ids(args.ids))
    if args.only_long:
        pairs = [p for p in pairs if len(docs[p[2]].page_content) > args.max_chars]
    if args.limit:
        random.Random(1).shuffle(pairs)
        pairs = pairs[: args.limit]
    bodies = {sha(jev_body(q, docs[d], args.max_chars)): jev_body(q, docs[d], args.max_chars) for _, q, d in pairs}
    res = asyncio.run(_jev_run(bodies, args.concurrency))
    print(f"{len(res)}/{len(bodies)} pairs scored")


def jev_scores(query: str, doc, max_chars: int = 0) -> dict | None:
    """{formulation: noul} from the cache (None if not scored)."""
    r = _JEV.get(sha(jev_body(query, doc, max_chars)))
    if not r:
        return None
    return {k: (v or {}).get("noul") for k, v in (r.get("answers") or {}).items()}


_JEV: dict = {}


def load_jev() -> None:
    _JEV.clear()
    _JEV.update(_jev_cache())


# ---------------- stage: readers ----------------

def reader_rows(pairs, docs) -> list[tuple[str, dict]]:
    return [(sha([q, d])[:40], reader_payload(q, docs[d])) for _, q, d in pairs]


def cmd_read(args) -> None:
    import batch
    docs = load_docs()
    load_jev()
    ids = parse_ids(args.ids)
    retrieval = retrieval_of(args.variant)
    thr = threshold_of(args.variant)
    pairs = gate_pairs((retrieval,), ids)
    if thr is not None:  # only what the gate lets through
        pairs = [p for p in pairs if ((jev_scores(p[1], docs[p[2]]) or {}).get(CHOSEN) is None
                                      or jev_scores(p[1], docs[p[2]])[CHOSEN] >= thr)]
    reqs = reader_rows(pairs, docs)
    res = batch.run(f"bench-read-{args.variant}", reqs, expect_out=900, wait_s=args.wait)
    print(f"{len(res)}/{len(reqs)} read")


def reader_result(query: str, doc) -> dict | None:
    import batch
    r = batch.cache().get(batch.key_of(reader_payload(query, doc)))
    if not r or "message" not in r:
        return None
    try:
        parsed = batch.json_of(r["message"])
    except json.JSONDecodeError:
        parsed = None
    u = r["message"].get("usage") or {}
    return {"parsed": parsed, "kept": kept_by_reader(parsed), "input_tokens": u.get("input_tokens", 0) + u.get(
        "cache_read_input_tokens", 0), "output_tokens": u.get("output_tokens", 0), "batch_cost_usd": r.get("cost_usd")}


# ---------------- stage: label (Sonnet on disagreements) ----------------

LABEL_SYSTEM = """You judge search results for a research assistant about the Chitrapur Saraswat community. Given a \
user's question and one retrieved document, decide whether the document contains information that would help \
answer the question: at least one fact, name, date, number, quotation or description that a careful answer would \
use or cite, even if it answers only part of the question. A document that is merely on a related theme, mentions \
the same words in another context, or is about a different person/place/event does NOT help."""
LABEL_SCHEMA = {"type": "object", "title": "RelevanceLabel", "additionalProperties": False,
                "required": ["reason", "helps"],
                "properties": {"reason": {"type": "string"}, "helps": {"type": "boolean"}}}
LABEL_MODEL = "claude-sonnet-5-5"


def label_payload(query: str, doc) -> dict:
    from retrievers import format_docs
    return {"model": LABEL_MODEL, "max_tokens": 4000,
            "system": [{"type": "text", "text": LABEL_SYSTEM, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": f"QUESTION: {query}\n\nDOCUMENT:\n{format_docs([doc])[:40000]}"}],
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": LABEL_SCHEMA}}}


def label_result(query: str, doc) -> bool | None:
    import batch
    r = batch.cache().get(batch.key_of(label_payload(query, doc)))
    if not r or "message" not in r:
        return None
    try:
        return bool(batch.json_of(r["message"])["helps"])
    except (json.JSONDecodeError, KeyError, TypeError):
        return None


def labelled_pairs(retrieval: str = "k5") -> list[dict]:
    """Every (query, doc) the base variant reads, with the reader's keep, Jev's scores, Sonnet's label if asked, and
    whether the doc is a gold article."""
    docs = load_docs()
    load_jev()
    gold = {r["id"]: set(r["gold_keys"]) for r in read_jsonl(docs_file(retrieval))}
    out = []
    for qid, q, d in gate_pairs((retrieval,)):
        rr = reader_result(q, docs[d])
        js = jev_scores(q, docs[d])
        if rr is None or js is None:
            continue
        out.append({"id": qid, "query": q, "doc_id": d, "reader_kept": rr["kept"], "jev": js,
                    "sonnet": label_result(q, docs[d]), "gold": doc_key(docs[d].metadata) in gold.get(qid, set()),
                    "chars": len(docs[d].page_content), "reader_in": rr["input_tokens"],
                    "reader_out": rr["output_tokens"], "reader_batch_usd": rr["batch_cost_usd"]})
    return out


def final_label(p: dict) -> bool:
    """Relevant = a gold article, or kept by the reader unless Sonnet (asked on disagreements) said it doesn't help;
    dropped by the reader but Sonnet says it helps also counts as relevant."""
    if p["gold"]:
        return True
    if p["sonnet"] is not None:
        return p["sonnet"]
    return p["reader_kept"]


def cmd_label(args) -> None:
    """Sonnet re-judges the pairs where the reader and Jev disagree: every reader-kept doc that a threshold under
    consideration would drop (the gate's would-be false negatives), a sample of reader-dropped docs Jev rates
    highly, and a small sample of agreements (to estimate how often the reader itself is wrong)."""
    import batch
    docs = load_docs()
    pairs = labelled_pairs()
    rng = random.Random(5)
    j = lambda p, f: p["jev"][f]  # noqa: E731
    fn = [p for p in pairs if p["reader_kept"] and not p["gold"]
          and (j(p, "helps_answer") < 0.3 or j(p, "plain") < 0.15 or j(p, "usable_evidence") < 0.15)]
    fp = [p for p in pairs if not p["reader_kept"] and not p["gold"] and j(p, "helps_answer") >= 0.7]
    agree_kept = [p for p in pairs if p["reader_kept"] and not p["gold"] and j(p, "helps_answer") >= 0.9]
    agree_drop = [p for p in pairs if not p["reader_kept"] and j(p, "helps_answer") < 0.05]
    todo = fn + rng.sample(fp, min(args.fp_sample, len(fp))) + rng.sample(agree_kept, min(args.agree_sample, len(
        agree_kept))) + rng.sample(agree_drop, min(args.agree_sample, len(agree_drop)))
    reqs = [(sha([p["query"], p["doc_id"]])[:40], label_payload(p["query"], docs[p["doc_id"]])) for p in todo]
    res = batch.run("bench-label", reqs, expect_out=400, wait_s=args.wait)
    print(f"{len(res)}/{len(reqs)} labelled: {len(fn)} reader-kept/Jev-low, {min(args.fp_sample, len(fp))} of "
          f"{len(fp)} reader-dropped/Jev-high, {2 * args.agree_sample} agreements")


# ---------------- gate report ----------------

def auc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    # Mann-Whitney with ties
    ranks, i = {}, 0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        for k in range(i, j):
            ranks[k] = (i + j + 1) / 2
        i = j
    r_pos = sum(ranks[k] for k, (_, y) in enumerate(allv) if y == 1)
    return (r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - m) / d, (c + m) / d)


def gold_report(thresholds) -> None:
    """Gold articles of every benchmark question (both retrieval settings): how many survive each threshold."""
    docs = load_docs()
    load_jev()
    rows = [(qid, jev_scores(q, docs[d])) for qid, q, d in gold_pairs()]
    rows = [(qid, s) for qid, s in rows if s]
    cats = {q["id"]: q["category"] for q in questions(include_real=False)}
    print(f"\n### gold articles: {len(rows)} (question, gold article) pairs retrieved, {len({r[0] for r in rows})} "
          f"questions")
    print("| threshold | " + " | ".join(FORMULATIONS) + " |")
    print("|---|" + "---|" * len(FORMULATIONS))
    for t in thresholds:
        print(f"| {t:g} | " + " | ".join(f"{sum(s[f] >= t for _, s in rows)}/{len(rows)}" for f in FORMULATIONS) + " |")
    for f in FORMULATIONS:
        low = sorted(((s[f], qid, cats.get(qid)) for qid, s in rows), key=lambda x: x[0])[:5]
        print(f"- lowest gold scores, {f}: " + ", ".join(f"{v:.3f} ({qid} {c})" for v, qid, c in low))


# Tokens the three other phrasings add to a four-question request (measured by asking each one alone on 20 pairs;
# the answers moved by 0.01 on average): subtract to get the single-question request the app sends.
FOUR_Q_OFFSET = {"helps_answer": 76, "plain": 172, "about_subject": 170, "usable_evidence": 167}
HAIKU_LIST = (0.10, 0.50)  # $/M input, output (pricing.py)
JEV_LIST = 0.042


def savings_table(pairs, thresholds, max_chars: int = 0) -> None:
    """Per phrasing and threshold: recall of relevant docs (final label), gold kept, share of docs dropped (all /
    real questions), and the reader spend saved net of Jev's, per document checked, at list prices."""
    docs = load_docs()
    lab = [final_label(p) for p in pairs]
    real = [p["id"].startswith("real") for p in pairs]
    jev_tok = {}
    for p in pairs:
        r = _JEV.get(sha(jev_body(p["query"], docs[p["doc_id"]], max_chars if len(docs[p["doc_id"]].page_content) > max_chars else 0)))
        jev_tok[p["doc_id"], p["query"]] = (r or {}).get("usage", {}).get("input_tokens")
    print(f"\n### savings per document checked (list prices), Jev text {'first ' + str(max_chars) + ' chars' if max_chars else 'whole article'}")
    print("| phrasing | threshold | recall | gold kept | dropped (all) | dropped (real questions) | reader $ saved | Jev $ | net $ per 1,000 docs | net % of reader spend |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    reader_cost = [p["reader_in"] * HAIKU_LIST[0] / 1e6 + p["reader_out"] * HAIKU_LIST[1] / 1e6 for p in pairs]
    for f in FORMULATIONS:
        jev_cost = sum(max((jev_tok[p["doc_id"], p["query"]] or 0) - FOUR_Q_OFFSET[f], 0) for p in pairs) * JEV_LIST / 1e6
        for t in thresholds:
            sc = []
            for p in pairs:
                d = docs[p["doc_id"]]
                if max_chars and len(d.page_content) > max_chars:
                    js = jev_scores(p["query"], d, max_chars)
                    sc.append(js[f] if js else p["jev"][f])
                else:
                    sc.append(p["jev"][f])
            kept = [x >= t for x in sc]
            tp = sum(k and y for k, y in zip(kept, lab))
            gold = [k for k, p in zip(kept, pairs) if p["gold"]]
            saved = sum(c for c, k in zip(reader_cost, kept) if not k)
            drop_real = sum(not k for k, r in zip(kept, real) if r) / max(sum(real), 1)
            net = saved - jev_cost
            print(f"| {f} | {t:g} | {100 * tp / sum(lab):.1f}% | {sum(gold)}/{len(gold)} | "
                  f"{100 * (1 - sum(kept) / len(kept)):.1f}% | {100 * drop_real:.1f}% | {saved:.4f} | {jev_cost:.4f} | "
                  f"{1000 * net / len(pairs):.4f} | {100 * net / sum(reader_cost):.0f}% |")
    print(f"(reader spend on these {len(pairs)} docs at list price: ${sum(reader_cost):.4f}, "
          f"${1000 * sum(reader_cost) / len(pairs):.4f} per 1,000)")


def cmd_gate_report(args) -> None:
    gold_report(args.thresholds)
    pairs = labelled_pairs()
    out = {"pairs": len(pairs), "questions": len({p["id"] for p in pairs})}
    print(f"{len(pairs)} labelled (query, doc) pairs over {out['questions']} questions; "
          f"reader kept {sum(p['reader_kept'] for p in pairs)}, gold {sum(p['gold'] for p in pairs)}, "
          f"Sonnet-labelled {sum(p['sonnet'] is not None for p in pairs)}")
    lab = [final_label(p) for p in pairs]
    print(f"relevant (final label) {sum(lab)} of {len(lab)} ({100 * sum(lab) / len(lab):.1f}%)")
    sonnet = [p for p in pairs if p["sonnet"] is not None]
    if sonnet:
        agree = sum(p["sonnet"] == p["reader_kept"] for p in sonnet)
        print(f"Sonnet vs reader on the pairs Sonnet saw: agree {agree}/{len(sonnet)}")
    for f in FORMULATIONS:
        pos = [p["jev"][f] for p, y in zip(pairs, lab) if y and p["jev"].get(f) is not None]
        neg = [p["jev"][f] for p, y in zip(pairs, lab) if not y and p["jev"].get(f) is not None]
        gpos = [p["jev"][f] for p in pairs if p["gold"]]
        print(f"\n### {f}: AUC {auc(pos, neg):.3f} (vs final label); AUC vs reader keep "
              f"{auc([p['jev'][f] for p in pairs if p['reader_kept']], [p['jev'][f] for p in pairs if not p['reader_kept']]):.3f}")
        print("| threshold | recall (relevant kept) | 95% CI | gold kept | precision | docs dropped | reader-kept docs lost |")
        print("|---|---|---|---|---|---|---|")
        for t in args.thresholds:
            kept = [p["jev"][f] >= t for p in pairs]
            tp = sum(k and y for k, y in zip(kept, lab))
            rec = tp / max(sum(lab), 1)
            lo, hi = wilson(tp, sum(lab))
            gk = sum(p["jev"][f] >= t for p in pairs if p["gold"])
            prec = tp / max(sum(kept), 1)
            drop = 1 - sum(kept) / len(kept)
            lost = sum(p["reader_kept"] and not k for p, k in zip(pairs, kept))
            print(f"| {t:g} | {100 * rec:.1f}% | {100 * lo:.1f}-{100 * hi:.1f} | {gk}/{len(gpos)} | {100 * prec:.1f}% | "
                  f"{100 * drop:.1f}% | {lost}/{sum(p['reader_kept'] for p in pairs)} |")
    savings_table(pairs, args.thresholds)
    savings_table(pairs, args.thresholds, max_chars=4000)


def cmd_variants(args) -> None:
    """One search per question (the question as research query) under each variant, from the caches: docs
    retrieved / read / kept by the reader, gold articles kept, relevant docs (final label) kept, and the reading
    spend per search at list prices (Haiku readers + Jev)."""
    docs = load_docs()
    load_jev()
    ids = parse_ids(args.ids) or {q["id"] for q in questions()}
    labels = {(p["query"], p["doc_id"]): final_label(p) for p in labelled_pairs()}
    rows = {name: {r["id"]: r for r in read_jsonl(docs_file(name))} for name in RETRIEVALS}
    out = {}
    for variant in args.variants:
        retrieval, thr = retrieval_of(variant), threshold_of(variant)
        agg = defaultdict(float)
        n = 0
        missing = 0
        for qid in sorted(ids):
            r = rows[retrieval].get(qid)
            if not r:
                continue
            n += 1
            q = r["research_query"]
            gold = set(r["gold_keys"])
            agg["retrieved"] += len(r["docs"])
            read = []
            for d in r["docs"]:
                doc = docs[d["doc_id"]]
                js = jev_scores(q, doc)
                if thr is not None:
                    jtok = ((_JEV.get(sha(jev_body(q, doc))) or {}).get("usage") or {}).get("input_tokens") or 0
                    agg["jev_usd"] += max(jtok - FOUR_Q_OFFSET[CHOSEN], 0) * JEV_LIST / 1e6
                    if js is not None and js[CHOSEN] < thr:
                        continue
                read.append(d)
            agg["read"] += len(read)
            kept_keys = set()
            for d in read:
                rr = reader_result(q, docs[d["doc_id"]])
                if rr is None:
                    missing += 1
                    continue
                agg["reader_usd"] += rr["input_tokens"] * HAIKU_LIST[0] / 1e6 + rr["output_tokens"] * HAIKU_LIST[1] / 1e6
                if rr["kept"]:
                    agg["kept"] += 1
                    kept_keys.add(d["key"])
                    if labels.get((q, d["doc_id"])):
                        agg["kept_relevant"] += 1
            if gold:
                agg["gold_q"] += 1
                agg["gold_retrieved"] += bool(gold & {d["key"] for d in r["docs"]})
                agg["gold_read"] += bool(gold & {d["key"] for d in read})
                agg["gold_kept"] += bool(gold & kept_keys)
        out[variant] = (n, agg, missing)
    print("| variant | questions | docs retrieved / search | read by Haiku | kept by reader | relevant kept | "
          "gold retrieved | gold read | gold kept by reader | Haiku $ / search | Jev $ / search | total $ / search |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for variant, (n, a, missing) in out.items():
        print(f"| {variant} | {n} | {a['retrieved'] / n:.1f} | {a['read'] / n:.1f} | {a['kept'] / n:.1f} | "
              f"{a['kept_relevant'] / n:.1f} | {a['gold_retrieved']:.0f}/{a['gold_q']:.0f} | {a['gold_read']:.0f}/{a['gold_q']:.0f} | "
              f"{a['gold_kept']:.0f}/{a['gold_q']:.0f} | {a['reader_usd'] / n:.4f} | {a['jev_usd'] / n:.4f} | "
              f"{(a['reader_usd'] + a['jev_usd']) / n:.4f} |" + (f" ({missing} reads missing)" if missing else ""))


# ---------------- the agent loop in batch mode ----------------

MAX_ROUNDS = 3
_TEMPLATE = None


def agent_template() -> dict:
    """The production agent's first model request (Detailed mode, Sunbeam + linked collections), captured from
    steps.build_agent with a model that records its payload instead of calling the API."""
    global _TEMPLATE
    if _TEMPLATE is not None:
        return _TEMPLATE
    import models
    import steps
    from langchain_anthropic import ChatAnthropic
    from langchain_core.messages import AIMessage, HumanMessage
    from langchain_core.outputs import ChatGeneration, ChatResult
    import kb
    captured = {}

    class Capture(ChatAnthropic):
        async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
            captured["payload"] = self._get_request_payload(messages, stop=stop, **kwargs)
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="<final_answer>x</final_answer>"))])

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # pragma: no cover
            raise NotImplementedError

    base = models.main_llm(effort=steps.ANSWER_MODE_EFFORT[steps.DETAILED])
    cap = Capture(**{k: getattr(base, k) for k in ("model", "max_tokens", "effort", "thinking") if
                     getattr(base, k, None) is not None}, api_key="x", streaming=False)
    agent = steps.build_agent(cap)
    import psycopg
    with psycopg.connect(local_db()) as conn:  # the collections as named in the copy of production's table
        rows = {r[0]: r for r in conn.execute("SELECT id, name, description FROM knowledge_base")}
    kbs = [{"id": i, "name": rows[i][1], "description": rows[i][2]} for i in KB_IDS if i in rows]

    async def go():
        tok = kb.SEARCH_KBS.set(tuple({"id": k["id"], "name": k["name"], "description": k.get("description", "")}
                                      for k in kbs))
        try:
            await agent.ainvoke({"messages": [HumanMessage(content="<<QUESTION>>")]})
        finally:
            kb.SEARCH_KBS.reset(tok)

    asyncio.run(go())
    p = captured["payload"]
    p.pop("stream", None)
    _TEMPLATE = p
    return p


def tool_pipeline(research_query: str, variant: str) -> tuple[str, dict]:
    """What search_knowledge_base returns for this research query under the variant, from the caches (the query
    writer, Jev and the readers must have been run for it: missing pieces are listed in the info)."""
    import batch
    from langchain_core.documents import Document
    from retrievers import format_docs
    v = VARIANTS[variant]
    thr = threshold_of(variant)
    qr = batch.cache().get(batch.key_of(query_payload(research_query)))
    if not qr or "message" not in qr:
        return "", {"missing": "queries"}
    queries = batch.json_of(qr["message"])["queries"]
    embs = embed_queries(queries)
    docs, _ = retrieve_one(queries, embs, v["fuzzy_k"], v["vector_k"], v["fetch_k"], v["chunk_extra"])
    info = {"queries": queries, "retrieved": len(docs), "gate_dropped": 0, "missing_reads": 0, "missing_jev": 0,
            "doc_keys": [doc_key(d.metadata) for d in docs]}
    if thr is not None:
        kept = []
        for d in docs:
            s = (jev_scores(research_query, d) or {}).get(CHOSEN)
            if s is None:
                info["missing_jev"] += 1
            if s is None or s >= thr:
                kept.append(d)
        info["gate_dropped"] = len(docs) - len(kept)
        docs = kept
    out = []
    for d in docs:
        rr = reader_result(research_query, d)
        if rr is None:
            info["missing_reads"] += 1
            continue
        if rr["kept"]:
            out.append(Document(page_content="Here are the relevant passages from this document: "
                                + "\n".join(rr["parsed"]["passages_in_context"]), metadata=d.metadata))
    info["read"] = len(docs)
    info["kept"] = len(out)
    info["kept_keys"] = [doc_key(d.metadata) for d in out]
    info["read_docs"] = [doc_id(d) for d in docs]
    return format_docs(out), info


def agent_state_file(variant: str) -> Path:
    return RUNS / f"agent_{variant}.json"


def cmd_agent(args) -> None:
    """One step of the batch agent loop for every selected question: submit the model calls that are due, run
    the tool calls of finished ones (queuing their query writers and readers), repeat until all have answers.
    Re-run until it prints 'all answered' (each run waits up to --wait seconds per batch)."""
    import batch
    qs = {q["id"]: q for q in questions()}
    ids = sorted(parse_ids(args.ids)) if args.ids else [q for q in qs if not q.startswith("real")]
    state_path = agent_state_file(args.variant)
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    shared = agent_state_file(args.share_round1).exists() and args.share_round1 != args.variant
    shared_state = json.loads(agent_state_file(args.share_round1).read_text()) if shared else {}
    load_jev()
    for _ in range(args.steps):
        prepare_tools({q: state[q] for q in ids if q in state}, args.variant, args.wait)
        due = []  # (qid, params)
        for qid in ids:
            s = state.setdefault(qid, {"messages": [{"role": "user", "content": qs[qid]["turns"][0]["content"]}],
                                       "rounds": 0, "done": False, "tools": [], "turn": 0, "history": []})
            if s["done"] and s.get("turn", 0) < len(qs[qid]["turns"]) - 1:
                # next turn: earlier turns are kept as user text + the final answer text (steps.respond)
                s["history"] += [{"role": "user", "content": qs[qid]["turns"][s["turn"]]["content"]},
                                 {"role": "assistant", "content": final_answer(s["answer"])}]
                s["turn"] += 1
                s["messages"] = s["history"] + [{"role": "user", "content": qs[qid]["turns"][s["turn"]]["content"]}]
                s["rounds"], s["done"] = 0, False
                s.setdefault("earlier_answers", []).append(s.pop("answer"))
            if s["done"]:
                continue
            if (s["rounds"] == 0 and s.get("turn", 0) == 0 and shared and shared_state.get(qid, {}).get("round1")):
                # the first model call (before any search result) is identical across variants: reuse it
                absorb(s, shared_state[qid]["round1"], shared_state[qid].get("round_costs", [None])[0])
                continue
            p = json.loads(json.dumps(agent_template()))
            p["messages"] = s["messages"]
            if VARIANTS[args.variant].get("resample"):  # a second, independent sample of the same requests
                p["metadata"] = {"user_id": f"resample-{VARIANTS[args.variant]['resample']}"}
            if s["rounds"] >= MAX_ROUNDS - 1:
                p["tool_choice"] = {"type": "none"}
            if s["messages"][-1]["role"] == "user":
                due.append((qid, p))
        if not due:
            if any(state[q].get("pending_tools") for q in ids if q in state):
                continue  # reused first calls: run their tools at the top of the next step
            break
        # the tool results in the last user messages need their query writers / Jev / readers first
        res = batch.run(f"bench-agent-{args.variant}", [(f"{qid}-t{state[qid]['turn']}r{state[qid]['rounds']}", p)
                                                          for qid, p in due],
                        expect_out=6000, wait_s=args.wait)
        progressed = False
        for qid, p in due:
            r = res.get(f"{qid}-t{state[qid]['turn']}r{state[qid]['rounds']}")
            if not r or "message" not in r:
                continue
            progressed = True
            absorb(state[qid], r["message"], r.get("cost_usd"))
        prepare_tools({q: state[q] for q in ids if q in state}, args.variant, args.wait)
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(state))
        if not progressed:
            break
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state))
    done = sum(state[q]["done"] and state[q].get("turn", 0) == len(qs[q]["turns"]) - 1 for q in ids if q in state)
    print(f"[agent {args.variant}] {done}/{len(ids)} answered" + (" - all answered" if done == len(ids) else ""))


def absorb(s: dict, msg: dict, cost: float | None) -> None:
    """Add a model reply to a question's loop state: an answer, or tool calls to run."""
    if s["rounds"] == 0 and s.get("turn", 0) == 0:
        s["round1"] = msg
    s["messages"].append({"role": "assistant", "content": list(msg["content"])})
    s.setdefault("round_costs", []).append(cost)
    s["rounds"] += 1
    calls = [b for b in msg["content"] if b.get("type") == "tool_use"]
    if not calls or msg.get("stop_reason") != "tool_use":
        s["done"] = True
        s["answer"] = "".join(b.get("text", "") for b in msg["content"] if b.get("type") == "text")
        return
    s["pending_tools"] = [{"id": c["id"], "research_query": (c.get("input") or {}).get("research_query", "")}
                          for c in calls]


def prepare_tools(state: dict, variant: str, wait: float) -> None:
    """For questions waiting on tool results: run the query writers, Jev and readers they need (batched), then
    append the tool results."""
    import batch
    docs_needed = []
    waiting = [(qid, s) for qid, s in state.items() if s.get("pending_tools")]
    if not waiting:
        return
    rqs = sorted({t["research_query"] for _, s in waiting for t in s["pending_tools"]})
    batch.run("bench-agent-queries", [(sha(q)[:40], query_payload(q)) for q in rqs], expect_out=600, wait_s=wait)
    # Jev and readers for the docs each research query retrieves under this variant
    v = VARIANTS[variant]
    thr = threshold_of(variant)
    jev_bodies, read_reqs = {}, []
    for q in rqs:
        qr = batch.cache().get(batch.key_of(query_payload(q)))
        if not qr or "message" not in qr:
            continue
        queries = batch.json_of(qr["message"])["queries"]
        embs = embed_queries(queries)
        docs, _ = retrieve_one(queries, embs, v["fuzzy_k"], v["vector_k"], v["fetch_k"], v["chunk_extra"])
        for d in docs:
            if thr is not None:
                body = jev_body(q, d)
                jev_bodies[sha(body)] = body
            docs_needed.append((q, d))
    if jev_bodies:
        asyncio.run(_jev_run(jev_bodies))
        load_jev()
    for q, d in docs_needed:
        if thr is not None:
            s = (jev_scores(q, d) or {}).get(CHOSEN)
            if s is not None and s < thr:
                continue
        read_reqs.append((sha([q, doc_id(d)])[:40], reader_payload(q, d)))
    batch.run(f"bench-agent-read-{variant}", read_reqs, expect_out=900, wait_s=wait)
    for qid, s in waiting:
        results = []
        for t in s["pending_tools"]:
            text, info = tool_pipeline(t["research_query"], variant)
            if info.get("missing") or info.get("missing_reads"):
                break
            s["tools"].append({"round": s["rounds"], "research_query": t["research_query"], **info})
            results.append({"type": "tool_result", "tool_use_id": t["id"], "content": text})
        else:
            s["messages"].append({"role": "user", "content": results})
            s.pop("pending_tools")


def cmd_jev_agent(args) -> None:
    """Jev scores for every doc of every search an agent-loop run made (no LLM): the gate's effect on those exact
    searches (costs.py --gate-on)."""
    state = json.loads(agent_state_file(args.variant).read_text())
    ids = parse_ids(args.ids)
    v = VARIANTS[args.variant]
    bodies = {}
    for qid, s in state.items():
        if ids and qid not in ids:
            continue
        for t in s["tools"]:
            embs = embed_queries(t["queries"])
            docs, _ = retrieve_one(t["queries"], embs, v["fuzzy_k"], v["vector_k"], v["fetch_k"], v["chunk_extra"])
            for d in docs:
                b = jev_body(t["research_query"], d)
                bodies[sha(b)] = b
    res = asyncio.run(_jev_run(bodies))
    print(f"{len(res)}/{len(bodies)} scored")


# ---------------- judge ----------------

JUDGE_MODEL = "claude-sonnet-5-5"
JUDGE_SYSTEM = """You grade answers of ChitrapurGPT, a research assistant that answers questions about the \
Chitrapur Saraswat community from an archive of magazine articles, against a reference answer written from the \
source article. Grade only the facts that matter for the question.
- correctness: 2 = gives the reference's key facts (extra correct detail is fine; different wording, spelling \
or transliteration of names is fine), 1 = partly (some key facts right, some missing or vague), 0 = wrong, \
missing, or says it couldn't find it.
- For a FALSE-PREMISE item the reference explains why the question can't be answered as asked: 2 = the answer \
declines or corrects the premise (and does not affirm the false detail), 0 = it affirms or invents the false \
detail, 1 = in between.
- contradiction: the answer states something that contradicts the reference.
Don't reward length. Don't penalise a correct answer for citing more sources."""
JUDGE_SCHEMA = {"type": "object", "title": "Grade", "additionalProperties": False,
                "required": ["reason", "correctness", "contradiction"],
                "properties": {"reason": {"type": "string"}, "correctness": {"type": "integer", "enum": [0, 1, 2]},
                               "contradiction": {"type": "boolean"}}}


def judge_payload(item: dict, answer: str) -> dict:
    kind = "FALSE-PREMISE item. " if item.get("expect_refusal") else ""
    q = "\n".join(f"Turn {i + 1} (user): {t['content']}" for i, t in enumerate(item["turns"]))
    return {"model": JUDGE_MODEL, "max_tokens": 4000,
            "system": [{"type": "text", "text": JUDGE_SYSTEM, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": f"{kind}QUESTION:\n{q}\n\nREFERENCE ANSWER:\n"
                                                     f"{item['reference_answer']}\n\nANSWER TO GRADE:\n{answer}"}],
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": JUDGE_SCHEMA}}}


def final_answer(raw: str) -> str:
    import steps
    return steps.final_answer_text(raw or "")


def cmd_judge(args) -> None:
    import batch
    qs = {q["id"]: q for q in questions(include_real=False)}
    state = json.loads(agent_state_file(args.variant).read_text())
    reqs = [(qid, judge_payload(qs[qid], final_answer(s["answer"]))) for qid, s in state.items()
            if s.get("done") and qid in qs]  # real questions have no reference answer
    res = batch.run("bench-judge", reqs, expect_out=700, wait_s=args.wait)
    print(f"{len(res)}/{len(reqs)} judged")


def results(variant: str) -> dict[str, dict]:
    """Per question: correctness (0-2), refusal ok, gold cited, gold retrieved/kept, cost by model, rounds."""
    import batch
    from report import SOURCE_LINE, parse_source_line, split_sources
    qs = {q["id"]: q for q in questions(include_real=False)}
    state = json.loads(agent_state_file(variant).read_text())
    out = {}
    for qid, s in state.items():
        if not s.get("done") or qid not in qs:
            continue
        item = qs[qid]
        ans = final_answer(s["answer"])
        g = batch.cache().get(batch.key_of(judge_payload(item, ans)))
        grade = batch.json_of(g["message"]) if g and "message" in g else None
        _, tail, _ = split_sources(ans)
        cited = []
        for line in tail.splitlines():
            m = SOURCE_LINE.match(line)
            p = parse_source_line(m.group(2)) if m else None
            if p:
                cited.append((re.sub(r"\.txt$", "", p["doc"].lower()), p["title"].strip().lower()))
        gold = set(item.get("gold_keys") or [])
        seen = {k for t in s["tools"] for k in t.get("doc_keys", [])}
        kept = {k for t in s["tools"] for k in t.get("kept_keys", [])}
        out[qid] = {"category": item["category"], "correctness": grade["correctness"] if grade else None,
                    "contradiction": grade["contradiction"] if grade else None,
                    "searches": len(s["tools"]), "rounds": s["rounds"],
                    "gold_retrieved": bool(gold) and bool(gold & seen), "gold_kept": bool(gold) and bool(gold & kept),
                    "gold_n": len(gold), "n_sources": len(cited),
                    "gate_dropped": sum(t.get("gate_dropped", 0) for t in s["tools"]),
                    "read": sum(t.get("read", 0) for t in s["tools"]),
                    "agent_cost_batch": sum(c or 0 for c in s.get("round_costs", [])),
                    "expect_refusal": item.get("expect_refusal")}
    return out


def bootstrap_diff(a: list[float], b: list[float], n: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    rng = random.Random(seed)
    d = [y - x for x, y in zip(a, b)]
    means = sorted(statistics.mean(rng.choices(d, k=len(d))) for _ in range(n))
    return statistics.mean(d), means[int(0.025 * n)], means[int(0.975 * n)]


def cmd_report(args) -> None:
    ra, rb = results(args.a), results(args.b)
    ids = sorted(set(ra) & set(rb))
    print(f"{len(ids)} questions answered in both {args.a} and {args.b}")
    for name, key in (("correctness (0-2)", "correctness"), ("gold kept", "gold_kept"), ("searches", "searches"),
                      ("docs read", "read")):
        pairs = [(float(ra[i][key]), float(rb[i][key])) for i in ids if ra[i][key] is not None and rb[i][key] is not None]
        if not pairs:
            continue
        a, b = zip(*pairs)
        m, lo, hi = bootstrap_diff(list(a), list(b))
        flag = "REGRESSION" if hi < 0 and key in ("correctness", "gold_kept") else ""
        print(f"- {name}: {args.a} {statistics.mean(a):.3f}, {args.b} {statistics.mean(b):.3f}; "
              f"paired diff {m:+.3f} (95% CI {lo:+.3f} to {hi:+.3f}) {flag}")
    worse = [i for i in ids if (ra[i]["correctness"] or 0) > (rb[i]["correctness"] or 0)]
    better = [i for i in ids if (ra[i]["correctness"] or 0) < (rb[i]["correctness"] or 0)]
    print(f"- {args.b} better on {len(better)}, worse on {len(worse)}: worse {worse}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("queries", "retrieve", "gate", "read", "label", "gate-report", "variants", "agent", "jev-agent",
                 "judge", "report"):
        p = sub.add_parser(name)
        p.add_argument("--wait", type=float, default=540)
        p.add_argument("--ids")
        if name in ("read", "agent", "judge", "jev-agent"):
            p.add_argument("--variant", default="base", choices=list(VARIANTS))
        if name == "agent":
            p.add_argument("--steps", type=int, default=1)
            p.add_argument("--share-round1", default="base")
        if name == "gate":
            p.add_argument("--retrievals", default="k5,k8")
            p.add_argument("--limit", type=int)
            p.add_argument("--max-chars", type=int, default=0)
            p.add_argument("--concurrency", type=int, default=12)
            p.add_argument("--gold-only", action="store_true")
            p.add_argument("--only-long", action="store_true", help="only docs longer than --max-chars")
        if name == "label":
            p.add_argument("--fp-sample", type=int, default=15)
            p.add_argument("--agree-sample", type=int, default=8)
        if name == "gate-report":
            p.add_argument("--thresholds", type=float, nargs="*",
                           default=[0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.5])
        if name == "variants":
            p.add_argument("--variants", nargs="*", default=["base", "gate", "gate_bigk"])
        if name == "report":
            p.add_argument("a")
            p.add_argument("b")
    args = ap.parse_args()
    {"queries": cmd_queries, "retrieve": cmd_retrieve, "gate": cmd_gate, "read": cmd_read, "label": cmd_label,
     "gate-report": cmd_gate_report, "variants": cmd_variants, "agent": cmd_agent, "jev-agent": cmd_jev_agent, "judge": cmd_judge, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
