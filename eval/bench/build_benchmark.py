"""Build the QA benchmark: questions with reference answers and gold articles, generated from sampled corpus
articles by Claude Sonnet (Message Batches, half price) and checked by code and by Claude Haiku.

  python eval/bench/build_benchmark.py sample      # stratified article sample -> $CGPT_BENCH_DIR/sample.jsonl
  python eval/bench/build_benchmark.py generate    # Sonnet writes one item per sampled article (or pair)
  python eval/bench/build_benchmark.py check       # quote check in code + Haiku answerability check
  python eval/bench/build_benchmark.py write       # -> $CGPT_BENCH_DIR/benchmark_v1.jsonl + eval/bench/manifest.json

Item types (strata): fact, number_date, needle (a detail from the second half of a long article), name_variant
(a person or place spelt the way a user might type it), multi (needs two articles), false_premise (must be declined
or corrected), followup (two turns). Articles are stratified by collection, Sunbeam decade and length; garbled
legacy-font pages, contents pages and very short articles are skipped.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter

import common  # noqa: F401  (sys.path)
from common import DATA, HERE, local_db, read_jsonl, sha, write_jsonl

import psycopg  # noqa: E402
from rapidfuzz import fuzz  # noqa: E402

import batch  # noqa: E402

SAMPLE = DATA / "sample.jsonl"
GENERATED = DATA / "generated.jsonl"
CHECKED = DATA / "checked.jsonl"
BENCH = DATA / "benchmark_v1.jsonl"
MANIFEST = HERE / "manifest.json"
VERSION = "v1"
GEN_MODEL = "claude-sonnet-5-5"
CHECK_MODEL = "claude-haiku-5-5"
SEED = 20261130
MAX_ARTICLE_CHARS = 14_000
MAX_NEEDLE_CHARS = 24_000

# How many items of each type to draw (before checks drop some).
PLAN = {"fact": 40, "number_date": 22, "needle": 20, "name_variant": 16, "multi": 14, "false_premise": 14,
        "followup": 10, "yt_fact": 6, "web_fact": 9}

_WEIRD = re.compile(r"[\^#@<>{}|~\\]|[a-z][A-Z]|[A-Za-z]\d|\d[A-Za-z]{2}")
_NO_VOWEL = re.compile(r"^[b-df-hj-np-tv-zB-DF-HJ-NP-TV-Z]{4,}$")


def garbled_share(text: str) -> float:
    toks = text.split()
    if not toks:
        return 1.0
    return sum(bool(_WEIRD.search(t) or _NO_VOWEL.match(t.strip(".,;:!?\"'()"))) for t in toks) / len(toks)


def decade(meta: dict) -> str | None:
    m = re.search(r"(\d{4})", str(meta.get("source") or ""))
    return f"{m.group(1)[:3]}0s" if m else None


def length_bucket(n: int) -> str:
    return "short" if n < 3000 else "medium" if n < 9000 else "long"


def load_articles(db: str) -> list[dict]:
    with psycopg.connect(db) as conn:
        rows = conn.execute("SELECT id, kb_id, content, metadata FROM kb_article").fetchall()
    out = []
    for aid, kb_id, content, meta in rows:
        if kb_id not in ("sunbeam", "youtube", "scm-website"):
            continue
        n = len(content)
        title = str(meta.get("title") or "")
        if n < 700 or garbled_share(content[:6000]) > 0.06:
            continue
        if re.search(r"(?i)contents|index|donation|donors|obituar|matrimon|crossword|classified|subscription",
                     title):
            continue
        out.append({"id": aid, "kb_id": kb_id, "chars": n, "decade": decade(meta) if kb_id == "sunbeam" else None,
                    "length": length_bucket(n), "title": title})
    return out


def cmd_sample(args) -> None:
    db = local_db()
    arts = load_articles(db)
    rng = random.Random(SEED)
    rng.shuffle(arts)
    used: set[str] = set()
    picks = []

    def take(pool, n, typ, **extra):
        got = 0
        for a in pool:
            if got >= n:
                break
            if a["id"] in used:
                continue
            used.add(a["id"])
            picks.append({"type": typ, "articles": [a["id"]], "kb_id": a["kb_id"], "decade": a["decade"],
                          "length": a["length"], **extra})
            got += 1

    sun = [a for a in arts if a["kb_id"] == "sunbeam"]
    decades = sorted({a["decade"] for a in sun if a["decade"]})
    by_dec = {d: [a for a in sun if a["decade"] == d] for d in decades}

    def spread(typ, n, pred):
        """n items spread evenly over the decades (round robin), articles matching pred."""
        pools = {d: [a for a in by_dec[d] if pred(a)] for d in decades}
        i = 0
        while sum(p["type"] == typ for p in picks) < n and any(pools.values()):
            d = decades[i % len(decades)]
            before = len(picks)
            take(pools[d], 1, typ)
            if len(picks) == before:
                pools[d] = []
            i += 1

    spread("fact", PLAN["fact"], lambda a: a["length"] in ("short", "medium") or a["chars"] < 14000)
    spread("number_date", PLAN["number_date"], lambda a: a["chars"] < 14000)
    spread("needle", PLAN["needle"], lambda a: a["length"] == "long")
    spread("name_variant", PLAN["name_variant"], lambda a: a["chars"] < 14000)
    spread("false_premise", PLAN["false_premise"], lambda a: a["chars"] < 14000)
    spread("followup", PLAN["followup"], lambda a: 2500 < a["chars"] < 14000)
    take([a for a in arts if a["kb_id"] == "youtube" and a["chars"] > 900], PLAN["yt_fact"], "fact")
    take([a for a in arts if a["kb_id"] == "scm-website" and 1200 < a["chars"] < 14000], PLAN["web_fact"], "fact")

    # multi: a seed article and a nearest neighbour (by embedding) from a different issue
    seeds = [a for a in sun if 1500 < a["chars"] < 9000 and a["id"] not in used]
    with psycopg.connect(db) as conn:
        n_multi = 0
        for a in seeds:
            if n_multi >= PLAN["multi"]:
                break
            rows = conn.execute(
                "SELECT b.id, b.metadata->>'source', length(b.content) FROM kb_article b, "
                "(SELECT embedding, metadata->>'source' AS src FROM kb_article WHERE id = %s) s "
                "WHERE b.kb_id = 'sunbeam' AND b.metadata->>'source' <> s.src "
                "ORDER BY b.embedding <#> s.embedding LIMIT 6", (a["id"],)).fetchall()
            ok = [r for r in rows[1:] if r[0] not in used and 1000 < r[2] < 9000]
            if not ok:
                continue
            b = ok[0]
            used.update([a["id"], b[0]])
            picks.append({"type": "multi", "articles": [a["id"], b[0]], "kb_id": "sunbeam", "decade": a["decade"],
                          "length": a["length"]})
            n_multi += 1
    for i, p in enumerate(picks):
        p["item"] = f"{VERSION}-{i:03d}"
    write_jsonl(SAMPLE, picks)
    print(f"{len(arts)} usable articles; sampled {len(picks)} items -> {SAMPLE}")
    print(Counter(p["type"] for p in picks), Counter(p["kb_id"] for p in picks), Counter(p["decade"] for p in picks))


# ---------------- generation ----------------

SYSTEM = """You write test questions for ChitrapurGPT, a research assistant that answers questions about the \
Chitrapur Saraswat community from an archive of about 11,000 documents: articles of the magazine "The Chitrapur \
Sunbeam" (1954 onwards), descriptions of the Chitrapur Math's YouTube videos, and pages of the Chitrapur Math \
website. Its users are community members asking in English, usually briefly.

Rules for every item:
- The question must sound like a real user's question and be self-contained: never say "the article", "this \
text", "the author" or "according to the document". Name the people, places, events, festivals or years needed \
for someone to find the answer among 11,000 documents.
- Prefer a specific fact. Avoid questions whose answer is generic, or that hundreds of documents would answer \
(e.g. "Who is the guru of the community?").
- reference_answer: 1-3 sentences with only facts stated in the given document(s); include the key name, number \
or date.
- evidence_quotes: copy verbatim (exact characters, including spelling and diacritics) the shortest passage(s) of \
at most 300 characters each that support the reference answer.
- If the document is unusable for this (garbled characters, a contents page, a bare list of names or donors, a \
notice with no substance, mostly not in English), set usable to false and leave the other fields empty.
- Fill every field; use "" for fields that don't apply to this item type."""

TYPES = {
    "fact": "Write one question about a specific fact (who, what, where, why or how) stated in the document.",
    "number_date": "Write one question whose answer is a number, a date or a year stated in the document (when "
                   "something happened, how many, how much, how long).",
    "needle": "The document is long. Write one question about a specific detail that appears only AFTER the marker "
              "<<<SECOND HALF>>> (not in the title, the summary or the first half), so that finding it means "
              "reading deep into the document.",
    "name_variant": "Write one question about a person or a place with an Indian name in the document, but spell "
                    "that name in the question the way a user might type it differently from the document (another "
                    "common romanisation, with or without diacritics, a doubled or dropped vowel, e.g. Shirali / "
                    "Shiraali, Parijñānāśram / Parijnanashram / Parijnanashrama, Swamiji / Swameeji, Mangalore / "
                    "Mangaluru, Anandashram / Anandaashram). In name_variant write '<document spelling> -> "
                    "<question spelling>'.",
    "false_premise": "Write one question that sounds like it is about this document's subject but rests on a false "
                     "or unsupported premise, so that the right response is to say the knowledge base doesn't "
                     "support it (and, if the document says otherwise, to correct it). For example attribute an "
                     "event to the wrong person, place or year, or ask about a plausible-sounding detail that you "
                     "invent and that the document does not contain. It must not be something a community magazine "
                     "is likely to have recorded elsewhere. reference_answer: what a careful assistant should say "
                     "(that this isn't recorded / the premise is wrong, plus the correct fact from the document if "
                     "there is one). answer_kind is refusal.",
    "followup": "Write a first question answerable from the document (in question), and a follow-up "
                "(followup_question) that only makes sense after the first because it refers back to it ('he', "
                "'she', 'it', 'that', 'there', 'what else'), answerable from the same document with a different fact. "
                "Also give the follow-up rewritten as a self-contained question (standalone_followup). "
                "reference_answer and evidence_quotes are for the follow-up.",
    "multi": "You are given TWO documents. Write one question whose complete answer needs facts from BOTH documents "
             "(compare them, combine them, or trace a person, place or event across both). Give evidence quotes "
             "from both. If no natural question needs both documents, set usable to false.",
}

SCHEMA = {
    "type": "object", "title": "BenchItem", "additionalProperties": False,
    "required": ["usable", "question", "reference_answer", "evidence_quotes", "answer_kind", "followup_question",
                 "standalone_followup", "name_variant", "notes"],
    "properties": {
        "usable": {"type": "boolean"},
        "question": {"type": "string"},
        "reference_answer": {"type": "string"},
        "evidence_quotes": {"type": "array", "items": {"type": "string"}},
        "answer_kind": {"type": "string", "enum": ["fact", "number_or_date", "person_or_place", "list",
                                                   "explanation", "refusal"]},
        "followup_question": {"type": "string"},
        "standalone_followup": {"type": "string"},
        "name_variant": {"type": "string"},
        "notes": {"type": "string", "description": "anything a grader should know (optional)"},
    },
}


def article_rows(db: str, ids: list[str]) -> dict[str, tuple]:
    with psycopg.connect(db) as conn:
        rows = conn.execute("SELECT id, kb_id, content, metadata FROM kb_article WHERE id = ANY(%s)",
                            (ids,)).fetchall()
    return {r[0]: r for r in rows}


def render_article(row, typ: str, label: str = "DOCUMENT") -> str:
    _, kb_id, content, meta = row
    head = {k: meta.get(k) for k in ("title", "source", "published_date", "author", "summary", "url")
            if meta.get(k) not in (None, "", "Unknown")}
    if typ == "needle":
        content = content[:MAX_NEEDLE_CHARS]
        mid = len(content) // 2
        cut = content.rfind("\n", 0, mid)
        cut = cut if cut > mid * 0.6 else mid
        content = content[:cut] + "\n<<<SECOND HALF>>>\n" + content[cut:]
    else:
        content = content[:MAX_NEEDLE_CHARS if typ == "needle-check" else MAX_ARTICLE_CHARS]
    return f"<{label}>\n{json.dumps(head, ensure_ascii=False)}\n\n{content}\n</{label}>"


def gen_params(pick: dict, rows: dict) -> dict:
    typ = pick["type"]
    if typ == "multi":
        body = "\n\n".join(render_article(rows[a], typ, f"DOCUMENT_{i + 1}") for i, a in enumerate(pick["articles"]))
    else:
        body = render_article(rows[pick["articles"][0]], typ)
    return {"model": GEN_MODEL, "max_tokens": 6000,
            "system": [{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": f"Item type: {typ}. {TYPES[typ]}\n\n{body}"}],
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}}}


def cmd_generate(args) -> None:
    db = local_db()
    picks = read_jsonl(SAMPLE)
    if args.limit:
        picks = picks[: args.limit]
    rows = article_rows(db, sorted({a for p in picks for a in p["articles"]}))
    reqs = [(p["item"], gen_params(p, rows)) for p in picks]
    res = batch.run("bench-generate", reqs, expect_out=1500, wait_s=args.wait)
    out = []
    for p in picks:
        r = res.get(p["item"])
        if not r or "message" not in r:
            continue
        try:
            item = batch.json_of(r["message"])
        except json.JSONDecodeError:
            item = None
        out.append({**p, "gen": item, "gen_usage": r["message"].get("usage"), "gen_cost_usd": r.get("cost_usd")})
    write_jsonl(GENERATED, out)
    cost = sum(o["gen_cost_usd"] or 0 for o in out)
    print(f"{len(out)}/{len(picks)} generated (${cost:.3f}); usable {sum(bool(o['gen'] and o['gen']['usable']) for o in out)}")


# ---------------- checks ----------------

CHECK_SYSTEM = """You check test items for a question-answering benchmark over a community magazine archive. You \
get a document (or two), a user question, and a reference answer. Answer strictly."""

CHECK_SCHEMA = {
    "type": "object", "title": "ItemCheck", "additionalProperties": False,
    "required": ["self_contained", "answerable_from_documents", "reference_correct", "unambiguous", "problem"],
    "properties": {
        "self_contained": {"type": "boolean", "description": "understandable without seeing the document: no "
                                                             "'the article', names the subject"},
        "answerable_from_documents": {"type": "boolean",
                                      "description": "for a false-premise item: true if the documents show the "
                                                     "premise is false or unsupported"},
        "reference_correct": {"type": "boolean", "description": "the reference answer is supported by the documents"},
        "unambiguous": {"type": "boolean", "description": "a single clear answer is expected"},
        "problem": {"type": "string", "description": "short reason if any check fails, else ''"},
    },
}


def quote_found(quote: str, text: str) -> bool:
    """Verbatim (whitespace-insensitive), nearly verbatim, or (the old archive's two-column pages are often
    interleaved line by line, so a sentence comes out in pieces) at least 90% of its words in the article."""
    q = re.sub(r"\s+", " ", quote).strip()
    t = re.sub(r"\s+", " ", text)
    if not q:
        return False
    if q in t or fuzz.partial_ratio(q.lower(), t.lower()) >= 90:
        return True
    words = [w for w in re.findall(r"\w+", q.lower()) if len(w) > 2]
    have = set(re.findall(r"\w+", t.lower()))
    return bool(words) and sum(w in have for w in words) / len(words) >= 0.9


def cmd_check(args) -> None:
    db = local_db()
    gen = [g for g in read_jsonl(GENERATED) if g.get("gen") and g["gen"].get("usable")]
    rows = article_rows(db, sorted({a for g in gen for a in g["articles"]}))
    reqs = []
    for g in gen:
        it = g["gen"]
        texts = [rows[a][2] for a in g["articles"]]
        quotes = it.get("evidence_quotes") or []
        g["quotes_found"] = [any(quote_found(q, t) for t in texts) for q in quotes]
        q = it["question"] if g["type"] != "followup" else (
            f"(turn 1) {it['question']}\n(turn 2, graded) {it['followup_question']}")
        docs = "\n\n".join(render_article(rows[a], "needle-check" if g["type"] == "needle" else "fact",
                                          f"DOCUMENT_{i + 1}") for i, a in enumerate(g["articles"]))
        kind = "This is a FALSE-PREMISE item: the right response declines or corrects the premise." \
            if g["type"] == "false_premise" else ""
        reqs.append((g["item"], {
            "model": CHECK_MODEL, "max_tokens": 3000,
            "system": CHECK_SYSTEM,
            "messages": [{"role": "user", "content": f"{docs}\n\nQUESTION: {q}\n\nREFERENCE ANSWER: "
                                                      f"{it['reference_answer']}\n{kind}"}],
            "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": CHECK_SCHEMA}}}))
    res = batch.run("bench-check", reqs, expect_out=600, wait_s=args.wait)
    for g in gen:
        r = res.get(g["item"])
        g["check"] = batch.json_of(r["message"]) if r and "message" in r else None
        c = g["check"] or {}
        g["passed"] = bool(c) and all(c.get(k) for k in ("self_contained", "answerable_from_documents",
                                                          "reference_correct", "unambiguous")) and (
            g["type"] == "false_premise" or (g["quotes_found"] and all(g["quotes_found"])))
    write_jsonl(CHECKED, gen)
    print(f"{sum(g['passed'] for g in gen)}/{len(gen)} passed;",
          Counter((g["type"], g["passed"]) for g in gen))


# ---------------- write ----------------

def doc_key(meta: dict) -> str:
    """Identifies an article from a retrieved Document's metadata (fuzzy hits and vector hits format numbers
    differently): source, title, start page, url."""
    def page(p):
        try:
            return str(int(float(p)))
        except (TypeError, ValueError):
            return ""  # None, "Unknown"
    return sha([str(meta.get("source") or ""), str(meta.get("title") or ""), page(meta.get("start_page")),
                str(meta.get("url") or "")])[:16]


def cmd_write(args) -> None:
    import kb
    db = local_db()
    checked = [g for g in read_jsonl(CHECKED) if g["passed"]]
    rows = article_rows(db, sorted({a for g in checked for a in g["articles"]}))
    items = []
    for g in checked:
        it = g["gen"]
        turns = [{"content": it["question"]}]
        if g["type"] == "followup":
            turns.append({"content": it["followup_question"]})
        items.append({
            "id": g["item"], "source": "bench", "category": g["type"], "kb_id": g["kb_id"], "decade": g["decade"],
            "length": g["length"], "turns": turns,
            "research_query": it["standalone_followup"] if g["type"] == "followup" else it["question"],
            "reference_answer": it["reference_answer"], "evidence_quotes": it["evidence_quotes"],
            "answer_kind": it["answer_kind"], "name_variant": it.get("name_variant") or "",
            "expect_refusal": g["type"] == "false_premise",
            "gold_articles": g["articles"],
            "gold_keys": [doc_key(kb.doc_metadata(rows[a][3])) for a in g["articles"]],
        })
    write_jsonl(BENCH, items)
    manifest = {
        "version": VERSION, "seed": SEED, "generator": GEN_MODEL, "checker": CHECK_MODEL, "n": len(items),
        "data_file": f"$CGPT_BENCH_DIR/{BENCH.name}", "sha256": sha(items),
        "counts": {"type": Counter(i["category"] for i in items), "kb": Counter(i["kb_id"] for i in items),
                   "decade": Counter(i["decade"] for i in items if i["decade"]),
                   "length": Counter(i["length"] for i in items)},
        "items": [{"id": i["id"], "category": i["category"], "kb_id": i["kb_id"], "decade": i["decade"],
                   "length": i["length"], "turns": len(i["turns"]), "expect_refusal": i["expect_refusal"],
                   "question_sha12": sha(i["turns"])[:12], "gold_article_sha12": [sha(a)[:12] for a in i["gold_articles"]]}
                  for i in items],
    }
    MANIFEST.write_text(json.dumps(manifest, indent=1, default=dict) + "\n")
    print(f"wrote {len(items)} items -> {BENCH}; manifest {MANIFEST.relative_to(HERE.parents[1])}")
    print(manifest["counts"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["sample", "generate", "check", "write"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--wait", type=float, default=540, help="seconds to wait for a batch before exiting")
    args = ap.parse_args()
    {"sample": cmd_sample, "generate": cmd_generate, "check": cmd_check, "write": cmd_write}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
