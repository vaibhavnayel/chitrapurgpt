"""Cost per question and per month, by model, for benchmark variants, from what the runs actually used.

  python eval/bench/costs.py --variants base gate             # agent-loop runs (bench.py agent)
  python eval/bench/costs.py --variants base gate --volume 10 # also at 10x today's traffic

Every model call in the runs is costed at list price (the batch runs bill half; production doesn't use batches):
the agent's model calls (Sonnet), the query writer (Sonnet), the readers (Haiku) and Jev, whose single-question
request is the measured four-question request minus bench.FOUR_Q_OFFSET tokens. Monthly figures use production
traffic over the 12 weeks to 29 Nov 2026 (Chainlit's Step table, read-only): 113 user messages and 333 searches,
i.e. 40.8 messages and 120.3 searches a month.
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict

import common  # noqa: F401
import bench
import batch
from common import sha
from pricing import BATCH_DISCOUNT

WEEKS = 12
MESSAGES, SEARCHES = 113, 333
PER_MONTH = 52 / 12 / WEEKS  # weeks of data -> months


def list_price(batch_usd: float | None) -> float:
    return (batch_usd or 0.0) / BATCH_DISCOUNT


def question_costs(variant: str, ids=None, searches_of: str | None = None) -> dict[str, dict]:
    """{question: {model role: list-price $}} plus searches and docs read, re-deriving each search from the
    caches (retrieval is deterministic). searches_of: take the searches (and agent calls) of another variant's
    run and apply this variant's retrieval and gate to them (e.g. the gate on exactly base's searches)."""
    state = json.loads(bench.agent_state_file(searches_of or variant).read_text())
    bench.load_jev()
    thr = bench.threshold_of(variant)
    v = bench.VARIANTS[variant]
    out = {}
    for qid, s in state.items():
        if ids and qid not in ids or not s.get("done"):
            continue
        c = defaultdict(float)
        c["agent (Sonnet)"] = sum(list_price(x) for x in s.get("round_costs") or [])
        n_read = n_ret = 0
        for t in s["tools"]:
            q = t["research_query"]
            qr = batch.cache().get(batch.key_of(bench.query_payload(q)))
            c["query writer (Sonnet)"] += list_price(qr.get("cost_usd") if qr else 0)
            embs = bench.embed_queries(t["queries"])
            docs, _ = bench.retrieve_one(t["queries"], embs, v["fuzzy_k"], v["vector_k"], v["fetch_k"], v["chunk_extra"])
            n_ret += len(docs)
            for d in docs:
                if thr is not None:
                    r = bench._JEV.get(sha(bench.jev_body(q, d)))
                    tok = ((r or {}).get("usage") or {}).get("input_tokens") or 0
                    c["relevance gate (Jev)"] += max(tok - bench.FOUR_Q_OFFSET[bench.CHOSEN], 0) * bench.JEV_LIST / 1e6
                    js = bench.jev_scores(q, d)
                    if js is not None and js[bench.CHOSEN] < thr:
                        continue
                rr = batch.cache().get(batch.key_of(bench.reader_payload(q, d)))
                c["readers (Haiku)"] += list_price(rr.get("cost_usd") if rr else 0)
                n_read += 1
        out[qid] = {"costs": dict(c), "searches": len(s["tools"]), "retrieved": n_ret, "read": n_read,
                    "rounds": s["rounds"]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="*", default=["base", "gate"])
    ap.add_argument("--ids")
    ap.add_argument("--volume", type=float, nargs="*", default=[1, 10])
    ap.add_argument("--gate-on-searches-of", nargs="*", help="variant:source, e.g. gate:base")
    args = ap.parse_args()
    ids = bench.parse_ids(args.ids)
    res = {v: question_costs(v, ids) for v in args.variants}
    for v in args.gate_on_searches_of or []:  # e.g. "gate:base": the gate applied to base's own searches
        gv, src = v.split(":")
        res[f"{gv} on {src}'s searches"] = question_costs(gv, ids, searches_of=src)
    common_ids = sorted(set.intersection(*(set(r) for r in res.values())))
    print(f"{len(common_ids)} questions answered in every variant: {', '.join(common_ids)}\n")
    roles = ["agent (Sonnet)", "query writer (Sonnet)", "readers (Haiku)", "relevance gate (Jev)"]
    print("| variant | searches / question | docs retrieved / search | docs read / search | "
          + " | ".join(f"{r} $/q" for r in roles) + " | total $/q | readers + Jev $/search |")
    print("|---|---|---|---|" + "---|" * len(roles) + "---|---|")
    summary = {}
    for v, r in res.items():
        rows = [r[i] for i in common_ids]
        n_s = sum(x["searches"] for x in rows) or 1
        per_q = {role: statistics.mean(x["costs"].get(role, 0) for x in rows) for role in roles}
        total = sum(per_q.values())
        read_jev = sum(x["costs"].get("readers (Haiku)", 0) + x["costs"].get("relevance gate (Jev)", 0)
                       for x in rows) / n_s
        sonnet_per_msg = per_q["agent (Sonnet)"] + per_q["query writer (Sonnet)"]
        summary[v] = {"per_q": per_q, "total": total, "read_jev_per_search": read_jev,
                      "sonnet_per_q": sonnet_per_msg, "searches_per_q": n_s / len(rows),
                      "qwriter_per_search": sum(x["costs"].get("query writer (Sonnet)", 0) for x in rows) / n_s,
                      "agent_per_q": per_q["agent (Sonnet)"]}
        print(f"| {v} | {n_s / len(rows):.2f} | {sum(x['retrieved'] for x in rows) / n_s:.1f} | "
              f"{sum(x['read'] for x in rows) / n_s:.1f} | " + " | ".join(f"{per_q[k]:.4f}" for k in roles)
              + f" | {total:.4f} | {read_jev:.4f} |")
    m_msgs, m_search = MESSAGES * PER_MONTH, SEARCHES * PER_MONTH
    print(f"\nMonthly, at production's {m_msgs:.1f} messages and {m_search:.1f} searches a month (x volume); "
          f"agent cost per message and query writer + readers + Jev per search from the runs above:")
    print("| variant | volume | agent (Sonnet) | query writer (Sonnet) | readers + Jev | total / month |")
    print("|---|---|---|---|---|---|")
    for v, s in summary.items():
        for vol in args.volume:
            a = s["agent_per_q"] * m_msgs * vol
            qw = s["qwriter_per_search"] * m_search * vol
            rj = s["read_jev_per_search"] * m_search * vol
            print(f"| {v} | {vol:g}x | ${a:.2f} | ${qw:.2f} | ${rj:.2f} | ${a + qw + rj:.2f} |")


if __name__ == "__main__":
    main()
