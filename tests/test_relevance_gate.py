"""Offline tests for the Jev relevance gate (relevance_gate.py) and its place in steps.contextualize_docs.
A fake Decisions endpoint (httpx.MockTransport) stands in for OpenRouter: no network, no keys.

  .venv/bin/python -m pytest tests/test_relevance_gate.py -q
"""
import asyncio
import json
import re

import httpx
import pytest

from fakes import KB, FakeStructured  # before steps: a tiny in-memory knowledge base

import steps  # noqa: E402
import relevance_gate as rg  # noqa: E402
from test_agent import chainlit_context, passages_for  # noqa: E402
from instrument import steps_from_events  # noqa: E402

REAL_CLIENT = httpx.AsyncClient
JEV = rg.Settings(mode=rg.JEV, threshold=0.3, ab=1.0, timeout=0.5, deadline=3.0)


def fake_jev(scores: dict, calls: list | None = None):
    """A Decisions endpoint: the noul for an article is scores[title] (a float), or an HTTP status to return (int),
    or a list of those consumed one per attempt, or "hang" (sleeps past the timeout)."""
    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        title = body["state"]["article"]["title"]
        if calls is not None:
            calls.append(body)
        s = scores[title]
        if isinstance(s, list):
            s = s.pop(0)
        if s == "hang":
            await asyncio.sleep(5)
        if isinstance(s, int) and not isinstance(s, bool) and s >= 100:
            return httpx.Response(s, json={"error": "fake"})
        return httpx.Response(200, json={"model": "typesafe/jev-1.14-20261014",
                                         "answers": {rg.QUESTION_ID: {"type": "noul", "noul": s}},
                                         "usage": {"input_tokens": 100, "cost": 0.0000042}})
    return REAL_CLIENT(transport=httpx.MockTransport(handler))


@pytest.fixture(autouse=True)
def key(monkeypatch):
    monkeypatch.setenv("CGPT_RELEVANCE_API_KEY", "test-key")
    monkeypatch.setattr(steps, "reader_llm", lambda: FakeStructured(passages_for))  # never a real model
    rg._semaphores.clear()
    steps._reader_semaphores.clear()


def run(coro):
    return asyncio.run(coro)


def titles(docs):
    return [d.metadata["title"] for d in docs]


# ---------- the gate on its own ----------

def test_off_makes_no_request_and_keeps_everything():
    calls = []
    res = run(rg.filter_docs(KB, "rathotsava", settings=rg.Settings(), client=fake_jev({}, calls)))
    assert res.arm == rg.OFF and res.docs == KB and calls == []


def test_threshold_keeps_order_and_records_scores():
    calls = []
    scores = {"Shri Chitrapur Rathotsava": 0.97, "Kojagiri": 0.02, "Hari Jagara": 0.3}
    res = run(rg.filter_docs(KB, "When is the rathotsava?", settings=JEV, client=fake_jev(scores, calls)))
    assert titles(res.docs) == ["Shri Chitrapur Rathotsava", "Hari Jagara"]  # >= threshold kept, in order
    assert res.scores == [0.97, 0.02, 0.3] and res.errors == 0
    assert res.input_tokens == 300 and res.cost_usd == pytest.approx(3 * 0.0000042)
    s = res.summary(len(KB))
    assert (s["docs_in"], s["docs_kept"], s["docs_dropped"], s["arm"]) == (3, 2, 1, "jev")
    body = calls[0]
    assert body["model"] == "typesafe/jev-1.14"  # a pinned version, not an alias
    assert body["state"]["user_question"] == "When is the rathotsava?"
    assert set(body["state"]["article"]) == {"title", "source", "published_date", "summary", "text"}
    assert body["questions"] == {rg.QUESTION_ID: rg.QUESTION}


def test_max_chars_truncates_the_article_text():
    calls = []
    s = rg.Settings(mode=rg.JEV, threshold=0.3, max_chars=10)
    run(rg.filter_docs(KB[:1], "q", settings=s, client=fake_jev({"Shri Chitrapur Rathotsava": 0.9}, calls)))
    assert calls[0]["state"]["article"]["text"] == KB[0].page_content[:10] + " [...]"


def test_fail_open_on_errors_with_one_retry():
    calls = []
    scores = {"Shri Chitrapur Rathotsava": [500, 500],  # fails twice: read anyway
              "Kojagiri": [429, 0.01],                  # rate-limited once, then answered: dropped
              "Hari Jagara": [400]}                     # a bad request isn't retried: read anyway
    res = run(rg.filter_docs(KB, "q", settings=JEV, client=fake_jev(scores, calls)))
    assert titles(res.docs) == ["Shri Chitrapur Rathotsava", "Hari Jagara"]
    assert res.scores == [None, 0.01, None] and res.errors == 2
    assert len(calls) == 2 + 2 + 1


def test_fail_open_on_timeouts_and_the_deadline():
    s = rg.Settings(mode=rg.JEV, threshold=0.5, timeout=0.05, deadline=0.5)
    scores = {"Shri Chitrapur Rathotsava": "hang", "Kojagiri": 0.0, "Hari Jagara": 0.0}
    res = run(rg.filter_docs(KB, "q", settings=s, client=fake_jev(scores)))
    assert titles(res.docs) == ["Shri Chitrapur Rathotsava"] and res.errors == 1
    s = rg.Settings(mode=rg.JEV, threshold=0.5, timeout=10, deadline=0.2)  # the whole gate's deadline
    res = run(rg.filter_docs(KB, "q", settings=s, client=fake_jev(scores)))
    assert titles(res.docs) == ["Shri Chitrapur Rathotsava"] and res.wall_s < 1.5


def test_no_key_reads_everything(monkeypatch):
    for var in ("CGPT_RELEVANCE_API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    calls = []
    res = run(rg.filter_docs(KB, "q", settings=JEV, client=fake_jev({}, calls)))
    assert res.docs == KB and calls == [] and res.errors == 3


def test_key_falls_back_to_the_openrouter_embeddings_key(monkeypatch):
    for var in ("CGPT_RELEVANCE_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "or-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    assert rg.api_key() is None  # a real OpenAI key is never sent to OpenRouter
    monkeypatch.setenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
    assert rg.api_key() == "or-key"


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("CGPT_RELEVANCE_GATE", "JEV")
    monkeypatch.setenv("CGPT_RELEVANCE_THRESHOLD", "0.2")
    monkeypatch.setenv("CGPT_RELEVANCE_AB", "0.5")
    s = rg.Settings.from_env()
    assert (s.mode, s.threshold, s.ab, s.model) == ("jev", 0.2, 0.5, "typesafe/jev-1.14")
    monkeypatch.setenv("CGPT_RELEVANCE_GATE", "maybe")
    assert rg.Settings.from_env().mode == rg.OFF
    monkeypatch.delenv("CGPT_RELEVANCE_GATE")
    assert rg.Settings.from_env().mode == rg.OFF  # off unless switched on


# ---------- A/B arms ----------

def test_ab_arms_are_sticky_and_split_by_the_fraction():
    half = rg.Settings(mode=rg.JEV, ab=0.5)
    ids = [f"thread-{i}" for i in range(4000)]
    arms = [rg.arm(t, half) for t in ids]
    assert arms == [rg.arm(t, half) for t in ids]  # same thread, same arm, every time
    share = arms.count(rg.JEV) / len(arms)
    assert 0.46 < share < 0.54 and set(arms) == {rg.JEV, rg.CONTROL}
    # Raising the fraction only moves control chats into the gate arm.
    more = rg.Settings(mode=rg.JEV, ab=0.8)
    assert all(rg.arm(t, more) == rg.JEV for t, a in zip(ids, arms) if a == rg.JEV)
    assert rg.arm("x", rg.Settings(mode=rg.JEV, ab=0.0)) == rg.CONTROL
    assert rg.arm("x", rg.Settings(mode=rg.JEV, ab=1.0)) == rg.JEV
    assert rg.arm("x", rg.Settings(mode=rg.OFF, ab=1.0)) == rg.OFF


def test_control_arm_makes_no_request():
    calls = []
    ctl = rg.Settings(mode=rg.JEV, ab=0.5)
    tid = next(f"t{i}" for i in range(100) if rg.arm(f"t{i}", ctl) == rg.CONTROL)
    res = run(rg.filter_docs(KB, "q", thread_id=tid, settings=ctl, client=fake_jev({}, calls)))
    assert res.arm == rg.CONTROL and res.docs == KB and calls == []


# ---------- inside the search tool ----------

def test_contextualize_docs_reads_only_the_docs_that_pass(monkeypatch):
    read = []

    def reader(messages):
        read.append(re.search(r"\d+\. (.*)\n", messages[-1].content).group(1))
        return passages_for(messages)

    monkeypatch.setattr(steps, "reader_llm", lambda: FakeStructured(reader))
    monkeypatch.setattr(rg, "SETTINGS", JEV)
    scores = {"Shri Chitrapur Rathotsava": 0.9, "Kojagiri": 0.1, "Hari Jagara": 0.8}
    monkeypatch.setattr(rg, "new_client", lambda: fake_jev(scores))

    async def go():
        events = chainlit_context()
        out = await steps.contextualize_docs(list(KB), "rathotsava")
        return out, events

    out, events = run(go())
    assert sorted(read) == ["Hari Jagara", "Shri Chitrapur Rathotsava"]  # Kojagiri was never read
    assert titles(out) == ["Shri Chitrapur Rathotsava"]  # the reader still drops Hari Jagara (second line)
    step = next(s for s in steps_from_events(events).values() if s.get("name") == "document analysis")
    info = step["metadata"]["cgpt_relevance"]
    assert (info["arm"], info["docs_in"], info["docs_kept"], info["scores"]) == ("jev", 3, 2, [0.9, 0.1, 0.8])


def test_contextualize_docs_unchanged_when_off(monkeypatch):
    monkeypatch.setattr(rg, "SETTINGS", rg.Settings())

    def no_client():
        raise AssertionError("no request when the gate is off")

    monkeypatch.setattr(rg, "new_client", no_client)

    async def go():
        events = chainlit_context()
        return await steps.contextualize_docs(list(KB), "rathotsava"), events

    out, events = run(go())
    assert titles(out) == ["Shri Chitrapur Rathotsava", "Kojagiri"]
    step = next(s for s in steps_from_events(events).values() if s.get("name") == "document analysis")
    assert "cgpt_relevance" not in (step.get("metadata") or {})


def test_answer_records_the_arm_only_when_the_gate_is_on(monkeypatch):
    monkeypatch.setattr(rg, "SETTINGS", rg.Settings(mode=rg.JEV, ab=0.5))
    assert rg.arm(None) in (rg.JEV, rg.CONTROL)
    monkeypatch.setattr(rg, "SETTINGS", rg.Settings())
    assert rg.arm(None) == rg.OFF
