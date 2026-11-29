# Eval harness

Measures the chat stack end to end on a fixed question set: answers, citations, tool calls and search queries,
retrieved and kept documents, Chainlit steps, latency, tokens and cost. It was built to compare the current
hand-written agent with the Deep Agents rebuild (`docs/AGENT_DESIGN.md`), and works unchanged for both because it
drives `app.py`, not the stack's internals.

## How it works

- `run_eval.py` imports `app.py` and, for each question, calls its Chainlit handlers (`on_chat_start`,
  `on_message`, `on_chat_resume`) inside a Chainlit HTTP context. That's the production code path minus the
  websocket. Nothing in the app is patched.
- `instrument.RecordingEmitter` replaces Chainlit's no-op emitter. It records every step, message, streamed token and
  element the UI would receive. That gives step names and nesting, the displayed answer, time to first visible text,
  and whether the streamed text equals the saved message.
- `instrument.Collector` is a LangChain callback handler, attached to every LangChain/LangGraph run through
  langchain-core's configure hook. It records LLM calls (model, tokens incl. cache and reasoning, cost via
  `pricing.py`, latency), tool calls, retriever queries and documents. Runs are attributed to the enclosing tool even
  when `@traceable` breaks LangChain's parent chain.
- Multi-turn questions support `resume_before` (rebuild the thread the way Chainlit's data layer would and call
  `on_chat_resume`), `edit_of` (do what Chainlit's `edit_message` handler does), `command` (Exact/Fuzzy Search) and
  `files` (attachments, built the way Chainlit builds uploaded elements).
- The current stack rewrites the shared fuzzy-retriever documents (see `docs/PARITY.md` 4.9). The harness restores
  them before each question, so every question sees a freshly started process, and records how many a question
  changed (`kb_docs_mutated`).
- Every question's cost goes to `results/spend_ledger.local.jsonl`, so the API spend across all runs is
  `report.py --spend`.

## Privacy

Real user questions and all outputs stay in git-excluded `*.local.*` files:
- `real_questions.local.jsonl`, `questions.local.jsonl` and `results/*.local.jsonl` are never committed.
- `questions/real_selection.json` holds only 12-hex-char hashes of the chosen questions plus category labels.
- `questions/edge_cases.jsonl` holds questions written for the eval.

The harness unsets `DATABASE_URL`/`BUCKET_NAME` so it can never touch a real database. It sets placeholder OAuth
variables because Chainlit refuses to register `@cl.oauth_callback` without them; no one signs in.

Vector search goes to `VECTOR_DATABASE_URL`, a local copy of the `kb_article` index (see the main README). The harness
exits if it's unset or isn't on localhost, rather than silently running without vector search. Each record notes
which copy it searched (`stack.vector_db`) and the `hnsw.ef_search` used. Since Phase E the app keeps its articles
and collections in that database and adds its tables and columns there at startup (idempotent, no row rewritten), so
running the eval migrates the copy; questions are answered as a person with the default collections (Sunbeam).

Adding issues has a separate eval, `ingest_eval.py` (read → check → split on a folder of PDFs, page reads cached under
`.cache/ingest-eval/`, costs in the spend ledger as `ingest-eval`, a `--budget-usd` cap) and `ingest_report.py`
(per-issue and total numbers, old vs new knowledge base, flags; `.cache/ingest-eval/REPORT.local.md`). Both stay
in `.cache/`: the PDFs and their text aren't for the public repo.

## Running

```sh
.venv/bin/python eval/build_questions.py              # -> eval/questions.local.jsonl (30 real + 15 edge)
.venv/bin/python -m pytest eval/test_instrument.py -q # offline checks of the instrumentation
.venv/bin/python eval/run_eval.py --label baseline --out eval/results/baseline.local.jsonl \
    --skip-requires uploads --budget-usd 9.5          # options: --ids a,b --source real|edge --limit N --exclude-done
.venv/bin/python eval/report.py eval/results/baseline.local.jsonl --per-question
.venv/bin/python eval/report.py eval/results/baseline.local.jsonl eval/results/new.local.jsonl   # compare
.venv/bin/python eval/report.py --spend
.venv/bin/python eval/langsmith_traces.py --label baseline   # trace shape in the dev LangSmith project
```

Run with `--concurrency 1` (the default) when latency matters. The old stack's retrieval blocks the event loop,
so concurrent questions distort each other's timings.

**Measuring the old stack.** The pre-Deep-Agents code and its exact dependency set can be run by the same harness
from the same venv:
```sh
git archive 7a090ba | tar -x -C .cache/oldstack && echo 7a090ba > .cache/oldstack/COMMIT
uv pip install -p .venv --target .cache/olddeps -r <old freeze>     # old package versions, outside the venv
.venv/bin/python eval/run_eval.py --label baseline --app-dir .cache/oldstack --site .cache/olddeps ...
```

**Blind pairwise judge.** `judge.py A B --out ...` shows `claude-opus-5-5` each question with both answers in
random order, each next to the passages its own stack retrieved (cited ones first, 24k chars per side), and asks
for faithfulness and quality scores (1-5) and a winner. Its cost goes to the spend ledger.

`check_openai.py` makes one one-word embeddings call to check the embeddings endpoint can serve requests (it
honours `OPENAI_BASE_URL`).

`--modes answer=quick` sends the chat composer's Quick answer mode with every message (the default is Detailed,
as in the app). Records note the modes sent (`modes_sent`, `stack.modes`) and the mode each answer was saved with
(`turns[].answer_mode`).

`--no-vector` runs with fuzzy retrieval only, for when the embeddings endpoint is unreachable. Such runs are marked
`no-vector-retrieval` in `stack.eval_shims` and aren't comparable with full runs.

Superseded runs are marked in the spend ledger with a `note` (`report.py --spend` shows it).

## Environment shims (sandbox only)

`sandbox_shims.py` (used by `run_eval.py` and the E2E server) applies a shim when the environment needs it; it's
listed in each record's `stack.eval_shims`:
- `embeddings-no-local-tiktoken`: where tiktoken can't download its vocabulary, `OpenAIEmbeddings` sends query text
  instead of locally tokenized ids. The API tokenizes with the same vocabulary, so short queries embed the same.

## Metrics (`report.py`)

- **Latency:** per question and per turn, plus time to the first visible answer text.
- **Cost:** per question and per model (tokens, cache reads, reasoning tokens).
- **Search behaviour:** searches per turn; per search: queries, docs retrieved, unique docs, docs kept after
  reading, duplicate articles kept, and retrieval and reading wall time; reader calls and errors.
- **Answer extraction:** `<final_answer>` tag compliance; streamed text == saved message.
- **Citations** (turns that searched):
  - a sources block is present;
  - indices sequential from 1, with no duplicate sources;
  - every sources line matches `[n] <title>, <document> page <start>-<end>`;
  - inline references ⊆ sources, and every source cited inline;
  - every source's document, title and pages appear among the docs the agent actually saw (grounding).
- Edge cases (out-of-KB refusals, translations, follow-ups, resume, edit) are also read by hand.
- **Relevance gate** (when `CGPT_RELEVANCE_GATE=jev`): per search, docs checked and dropped, Jev tokens and cost
  (`tool_calls[].relevance_gate`, `turns[].gate_cost_usd`, and a `typesafe/jev-1.14` row in the cost per model).

## QA benchmark (`eval/bench/`)

A fixed, versioned question set over the actual corpus, and a runner whose stages cache every model call, so a
change is measured for only what it changes and a run can be replayed offline. All LLM calls go through the
Message Batches API (`bench/batch.py`: half price, results in minutes to hours); every batch's cost goes to the
spend ledger, and a batch is refused before submission if it could take total spend over `CGPT_BENCH_BUDGET_USD`
(default 4.8).

**Where the data is.** Questions, reference answers and cached outputs contain corpus text, so they never go into
git. They live in `CGPT_BENCH_DIR` (default `~/projects/dad-apps-data/cgpt-benchmark/`): `benchmark_v1.jsonl` (the
questions), `sample.jsonl` / `generated.jsonl` / `checked.jsonl` (how they were made), `cache/` (every batch result,
Jev answer and query embedding, keyed by a hash of the exact request), `runs/` (retrievals and agent-loop states)
and `REPORT.md`. The repo has the code and `bench/manifest.json`: per item its type, collection, decade, length
bucket, and hashes of the question and of the gold article ids, plus a hash of the whole file.

**The set (v1).** 127 items generated by Claude Sonnet 5.5 from 151 sampled articles and pairs, checked by code
(evidence quotes found in the article; the old archive's interleaved two-column text is matched by words) and by
Claude Haiku 5.5 (self-contained, answerable, reference correct, unambiguous): 52 single-article facts, 16
number/date, 18 needles (a detail from the second half of a long article), 12 name-spelling variants, 12
two-article questions, 12 false-premise questions that must be declined or corrected, 5 two-turn follow-ups. 113
Sunbeam (every decade 1950s-2020s), 8 Chitrapur Math website pages, 6 YouTube entries. The 30 real questions
(`questions.local.jsonl`) are used too, without reference answers (for retrieval, gate and cost numbers).

```sh
export VECTOR_DATABASE_URL=postgresql://postgres@127.0.0.1:55433/cgpt_bench  # a local copy of production's kb tables
python eval/bench/build_benchmark.py sample|generate|check|write    # (re)build the set (v1 is built; ~$0.70)
python eval/bench/bench.py queries        # the query writer for every question (~$0.26 for 153)
python eval/bench/bench.py retrieve       # retrieval at k5 (production) and k8 (wider); no LLM
python eval/bench/bench.py gate --ids @subset      # Jev scores (4 phrasings in one request per doc)
python eval/bench/bench.py read --variant base --ids @subset   # Haiku readers, the app's prompt and settings
python eval/bench/bench.py label          # Sonnet re-judges reader/Jev disagreements
python eval/bench/bench.py gate-report    # recall / precision / AUC / drop rate / savings vs threshold
python eval/bench/bench.py variants --ids @subset  # one search per question under each variant
python eval/bench/bench.py agent --variant base --ids @agent20 --steps 8   # the agent loop in batch mode
python eval/bench/bench.py judge --variant base   # correctness vs the reference answers (Sonnet)
python eval/bench/bench.py report base gate        # paired comparison with bootstrap CIs; flags REGRESSION
python eval/bench/costs.py --variants base gate    # cost per question and per month by model
```

Run with production's efforts (`CGPT_MAIN_EFFORT=high CGPT_READER_EFFORT=medium`). `@subset` and `@agent20` name id
lists in `CGPT_BENCH_DIR` (`subset.json`: 28 benchmark + 12 real questions whose retrievals are fully read and
labelled; `agent20.json`: the agent-loop pilot). Variants are in `bench.VARIANTS` (retrieval breadth x gate); add
one there to benchmark a change. **Regression check:** run `agent` and `judge` for the new variant on the same ids
and `report base <new>`: it prints the paired difference in correctness and gold recall with a 95% bootstrap CI and
flags a regression when the CI is entirely below zero; `base2` (base re-sampled) shows the run-to-run noise.

**The agent loop in batch mode** replays the production agent's model request (captured from `steps.build_agent`:
the system prompt with the person's collections, the search tool, Sonnet at the configured effort): the model
calls the tool, the tool runs offline from the caches (query writer, retrieval, gate, readers, `format_docs`), the
model answers or searches again, at most 3 model calls (the last with tools off). Variants share the first model
call (it doesn't depend on search results), so they differ only by what the search returns. It is the production
prompt, models and tool, not the Deep Agents harness; `run_eval.py` stays the end-to-end check of the live code.

**Labels for the gate** (`gate-report`): a (query, doc) pair is relevant if it's a gold article, or the Haiku reader
kept it, except where Sonnet (asked about every reader-kept doc that a candidate threshold would drop, a sample of
reader-dropped docs Jev rates highly, and a sample of agreements) says the doc wouldn't help.
