# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

`knowledge-base-math` is a math-focused RAG QA system for family use. Goal: performance comparable to Claude/OpenAI, built entirely on free/open-source models and infrastructure (no paid APIs). It is the only active project in this repo — everything else (other RAG experiments: hybrid retrieval, LLM-equations, vision, speech-to-text) was moved to the `archive/experiments` branch when this one outgrew being a side experiment. The `Base RAG explained/` folder holds the numbered `0X_*.md` general RAG concept notes, kept as background reading.

## Commands

All commands run from `knowledge-base-math/`, with the venv active:

```bash
cd knowledge-base-math
source venv/bin/activate
```

```bash
# Install deps
pip install -r requirements.txt
pip install -r requirements-eval.txt   # only to run evaluation/calibrate_floor.py

# Extract a PDF to .mmd (Markdown+LaTeX)
python extract.py docs/raw/textbook.pdf
KBM_EXTRACT_ENDPOINT=<id> RUNPOD_API_KEY=... KBM_BACKUP_URL=s3://... \
  python extract.py docs/raw/textbook.pdf                 # same, on the RunPod Serverless worker

# Ingest .mmd file(s) into a user's BM25 + Chroma indexes
python ingest.py --user alice docs/extracted/textbook.mmd
python ingest.py --user alice docs/extracted/                # whole directory

# Query from the CLI (hybrid retrieval + LLM)
python query.py --user alice
python query.py --user alice --retrieval-only    # print retrieved chunks, skip LLM
python query.py --user alice --no-bm25           # dense-only (for comparison)
python query.py --user alice --no-dense          # BM25-only (for comparison)

# Evaluate retrieval — the eval harness lives in evaluation/, run from knowledge-base-math/
# (see evaluation/EVALUATION.md for the protocol — read it before trusting numbers)
python evaluation/make_evalset.py --user alice --n 50   # build evaluation/goldset.jsonl, THEN HAND-CLEAN IT
python evaluation/eval.py --user alice --all            # sweep configs: recall@5, recall@pool, MRR, nDCG, latency
python evaluation/eval.py --user alice --all --answers  # also LLM-judge the end-to-end answers (slow)
python evaluation/embed_chunk_sweep.py                  # 3 chunkers × 3 embedders → evaluation/results/sweep_results.json

# Does retrieval survive a pronoun? Turn 1 standalone, turn 2 elliptical, same gold chunk.
# Also prices the rewrite heuristic's false positives — that arm is the ship gate.
python evaluation/eval_followup.py --user alice

# Is the generator's self-consistency (majority vote over k samples) worth k× the decode?
# Closed-book, no retrieval — this measures the generator, not the pipeline. Two tiers:
python evaluation/self_consistency.py                   # --baseline (college, 30 Q) — the deciding tier
python evaluation/self_consistency.py --easy            # grade-school regression tier (20 Q)
python evaluation/self_consistency.py --dry-run         # validate the set, generate nothing
python evaluation/verify_reasoning_set.py               # recompute every gold answer with sympy

# Generator bake-off: which model, which tool protocol? (EVALUATION.md §12)
# --model picks the generator; --tir is the text protocol, --tools is native tool calling
# (mutually exclusive). Output paths are keyed by tier + model + arm, so arms coexist and
# --report-only re-scores any of them.
python evaluation/self_consistency.py --model qwen3:8b --tir      # arm D
python evaluation/self_consistency.py --model qwen3:8b --tools    # arm E
GEN_MODEL=hf.co/bartowski/Qwen2.5-Math-7B-Instruct-GGUF:Q4_K_M \
  bash evaluation/eval.sh --skip-sweep --self-consistency --tir

# Is another 7B generator better than deepseek-math? Same questions, prompt and scoring;
# only the model tag varies. Paired (McNemar), because n=30 cannot support an unpaired test.
# --tir/--tools apply to every arm, so the protocol stays held constant within a run.
python evaluation/model_bakeoff.py --check              # published GSM8K/MATH + which arms are pulled
python evaluation/model_bakeoff.py --dry-run            # plan and cost, generate nothing
python evaluation/model_bakeoff.py                      # the run (~15 min on a pod, ~2.2 h on the Mac)
python evaluation/model_bakeoff.py --report-only        # re-compare saved runs, generate nothing
# Pre-download all HuggingFace models (embedder + reranker + Marker/surya, ~6GB cold)
python prefetch_models.py
python prefetch_models.py --skip-marker   # query-only; skips the ~3-4GB extraction models

# End-to-end smoke test: ingests docs/extracted/test.mmd for a "test" user, then interactive CLI chat
python test_chat.py
python test_chat.py --retrieval-only
python test_chat.py --selftest        # pure regression checks (echo filter, chunk ids, memory paths) — no GPU/model

# Curated per-user memory the tutor carries between conversations (kbm/memory.py).
# Human-curated only; recall is on only for a model with headroom (qwen3), see mem_tokens.
python -m kbm.memory add alice "in year 10, GCSE higher tier" --pin
python -m kbm.memory add alice "often drops a minus sign when distributing"
python -m kbm.memory list alice
python -m kbm.memory forget alice <fact-id>

# API service (this is what gets deployed) — http://localhost:8000
# /docs is served only when KBM_API_TOKEN is unset (or KBM_ENABLE_DOCS=1) — see api/settings.py
uvicorn api.main:app --host 0.0.0.0 --port 8000

# Web UI (React: upload, chat, feedback). `npm run build` writes web/dist/, which the
# API above serves at http://localhost:8000/ — no second process. For UI work, the Vite
# dev server hot-reloads on :5173 and proxies /api to the API. Run from knowledge-base-math/web/.
cd web && npm install
npm run gen:api     # regenerate src/lib/api.d.ts from the API's /openapi.json
npm run dev         # Vite dev server, proxying /api -> :8000
npm run build       # tsc -b + production bundle into web/dist/ (then served by uvicorn)
```

`npm run gen:api` reads a *running* API, so start uvicorn first. `/openapi.json` is served
only when `KBM_API_TOKEN` is unset or `KBM_ENABLE_DOCS=1` — the laptop case is the former.

**Deployment is one container on one RunPod GPU pod**, built from `docker/Dockerfile.gpu`:
the API, retrieval, extraction, Ollama **and the React UI** (built in a Node stage,
served by uvicorn from `web/dist` on the same port). `startup.sh` is the entrypoint. The
old always-on CPU pod held only the Gradio UI and is gone with it — and with it the
auto-wake path, since a static UI cannot hold `RUNPOD_API_KEY`. See `SETUP.md §0` and
`Information_files/DEPLOYMENT.md §1`.

**Target layout (migration in progress — decided 2026-11).** The stateful GPU pod kept
needing migration (a stopped pod gives up its GPU; the volume is pinned to one host), so
state and GPUs are being separated. **Nothing stateful may live on a GPU host.**

| Part | Runs on | Status |
|---|---|---|
| API, React UI, retrieval (BM25, Chroma, embedder, **reranker on CPU**), agent loop, sandbox, indexes, memory, telemetry | one always-on **CPU VPS** (`DATA_DIR` on local disk) | planned |
| PDF extraction (Marker) | **RunPod Serverless**, `docker/Dockerfile.marker` + `ops/marker_worker.py`, selected by `KBM_EXTRACT_ENDPOINT` | code done, not deployed |
| Generator (qwen3) | **Modal**, vLLM's OpenAI-compatible server, selected by `KBM_LLM_BACKEND=openai` | backend done (verified against Ollama `/v1`); Modal app not written |
| Transient files + index backups | **Cloudflare R2** bucket (`KBM_BACKUP_URL`, `KBM_BACKUP_ENDPOINT`) — chosen 2026-11 over B2/Hetzner/S3: free under 10 GB, no egress fees, and a different provider from the VPS so one outage cannot take both the data and its backup. Live indexes stay on the VPS local disk (Chroma is SQLite; never on a network FS) | code done |

Once all four land, `ops/idle_stop.py`, `ops/runpod.py`, `docker/Dockerfile.gpu` and the
GPU half of `startup.sh` are deleted, not kept. The reranker stays `bge-reranker-v2-m3` so
the 0.15 floor holds; CPU rerank is ~2 s at pool=20 on an M1 Pro, projected 3–5 s on a
2-core cloud box — rent ≥4 dedicated cores.

**Why this layout — the measurements behind it** (2026-10, Apple M1 Pro 8-core 16 GB,
CPU-only, through the repo's own loaders; `evaluation/rerank_cpu_bench.py` re-measures the
reranker on target hardware). The M1 Pro's unified memory makes these a *floor* for a
cloud VPS, not a typical figure.

| Stage | GPU (A5000, `LATENCY.md`) | CPU (M1 Pro) |
|---|---|---|
| BM25 + dense + RRF | ~20 ms | already CPU |
| Query embed (bge-small) | few ms | 17.6 ms |
| Rerank pool=20 / 10 / 5 | ~850 ms | 1,990 / 1,072 / 589 ms |
| Prefill, 1.9k–3.4k tok | ~7 s cold, 47 ms warm-cache | **40–71 s** (47.7 tok/s) |
| Decode | 26 tok/s | 21.7 tok/s |
| Embedder + reranker resident | 2.7 GB VRAM | 1.66 GB RSS |

- **Retrieval on CPU is fine; generation on CPU is dead, and prefill is why, not decode.**
  RAG fills the prompt with retrieved chunks, so first-token latency on CPU is 40–71 s
  before any output. More cores do not close that gap. Never propose CPU generation.
- **Reranker thread scaling flattens after ~2 cores** (pool=20: 1t 4,280 ms, 2t 2,265,
  4t 2,243, 8t 1,990): it is memory-bandwidth-bound. When re-measuring, set
  `OMP_NUM_THREADS`/`MKL_NUM_THREADS` **before** importing torch;
  `torch.set_num_threads()` after the import gave a bogus ~12 s at every count.
- **Levers if CPU rerank is too slow**, in order: `RERANK_TOP_C` 20→10 (halves the time
  *and* the pool the reranker can reorder, so check recall@pool in `EVALUATION.md` first),
  then ONNX int8 (2–4×). ⚠️ Quantising or swapping the reranker invalidates
  `KBM_RELEVANCE_FLOOR`, so re-run `evaluation/calibrate_floor.py`.
- ⚠️ **Scale-to-zero generation loses the KV cache.** `LATENCY.md`'s 7,358 ms → 47 ms
  prefix-cache win is a property of a *resident* process. A worker that scales to zero
  pays a cold ~7 s prefill on every message (~+30% billed GPU seconds). Modal's idle
  timeout is a dial: short means cheap with a cold prefill every message; long means fast
  follow-ups, but on short conversations the idle tail costs more than the answers. Set it
  from the session shape in `kbm/telemetry.py`.
- **Per-message cost** ≈ 22 GPU-s (no cache hit): ~$0.004–0.007/message on L4/A10G-class
  serverless, i.e. ~$3–20/mo at 20–100 msg/day. Modal's $30/mo free credit plausibly
  covers it; prototype on that, but don't treat it as a permanent price. A Marker run
  costs ~$0.02–0.07 per textbook (0.3–1 s/page). Rates are from a 2026-10 survey and
  change; re-check them before relying on these numbers.
- **Free hosted inference** (Groq, Cerebras, Mistral free tiers, all open weights) is the
  cost floor and a possible fallback generator, **not the backbone**: no arbitrary model
  tag (breaks `llm_profiles.py` and the bake-off), no fine-tuning, and volatile limits.
- **Oracle Always Free** (cut to 2 OCPU / 12 GB on 2026-06-15) reclaims idle instances
  and is often out of ARM capacity. Never keep the only copy of anything there.

```bash
# Build (from knowledge-base-math/). CI does this too — .github/workflows/build.yml
docker build -f docker/Dockerfile.gpu -t ghcr.io/<owner>/kbm-gpu:latest .

bash startup.sh              # GPU check → Ollama → prefetch → uvicorn (API + UI on :8000)

# Archive the indexes (no-op unless KBM_BACKUP_URL is set). Runs automatically after
# every successful ingest; this is the manual/one-off form.
python -m ops.backup_indexes --dry-run
python -m ops.backup_indexes
```

Requires [Ollama](https://ollama.com) running locally with the model pulled:
```bash
ollama pull qwen3:8b
```

The generator is selected by **`KBM_LLM_MODEL`** (default: the tag above) and is no longer
a literal in the source — `kbm/config.py`'s `OLLAMA_MODEL` is the single place that default
lives, and `startup.sh`/`evaluation/eval.sh` read it from there rather than repeating it.
Naming a model also configures it — `kbm/llm_profiles.py` supplies its context window,
decode budget and whether it may use the Python sandbox:
```bash
KBM_LLM_MODEL=t1c/deepseek-math-7b-rl:Q4 uvicorn api.main:app --port 8000    # the old default
KBM_LLM_MODEL=hf.co/bartowski/Qwen2.5-Math-7B-Instruct-GGUF:Q4_K_M uvicorn api.main:app --port 8000
```

**Agent mode.** A model with a `tools` template gets native tool calling instead of TIR:
it can run Python *and* decide to search the family's documents again mid-answer. Selected
by the profile, overridable with `KBM_TOOLS`, and mutually exclusive with `KBM_TIR`.
`GET /healthz` reports the effective arm as `protocol` (`tools` / `tir` / `none`).

Since qwen3:8b became the default this is the **out-of-the-box** arm, not an opt-in one:

```bash
uvicorn api.main:app --port 8000                          # protocol: tools  (the default now)
KBM_TOOLS=0 uvicorn api.main:app --port 8000              # protocol: tir   (bake-off arm D)
KBM_LLM_MODEL=t1c/deepseek-math-7b-rl:Q4 uvicorn api.main:app   # protocol: none
```

**Hosted generator.** `KBM_LLM_BACKEND=openai` sends generation to any OpenAI-compatible
host serving the same open weights instead of Ollama (`KBM_LLM_MODEL` is then the host's
model name). On that backend TIR and continuation are off (both resume *inside* an
assistant turn, which only Ollama continues), so raise `KBM_NUM_PREDICT` instead; how
thinking is disabled varies per host (`KBM_LLM_EXTRA_BODY`, see `kbm/config.py`).
```bash
KBM_LLM_BACKEND=openai KBM_LLM_BASE_URL=https://openrouter.ai/api/v1 KBM_LLM_API_KEY=... \
  KBM_LLM_MODEL=qwen/qwen3-8b KBM_LLM_EXTRA_BODY='{"reasoning":{"enabled":false}}' \
  uvicorn api.main:app --port 8000
```

Forced onto a model with no tools template, the server logs an error and **downgrades**
rather than failing every answer — `api/deps.py` asks Ollama's `/api/show` at startup
instead of trusting the profile table. See `Information_files/AGENT.md`.

On a RunPod GPU pod, see `knowledge-base-math/SETUP.md` — **§0 (build from the image) is the normal path; §1 is the manual fallback** — and `knowledge-base-math/startup.sh` for start-up (run from inside `knowledge-base-math/`; four stages: GPU check → Ollama + `ollama pull $KBM_LLM_MODEL` → HF prefetch → uvicorn (API + `web/dist`) behind a `/healthz` gate that prints the live tool protocol; it warns if `KBM_API_TOKEN` is unset or `web/dist` is missing). `--api-only` is still accepted as a no-op for pods whose start command passes it. `startup.sh --allow-cpu` runs it locally without CUDA.

There is no automated test suite/linter configured — `test_chat.py` is a manual smoke test, not a pytest suite.

## Architecture

Pipeline: PDF → `extract.py` → `.mmd` → `ingest.py` → per-user BM25 + Chroma indexes → `api/` (or `query.py`) → hybrid retrieval + RRF → cross-encoder rerank → LLM answer.

### System flow: input to output

```mermaid
flowchart TD
    subgraph ING["Ingestion (offline, per upload)"]
        PDF[/"PDF upload"/] --> EX{"extract.py:\nKBM_EXTRACT_ENDPOINT?"}
        EX -->|unset| MARK["marker-pdf, local\n(Surya models)"]
        EX -->|set| REMOTE["RunPod Serverless worker\nops/marker_worker.py\n(files via presigned S3 URLs)"]
        MARK -->|ok| MMD[/".mmd\n(Markdown+LaTeX)"/]
        REMOTE -->|ok| MMD
        MARK -->|fails| FAIL["job FAILED\n(no fallback extractor)"]
        REMOTE -->|fails| FAIL
        MMD --> CHUNK["kbm/chunking.py\nbaseline / eqaware / eqaware_context"]
        CHUNK --> IDX1[("BM25 pickle\nbm25_indexes/user_*.pkl")]
        CHUNK --> IDX2[("Chroma collection\nchroma_db/ user_*")]
        CHUNK -.->|"async"| BACKUP["ops/backup_indexes.py\n(S3-compatible, if KBM_BACKUP_URL set)"]
    end

    subgraph Q["Query (api/ POST /chat, or query.py)"]
        MSG[/"student message"/] --> REWRITE{"follow-up?\n(short / anaphor)"}
        REWRITE -->|yes| RWQ["+ previous student question\n(chat.retrieval_query)"]
        REWRITE -->|no| RWQ
        RWQ --> RET["kbm/retrieval.py\nBM25 top-10 + dense top-10\n→ RRF (k=60) → top-20 pool\n→ cross-encoder rerank → top-5"]
        IDX1 --> RET
        IDX2 --> RET
        RET --> FLOOR{"best score ≥\nKBM_RELEVANCE_FLOOR (0.15)?"}
        FLOOR -->|yes| GROUNDED["mode = grounded"]
        FLOOR -->|no| GENERAL["mode = general"]
        MEM[("kbm/memory.py\nper-user curated facts")] -->|"recall() if mem_tokens>0"| PROMPT
        GROUNDED --> PROMPT["api/chat.py\nprompt = static rules + {memory} + history + context + question\n(prefix order is cache-sensitive, Information_files/LATENCY.md)"]
        GENERAL --> PROMPT
    end

    subgraph GEN["Generation (Ollama)"]
        PROMPT --> LLM["generator\n(qwen3:8b default, or deepseek-math)"]
        LLM --> PROTO{"protocol\n(kbm/llm_profiles.py)"}
        PROTO -->|"tools capable\n(qwen3, default)"| AGENT["kbm/tools/agent.py\nnative tool_calls:\nsearch_documents / run_python / list_documents"]
        PROTO -->|"TIR\n(KBM_TOOLS=0)"| TIR["kbm/tools/tir.py\ntext protocol: ```python block\nstops at ```output"]
        PROTO -->|"none\n(4096-token models)"| PLAIN["plain decode"]
        AGENT -->|"run_python"| SANDBOX["kbm/tools/sandbox.py\nAST allow-list → subprocess,\nrlimits, no network"]
        TIR -->|"```python block"| SANDBOX
        AGENT -->|"search_documents\n(re-query mid-answer)"| RET
        SANDBOX --> LLM
        LLM --> TRUNC{"done_reason ==\nlength?"}
        TRUNC -->|yes, up to\nKBM_MAX_CONTINUATIONS| LLM
        TRUNC -->|no| DONE["final generated text"]
    end

    subgraph OUT["Output filtering & delivery"]
        DONE --> FILT["api/chat.py filters:\nQuestionEcho · PrefillEcho ·\nCodeFenceFilter (hide code unless\nKBM_SHOW_TOOL_CODE=1)"]
        FILT --> FOOT{"mode == grounded?"}
        FOOT -->|yes| SRC["+ Sources: footer\n(deduped doc names)"]
        FOOT -->|no| NOFOOT["no footer"]
        SRC --> SSE
        NOFOOT --> SSE["SSE stream:\nsources → token* → done\n(mode, timings, tool/search counters)"]
        SSE --> UI[/"web/ (React), served from web/dist\nby the same uvicorn — HTTP client only"/]
        DONE -.-> TEL[("kbm/telemetry.py\nevents.jsonl: query + feedback")]
    end
```

**`api/` is the deployable unit**, and it also serves the React frontend's static build;
the frontend is still just an HTTP client of it. See `Information_files/DEPLOYMENT.md` for hosting, cost, and env vars.

- **extract.py** — PDF → `.mmd` (Markdown+LaTeX), **Marker only**. `extract(pdf, out_dir)` runs `marker-pdf` (Surya models) and returns the `.mmd` path; if Marker fails it raises `RuntimeError("Marker failed: …")`, and the upload job ends `FAILED` at stage `extract`. Marker downloads its models to the HuggingFace cache on first run (GPU-fast, CPU-slow-but-correct). Output goes to `docs/extracted/`.
  - **Remote mode:** with `KBM_EXTRACT_ENDPOINT` set, `extract()` runs Marker on a stateless RunPod Serverless worker (`ops/marker_worker.py`, image `docker/Dockerfile.marker`) instead of locally. The PDF and the result travel via presigned URLs in the `KBM_BACKUP_URL` bucket (`extract-tmp/`, deleted in a `finally`), because job payloads cap at ~10–20 MB. Same return contract, same no-fallback rule: a failed job raises `RuntimeError("Marker failed: …")`. See `SETUP.md §0b`.
  - **⚠️ There is deliberately no fallback extractor and no math detection — do not add either back.** `pymupdf4llm` used to be both, and was removed. As a *fallback* it indexed "successfully" with every equation flattened to Unicode, so a broken Marker install looked like a working upload while quietly ruining retrieval for that document; a visible failure the family can retry is better. As a *router* ("non-math → pymupdf") it could not work: pymupdf4llm emits **no LaTeX**, so grepping its output for `\frac`/`$$` classifies every math PDF as prose (this mistake was made repeatedly), and on OpenStax Calculus Vol 1 the equations are embedded images, so a Unicode-glyph check finds no math in a calculus textbook either. The cost accepted: a prose-only PDF pays Marker's full runtime. If that ever matters, the only viable pre-check is a layout signal (image/vector-drawing area per page), never a text one.
- **kbm/chunking.py** — the three splitting strategies (`baseline` = the old `RecursiveCharacterTextSplitter` 400/80; `eqaware` = never split inside `$$…$$`/`$…$`; `eqaware_context` = eqaware plus the sentence before/after each equation) and `assign_chunk_ids`. The equation-blind baseline will cut a `$$…$$` in half; the eqaware variants keep equations atomic (the overlap seed is equation-aware too). Chunk ids are stable within a strategy but **not comparable across strategies** — eval matches by content overlap for that reason.
- **kbm/latex_norm.py** — `normalize_latex(text)` via pylatexenc, rendering LaTeX to readable glyphs/words (`\theta`→`θ`, `\cos`→`cos`, `\frac{a}{b}`→`a/b`). Used **only** to compute embeddings (see `retrieval.NormalizingEmbeddings`); `page_content` stays raw LaTeX so BM25, the reranker, LLM context, and eval overlap-matching all see the original.
- **ingest.py** — chunks `.mmd` files via `chunking.CHUNKERS[--chunker]` (default `baseline`) and builds two indexes per user: a BM25 pickle (`bm25_indexes/user_<name>.pkl`, `{"bm25": BM25Okapi, "chunks": [...]}`) and a Chroma collection (`chroma_db/`, collection `user_<name>`). Index paths are **imported from `kbm/retrieval.py`** (which re-exports them from `kbm/config.py`), not redefined here — a second local copy of those constants would mean ingest writing where retrieval never reads. `--embed-model` / `--normalize-latex` select the embedder via `retrieval.load_embeddings` (no more duplicate model constant); returns build stats for the sweep.
- **kbm/retrieval.py** — **the retrieval pipeline, and the single source of truth for it.** BM25 top-10 + dense top-10 (`BAAI/bge-small-en-v1.5`) merged via Reciprocal Rank Fusion (RRF, k=60); the RRF top-20 candidate pool is rescored by a cross-encoder (`BAAI/bge-reranker-v2-m3`) and the top 5 go to the LLM. Imported by `query.py`, `api/`, and `eval.py` — change retrieval behaviour here and nowhere else. (`web/` is an HTTP client and imports none of it.) Tunables live here too (`TOP_K`, `RERANK_TOP_C`, `TOP_N`, `RRF_K`). `load_embeddings(model_name, normalize_latex)` is the one place embedders are built (query and ingest share it, so query normalization always matches the index); `NormalizingEmbeddings` wraps a base embedder to LaTeX-normalize text before encoding while leaving `page_content` raw.
  - `retrieve()` returns the final top-N. `retrieve_detailed()` additionally returns the pre-rerank candidate pool, the full ranked list, and per-stage timings — that's what `eval.py` needs.
  - **`top_k` bounds the candidate pool**: RRF can emit at most `top_k × 2` candidates, so raising `RERANK_TOP_C` above that is a silent no-op. Raise `top_k` too.
- **query.py** — interactive CLI around `kbm/retrieval.py` + DeepSeek-Math generation. `--no-rerank` / `--no-bm25` / `--no-dense` toggle stages for A/B comparison.
- **kbm/tools/sandbox.py** — the only place model-written code is executed, and the thing that makes both tool protocols possible (`kbm/tools/tir.py`'s text blocks and `kbm/tools/agent.py`'s `run_python`; two callers, one gate). `run_python(code)` → an AST allow-list (whitelisted imports; no `open`/`eval`/`exec`/`__import__`/dunder access), then a **separate short-lived process** in its own session and empty temp cwd with a scrubbed environment, under rlimits and a wall-clock group kill. Output is capped at 400 chars. **It never raises** — a refusal, a `SyntaxError`, a timeout and a crash all come back as a short string the model can read and react to, because "your program had a SyntaxError" is something a generator fixes on the next round and an exception in the server is not. **It is a gate, not a jail**: no namespace, no seccomp, no container, and network isolation is a policy check rather than a kernel boundary — see `Information_files/DEPLOYMENT.md §8` before widening `ALLOWED_IMPORTS` or exposing this beyond the family.
- **kbm/tools/tir.py** — the tool-integrated-reasoning protocol, pure functions only. Qwen2.5-Math's TIR is **not** OpenAI-style function calling: no JSON tool schema, no `<tool_call>` tag, no `bind_tools()`. It is a text protocol — the model writes a ` ```python ` block, generation stops at the stop word `` ```output ``, and the result is spliced back into the same assistant turn. Every constant here is **Qwen's own** (from `QwenLM/Qwen2.5-Math`'s `evaluation/math_eval.py`), because the model was fine-tuned against that exact shape and drifts off-distribution if it is improvised on. `pending_program()` decides "is the model waiting on a tool?" from the *transcript*, never from `done_reason` — with a stop word Ollama reports `"stop"` for both a stop-sequence and a natural EOS, so `done_reason` cannot tell them apart. An **unclosed** ` ```python ` block is deliberately not a tool call: that is a generation cut off at the token cap, and it belongs to the continuation arm.
- **kbm/tools/agent.py** — the **native tool-calling** protocol, pure functions and schemas only, and `kbm/tools/tir.py`'s sibling rather than its replacement. Where TIR is a *text* protocol the model was fine-tuned on, this is OpenAI-style function calling over Ollama's own `tools` field: a JSON schema goes out, a structured `tool_calls` array comes back, and each result returns as a `ToolMessage` in a **new turn** (TIR pauses *inside* a turn; a native call *ends* it — which is why `api/routes.py` grew a `turns` list). Three tools: `search_documents`, `run_python`, `list_documents`. **This is the first time retrieval is reachable from inside generation** — the model can decide the retrieval the server already did was not the one the question needed, rewrite the query, and search again. ⚠️ **No schema has a `user` parameter and none may ever gain one**: isolation here is directory naming, not auth, so a `user` the model can write is a `user` the model can change — and `search_documents` returns text the family *uploaded*, which is a prompt-injection route (`Information_files/DEPLOYMENT.md §8`). The caller closes `user` over from the request; static dicts rather than `@tool` callables is what makes that structural instead of remembered. See `Information_files/AGENT.md`.
- **kbm/llm_profiles.py** — window size, decode budget, TIR capability, **native-tools capability**, thinking-mode and **`mem_tokens`** (how much recalled `kbm/memory.py` may enter the prompt — 0 for the 4096-token models, 400 for qwen3) per generator, matched by substring against the Ollama tag. Exists because those properties belong to the *model* and arrive together: scattering them is how you end up running Qwen with deepseek's 350-token cap and concluding that TIR does not work. Env vars still override. Imports nothing from the repo, so `kbm/config.py` can import it without a cycle.
  - **`tir` and `tools` are both capabilities, and qwen3 has both.** Which protocol a model actually gets is a *policy*, decided in one line in `kbm/config.py` — `TIR_ENABLED = False if TOOLS_ENABLED else …` — downstream of every env var, so no combination can hand a model a `tools` array *and* a ` ```output ` stop word. It would interleave the two mid-answer: unreadable for the student, un-attributable for the eval. Keeping the two fields independent is also what keeps `EVALUATION.md §12`'s arm D (qwen3 + TIR) runnable via `KBM_TOOLS=0`.
- **api/** — the FastAPI service, and **the deployable unit**. Imports the pipeline from `kbm/retrieval.py`; never reimplements it. Loads embeddings/reranker/LLM once at startup.
  - `api/main.py` app + lifespan, `api/routes.py` endpoints, `api/schemas.py` the wire contract (what the TS frontend is generated from), `api/chat.py` prompts + history + provenance, `api/deps.py` model singletons + auth, `api/settings.py` env config.
  - **The retrieval query is not always the student's message.** On a follow-up turn — history is non-empty *and* the message is ≤`chat.FOLLOWUP_MAX_WORDS` words or contains an anaphor — `chat.retrieval_query` appends the previous **student** question (capped at `FOLLOWUP_CONTEXT_CHARS`, tutor replies never borrowed: they would swamp a two-word question). Without it "explain that again" retrieves on stopwords, every chunk falls under the floor, `decide_mode` returns `general`, and the answer *silently* loses its grounding — measured at recall@5 **0.21 → 0.95**, with recall@pool 0.26 on the raw arm, i.e. the miss is upstream of the reranker and no tuning there could reach it (`EVALUATION.md §14`). ⚠️ **It is the retrieval query and nothing else**: `base_messages` gets `req.message` verbatim and so does `QuestionEcho`, because a rewrite in the prompt is per-query text moved inside the cached prefix (`Information_files/LATENCY.md §5`) and would desynchronise the echo guards from what the model was actually asked. Agent mode's `search_documents` is deliberately *not* rewritten — the model has the history and wrote the query it meant. A heuristic and not a model: deepseek-math cannot rewrite (it is a solver), and a second instruct model would cost ~4–5GB and put a prefill+decode in front of `ttft_ms`. `KBM_QUERY_REWRITE=0` turns it off; `kbm/telemetry.py` logs `retrieval_query` beside `question` so the real follow-ups can eventually replace the hand-written ones.
  - ⚠️ **It must run `uvicorn --workers 1`, and that is correctness, not tuning.** Ingest job state is the in-process dict `routes._jobs`, and `ops/idle_stop.py` reads it and `routes.last_chat_at` directly. With N workers, `GET /jobs/{id}` would 404 on ~(N-1)/N of the client's 3-second polls — indistinguishable from a bad job id — and one worker's watchdog could not see another's running ingest, so it would stop the pod mid-Marker and leave a half-built index. The single worker is also the implicit GPU admission gate that keeps two Marker runs off one card. Raising it needs job state moved out of process first.
  - `POST /chat` streams **SSE**: one `sources` frame, then `token` frames, then `done` (carrying `mode`, timings, the telemetry `event_id`, `truncated`/`continuations`, and the tool counters `tool_calls`/`tool_errors`/`searches`/`late_sources`). `POST /upload` returns a job handle polled via `GET /jobs/{id}` — Marker ingest is minutes long. Also `GET /users/{u}/status`, `POST /feedback`, `GET /healthz`.
  - **Job messages are two strings, not one.** `Job.detail` is a plain sentence for the family member who uploaded the file; `Job.diagnostic` carries the exception text, install URLs and stage for the log and for operators (`KBM_SHOW_DIAGNOSTICS=1` shows it in the UI). Never interpolate an exception into `detail` — that was a real bug, and "surface the error" does not mean "show the user the traceback".
  - **Uploaded documents are not retained.** The PDF and its `.mmd` live in the request's temp dir and are deleted when the job ends; the per-user indexes are the only copy the pod holds (`Information_files/DEPLOYMENT.md §7`, `Information_files/ARCHITECTURE.md §5`). Chunk ids are `<basename>::<n>`, so the temp *directory* may be random but the *file name* must not be — randomising it turns every re-upload into a duplicate instead of a replacement.
  - **A truncated answer is a server fact too.** The generator hits `KBM_NUM_PREDICT` often (deepseek-math fills any budget), so `routes` reads Ollama's `done_reason` and resumes up to `KBM_MAX_CONTINUATIONS` times, appending `chat.TRUNCATION_MARKER` if it is still cut off. Continuation works by sending the partial answer back as an `AIMessage`; Ollama echoes that prefill back at the head of the stream, which `chat.PrefillEcho` strips — **do not remove it, and do not reintroduce `StrOutputParser` into the chat chain**, which would discard `done_reason` and make truncation invisible again.
  - **The continuation loop and the tool loops are one loop with three arms.** `routes` generates, then either the answer ended, or it was cut off at `KBM_NUM_PREDICT` (continuation), or it ends in a closed ` ```python ` block (TIR round), or it came back with native `tool_calls` (agent round). The last two are mutually exclusive by `kbm/config.py`, so only ever two arms are live at once.
  - ⚠️ **A native tool call very often arrives with EMPTY content** — measured on qwen2:7b, two of three probe questions produced zero text beside the call. So the loop's stop condition is `if echo.mismatch or (not produced and not calls)`; without `and not calls` it breaks *before* the tool arm and the student gets `NO_ANSWER_TEXT`. Silent, model-dependent, and it would look like the model failing rather than the server discarding its request. Related: `done_reason` is `"stop"` for a tool call exactly as for EOS, and langchain-ollama mints a fresh `uuid4` per parse — so detect a call from `.tool_calls`, and dedupe on `(name, args)`, never on `id`.
  - **Every tool call gets exactly one result.** Refusals, bad arguments, unknown names and budget denials included. A dangling call breaks the chat template's rendering and leaves the model waiting on a number that never comes — the native form of splicing an ` ```output ` block rather than leaving a fence open. Both arms re-enter by *appending* to `generated` and re-prefilling, which is what keeps `Information_files/LATENCY.md`'s prompt-prefix rule intact. They are budgeted separately (`KBM_MAX_CONTINUATIONS` vs `tir.MAX_TOOL_ROUNDS`, or in agent mode `agent.MAX_SEARCH_ROUNDS`/`MAX_PYTHON_ROUNDS`/`MAX_CALLS_PER_PASS`) because they mean different things, and the `while True` carries a pass ceiling on top: the loop is driven by model output, and the round-cap notice is spliced **once** — telling a model twice that it is out of calculations is a loop with no exit.
  - **`PrefillEcho` handles two model behaviours, not one.** Resuming works by sending the partial answer back as a trailing `AIMessage`; deepseek replays that prefill byte-for-byte before continuing, and **ChatML models (Qwen) do not replay it at all**. The class distinguishes full echo (strip it) from divergence-at-character-0 (there was no echo — emit everything) from divergence deep in (abandon). Getting this wrong is invisible: the old version treated the Qwen case as a fault and emitted nothing, so every continuation and every tool round silently produced no text. See `Information_files/ERRORS.md` 2026-08-20.
  - **The student sees the result, not the code.** `chat.CodeFenceFilter` keeps ` ```python ` blocks out of the token stream while leaving them in `generated` — third in the family with `PrefillEcho` and `QuestionEcho`, same contract: **filters what is shown, never what the model is fed back**. A bare ` ``` ` fence passes through, so a quoted matrix survives. The computed result is always shown (`chat.tool_output_marker`), because hiding the arithmetic entirely would make a wrong sandbox answer indistinguishable from a hallucination — the exact failure TIR exists to remove. `KBM_SHOW_TOOL_CODE=1` reveals the code. **In agent mode `CodeFenceFilter` is inert and inverting it would not help** — the code was never in the token stream at all, it arrives in `tool_calls[i]["args"]` — so the same env var needs its own renderer (`chat.tool_code_marker`), or a debugging switch silently stops working on the newer arm. `chat.search_marker` is the search's counterpart: a native call is invisible in a way a TIR block was not, so without it the student watches a still bubble while retrieval runs and then the answer changes direction for no visible reason. Sandbox *errors* follow the `Job.detail`/`Job.diagnostic` rule: the model gets the traceback line, the student gets a sentence.
  - **Answer provenance is a server fact, not a model claim.** `chat.decide_mode` returns `grounded` (retrieval produced a chunk scoring ≥ `KBM_RELEVANCE_FLOOR`) or `general`, and the server *appends* the provenance itself, as one `Sources:` line at the end of a `grounded` answer (`chat.sources_footer`), listing the deduped document names. A `general` answer gets **no footer at all** — the line exists to name documents and there are none to name, and a "Sources: general knowledge" line printed under every ungrounded answer only taught the eye to skip the footer that does name a file. `mode` on the `sources`/`done` frames remains the authoritative provenance for clients. **A mid-answer `search_documents` does not revise `mode`** — it is the decision the calibrated floor made up front, on the question as asked, and a label that means something different on answers where the model happened to search again is not a label. The late finds go to `done.sources` (same floor applied) and are counted in `done.late_sources`; the footer names them, since its own rule is "name documents iff there are documents". `sources` stays a once-only frame. The model is told not to write a source list of its own, and clients render the footer from the token stream — it arrives flagged `server_marker` so a client can keep it out of the history it sends back. Asking deepseek-math to emit that line was measured and it ignores the instruction — it is a solver, not an instruction-follower. This is also what makes faithfulness measurable at all: without the label, a grounded answer and a hallucination are indistinguishable downstream.
  - **An answer that is only the question is not an answer.** Reported from the running app (no documents ingested) and **not reproducible** — see `Information_files/ERRORS.md`. `chat.QuestionEcho` guards the head of the stream: it holds text back only while that text is still a prefix of the question and drops it only if it proves to be a verbatim copy, so a real answer streams through untouched. It filters what is *shown*, never `generated` — the continuation prefill must stay byte-identical to the model's own output or `PrefillEcho` will not match it. When the model returns nothing at all, the server says so (`chat.NO_ANSWER_TEXT`) rather than rendering an empty bubble with a sources footer under it.
  - ⚠️ `KBM_RELEVANCE_FLOOR` is on a **sigmoid (0–1) scale**, not raw logits: `sentence_transformers.CrossEncoder` applies the model's activation and bge-reranker-v2-m3 carries a Sigmoid. Setting it to a logit-like `0.0` makes every score pass and abstention impossible. **Calibrated to 0.15** by `evaluation/calibrate_floor.py` (was `0.01`, which abstained on only 67% of off-topic questions). It is a property of *that reranker's* output scale — re-run the calibration if the reranker changes.
- **web/** — the React + TypeScript + Tailwind frontend, and **the only UI** (the Gradio `app.py` it replaced is deleted). An **HTTP client of `api/`** with no pipeline imports, enforced by the file simply not being Python. Chat, PDF upload (`components/Upload.tsx`: choosing a file *is* the ingest trigger, then `GET /jobs/{id}` is polled every 3 s) and thumbs feedback. In production `api/main.py` serves `web/dist` at `/` and mounts the router a second time under `/api` (hidden from the schema), so the client calls `/api/...` both there and through the Vite dev proxy.
  - **Auth is one shared secret, the "family password" = `KBM_API_TOKEN`**, which the browser now holds (localStorage, `lib/sse.ts:apiFetch`) and sends as the bearer header; a 401 from `/healthz` shows the password form. This replaced Gradio's `APP_AUTH` login, which existed because the Gradio *server* held the token on the browser's behalf. The static bundle is public; every request that reads a document is behind the token. In dev the Vite proxy injects the header from its own env.
  - **`Job.diagnostic` is gated on the server now** (`KBM_SHOW_DIAGNOSTICS`, `api/settings.py`; `GET /jobs/{id}` blanks it otherwise), because a browser cannot read an env var. Same rule as before: the family sees `detail`.
  - **`src/lib/api.d.ts` is generated, never edited** — `npm run gen:api` runs `openapi-typescript` against the live `/openapi.json`, which FastAPI builds from `api/schemas.py`. That makes a renamed wire field a compile error instead of a blank bubble, and it is why `api/schemas.py` grew `ChatEvent`: `/chat` returns a bare `StreamingResponse`, so the four SSE models were referenced by no `response_model` and reached no schema. `ChatEvent` is declared on the route through `responses=`, which registers the schema and nothing else — **do not turn it into a `response_model`**, which would make FastAPI try to validate a stream.
  - **`src/lib/sse.ts` hand-frames the stream, and `EventSource` is not an option** — it is GET-only and cannot set headers, while `/chat` is a POST behind a bearer header. So: `fetch` → `body.getReader()` → `TextDecoder({stream:true})` → split on `\n\n`. The decoder's streaming flag is load-bearing in a *math* app, where a chunk boundary routinely lands mid-character (−, ×, √, θ). There is **no heartbeat** on this stream, so quiet is never treated as dead; a 45-second gap before the first token is an ordinary reranker pass on a laptop. An `error` frame is terminal — no `done` follows it.
  - **`src/lib/history.ts` is the clean-history rule**, ported from the old Gradio `app.py` and the one piece that must not drift: assistant content sent back is the turn's `clean` text, which excludes every `server_marker` run, and a turn that produced no model text (an error, an empty generation) is dropped **with its question** rather than recorded as an empty assistant turn. Verified in DevTools, not by eye — the symptom of getting it wrong is the model being handed the server's `Sources:` footer as its own words, which looks like nothing at all.
  - **Tailwind is a build step, not a runtime.** It scans the source for utility class strings and emits only those rules; nothing of it ships as JS, and the API never sees it. One consequence worth knowing: a class name assembled at runtime (`` `text-${c}-500` ``) is invisible to that scan and produces no CSS. Configured in CSS (v4) via `@import "tailwindcss"` and an `@theme` block in `src/index.css` — there is no `tailwind.config.js` and adding one is a v3 habit.
  - **The sources panel and the timings disclosure are new capability, not ports.** The `sources` frame and all of `DoneEvent` but `event_id` were already on the wire and Gradio dropped them, so `score`, `chunk_id`, `preview`, the per-stage timings and the tool counters have never been visible despite being computed every query.
  - KaTeX rendering (`react-markdown` + `remark-math` + `rehype-katex`) is a requirement rather than polish: the pipeline produces Markdown+LaTeX and `gr.Chatbot` had `latex_delimiters` set, so a frontend showing raw `\frac{...}` would be a regression.
  - **`#/dashboard` is the operator's monitoring page** (`src/components/Dashboard.tsx`, hash switch in `App.tsx`; no router dep). It reads `GET /telemetry/events` and shows KPIs (TTFT p50/p95, MTPT, tok/s, tokens, tool/grounded/truncation/error rates, feedback), TTFT and MTPT over time, per-tool stats, a request table and a per-request trace waterfall. Its types are local and every field is optional, because the log is append-only and old rows lack newer fields.
- **kbm/telemetry.py** — append-only JSONL event log (`$DATA_DIR/telemetry/events.jsonl`): one `query` record per answer (hashed user, mode, retrieved chunk ids/scores, per-stage timings) plus `feedback` records keyed by `event_id`. Exists to be *already collecting* by the time it's needed: logged questions are the real query distribution that `EVALUATION.md §8` names as the gap synthetic gold sets cannot close, and thumbs-up (question, chunk) pairs are the contrastive data for an embedding fine-tune (`EVALUATION.md §10.9`). Never let a telemetry failure break a query. Each `query` row also carries `passes` (one per generation pass: Ollama's `prompt_eval_count`/`eval_count`/durations, plus `at_ms` from request start) and `tokens` (totals, `mtpt_ms`, `tok_s`). `tool_log` entries carry `at_ms` too. All of these are built in `api/routes.py` (`_pass_record`, `_token_totals`). ⚠️ In `/chat` the per-pass list is `pass_log`, because `passes` is already the pass-ceiling counter there. `read_events()` tails the log for `GET /telemetry/events`, which sits behind `require_token` because rows carry the family's questions.
- **kbm/memory.py** — curated per-user memory: a small profile the tutor carries between conversations (year group, goals, recurring mistakes, how the student likes things explained). One append-only JSONL file per user (`$DATA_DIR/memory/user_<name>.jsonl`), same lock/append/swallow-errors idiom as `kbm/telemetry.py`, and archived by `ops/backup_indexes.py` alongside the indexes. **Writes are human-curated only** — `python -m kbm.memory add|list|forget|pin <user> …` — because *what is worth remembering* is a judgment neither shipped model is trained for. `add()` is the single documented entry point any future automatic capture (a post-turn extractor, a `remember` tool) must call. `recall(user, question, budget_tokens, reranker, floor)` returns the facts to inject: all pinned facts plus the non-pinned ones the cross-encoder judges relevant (reusing `kbm.retrieval.rerank`), trimmed to the budget; `api/chat.format_memory` renders them into the `{memory}` slot in the mode rules, which sits just before `{history}` so it stays in the cacheable prefix (`Information_files/LATENCY.md`). Gated by **`mem_tokens`** in `kbm/llm_profiles.py` (`KBM_MEMORY_TOKENS` overrides): **0 on any 4096-token model** — deepseek-math's window is already ~3.4k with context and history, so recall is opt-in there — and **400 on qwen3** (8192), which is also the only model with a write path in agent mode. Imports nothing from `api/`; keeps the reranker import lazy so the CLI does not pull in torch. `DoneEvent.memories_recalled` and the telemetry `query` record report how many facts were injected.
- **kbm/logsetup.py** — `configure_logging()`, and the only place logging is configured. There were two before it (`api/main.py` and the since-deleted Gradio `app.py`) and they disagreed on level and format. Same trap as `CHROMA_DIR` and the decode budget — two spellings of one decision, and raising the level in one silently leaves the other. It lives in `kbm/` for the same reason `TELEMETRY_PATH` does (`kbm/config.py`): `ops/` needs it and `kbm/` must not import from `api/`. It imports nothing from this repo, so a small host with a short `COPY` list can carry it alone. `basicConfig`, not `dictConfig`, because uvicorn owns its own loggers and this must not fight them.
  - **What deliberately stayed `print()`.** Terminal output a person is reading is not a log: `query.py`, `ingest.py`, `extract.py` and `ops/backup_indexes.py`'s `main()` keep theirs, because routing them through `logging` would prefix them with levels and make them level-suppressible. So do `kbm/config.py`'s device lines — `resolve_device()` is reached from eight entry points, most with no logging configured, and its whole point is that a silent CPU fallback looks identical to success. The converted ones are the eleven that run *inside the API process*, where the configuration is guaranteed: `api/main.py`'s startup banner, `ops/idle_stop.py` (which also settles four-to-stderr-one-to-stdout), and `kbm/telemetry.py`'s dropped-event line — `log.warning`, not `info`, so it still surfaces under the handler-of-last-resort in the CLI and eval contexts that configure nothing.
- **docker/** — `Dockerfile.gpu`, the deployment artifact. A `node:22-slim` stage builds `web/dist` and only the bundle is copied into the runtime image (no Node on the pod). Otherwise it **is `SETUP.md §1` executed at build time**, which is the point: the environment stops being the residue of a hand-run procedure (reproducible only by *migrating* a pod) and becomes something rebuilt identically on demand. Two details are load-bearing and were both traps in the manual path. The install order — `requirements.txt` first, the cu128 torch/torchvision pair force-reinstalled **last** — is asserted at build by `from torchvision.ops import nms`, so a mismatched pair fails the build instead of the first PDF upload. And Ollama goes to `/usr/local/bin`, **reversing** SETUP's instruction to install it on the volume: that instruction existed only because the container filesystem is wiped on restart, which is untrue of an image. That reversal is what retires `ollama: command not found`. ⚠️ The image pins the CUDA *toolkit*; the pod supplies the *driver*, and Docker does not bridge a major-version gap — check `nvidia-smi` on the target pod.
- **requirements-eval.txt** — one line (`datasets`), and that is the finding: **there is no eval-only weight in `requirements.txt`.** Everything `evaluation/` imports is already there because serving needs it too (`sympy` included — `kbm/tools/sandbox.py`'s allow-list reaches for it). The coupling ran the other way: `evaluation/calibrate_floor.py` imports `datasets` and nothing declared it, so it worked only because marker-pdf pulled it in transitively and would have died on a clean install. Install *on top of* `requirements.txt`, never instead of it.
- **docker/Dockerfile.marker** + **ops/marker_worker.py** — the Marker worker for RunPod Serverless, and the first piece of the target layout above. The image holds Marker alone (no API, no Ollama, no UI), installs only Marker's slice of `requirements.txt` **at the same pins** (so the worker extracts like the eval corpus was built), repeats `Dockerfile.gpu`'s torch install-order trap and its build-time `nms` check, and **bakes the surya weights in** via `prefetch_models.prefetch_marker()` so a cold start reads local disk instead of downloading 3–4 GB. The handler reuses `extract.extract_marker` rather than copying it. Files travel as presigned URLs, never in the job payload, because RunPod caps request/response bodies at ~10–20 MB; the client (`extract._extract_remote`) deletes both objects in a `finally` — uploaded documents are not retained — with a 1-day bucket lifecycle rule as the backstop. Endpoint settings: `SETUP.md §0b`. CI builds it as `kbm-marker`.
- **ops/runpod.py** — `start_pod()` / `stop_pod()`, the RunPod REST calls. `ops/idle_stop.py` stops the pod; `start_pod()` has had **no caller** since the Gradio UI and its always-on CPU pod were removed, and is kept for a future wake host (a static UI cannot hold `RUNPOD_API_KEY`, so waking needs a small server somewhere that is always on). **Credentials are arguments, not imports**, so that host would not need `api/`.
- **ops/backup_indexes.py** — archives `chroma_db/`, `bm25_indexes/`, `memory/` and `telemetry/` to S3-compatible storage, and **never raises** (same contract as `kbm/telemetry.py`: a failed upload must not fail an ingest the family waited ten minutes for). Called at the end of a successful ingest, **before** the job is marked DONE — `idle_stop` defers only while a job is queued/running, so an archive started after the flip could be killed mid-upload. No-op unless `KBM_BACKUP_URL` is set. It exists because uploaded PDFs are not retained, so the indexes are the only copy (`Information_files/ARCHITECTURE.md §5`), *and* because a network volume does not follow you to another datacenter — with the image reproducible, this archive is the difference between recreating a pod anywhere and asking the family to re-upload their textbooks.
- **ops/idle_stop.py** — watchdog that stops the pod after `KBM_IDLE_STOP_MINUTES` without a `/chat`. This is the entire cost model: on-demand ~$20/mo vs ~$115/mo always-on. Defers while an ingest job is active. Reads `routes._jobs` and `routes.last_chat_at` **in process**, which is why the API must run `--workers 1` — see `api/` above.
- **evaluation/** — the whole eval harness lives here (scripts, gold set, and a `results/` subfolder for run outputs). The scripts add the parent dir to `sys.path` and use paths relative to `knowledge-base-math/`, so **run them from `knowledge-base-math/`** (e.g. `python evaluation/eval.py …`). Only `evaluation/goldset.jsonl` and the scripts are tracked; `evaluation/results/`, `goldset.raw.jsonl`, and `goldset_review.md` are gitignored.
- **evaluation/make_evalset.py** — builds `evaluation/goldset.jsonl` (question → gold `chunk_id`) by sampling chunks (biased toward math-bearing ones) and having an *instruct* model (`qwen2:7b`, **not** deepseek-math, which is a solver) write the question each chunk answers. Output is a **draft**: questions that parrot chunk wording flatter BM25 and must be rewritten by hand.
- **evaluation/eval.py** — runs the gold set against retrieval configs (`bm25`, `dense`, `hybrid`, `hybrid+rerank`, pool variants) and reports recall@1/@5, **recall@pool**, MRR, nDCG@5, per-stage latency, peak VRAM, and optionally LLM-judged answer quality (`--answers`); writes to `evaluation/results/`. **recall@pool** is the key diagnostic: the reranker can only reorder what BM25/dense already found, so if the gold chunk isn't in the pool the miss is upstream (extraction/chunking), not the reranker's fault.
  - `--match` selects how a retrieval counts as the gold hit: `id` (exact chunk id, same-chunking only) or `overlap` (default; token-containment ≥0.70 against the gold `chunk_text`, so one frozen gold set scores any chunking). `--embed-model`/`--normalize-latex` must match how the target index was built.
- **evaluation/eval_followup.py** + **evaluation/followup_set.jsonl** — the multi-turn arm `goldset.jsonl` structurally cannot cover: every question in it stands on its own, and the second turn is where retrieval quietly stops working. Three arms on one config (standalone / follow-up raw / follow-up rewritten) plus a **false-positive arm** that attaches an unrelated prior question to the *ordinary* gold set — that arm is the ship gate, not the win. The gate is recall@**5**, not @1, and that is a claim about the serving path: all `TOP_N=5` chunks reach the prompt, so a demotion inside the top 5 costs the answer nothing. The set carries **no `chunk_text`** — it joins to `goldset.jsonl` on `gold_chunk_id`, so there is one copy of every gold passage and it is the hand-cleaned one. Imports the matcher, the metrics and the rewrite rather than reimplementing any of them.
- **evaluation/embed_chunk_sweep.py** — the chunking×embedding sweep: builds 9 indexes (3 chunkers × {bge-small, bge-m3, bge-m3+pylatexenc}) from the gold set's source doc into `sweep_<chunk>_<embed>` users, evals each at dense-only + hybrid+rerank via overlap matching, and writes a quality+latency table to `evaluation/results/sweep_results.json`. This is how the "same embedder for LaTeX and prose?" question is decided by measurement.
- **evaluation/self_consistency.py** — does majority voting over k sampled answers beat one greedy answer? Runs **closed-book — no retrieval**, because the subject is the generator's reasoning stability and routing it through retrieval would make a wrong answer un-attributable. Two tiers, and the distinction is the point: `--baseline` (default, `reasoning_set_college.jsonl`, 30 college-level questions) is **the tier that decides model choice**, because a benchmark only discriminates near the incumbent's ~50% mark — deepseek scores 0.85 on the easy tier, where every candidate model would tie inside the noise; `--easy` (`reasoning_set_easy.jsonl`, 20 grade-school questions) is a **regression tripwire** for changes that win on hard questions while breaking basic arithmetic, never a quality score. Draws N samples per question **once** and estimates accuracy at k=1/5/10 by resampling that pool, so every k is scored on identical outputs and k=1 isn't a single-sample coin flip; greedy (temperature 0) is scored separately as the baseline that actually ships. Answers are normalized to numbers before voting — including π/e and LaTeX fractions — so `\pi/2` and `1.5708` are one vote, not two. The output that decides the question is the ERROR STRUCTURE block, not the accuracy table: **BEYOND VOTING'S REACH** counts questions the model is stably wrong about *or* never gets right, and that count is the ceiling sampling can never move. `--report-only` re-scores a saved run without regenerating, and `--model` points it at any Ollama tag (result files are per tier **and** per model, so a challenger cannot overwrite the incumbent it is measured against). See `EVALUATION.md §11`.
- **evaluation/model_bakeoff.py** — ranks generators, where `self_consistency.py` measures one. It imports that script's `run_tier`/`print_report`/scoring rather than reimplementing them, and owns only orchestration and comparison. Exists because eyeballing two `self_consistency.py` reports side by side is the wrong statistics: on 30 questions an **unpaired** gap needs ~18 points to clear 95%, so a real 10-point win reads as noise. Both models answer the *same* questions, so it uses **McNemar's exact test** on the disagreements alone. Everything but the model tag is held identical — same prompt, questions, extraction, scoring, sampling, and Q4-class quantization (comparing Q4 against fp16 measures the quantization and calls it the model). ⚠️ **Parse rate is the confound, not accuracy**: `SC_PROMPT` asks for `\boxed{}`, which deepseek-math emits natively but a general instruct model may not — correct prose reasoning then extracts to `None` and scores zero. The report prints unparseable rates *above* the accuracy table and refuses a verdict when they differ by >5 points. Arms are unloaded between runs (`keep_alive=0`) so three 7B models don't sit in VRAM at once. See `EVALUATION.md §12`.
- **evaluation/verify_reasoning_set.py** — recomputes every gold answer in both tiers with sympy, from an independent formulation that never reads the JSONL, and exits non-zero on a mismatch or a question with no verification. A wrong answer key marks a *right* model wrong and silently corrupts accuracy, the self-consistency delta, and any model bake-off — it already caught a bad determinant in the first draft of the college set. **Edit a question, edit its verification.** Run it before trusting any generator number.
- **evaluation/eval.sh** — pod runner that wraps the GPU eval: CUDA check → data check → **prefetch all models before any testing** → the sweep, with an optional `--answers` run. See `SETUP.md § GPU eval run`.
- **evaluation/calibrate_floor.py** — sets `KBM_RELEVANCE_FLOOR` from data, two ways. `--corpus-check` runs the real pipeline against a real user index with on-topic (gold set) and deliberately-absent questions, which is the deployment-shaped bound. The default mode scores all 34,813 human-graded pairs of **ARQMath-1** (`hcju/mseqa`, from MIRB, CC-BY-4.0) with the shipping reranker and sweeps the floor for abstention. The external set exists because calibrating a threshold needs **negatives**, and `goldset.jsonl` has none — every row is a question generated *from* its gold chunk, so its positives are vocabulary-matched by construction and would drag the floor upward. ⚠️ That run also measured **pairwise AUC 0.60** for bge-reranker-v2-m3 on human relevance grades, corroborating MIRB's finding that it degrades math retrieval — our final ranking *and* our abstention gate both depend on that model. It is the one script needing `requirements-eval.txt` (`datasets`).
- **evaluation/EVALUATION.md** — the evaluation protocol: what's measured, why, the gold-set caveats, cost expectations, and how to act on the numbers. **Read before changing retrieval.**
- **Information_files/ERRORS.md** — a log of failures actually hit, their real causes, and the fixes. Kept because in nearly every case the symptom pointed somewhere other than the cause (a CUDA build that reports "no GPU", a clean merge that breaks every entry point, an upload path that silently triples the index). **Check it before debugging an environment or ingest problem**, and add an entry whenever a bug takes more than a few minutes to diagnose.
- **Information_files/AGENT.md** — agent mode's decision record: the two tool protocols and why a model gets exactly one, the three tools, the `user`-is-closed-over rule, why provenance did not move — and **why the loop is hand-rolled rather than a LangGraph agent**, with the four conditions that would make migrating worth it. Read it before adding a tool or reaching for a graph framework.
- **Information_files/MEMORY_DESIGN.md** — cross-conversation memory's decision record (`kbm/memory.py`): why writes are human-curated rather than model-decided, why JSONL and not a database, the `mem_<name>` Chroma collection as the v2, the `{memory}` prompt-slot placement and its KV-cache rationale, and the out-of-scope list. Read it before adding an automatic-capture path.
- **Information_files/IMAGE_DESIGN.md** — the decision record for resolving indirect image references ("the most recent photo", "the figure from chapter 3"), not yet implemented: no-retention chat-upload captions folded into `history`, vs. a persisted per-document figure sidecar (`<basename>.images.jsonl`) reranked the same way `kbm/memory.py` reranks facts. Read it before adding automatic image logging or a vision-embedding store.
- **Information_files/ARCHITECTURE.md** — the residency map: which stage runs on the GPU, which on the CPU, what sits on the volume, and what is left on the laptop. Answers the question the other docs assume: the GPU runs neural-network forward passes and nothing else (four models), while BM25, RRF, chunking and **Chroma's HNSW search** are all CPU. Also carries the VRAM budget and the local-footprint measurement. Read it before reasoning about where a change will cost time or memory.
- **Information_files/MAIN_LLM_ANALYSIS.md** — what is actually wrong with the generator, and which of four levers matches it. deepseek-math is **not bad at mathematics; it is bad at executing arithmetic** — in every failure examined the method was right and one long division was wrong, and it never wrote the division at all. Carries the published GSM8K/MATH scores for the incumbent and its challengers (one harness, so the rows compare), the traces, and the mechanism: a fixed-depth forward pass cannot run an iterative algorithm, so an un-memorized modulus comes out as associative recall. ⚠️ **It is NOT tokenization** — deepseek-math already uses `individual_digits: True` with zero multi-digit vocab entries, same as Qwen; that hypothesis is the obvious one, it is wrong, and the doc records the one-line check so nobody re-derives it. Explains why sampling was the wrong lever (`EVALUATION.md §11`) and why tool-integrated reasoning is the matched one. Read it before proposing a generator change.
- **Information_files/LATENCY.md** — where query time actually goes (generation is ~95%, retrieval ~4%), the fixes applied, and the measurements behind them. **Read before editing the prompts — `api/chat.py` for the service, `query.py` for the CLI (`web/` has none; it is an HTTP client):** the prompt order is load-bearing — static text → history → context → question — because Ollama only reuses the KV cache of a common prompt *prefix*. Putting per-query context before stable content silently re-prefills the whole prompt every turn.
- **prefetch_models.py** — downloads every HuggingFace model the app needs, before anyone uses it. Exists because the three model sets are fetched at wildly different moments: the embedder (~130MB) and reranker (~2.2GB) load at API startup, so a cold cache just makes startup look hung — but **Marker/surya (~3-4GB) is built inside `extract_marker()` and therefore does not download until the first PDF upload**, where `handle_upload`'s `except` reports the stall as a generic `Ingestion failed: <e>`. Fetches through the pipeline's own loaders, so it pulls exactly the files that will be used and doubles as a "do these load here?" check. Called by `startup.sh` (stage 4, skippable with `--no-prefetch`) and by `evaluation/eval.sh` with `--skip-marker` — **one prefetch implementation; don't reintroduce an inline copy in a shell script.**
- **test_chat.py** — ingests a fixed test doc for a `test` user and drops into the same interactive CLI loop as `query.py`, for manual end-to-end verification.

Note: retrieval logic used to be duplicated between `query.py` and `app.py`. It is now shared via `kbm/retrieval.py` — **do not reintroduce a second copy.** An `eval.py` that measures a reimplementation of the pipeline rather than the pipeline itself will drift from what ships and quietly start lying.

The same trap caught the index paths: `CHROMA_DIR`/`BM25_DIR` were declared in *both* `kbm/retrieval.py` and `ingest.py`, so the reader and the writer could disagree about where the data lived. They now come from `kbm/config.py` alone. `test_chat.py` had a third copy of the problem — it built its own `HuggingFaceEmbeddings` instead of calling `load_embeddings`, so the smoke test would have exercised a different loader (and different device) than the app it was meant to smoke-test. **When you add a path, a model, or a host, define it once and import it.**

## Model & infra

- LLM: **`qwen3:8b`** served via Ollama — the **default** since 2026-08-30, not a constant. Selected by `KBM_LLM_MODEL`; candidates and the protocol for choosing between them are `EVALUATION.md §12`. ⚠️ This default was **chosen, not measured** — `EVALUATION.md §13.6` still has no numbers in it, and the swap was made ahead of that gate deliberately. The reason is a *capability*, not a score: qwen3 is the only pulled model with a `tools` template, so it is the only default under which the generator can run Python and re-search the family's documents mid-answer. Treat §13.6 as still owed, not as satisfied.
- Previous default: `t1c/deepseek-math-7b-rl:Q4` — set aside, not removed. It keeps its `llm_profiles.py` row and its bake-off arm, and `KBM_LLM_MODEL=t1c/deepseek-math-7b-rl:Q4` brings it back in one variable. It is still the comparison §13.6 has to make.
- Embeddings: `BAAI/bge-small-en-v1.5` (HuggingFace, normalized).
- Reranker: `BAAI/bge-reranker-v2-m3` cross-encoder via `sentence_transformers.CrossEncoder` (~2.2GB, downloads to the HF cache on first use — keep the HF cache on `/workspace` on the pod so it survives restarts).
- Generator bake-off candidates (`EVALUATION.md §12`, all Q4_K_M to match the incumbent's Q4): `hf.co/bartowski/Qwen2.5-Math-7B-Instruct-GGUF:Q4_K_M` (no official Ollama library entry — Ollama pulls the GGUF from HF), `qwen2.5:7b-instruct-q4_K_M`, and `qwen2-math:7b-instruct-q4_K_M` as a library-hosted fallback. Published GSM8K/MATH numbers for all of them are tabulated in `EVALUATION.md §12.2` from one harness (arXiv:2409.12122 Table 3) — **reference for choosing what to test, never evidence for what ships**: wrong distribution, public test sets, unquantized. Note the context windows differ 32×: deepseek-math and Qwen2.5-Math are 4,096, Qwen2.5-Instruct is 131,072, and the serving path spends that budget on retrieved chunks + history.
- Tool-capable generator: **`qwen3:8b`** — the only pulled model with a `tools` template, and therefore the only way to run agent mode. It is now the default, so **agent mode is on out of the box** and `GET /healthz` reports `protocol: tools` unless something overrides it. `ollama pull qwen3:8b` is no longer optional.
- Eval-only model: `qwen2:7b` (Ollama) — used by `make_evalset.py` as the *instruct* question-writer and by `eval.py` as the LLM-as-judge. Deliberately **not** deepseek-math (a solver, not a writer; and a model must not grade its own output). Only needed when running the eval harness, not the serving pipeline — `ollama pull qwen2:7b`. ⚠️ It is also the model the agent protocol was first verified on, and it *does* report a `tools` template — its profile sets `tools=False` as policy, not capability, so it cannot quietly become the generator. And when judging Qwen arms in the bake-off, pass `--judge-model` with something non-Qwen: a Qwen judge on Qwen arms is a same-family self-preference risk (`EVALUATION.md §13.3`).
- **Moving off this** — see *Target layout* above: CPU VPS + RunPod Serverless (Marker) + Modal (generator). Until then: designed to run on a RunPod GPU pod; everything must survive on `/workspace` (persistent volume) between pod restarts — `OLLAMA_MODELS`, `HF_HOME`, and **`DATA_DIR`**. The first two cost a ~10GB re-download if missed; `DATA_DIR` is the one that loses the family's uploaded documents outright, because the container filesystem is wiped on restart and the indexes default to the current directory.

## Conventions / constraints

- Prioritize free/open-source models and infra when suggesting changes (Ollama, HuggingFace-hosted models, open embedding models). Do not recommend paid APIs (OpenAI, Anthropic) as the generation backbone.
- Math retrieval quality (notation, proofs, formulas) is a primary concern — consider math-aware chunking/embeddings over generic RAG defaults.
- User wants the option to fine-tune models themselves (embedding and/or generation LLM) down the line.
- Multi-user isolation is per-username directory/collection naming, not real auth — keep this in mind before suggesting security-sensitive changes.
- `chroma_db/`, `bm25_indexes/`, PDFs, and extracted `.mmd` files under `docs/raw`/`docs/extracted` are all gitignored (private user document data) — don't try to commit them.
