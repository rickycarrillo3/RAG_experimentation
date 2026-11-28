# RAG experimentation

A math-focused **RAG question-answering system for family use** — upload a textbook,
ask questions, get worked explanations grounded in the actual book.

The goal is quality comparable to Claude or ChatGPT while running entirely on
**free and open-source models and infrastructure**. No paid APIs anywhere in the
pipeline.

## Where things are

| Path | What it is |
|---|---|
| **[`knowledge-base-math/`](knowledge-base-math/)** | **The project.** The only active code in this repo. |
| [`Base RAG explained/`](Base%20RAG%20explained/) | Background reading: how a RAG pipeline works, start to finish |
| [`info_files/`](info_files/) | Longer reference notes — embeddings, fine-tuning, sparse vs dense retrieval |
| [`CLAUDE.md`](CLAUDE.md) | The working spec: architecture, commands, conventions |
| [`plan.md`](plan.md) | ⚠️ Superseded design doc, kept for its reasoning only |

Everything else — earlier experiments in hybrid retrieval, vision, and
speech-to-text — moved to the `archive/experiments` branch once the math system
outgrew being a side project.

## The pipeline

```
PDF → extract.py → .mmd → ingest.py → BM25 + Chroma (per user)
                                            ↓
                   api/  ←  hybrid retrieval → RRF → cross-encoder rerank → LLM
                    ↑                                        ↑
               web/ (React)                      (agent mode: the model can
          served by api/ itself                   search again, and run Python)
```

- **Extraction** — Marker only (LaTeX-faithful); a failed extraction fails the upload, no fallback
- **Retrieval** — BM25 + `bge-small` dense, fused with Reciprocal Rank Fusion
- **Reranking** — `bge-reranker-v2-m3` cross-encoder over the top-20 candidates
- **Generation** — `qwen3:8b` via Ollama by default; the generator is a
  deployment knob (`KBM_LLM_MODEL`), and naming a model also configures it
- **Tools** — the default generator is tool-capable, so out of the box the model runs
  Python in a sandbox and decides when to search the documents again
  ([`AGENT.md`](knowledge-base-math/Information_files/AGENT.md))
- **Serving** — `api/` is the deployable unit, and it also serves the React UI (`web/dist`)
- **Isolation** — per-username indexes (a naming convention, **not real auth**), which is
  load-bearing once the model can search: see [`DEPLOYMENT.md §8`](knowledge-base-math/Information_files/DEPLOYMENT.md)

## Where it runs (migration in progress)

Moving off a single RunPod GPU pod. The rule: **state lives on one always-on CPU box;
GPUs are rented by the second and hold nothing.**

```mermaid
flowchart LR
    B["Family browser<br/>React: chat, upload, sources"]
    V["<b>CPU box · always on</b><br/>FastAPI + site · BM25 · Chroma<br/>bge-small · bge-reranker-v2-m3 (CPU)<br/>agent loop · sandbox<br/>indexes · memory · telemetry<br/><i>planned</i>"]
    M["<b>Modal</b><br/>qwen3-8B on vLLM<br/>OpenAI-compatible API<br/><i>backend done · app to write</i>"]
    R["<b>RunPod Serverless</b><br/>Marker: PDF → Markdown+LaTeX<br/><i>code done · deploy pending</i>"]
    S["<b>Cloudflare R2</b><br/>extract-tmp/ (deleted per job)<br/>index backups<br/><i>code done</i>"]

    B -- "HTTPS + token" --> V
    V -. "SSE answer stream" .-> B
    V -- "prompt + tools" --> M
    M -. "tokens" .-> V
    V -- "job: two presigned links" --> R
    R -. "status" .-> V
    V -- "PDF, backups" --> S
    S -. ".mmd result" .-> V
    R <-->|"read PDF / write .mmd"| S

    subgraph NEXT["Next steps"]
        direction LR
        N1["1 · R2 bucket"] --> N2["2 · Marker endpoint<br/>on RunPod"] --> N3["3 · Modal app"] --> N4["4 · CPU box,<br/>restore indexes"] --> N5["5 · retire GPU pod"]
    end

    classDef vps fill:#e3f1e9,stroke:#2f6f4f,color:#17212b
    classDef modal fill:#fbeadf,stroke:#b5541b,color:#17212b
    classDef runpod fill:#efe5f8,stroke:#7a3fb0,color:#17212b
    classDef r2 fill:#e1eef8,stroke:#1f6fa8,color:#17212b
    class V vps
    class M modal
    class R runpod
    class S r2
```

Retiring the GPU pod also deletes `ops/idle_stop.py`, `ops/runpod.py` and `docker/Dockerfile.gpu`.
Details: [`CLAUDE.md`](CLAUDE.md) (Target layout), [`SETUP.md §0b`](knowledge-base-math/SETUP.md),
[`DEPLOYMENT.md`](knowledge-base-math/Information_files/DEPLOYMENT.md).

## Getting started

```bash
cd knowledge-base-math
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt        # pinned; read its header before changing
ollama pull qwen3:8b                    # the generator (tool-capable: agent mode is on)
ollama pull qwen2:7b                    # eval only (gold-set author + judge)
ollama pull t1c/deepseek-math-7b-rl:Q4  # optional: the previous default, no tool protocol

python prefetch_models.py              # warm the HF cache (~6GB, one time)

(cd web && npm ci && npm run build)    # the UI, served by the API from web/dist
uvicorn api.main:app --port 8000        # → http://localhost:8000
# or, while editing the UI: `cd web && npm run dev` → http://localhost:5173 (hot reload)
```

If `KBM_API_TOKEN` is set, the UI asks for it once per device as the "family password".

Running on a remote GPU box: see **[`knowledge-base-math/SETUP.md`](knowledge-base-math/SETUP.md)**.

## Docs worth knowing about

- [`SETUP.md`](knowledge-base-math/SETUP.md) — remote GPU pod setup, env vars, troubleshooting
- [`LATENCY.md`](knowledge-base-math/Information_files/LATENCY.md) — where query time actually goes, and the fixes applied
- [`ARCHITECTURE.md`](knowledge-base-math/Information_files/ARCHITECTURE.md) — what runs on the GPU, what on the CPU, and the VRAM budget
- [`AGENT.md`](knowledge-base-math/Information_files/AGENT.md) — the two tool protocols, why a model gets exactly one, and why the loop is hand-rolled
- [`DEPLOYMENT.md`](knowledge-base-math/Information_files/DEPLOYMENT.md) — hosting, cost, env vars, and what the sandbox does and does not protect
- [`ERRORS.md`](knowledge-base-math/Information_files/ERRORS.md) — failures actually hit and what really caused them; **check before debugging an environment problem**
- [`evaluation/EVALUATION.md`](knowledge-base-math/evaluation/EVALUATION.md) — the eval protocol; **read before changing retrieval**
