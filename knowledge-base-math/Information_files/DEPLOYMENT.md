# Deployment

How this runs somewhere other than a laptop, and what it costs.

Target: reachable by 1–5 family members, 2–4 hrs/day, **under $30/month**, on free/open
models throughout.

---

## 1. Shape

```
            ┌─ RunPod GPU pod (on-demand, stopped when idle) ────┐
 browser ──▶│  uvicorn --workers 1  :8000          api/main.py   │   docker/Dockerfile.gpu
            │    /            React UI (web/dist, static)        │   startup.sh
            │    /api/*       the API, behind KBM_API_TOKEN      │
            │    ├─ kbm/retrieval.py  (BM25 + Chroma + reranker) │
            │    ├─ extract.py    (Marker, GPU)                  │
            │    └─ Ollama        (generator, :11434 loopback)   │
            │  idle watchdog ─── no /chat for N min ─▶ stop self │
            └─ /workspace network volume ───────────────────────┘
                 chroma_db/  bm25_indexes/  telemetry/
                 ollama-models/  .cache/huggingface/
                       │
                       └─▶ ops/backup_indexes.py ─▶ S3-compatible archive
```

One pod, one process, one port. The UI is the React build in `web/dist`, produced by a
Node stage in `docker/Dockerfile.gpu` and served by the same uvicorn as the API; the
browser is still just an HTTP client of `api/`, it simply loads its JavaScript from the
same origin. For which stage runs on which piece of hardware — and why only four things
ever touch the GPU — see **`ARCHITECTURE.md`**.

### What happened to the split

Until the Gradio UI was deleted this was two pods: an always-on CPU pod (~$7/mo) running
`app.py`, and this GPU pod. The CPU pod existed for one reason — Gradio was a *server*,
so it could hold `RUNPOD_API_KEY` and start a stopped GPU pod when someone opened the
page (the wake path, §5). A static React bundle cannot hold that key, so serving it from
anywhere other than the GPU pod would buy nothing, and the CPU pod went with Gradio.

The boundary that mattered is unchanged: retrieval, extraction and generation stay
together, because agent mode's `search_documents` runs *inside* the generation loop
(`ARCHITECTURE.md §2`, row 7b) and splitting them would put a network hop mid-answer.

**What was given up is auto-wake.** A family member who opens the link while the pod is
stopped gets a dead URL again (§5). Getting it back means a small always-on server that
holds the key — `ops/runpod.start_pod()` is kept for exactly that.

---

## 2. Cost

| Line | Rate | Monthly |
|---|---|---|
| RTX A5000 24GB, **community** cloud | $0.16/hr × 3.5 hr/day × 30 | **$16.80** |
| Network volume, 50GB | $0.07/GB/mo | **$3.50** |
| Backup storage (S3-compatible, a few GB) | ~$0.005–0.015/GB/mo | **< $1** |
| | | **≈ $21/mo** |

Dropping the CPU pod (with Gradio) took ~$7/mo off; the price is the wake path (§1, §5).

Four things are load-bearing:

- **The pod must actually stop.** An always-on 24GB card is ~$115/mo. `ops/idle_stop.py`
  is what keeps this honest; without it there is no budget, only an intention.
- **Card choice.** RTX 4090 community is $0.34/hr → $35.70/mo on compute alone, over
  budget before storage. The A5000's 24GB covers the ~10.7GB steady-state query footprint
  on the default generator (`qwen3:8b`, agent mode), or ~8GB if you fall back to deepseek
  (`ARCHITECTURE.md §4`), with room for a Q8 generator either way — so the cheap card is
  also the sufficient one. **If the generator benchmark picks a model needing >24GB,
  this table has to be redone** — treat that as an exit criterion of the benchmark, not
  a detail. Agent mode does not trip it, but it was checked rather than assumed.
- **Network volume, not container disk.** RunPod bills container/volume disk at
  **$0.20/GB/mo while the pod is stopped**, versus $0.07/GB/mo for a network volume.
  50GB of model weights on container disk would cost more sitting idle than the GPU
  costs running.

---

## 3. Environment

Deployment knobs shared with the CLI live in **`kbm/config.py`**
(`DATA_DIR`, `CHROMA_DIR`, `BM25_DIR`, `OLLAMA_BASE_URL`, `REQUIRE_GPU`). `api/settings.py` holds only what is specific to the HTTP
service. Do not add a second name for the same thing in both — see `SETUP.md §3`.

| Variable | Purpose |
|---|---|
| `KBM_API_TOKEN` | **Required in any deployment.** Bearer secret for the API, and the "family password" the web UI asks for once per device; fully open without it. See §4. |
| `DATA_DIR` | Root for `chroma_db/`, `bm25_indexes/`, `telemetry/`. Set to `/workspace/kb-data` on the pod. |
| `REQUIRE_GPU` | `1` turns a silent CPU fallback — which looks exactly like success, only 10–40× slower — into a startup error. |
| `KBM_RELEVANCE_FLOOR` | Cross-encoder score below which we answer in `general` mode. Sigmoid scale (0–1). |
| `KBM_IDLE_STOP_MINUTES` | Minutes idle before the pod stops itself. `0` disables. |
| `RUNPOD_API_KEY`, `RUNPOD_POD_ID` | Pod identity and account credential, for idle-stop. Without them idle-stop warns and does nothing. ⚠️ This key controls the whole RunPod account — never put it anywhere the web bundle could read it. |
| `KBM_CORS_ORIGINS` | Comma-separated browser origins the API accepts. Defaults to the localhost dev origins (Vite on 5173). The built UI is same-origin and needs nothing here; this is only for a frontend hosted elsewhere. No wildcard: `allow_credentials=True` forbids it, and a wildcard plus a bearer token means any page a family member visits can spend that token. |
| `KBM_BACKUP_URL` | `s3://bucket/prefix` for the index archive (`ops/backup_indexes.py`). **Unset disables backups entirely** — which is the laptop default and, until this is set on a pod, means the indexes still exist in exactly one place. |
| `KBM_BACKUP_ENDPOINT` | S3-compatible endpoint (Backblaze B2, Cloudflare R2, RunPod's own S3 API). Omit for real AWS. |
| `KBM_BACKUP_KEEP` | How many archives to retain before pruning the oldest. Default `7`. |
| `KBM_EXTRACT_ENDPOINT` | RunPod Serverless endpoint id for the Marker worker (`ops/marker_worker.py`, `docker/Dockerfile.marker`). Set → PDFs are extracted on a stateless remote GPU, so this host needs none; unset → Marker runs locally. Needs `RUNPOD_API_KEY` and the `KBM_BACKUP_URL` bucket: the PDF and result travel through `extract-tmp/` as presigned URLs (job payloads cap at ~10–20 MB) and are deleted after every job. Set a 1-day lifecycle rule on `extract-tmp/` as the backstop. |
| `KBM_EXTRACT_TIMEOUT_MIN` | Give up on a remote extraction (and cancel the job) after this many minutes. Default `30`. |
| `KBM_LLM_BACKEND`, `KBM_LLM_BASE_URL`, `KBM_LLM_API_KEY`, `KBM_LLM_EXTRA_BODY` | `openai` sends generation to an OpenAI-compatible host (vLLM on Modal, OpenRouter, …) instead of Ollama. TIR and continuation are off there. See `kbm/config.py`. |
| `KBM_LLM_MODEL` | The generator's Ollama tag. Selects a profile in `kbm/llm_profiles.py` that supplies the window size, decode budget and whether the Python sandbox is enabled — so naming a model configures it. Default: `qwen3:8b` (defined once, in `kbm/config.py`; `startup.sh` and `evaluation/eval.sh` read it from there). Set it to `t1c/deepseek-math-7b-rl:Q4` for the previous default. |
| `KBM_NUM_PREDICT`, `KBM_KEEP_ALIVE` | Decode cap, and how long Ollama holds the weights in VRAM. Keep `KEEP_ALIVE` **≥** the idle-stop window — see §5. `NUM_PREDICT` now defaults per model (350 for deepseek, 1024 for a TIR model, which needs room to reason, write a program, and reason again). |
| `KBM_NUM_CTX` | Context window sent to Ollama. Defaults to the model's real window. **Do not raise it above what the model was trained for** — Ollama will not refuse, it will degrade. Ollama also shifts an overflowing context from the *left*, which eats the system prompt first and silently. |
| `KBM_TIR` | `1`/`0` forces tool-integrated reasoning on or off, overriding the model's profile. On, the generator may write Python and have it executed between passes (§8). |
| `KBM_TOOLS` | `1`/`0` forces **native tool calling** on or off, overriding the model's profile. On, the generator gets `search_documents`, `run_python` and `list_documents` as JSON tools — it can compute, and it can search the family's documents again mid-answer (`AGENT.md`, §8). **Takes precedence over `KBM_TIR`**, which is forced off whenever this is on: a model must never be handed both protocols. Forced onto a model with no tools template, the server logs an error and downgrades rather than failing every answer. |
| `KBM_SANDBOX_TIMEOUT` | Wall-clock seconds for one sandboxed program. Default `10`. |
| `KBM_SHOW_TOOL_CODE` | `1` shows the student the raw ```python block instead of just the computed result. Off by default — the same escape hatch as `KBM_SHOW_DIAGNOSTICS`, for the same reason. |
| `KBM_MAX_CONTINUATIONS` | How many times the server may resume an answer cut off at `KBM_NUM_PREDICT`. `0` = label it truncated instead. |
| `KBM_SHOW_DIAGNOSTICS` | `1` lets `GET /jobs/{id}` return `diagnostic`, so the web UI shows the technical cause under an upload failure. Off by default — the server blanks the field, the family sees plain sentences, the log keeps the exception. |
| `KBM_ENABLE_DOCS` | `1` serves `/docs`, `/redoc`, `/openapi.json`. Defaults **on** with no `KBM_API_TOKEN` (laptop) and **off** once one is set — those routes belong to the app, not the router, so the token never covered them. |
| `KBM_TELEMETRY_SALT` | Salt for hashing usernames in the event log. Set it per deployment. |
| `OLLAMA_MODELS`, `HF_HOME` | Must point at the volume, or ~15GB of weights re-download on every wake (`SETUP.md`). |

Run:

```bash
cd knowledge-base-math
(cd web && npm ci && npm run build)   # once; the image does this for you
uvicorn api.main:app --host 0.0.0.0 --port 8000   # UI at /, API at /api/* (and /*)
```

---

## 4. Auth — read this before exposing a port

Per-user isolation is a **lowercased username string**, with no verification
(`CLAUDE.md`). It separates one family member's documents from another's; it does not
authenticate anyone. On a public URL with no token, anyone who finds the host can read
every uploaded document by guessing a name.

There is **one lock: `KBM_API_TOKEN`.** Every API route sits behind it, under both `/`
and `/api`. The web UI asks for it as the "family password", keeps it in the browser's
localStorage, and sends it as the bearer header. The static bundle at `/` is *not*
behind it — it is public JavaScript and holds no data — so a stranger who finds the URL
sees a password box and nothing else.

This replaced Gradio's `APP_AUTH` login, which existed because the Gradio *server* held
the token on the browser's behalf. Two consequences of the browser holding it instead:
it is one shared secret rather than per-person logins, and anything that can run script
on the page could read it — so keep the UI free of raw-HTML rendering (react-markdown
does not render HTML by default; keep it that way). Neither lock was ever multi-user
auth: real per-user auth is separate work, needed before this is shared beyond people
who already trust each other with one password.

### Which ports to expose

**HTTP `8000` only** — the UI and the API, one door, guarded by `KBM_API_TOKEN`:

- **`KBM_API_TOKEN` is not advisory.** Without it, port 8000 is an open document store
  for anyone who finds the host and guesses a username.
- **Use TLS.** RunPod's `proxy.runpod.net` HTTP service terminates HTTPS for you; a raw
  TCP mapping does not, and a bearer token over plain HTTP is a token in cleartext.

Add TCP `22` only if you want `scp` for the eval corpus.

**Never expose `11434`.** Ollama's API is unauthenticated: a public port there lets anyone
run inference on the GPU you are paying for.

CORS only matters for a frontend on *another* origin (the Vite dev server). If you ever
host the UI elsewhere, add that origin to `KBM_CORS_ORIGINS`; keep it a list — a wildcard
plus a bearer token means any page a family member visits can spend that token.

---

## 5. Wake / sleep

**Sleep** is automatic via `ops/idle_stop.py`: no `/chat` for `KBM_IDLE_STOP_MINUTES`
and the pod calls RunPod's REST API to stop *itself*. It defers while an ingest job is
running — stopping mid-Marker would lose the work and leave a half-built index. Note it
stops rather than terminates, so the volume and its model weights survive.

### keep-alive vs idle-stop — two timers, one of them free

They sit at different layers and are easy to conflate:

| | `KBM_KEEP_ALIVE` | `KBM_IDLE_STOP_MINUTES` |
|---|---|---|
| Controls | Ollama holding weights in VRAM | whether the pod exists |
| On expiry | model unloads; next query reloads it (~10-20s) | **pod stops; billing stops** |
| Affects the bill | no — the pod bills regardless | **yes, entirely** |

**Idle-stop is the outer bound.** The model cannot stay resident longer than the pod
lives, so a keep-alive longer than the idle window is simply never reached — harmless.

Setting keep-alive *shorter* than the idle window is the real mistake. With keep-alive
5m and idle-stop 10m, the model unloads at minute 5 while the pod keeps billing until
minute 10; a question at minute 6 pays a reload for no saving at all. **Keep it ≥ the
idle window** — the `30m` default is fine with idle-stop at 10.

The one reason to lower it is VRAM: upload peaks at ~12-13GB with the generator resident
(`evaluation/EVALUATION.md §6`), so drop it toward 0 during ingest if it ever OOMs.

### Wake is two things, and neither is automatic

Sleep is one action; wake is two, and it is easy to plan for only the first:

1. **The pod must be started.** A stopped pod has no container and no network — the
   `proxy.runpod.net` URL fails outright. Opening the link does not wake anything.
2. **The processes must be started.** A pod start recreates the container from the image,
   so nothing is running: no Ollama, no uvicorn. `/workspace` survives; running
   processes do not. `startup.sh` is what brings them back.

Starting the pod:

```bash
curl -X POST https://rest.runpod.io/v1/pods/$RUNPOD_POD_ID/start \
     -H "Authorization: Bearer $RUNPOD_API_KEY"
```

### Automate step 2 with the container start command

RunPod's **Container Start Command** runs on every pod start. Point it at the script and
a wake brings the app up with no terminal involved:

```
bash -lc 'cd /workspace/RAG_experimentation/knowledge-base-math && bash startup.sh --no-prefetch'
```

Output lands in the pod's log tab. Use `--no-prefetch` on this path: `prefetch_models.py`
loads the embedder and reranker to verify them, and the API loads them again thirty
seconds later — on a warm volume that is a duplicated ~30 s on every single wake. Keep the
full `bash startup.sh` for manual runs, where a cold cache or a fresh `git pull` makes the
check worth paying for.

### What the cold path actually costs

| Step | Cost |
|---|---|
| Pod start (container created, volume mounted) | ~30 s |
| `startup.sh`: torch import + CUDA check, Ollama start | ~10–20 s |
| API startup: embedder + 2.2 GB reranker loaded | ~30 s |
| First query: Ollama loads the generator from the volume | ~10–20 s (4.2 GB; longer on a bigger generator) |
| **Click → first token** | **~1–2 min** |

⚠️ **This is an estimate assembled from component measurements, not an end-to-end
timing.** The figure the deployment was planned against was "30–60 s", which counted only
pod start plus the model load and missed the two model-loading stages in between. Time a
real wake and replace this table with the measured number — and if it lands materially
above 2 minutes, that is a finding, not a detail.

`GET /healthz` reports `model_loaded`, which is the flag a client should poll — after a
cold start the API answers HTTP 200 well before the model is resident, so a client that
only checks for 200 fires its first question into a model load and looks broken.

It also reports **`protocol`** (`tools` / `tir` / `none`) — the arm that is actually live,
after the startup capability probe. Worth reading once per deploy rather than per query:
`KBM_TOOLS` can ask for a protocol the model has no template for, and the server downgrades
and carries on rather than failing every answer. `startup.sh` prints it at stage 4 for the
same reason.

`/healthz` sits **behind `KBM_API_TOKEN`** like every other endpoint: every caller today
(`startup.sh`, the web UI once the password is entered, you over SSH) already holds the
token, so an unauthenticated probe would buy little — and the UI uses the 401 itself as
its "ask for the password" signal. Note the consequence
for the wake page in §6 — it would need a credential to poll readiness, which is an
argument for giving that page its own narrow endpoint rather than for opening this one.
Poll the **status code**, not merely whether the request completed: a 401 and a 500 are
both "not ready", and treating any response as success is how a broken API reads as
healthy.

### The wake gap — open again

Waking is manual: start the pod from the RunPod dashboard (or the `curl` above), and the
container start command brings the app up. A family member who opens the link while the
pod is stopped gets a dead URL with no explanation.

It was closed for a while. Gradio's `app.py` ran on an always-on CPU pod holding
`RUNPOD_API_KEY`; on each request it probed `/healthz`, called `ops.runpod.start_pod()`
if nothing answered, and showed the wait as progress. That died with Gradio, because a
static React bundle cannot hold an account-wide credential.

To restore it, the browser needs somewhere always-on to ask: a tiny server (a few dozen
lines around `ops.runpod.start_pod()`, behind its own login) that the UI calls when
`/healthz` does not answer. That host is where the key would live — never the bundle.

---

## 6. Known gaps

- **Nothing verifies the generator before the pod says it is ready.** `startup.sh` pulls
  `KBM_LLM_MODEL` and `api/deps.py` asks Ollama whether it has a tools template, but
  `prefetch_models.py` is HuggingFace-only by design, and a pod whose Ollama is slow to
  answer falls back to trusting the profile. The failure that remains is a model that is
  present but wrong for the job — nothing checks that the thing serving the family is the
  thing the operator intended beyond the tag matching.
- **The cost model is wall-clock and does not price tool rounds.** §2 assumes 3.5 hr/day.
  A tool-using answer is still one `/chat`, so the idle-stop trigger is unchanged, but each
  answer holds the pod awake longer — a search re-enters retrieval and re-prefills a
  transcript that grew by a retrieved chunk. `LATENCY.md` names the measurement to take;
  until it is taken, agent mode's effect on the bill is unquantified.
- **Documents still land wherever `DATA_DIR` points.** On the pod that's the network
  volume, which solves the "not on my laptop" problem. It does **not** solve durability:
  a deleted volume is a deleted corpus, and RunPod may terminate a volume whose storage
  charges go unpaid. Moving `chroma_db/` and the uploaded PDFs to a managed store
  (S3-compatible object storage, or a hosted vector DB) is the next step — it also
  decouples retrieval from the GPU pod entirely, which is the same refactor as the
  CPU/GPU split in §1. Worth doing once the corpus is real textbooks rather than test
  files.
- **No quota on uploads.** Nothing limits how many PDFs a user can add or how large they
  are — `/upload` streams to disk without a size check. Since 2026-08-19 the PDF itself is
  not retained (§7), so the volume grows by index size only: ~450 MB per 1000-page
  textbook rather than ~550 MB. That is a smaller slope, not a bound. A family member
  uploading a shelf of textbooks still fills the volume, and a full network volume fails
  writes rather than auto-expanding. Watch `du -sh $DATA_DIR`; a per-user cap is the
  obvious next guard.
- **No per-user auth** (§4). With the split this is now the largest remaining gap in the
  day-to-day experience, the wake path having taken that title with it.
- **The images have never run on a real pod.** `docker/Dockerfile.gpu` was authored on a
  machine with no Docker daemon; CI is the first thing that builds it, and CI has no GPU.
  So the build-time check (`from torchvision.ops import nms`) is verified and
  `torch.cuda.is_available()` on the actual card is not. Run one pod from the image before
  trusting the template.
- **The CUDA base tag is a guess about the target pod's driver.** The image pins the
  toolkit; the pod supplies the driver, and Docker does not bridge a major-version gap.
  `nvidia/cuda:12.8.1-*` needs a 12.x driver. Check `nvidia-smi` on the pod you actually
  rent and rebuild with `--build-arg CUDA_IMAGE=...` if it differs.
- **`ops/idle_stop.py` has never run against a live pod.** It is the difference between
  ~$20/mo and ~$115/mo and carries zero evidence. Verify with
  `KBM_IDLE_STOP_MINUTES=2` before relying on it — a silent failure here surfaces on the
  invoice, not in a log.
- **Backups exist but are off by default.** `ops/backup_indexes.py` archives
  `chroma_db/`, `bm25_indexes/` and `telemetry/` to S3-compatible storage after every
  successful ingest — and does **nothing at all** unless `KBM_BACKUP_URL` is set. Until it
  is set on the pod, this gap is unchanged: uploaded PDFs are not kept, so those indexes
  are the only copy that exists, and losing them means asking the family to re-upload
  every document and paying for Marker again. Setting one variable is the whole fix; not
  setting it is indistinguishable from before.
- **Restore has never been exercised.** Writing an archive is not the same as being able
  to use one. Untar an archive into a fresh `DATA_DIR` and confirm a question still finds
  its sources, before the day you need it.
- **`KBM_RELEVANCE_FLOOR` is calibrated but on a thin sample.** 0.15, set from
  `evaluation/calibrate_floor.py`; see `api/settings.py` for the measurements. The
  deployment-shaped half of that calibration is 19 on-topic and 18 off-topic questions
  against a single chapter — wide separation, small n. Re-run it against real logged
  questions once telemetry has collected them (`EVALUATION.md §10.9`), and re-run it
  after any change of reranker, since the number is a property of that model's output
  scale and does not survive swapping it.

---

## 7. What an upload actually costs you

`POST /upload` → Marker extraction → chunk → BM25 + Chroma. What persists per document,
under `$DATA_DIR`:

| Artifact | Path | Size (measured) |
|---|---|---|
| Source PDF | *(not retained)* | temp dir only, deleted when the job ends |
| Extracted `.mmd` | *(not retained)* | temp dir only, deleted when the job ends |
| Chroma vectors | `chroma_db/` | ~64 KB per chunk with `bge-small` (384-dim) |
| BM25 pickle | `bm25_indexes/user_<u>.pkl` | ~5.8 KB per chunk |

So a 1000-page textbook ≈ 6–7k chunks ≈ **~450 MB of index**, with the PDF costing nothing
after the job ends. Five of them is roughly 2.3 GB — small next to the ~25 GB of model
weights.

**The documents themselves are not kept.** The PDF and its `.mmd` live in the request's
temp directory and are removed when the job finishes, successfully or not. What this buys
is that the pod holds no copy of the family's library; what it costs is that the indexes
become irreplaceable and a chunking change cannot be evaluated against real user documents
without a re-upload. `ARCHITECTURE.md §5` carries the full trade.

Two behaviours worth knowing:

**Re-uploading the same document replaces it, rather than duplicating it.** Chunks are
keyed by `chunk_id` (`<source>::<n>`) and merged with `ingest.merge_chunks`, so the
second upload of `calculus.pdf` overwrites its chunks in place. This still holds now that
extraction happens in a temp directory, and the reason is worth knowing before anyone
refactors that path: `assign_chunk_ids` takes `os.path.basename`, and `mkdtemp()`
randomises the *directory* while the uploaded *file name* is preserved. Randomise the file
name — a uuid prefix, `NamedTemporaryFile` — and every re-upload becomes a duplicate. Before this was fixed,
each upload re-added the user's *entire* accumulated corpus to Chroma — 66 → 136 → 210
entries for uploads of 66, 4 and 4 chunks. Quadratic growth, and it degraded retrieval:
the dense top-k filled with copies of one chunk, so fewer distinct candidates reached the
reranker than `TOP_K` implied.

**Filenames are the identity.** Two different documents both named `notes.pdf`, uploaded
by the same user, collide — the second silently replaces the first, because chunk ids are
derived from the basename. Uploading under distinct filenames avoids it; a content hash
in the chunk id would fix it properly.

**Ingest is serialised** (`_ingest_pool`, one worker). Marker peaks at ~12–13 GB VRAM on
top of a resident generator and reranker (`evaluation/EVALUATION.md §6`), so two
concurrent extractions would race for memory on a 24 GB card. Several uploads at once
queue rather than fail; `GET /jobs/{id}` reports each one's position by status.

---

## 8. The Python sandbox — what it is, and what it is not

With `KBM_TIR` **or `KBM_TOOLS`** on, the generator writes Python and the server executes
it. Two protocols reach the same sandbox — `kbm/tools/tir.py`'s text blocks and `kbm/tools/agent.py`'s native
`run_python` tool — and `kbm/config.py` guarantees a model gets exactly one of them, never
both. That is the point — `evaluation/EVALUATION.md §11.6`
traced the model's errors to arithmetic *execution*, and a model that can call Python does
not compute `2401 mod 13` as 3. It also means **a language model now decides what code
this pod runs**, so be exact about what protects it.

**What is in place.** Three independent layers, in order:

1. An **AST allow-list**, checked before anything runs. Imports are whitelisted (`math`,
   `sympy`, `numpy`, `fractions`, … — the list is short on purpose); `open`, `eval`,
   `exec`, `compile`, `__import__` and any dunder attribute are rejected. Blocking dunder
   access closes the `().__class__.__bases__[0].__subclasses__()` route back to arbitrary
   code without having to enumerate the escapes.
2. A **separate short-lived process** — never a thread — in its own session, its own empty
   temp cwd, and a **scrubbed environment**. The pod's real environment carries HF tokens,
   a `RUNPOD_API_KEY` with the power to stop the pod, and the paths to the family's
   indexes; none of it is visible to generated code.
3. **rlimits** (CPU, address space, file size) plus a wall-clock kill of the whole process
   group, so a program that ignores signals still burns a bounded number of CPU seconds.

**What is not in place.** There is no namespace, no seccomp filter, no container, and
**no network isolation** — outbound sockets are prevented by the import allow-list, which
is a policy check and not a kernel boundary. This is a gate, not a jail.

**The threat it is actually sized for** is a 7B math model emitting a runaway loop or a
typo. There is a second, narrower path worth naming rather than leaving implied: the model
writes code after reading text the family **uploaded**, so a PDF containing instructions
aimed at the model is a prompt-injection route to the sandbox. The layers above bound what
that could achieve on a single-tenant family pod. They would not be sufficient if this were
ever exposed to untrusted users — at that point the execution belongs in a container with
no network, not in this process.

**Agent mode shortens that path, and adds a second thing worth protecting.** With
`KBM_TOOLS` on the model can call `search_documents`, so within a single turn it can read
uploaded text, choose what to search for next, and choose what to execute — the retrieval
and the execution are no longer separated by a request boundary. Two consequences:

- The sandbox's exposure is unchanged in *kind* but reached more readily. The three layers
  above apply identically to both protocols; there is one gate, not two.
- **The second asset is now the other family members' indexes.** `search_documents` takes a
  `query` and nothing else: `user` is closed over from the HTTP request and is not a tool
  parameter, so a poisoned PDF cannot instruct the model to read someone else's documents —
  there is no argument in which to say so. This is the control, it is structural rather than
  a validation check, and `agent.TOOL_SCHEMAS` must never gain a `user` field. Isolation
  here is directory naming, not auth (`CLAUDE.md`), so nothing downstream would catch it.

`KBM_TIR=0` **and `KBM_TOOLS=0`** turns the whole thing off and costs only the accuracy the
tools were buying. `GET /healthz` reports which arm is actually live as `protocol`.
