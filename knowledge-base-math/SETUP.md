# Running on a Remote GPU Pod (RunPod)

The app is machine-independent; what changes between your Mac and a rented GPU box is
**where things are stored**, **where Ollama is**, and **who can connect**. All three are
environment variables (see `kbm/config.py`) — there is no code to edit when you move.

The single rule that governs everything below: **a pod's container filesystem is wiped on
restart, only `/workspace` survives.** Anything expensive to rebuild (model caches) or
impossible to rebuild (the family's uploaded documents) must live on `/workspace`.

---

## 0. From the image (do this instead of §1)

§1 below is a ~12-step manual procedure with four documented traps in it. It is now the
**fallback**, kept because it explains what the image does and because a bare pod is
still sometimes the fastest way to debug. The normal path is a container.

**Why this is the fix for migration pain, specifically.** In §1 the *pod* is the
artifact: its environment is the residue of a procedure someone ran once, months ago,
which cannot be reproduced — only moved. With an image the *image* is the artifact and
the pod is disposable. There is no step at which anyone makes a choice, so a new pod
cannot come out subtly different from the last one.

```bash
# Build and push (from knowledge-base-math/, or let .github/workflows/build.yml do it)
# The image includes the React UI: a Node build stage writes web/dist into it.
docker build -f docker/Dockerfile.gpu -t ghcr.io/<owner>/kbm-gpu:latest .
docker push ghcr.io/<owner>/kbm-gpu:latest
```

Then, once, in the RunPod dashboard:

1. **Templates → New Template** → container image `ghcr.io/<owner>/kbm-gpu:latest`,
   expose HTTP port `8000`, volume mount path `/workspace`, and the environment
   variables from the table at the end of §1. That template is the thing you reuse.
2. Deploy a GPU pod from it with your network volume attached. Port 8000 serves both
   the web UI (at `/`) and the API.

Creating a replacement pod after that is: pick the template, attach the volume, start.

⚠️ **Check the driver, still.** The image pins the CUDA *toolkit*; the pod supplies the
*driver*, and Docker does not bridge a major-version gap. `nvidia-smi` on the target pod
must report CUDA 12.x for the default `nvidia/cuda:12.8.1-*` base. If it reports 13.x,
rebuild with `--build-arg CUDA_IMAGE=... --build-arg CUDA_INDEX=cu130`. This is the one
judgment call from §1 that containerisation does **not** remove — it narrows it from four
steps to one comparison.

### What moves with you, and what does not

A network volume is pinned to its datacenter and does not follow you to another region.
After the image, that splits cleanly in two:

| On the volume | If you land somewhere new |
|---|---|
| Ollama weights (~5GB), HF models (~6GB) | re-downloaded **automatically** by `startup.sh` stages 2–3 — bandwidth, not decisions |
| `chroma_db/` + `bm25_indexes/` | **the only irreplaceable thing** — restore from `ops/backup_indexes.py`, which is why it exists |

So a migration becomes: launch the template in the new region, restore one archive, wait
for the weights. Set `KBM_BACKUP_URL` *before* you need that second row.

---

## 0b. Marker on RunPod Serverless (ingest without a GPU on the API host)

`docker/Dockerfile.marker` is the Marker worker alone (`ops/marker_worker.py`), with the
surya weights baked in. CI pushes it as `ghcr.io/<owner>/<repo>/kbm-marker`. In the RunPod
console → Serverless → New Endpoint, from that image:

| Setting | Value | Why |
|---|---|---|
| GPU | 16 GB+ (A4000 / L4), CUDA 12.x driver | Marker peaks ~3–5 GB; the image pins a 12.8 toolkit |
| Min / max workers | 0 / 1 | scale to zero; one Marker at a time |
| Idle timeout | ~5 s | uploads are rare, so a warm worker is billed for nothing |
| Execution timeout | 30 min | a long textbook; match `KBM_EXTRACT_TIMEOUT_MIN` |
| FlashBoot | on | shorter cold starts |

On the API host set `KBM_EXTRACT_ENDPOINT=<endpoint id>`, `RUNPOD_API_KEY` and the
`KBM_BACKUP_URL`/`KBM_BACKUP_ENDPOINT`/`AWS_*` bucket (Cloudflare R2's free tier works).
Add a lifecycle rule deleting `extract-tmp/` objects after 1 day: the client deletes
them itself, and the rule covers a process killed mid-job. Check it with
`python extract.py some.pdf`, which takes the same remote path as an upload.

## 1. One-time pod setup (manual — the fallback path)

> Prefer §0. Everything here is what `docker/Dockerfile.gpu` already does, in the same
> order and for the same reasons; read it when you want to know *why* the image is shaped
> the way it is, or when you are debugging on a bare pod.

```bash
# ── Caches and data on the persistent volume ──────────────────────────────────
export WORKSPACE=/workspace
export OLLAMA_MODELS=$WORKSPACE/ollama-models          # Ollama models (~5-10GB)
export HF_HOME=$WORKSPACE/.cache/huggingface           # Marker ~3-4GB + reranker 2.2GB + embedder
export DATA_DIR=$WORKSPACE/kb-data                     # chroma_db/ + bm25_indexes/ (user documents)

# ── Code ──────────────────────────────────────────────────────────────────────
git clone https://github.com/rickycarrillo3/RAG_experimentation.git $WORKSPACE/RAG_experimentation
cd $WORKSPACE/RAG_experimentation/knowledge-base-math
# main is current — no branch checkout needed.

# ── Python deps ───────────────────────────────────────────────────────────────
python -m venv venv          # optional; skip to use the pod's system python
source venv/bin/activate

# ── Find out which CUDA the DRIVER supports. Do this before installing torch. ──
# nvidia-smi is the only authority. The CUDA number in RunPod's pod listing is not the
# driver's CUDA version and has been wrong by two major versions.
nvidia-smi | head -3
#   → "CUDA Version: 12.4"  means install a cu12x wheel, NOT cu130.

# ── Deps, THEN torch. The order is deliberate. ────────────────────────────────
# requirements.txt pulls marker-pdf, which pulls torchvision from PyPI. torchvision
# ships compiled ops linked against one exact torch build, so a PyPI torchvision on top
# of a CUDA-index torch breaks every import with "operator torchvision::nms does not
# exist". Installing torch first therefore does NOT work — requirements.txt clobbers it.
# Install requirements first and let the CUDA pair be the last write.
pip install -r requirements.txt

# Match the index to the driver from nvidia-smi above. cu128 for a 12.x driver:
# any CUDA 12.x build runs on a driver supporting 12.0+, so 12.8 is fine on a 12.4
# driver. A 13.x build is NOT — major versions are outside that guarantee.
pip install --force-reinstall \
    torch==2.11.0+cu128 torchvision==0.26.0+cu128 \
    --index-url https://download.pytorch.org/whl/cu128

# --force-reinstall re-resolves torch's dependencies too and drags in the newest Pillow,
# clobbering requirements.txt's pin: "marker-pdf ... requires Pillow<11.0.0, but you have
# pillow 13.0.0". Restore it. Quote it — unquoted, bash reads `<` as a redirect.
# (docker/Dockerfile.gpu does the same step.)
pip install "pillow<11.0.0"

# ── Confirm torch sees the GPU AFTER installing ───────────────────────────────
# The one check worth doing by hand; startup.sh and REQUIRE_GPU also enforce it.
python -c "import torch, torchvision; print(torch.cuda.is_available(), torch.version.cuda, torchvision.__version__)"
#   → True 12.8 0.26.0+cu128      good
#   → False None                  CPU-only wheel — reinstall from the CUDA index
#   → False 13.0                  CUDA build NEWER than the driver — install a LOWER
#                                 major version (see §8)
pip check                         # must report no broken requirements

# ── Ollama ────────────────────────────────────────────────────────────────────
# NOT in the pod image. Install it ON THE VOLUME: the official install script
# (curl https://ollama.com/install.sh | sh) writes to /usr/local/bin, which is container
# filesystem and is wiped on every pod stop — you would re-install it on every wake.
# Note this is the ollama *binary*; OLLAMA_MODELS above is where the weights go.
mkdir -p $WORKSPACE/ollama
# ~1.4GB: the archive bundles the CUDA runners. zstd, not gzip — and note the URL is
# the GitHub release asset directly. ollama.com/download/...tgz 404s: that asset name
# no longer exists (renamed to .tar.zst), and the redirect chain hides it behind a
# generic 404 from a URL that looks official.
curl -fL https://github.com/ollama/ollama/releases/latest/download/ollama-linux-amd64.tar.zst \
  | tar --zstd -x -C $WORKSPACE/ollama
# If tar lacks --zstd:  apt-get install -y zstd  then  zstd -dc file | tar -x -C ...
export PATH=$WORKSPACE/ollama/bin:$PATH
ollama --version

# PERSIST IT. The line above lasts until this shell closes, and the next SSH session gets
# `ollama: command not found` all over again — the single most repeated error in this
# project. startup.sh does not need it (it adds the directory itself), but every
# interactive `ollama` command does, and that is the one nobody remembers.
grep -q '/ollama/bin' ~/.bashrc || echo "export PATH=$WORKSPACE/ollama/bin:\$PATH" >> ~/.bashrc

# ── Models ────────────────────────────────────────────────────────────────────
# Optional: `startup.sh` pulls whichever generator KBM_LLM_MODEL names, so you can skip
# straight to §2 and let it do this. Pulling here just pays the download now, on a volume
# you are already watching, rather than inside someone's first question.
ollama serve &
sleep 3
ollama pull qwen3:8b                     # generator, the default (~5.2GB)
ollama pull qwen2:7b                     # eval only: gold-set author + answer judge
# Optional: the previous default. It is the only arm with NO tool protocol — `ollama show`
# reports it as completion-only, with no tools template — so it is what you pull to compare
# the family's answers against a generator that cannot search or compute. See Information_files/AGENT.md.
ollama pull t1c/deepseek-math-7b-rl:Q4   # previous default (~4.2GB)

# ── HuggingFace models (~6GB cold) ────────────────────────────────────────────
# Worth doing explicitly here rather than letting it happen mid-use. The embedder
# and reranker would download at app startup anyway; Marker's models would NOT —
# they wait until the first PDF upload, where a multi-GB download surfaces to
# whoever uploaded it as "Ingestion failed". startup.sh runs this too, so this is
# really just to pay the cost now, on a volume you're already watching.
python prefetch_models.py
```

### A note on the pod's CUDA version

**Trust `nvidia-smi` on the pod. Do not trust the CUDA number in RunPod's listing.**

This was learned the expensive way: a pod listed as CUDA 14.2 reported
`Driver Version: 550.127.05 / CUDA Version: 12.4` once running — two major versions
lower. cu130 wheels installed cleanly, imported cleanly, and reported
`torch.cuda.is_available() == False` with an idle A5000 sitting right there.

The rule that actually governs it:

- **Within a CUDA major version, compatibility is guaranteed.** Any 12.x build runs on a
  driver supporting 12.0 or later (driver ≥ 525). So cu128 on a 12.4 driver is fine, and
  you do not need to match minor versions.
- **Across a major version, it is not.** A 13.x build on a 12.x driver fails — the driver
  is older than the toolkit, which is the direction that does not work.

So: read the driver's CUDA version off `nvidia-smi`, then pick the **highest published
index sharing that major version** (12.4 driver → `cu128`). Judge the result by
`torch.cuda.is_available()`, never by matching version numbers to a dashboard label.

For the record, the cu14 question is moot: `download.pytorch.org/whl/cu140/` returns 403
and the newest published index is cu130.

### Set these in the RunPod dashboard → your pod → **Environment Variables**

So every future session inherits them without re-exporting:

| Variable | Value | Why |
|---|---|---|
| `OLLAMA_MODELS` | `/workspace/ollama-models` | else a ~5GB re-pull every restart |
| `HF_HOME` | `/workspace/.cache/huggingface` | else a ~6GB re-download every restart |
| `DATA_DIR` | `/workspace/kb-data` | **else every uploaded document is lost on restart** |
| `KBM_API_TOKEN` | a long random string | **the family password** — the web UI asks for it once per device. Unset, the pod URL is open to anyone who has it |
| `REQUIRE_GPU` | `1` | turns a silent CPU fallback into a startup error |
| `KBM_LLM_MODEL` | *(optional)* `t1c/deepseek-math-7b-rl:Q4` | the generator to pull **and** serve; leave unset for the repo default, `qwen3:8b`. Set it only to run a different arm. This is the only channel `startup.sh` has for model selection |
| `KBM_TOOLS` | *(optional)* `1` / `0` | force native tool calling on or off, overriding the model's profile. Takes precedence over `KBM_TIR` |

---

## 2. Every session

**From the image (§0) there is no "every session" step** — the entrypoint is
`startup.sh` and it runs when the container starts. What
follows is the manual path, and the reference for what those entrypoints do.

```bash
cd /workspace/RAG_experimentation/knowledge-base-math
bash startup.sh                             # default generator (qwen3:8b, agent mode on)
KBM_LLM_MODEL=t1c/deepseek-math-7b-rl:Q4 bash startup.sh   # the previous default, no tools
```

**On the manual path, build the UI once** — the pod has no Node by default, and without
`web/dist` uvicorn serves the API alone (`startup.sh` warns). Either install Node on the
pod, or build on your laptop and copy the folder over:

```bash
(cd web && npm ci && npm run build)    # writes web/dist/
```

You do **not** need to `ollama pull` first — stage 2 pulls whatever `KBM_LLM_MODEL` names.
And if a bare `ollama …` gives you `command not found`, the `~/.bashrc` line from §1 is
missing on this pod; `startup.sh` itself is unaffected either way. **From the image that
cannot happen** — `docker/Dockerfile.gpu` installs Ollama to `/usr/local/bin`, which is
correct there precisely because the container filesystem is the artifact and comes back
on every start.

`startup.sh` starts Ollama (if not already up), then uvicorn on port 8000, serving the
web UI and the API together. Open the public URL in your browser:
- RunPod dashboard → your pod → **Connect** → **HTTP Service** → port `8000`

**Expose HTTP port `8000` only.** 11434 (Ollama, unauthenticated) must never be public. `/docs` is *off*
whenever `KBM_API_TOKEN` is set — those routes sit outside the token — so add
`KBM_ENABLE_DOCS=1` if you need them, and only over the SSH tunnel. Full reasoning in
`Information_files/DEPLOYMENT.md §4`.

`startup.sh` **installs nothing** — it starts things. Creating the venv and the two `pip
install` steps in §1 are one-time; this is what runs every session. Note that a missing
torch and a missing GPU both surface as stage 1's "No CUDA device visible to torch", so
if you see that on a fresh clone, check the install before you blame the pod.

To run it automatically on every pod start, set RunPod's **Container Start Command** —
see `Information_files/DEPLOYMENT.md §5`.

> **Set `KBM_API_TOKEN` before exposing the port.** Without it the API is open and the
> per-username "isolation" is just a guessable string — anyone who finds the host reads
> every uploaded document. See `Information_files/DEPLOYMENT.md §4`.

For hosting shape, cost, idle-stop and the full environment-variable table, see
**`Information_files/DEPLOYMENT.md`**.

---

## 3. What the environment variables do

All defined in `kbm/config.py`; every default reproduces the original local-Mac behaviour, so
nothing changes until you set one.

| Variable | Default | Effect |
|---|---|---|
| `DATA_DIR` | `.` | base dir for `chroma_db/` and `bm25_indexes/` |
| `CHROMA_DIR` / `BM25_DIR` | `$DATA_DIR/...` | override either index path outright |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | point the app at an Ollama on another host |
| `API_PORT` | `8000` | the one port: web UI + API |
| `REQUIRE_GPU` | unset | `1` = refuse to start without CUDA |
| `KBM_LLM_MODEL` | `qwen3:8b` (from `kbm/config.py`) | which generator to pull and serve. Naming a model also configures it — window, decode budget and tool capability come from `kbm/llm_profiles.py`. `startup.sh` reads the default out of `config.py` rather than repeating the tag, so the pod cannot serve a model the repo no longer defaults to |
| `KBM_TOOLS` | from the model's profile | `1`/`0` forces native tool calling (`search_documents`, `run_python`, `list_documents`). Wins over `KBM_TIR` |
| `KBM_TIR` | from the model's profile | `1`/`0` forces the ` ```python ` text protocol. Forced off whenever tools are on |
| `KBM_NUM_CTX` / `KBM_NUM_PREDICT` | from the model's profile | window and decode cap; override only to test |
| `KBM_API_TOKEN` | unset (**app is open**) | bearer token for `api/`, typed into the web UI as the "family password" — see `Information_files/DEPLOYMENT.md §4` |
| `KBM_SHOW_DIAGNOSTICS` | unset | `1` = upload errors show their technical cause in the web UI |

**Agent mode is the default.** The default generator has a tools template, so `bash
startup.sh` already gives you the arm where the model searches the documents and runs
Python. To get back to a generator with no tool protocol:

```bash
KBM_LLM_MODEL=t1c/deepseek-math-7b-rl:Q4 bash startup.sh
```

Stage 4 prints which protocol actually came up (`native tool calling`, `tool-integrated
reasoning`, or `no tool protocol`) — if you asked for one and see "no tool protocol", the
model was not pulled or has no tools template, and the log above says which.
`Information_files/DEPLOYMENT.md §3` is the full variable list.

**On the family password:** it is one shared front-door lock, not real authentication.
Behind it, users are still just lowercased strings typed into a textbox — anyone who has
the password can read any user's documents by typing their name. Fine for family; not
fine for a link shared more widely.

---

## 4. Moving your existing documents to the pod

`chroma_db/` and `bm25_indexes/` are gitignored (private document text), so they do **not**
arrive with `git pull`. Two options:

**Re-ingest on the pod** (simplest, and faster on a GPU) — upload the PDFs or `.mmd` files,
then:
```bash
python ingest.py --user alice docs/extracted/textbook.mmd
```

**Or copy the indexes up** and skip re-ingesting:
```bash
# from your Mac, into whatever DATA_DIR points at
scp -r knowledge-base-math/chroma_db      pod:/workspace/kb-data/
scp -r knowledge-base-math/bm25_indexes   pod:/workspace/kb-data/
```
The indexes are portable as long as the embedding model matches — an index built with
`bge-small` must be queried with `bge-small`, or the vectors are meaningless.

---

## 5. GPU eval run

A **parity check** against the Mac baseline in `evaluation/EVALUATION.md §7` (does the pod
reproduce the numbers, and how fast), plus `--answers` (LLM-judged end-to-end answers — too
slow on CPU, affordable on GPU).

**Get the corpus onto the pod out-of-band.** The curated gold set
(`evaluation/goldset.jsonl`) is **tracked** and arrives with `git pull`. The extracted
`.mmd` under `docs/extracted/` is **gitignored** and does not — upload it with the RunPod
file uploader or `scp` to the matching path:
- `knowledge-base-math/docs/extracted/calculus_chainrule.mmd`

> ⚠️ Do **not** re-extract the PDF or regenerate the gold set on the pod. A fresh extraction
> shifts chunk boundaries, the `<source>::<n>` chunk_ids change, and every gold label
> silently breaks. Uploading the same `.mmd` is what makes it a *parity* run against an
> identical exam.

```bash
cd /workspace/RAG_experimentation/knowledge-base-math
bash evaluation/eval.sh              # GPU check → data check → prefetch → 9-combo sweep
bash evaluation/eval.sh --answers    # also ingest + eval.py --all --answers (Ollama-judged)
```

`eval.sh` itself needs nothing beyond `requirements.txt`. Only
`evaluation/calibrate_floor.py`, run by hand, needs the harness extra:

```bash
pip install -r requirements-eval.txt   # datasets, for the ARQMath floor calibration
```

The harness ships **inside the GPU image** (`.dockerignore` excludes only
`evaluation/results/`), so these commands work on a pod built from `docker/Dockerfile.gpu`
with no repo checkout. Run them from `knowledge-base-math/`: the scripts' own files
resolve relative to themselves, but the indexes they read still come from `DATA_DIR`.

**Generator work** — which model, and whether a tool protocol earns its keep. Every arm
goes through the same script on purpose: it is what supplies the CUDA check, the data
check, the prefetch, `ollama pull`, and the sympy verification of the answer key. An arm
run as a bare `python` skips all of that and is not comparable with one that does not.

```bash
# Which model? Paired McNemar over the same 30 questions (EVALUATION.md §12).
python evaluation/model_bakeoff.py --check     # what is pulled, and the published numbers
python evaluation/model_bakeoff.py             # ~15 min on a pod

# Which tool protocol? Same model, one variable (EVALUATION.md §13).
GEN_MODEL=qwen3:8b bash evaluation/eval.sh --skip-sweep --self-consistency          # CoT
GEN_MODEL=qwen3:8b bash evaluation/eval.sh --skip-sweep --self-consistency --tir    # arm D
GEN_MODEL=qwen3:8b bash evaluation/eval.sh --skip-sweep --self-consistency --tools  # arm E
```

Read the **TOOL USE** block before the accuracy table: `greedy answers that ran a program:
0/30` means the arm measured plain chain-of-thought whatever the accuracy column says.

Results land in `evaluation/results/`. Compare recall@1/@5/@pool, MRR, nDCG against the §7
Mac table — they should match within noise; a real divergence points at an env or
model-version difference, not the pipeline. `answer_score_1to5` (judged by `qwen2:7b`) is
end-to-end answer quality per config.

---

## 6. Updating the app

```bash
cd /workspace/RAG_experimentation && git pull
```
Then restart with `startup.sh`. Your indexes live in `DATA_DIR`, outside the repo, so a
pull never touches them.

---

## 7. Syncing an existing local venv

```bash
cd knowledge-base-math
source venv/bin/activate
pip install -r requirements.txt
pip check          # should print "No broken requirements found."
```

An install that reports a package version outside another's declared range is
inconsistent in a way pip's resolver would never produce from scratch, which is exactly
what pinning is meant to prevent. (Gradio is no longer a dependency; `pip uninstall
gradio` in an old venv is optional and harmless.)

---

## 8. Troubleshooting

**"REQUIRE_GPU=1 but torch.cuda.is_available() is False"** — three different causes, and
`torch.version.cuda` tells them apart. Check it before reinstalling anything:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"
nvidia-smi | head -3
```

| Printed | Meaning | Fix |
|---|---|---|
| `False None` | CPU-only wheel | reinstall from the CUDA index (§1) |
| `False 13.0` | CUDA build **newer** than the driver | install a **lower** major version — see §1 |
| `False 12.8` + `nvidia-smi` fails | no GPU in the container | wrong pod type, or GPU not attached |

The middle row is the one that wastes time: the wheel is correct, `--force-reinstall`
changes nothing, and `is_available()` returns False silently rather than raising.
`python -c "import torch; torch.cuda.init()"` surfaces the real error.

**`RuntimeError: operator torchvision::nms does not exist`** (or any traceback from
`torchvision/_meta_registrations.py`) — torch and torchvision are from different builds.
`pip list | grep -i torch` will show one with a `+cuXXX` suffix and one without; the bare
one came from PyPI via `marker-pdf`. Uninstall both and reinstall as a pinned pair from
one index (§1). `--force-reinstall` alone is not enough — uninstall first, or stale
compiled objects survive.

**The app starts but answers are very slow** — check the startup log for
`[config] CUDA available — pinning models to GPU: ...`. If it says "No CUDA device"
instead, everything is running on CPU.

**Uploaded documents disappeared after a restart** — `DATA_DIR` was not set, so the indexes
were written to the container filesystem instead of `/workspace`. Set it in the dashboard
env vars (§1) and re-ingest.

**Nothing appears in the log file** — `startup.sh` exports `PYTHONUNBUFFERED=1` for exactly
this reason; if you launch uvicorn directly and redirect output, add it yourself or
Python buffers the diagnostics until the process exits.

**Can't reach the app** — uvicorn must bind `0.0.0.0` (`startup.sh` does) for RunPod's
HTTP proxy to reach it; `127.0.0.1` binds successfully and is unreachable from outside.

**The page asks for a password** — that is `KBM_API_TOKEN`. It is stored per browser; a
wrong one shows the form again.

**`ValueError: ... 'hf_transfer' package is not available`** during `prefetch_models.py`
(usually followed by the reranker failing with "Can't load the configuration of
`BAAI/bge-reranker-v2-m3`") — the pod image exports `HF_HUB_ENABLE_HF_TRANSFER=1` and the
package is missing, so every HuggingFace download raises. The reranker's message is a
red herring: the download never ran, so there is no `config.json` to load. `pip install
hf_transfer` in the venv (it is in `requirements.txt`, so `pip install -r
requirements.txt` also fixes it) and re-run. See `Information_files/ERRORS.md 2026-08-19`.

**`ResolutionImpossible` when installing** — something has been added or bumped that
re-opens a dependency conflict (historically gradio vs `marker-pdf`). Check the constraint chain in the
`requirements.txt` header before loosening a pin to make the error go away.
