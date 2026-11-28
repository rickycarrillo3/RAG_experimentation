"""
api/deps.py - Shared model handles and the auth dependency.

The embedder, reranker and LLM client are loaded once at process start and shared
across requests, exactly as app.py did at module scope. Loading the 2.2GB reranker
per request would dominate every other cost in the system.
"""

import hmac
import re
import logging
import os
import pickle
import threading

import httpx
from fastapi import Header, HTTPException, status
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from kbm import retrieval
from kbm.config import (
    LLM_API_KEY,
    LLM_BACKEND,
    LLM_BASE_URL,
    LLM_EXTRA_BODY,
    OLLAMA_BASE_URL,
    VISION_OLLAMA_MODEL,
    VISION_PROFILE,
)
from kbm.retrieval import BM25_DIR, OLLAMA_MODEL, load_embeddings, load_reranker
from kbm.tools import agent

from .settings import (
    API_TOKEN,
    KEEP_ALIVE,
    NUM_CTX,
    NUM_PREDICT,
    THINK,
    TIR_ENABLED,
    TOOLS_ENABLED,
)

log = logging.getLogger(__name__)


def _model_supports_tools(model: str) -> bool | None:
    """Does Ollama report a tools template for this model? None if it could not be asked.

    kbm/llm_profiles.py exists because a model's capabilities are facts about the weights,
    and KBM_TOOLS is an environment variable — so the two can disagree, and only one of
    them is ever right. Forced onto a completion-only model, `tools` makes Ollama reject
    every /api/chat with a 400 that surfaces as an SSE error frame on every answer, with
    the real cause named only inside an exception string.

    So ask the runtime rather than trusting the table, which is the same lesson
    Information_files/ERRORS.md 2026-08-20 records for `think=`: assert on what actually goes out, not on
    what the config says. Verified locally —

        t1c/deepseek-math-7b-rl:Q4  ->  ['completion']
        qwen2:7b                    ->  ['completion', 'tools']

    httpx rather than the `ollama` package because httpx is a named dependency and
    `ollama` only arrives transitively via langchain-ollama.
    """
    try:
        r = httpx.post(f"{OLLAMA_BASE_URL}/api/show", json={"model": model}, timeout=10.0)
    except Exception as e:
        # Ollama is not answering yet. Deliberately not fatal: startup.sh already waits on
        # Ollama, and turning this probe into a second liveness gate would make a slow
        # Ollama start look like a broken model load. Trust the profile.
        log.warning("could not reach Ollama to ask whether %s supports tools (%s) — "
                    "trusting the profile", model, e)
        return None

    # A 404 is NOT the same as "could not ask", and conflating them was a real bug: both
    # returned None, None is not False, so the caller's `else` branch bound tools against a
    # model that is not on this box at all. The pod then reported itself ready and failed on
    # the family's first question. A 404 here means Ollama is up and has never heard of this
    # model — the most actionable signal in the whole startup path, so say so and refuse.
    if r.status_code == 404:
        log.error("Ollama has no model named %s — it is not pulled on this machine. "
                  "Run `ollama pull %s`.", model, model)
        return False
    try:
        r.raise_for_status()
        return "tools" in (r.json().get("capabilities") or [])
    except Exception as e:
        log.warning("Ollama gave an unexpected answer for %s (%s) — trusting the profile",
                    model, e)
        return None


def _hosted_llm() -> ChatOpenAI:
    """The generator on an OpenAI-compatible host (KBM_LLM_BACKEND=openai).

    No num_ctx and no keep_alive: the host owns the window and residency. No /api/show
    probe either — there is no standard capability endpoint, so the profile's `tools`
    is trusted; a host whose model lacks tool support fails the first agent answer loudly
    (an SSE error frame), which is what the `tools` smoke check in the plan is for.
    """
    if not (LLM_BASE_URL and LLM_API_KEY):
        raise RuntimeError("KBM_LLM_BACKEND=openai needs KBM_LLM_BASE_URL and KBM_LLM_API_KEY")
    return ChatOpenAI(
        model=OLLAMA_MODEL,
        base_url=LLM_BASE_URL,
        api_key=LLM_API_KEY,
        temperature=0,
        max_tokens=NUM_PREDICT,
        # langchain-openai sends the cap above as `max_completion_tokens`, which some
        # OpenAI-compatible servers ignore (Ollama's /v1 does — measured: a 40-token cap
        # produced 767 tokens). The legacy field too, so the cap holds on every host.
        # Thinking off, in whatever dialect this host speaks — see config.LLM_EXTRA_BODY.
        extra_body={"max_tokens": NUM_PREDICT, **(LLM_EXTRA_BODY or {})},
        # Token counts on the last chunk, for routes._pass_record / telemetry.
        stream_usage=True,
    )


class Models:
    """Lazily-built singletons, so importing this module stays cheap (tests, CLI tools)."""

    def __init__(self):
        self._lock = threading.Lock()
        self.embeddings = None
        self.reranker = None
        self.llm = None
        # Separate client, separate model — never bound as the chat generator. Loaded
        # lazily on first use (caption_image call), not in load() below, because it is
        # needed far less often than the generator/reranker/embedder and must not add
        # to every process's startup VRAM. See kbm/llm_profiles.VisionProfile.
        self.vision_llm = None
        # The same client with agent.TOOL_SCHEMAS bound, or None when this model does not
        # get the native protocol. Two handles rather than one because binding is not
        # free of consequence: a `tools` array sent to a completion-only model is a 400
        # from Ollama on every single request.
        self.llm_tools = None
        # The EFFECTIVE answer, after the probe below — which is not the same thing as
        # settings.TOOLS_ENABLED. routes.py must read this one.
        self.tools_enabled = False

    def load(self) -> None:
        with self._lock:
            if self.embeddings is None:
                self.embeddings = load_embeddings()
            if self.reranker is None:
                self.reranker = load_reranker()
            if self.llm is None and LLM_BACKEND == "openai":
                self.llm = _hosted_llm()
            if self.llm is None:
                self.llm = ChatOllama(
                    model=OLLAMA_MODEL,
                    # Same knob query.py and test_chat.py use, so the API can point at
                    # an Ollama on another host instead of assuming it shares the box.
                    base_url=OLLAMA_BASE_URL,
                    temperature=0,
                    num_predict=NUM_PREDICT,
                    # Ollama does not take the window from the model file — it applies
                    # its own default, and shifts the context from the LEFT when a prompt
                    # overflows. The left end is the system prompt, so an over-long turn
                    # (a TIR trace especially, since every round re-sends the whole
                    # transcript) does not error: the tutor persona and the grounding
                    # rules just quietly stop being in the prompt. Stating the model's
                    # real window is what makes that bounded. See config.NUM_CTX.
                    num_ctx=NUM_CTX,
                    # How long Ollama keeps the weights in VRAM after the last request.
                    # Without it, Ollama unloads after 5 min and the second question of
                    # an evening pays a ~10-20s reload.
                    #
                    # This costs nothing either way — the pod bills whether the model is
                    # resident or not. Only KBM_IDLE_STOP_MINUTES affects the bill, and it
                    # is the outer bound: the model cannot outlive the pod, so a keep_alive
                    # longer than the idle window is simply never reached. Setting it
                    # *shorter* is the actual mistake — it unloads while the pod is still
                    # alive and billing, so a question in that gap pays a reload for
                    # nothing. Keep it >= the idle window.
                    #
                    # The exception is VRAM pressure: upload peaks at ~12-13GB with the
                    # generator resident (EVALUATION.md §6), so drop this toward 0 during
                    # ingest if it ever OOMs.
                    keep_alive=KEEP_ALIVE,
                    # Qwen3-style thinking mode. None for every model that has none, and
                    # passing None leaves the request unchanged; False turns it off for
                    # models that default it on, whose <think> block would otherwise be
                    # streamed into the student's answer bubble.
                    #
                    # The kwarg is `reasoning`, NOT `think`. langchain-ollama renames it on
                    # the way to Ollama's `think` field (chat_models._chat_params), and
                    # ChatOllama accepts unknown kwargs without complaining — so `think=`
                    # here constructs cleanly, is never sent, and leaves thinking mode on.
                    reasoning=THINK,
                )
            if TOOLS_ENABLED and self.llm_tools is None:
                supported = (_model_supports_tools(OLLAMA_MODEL)
                             if LLM_BACKEND == "ollama" else None)
                if supported is False:
                    # Loud, and then carry on serving. An unusable /chat is a worse
                    # outcome than a downgraded one, and the operator who set KBM_TOOLS
                    # needs to be told which of the two facts won.
                    log.error(
                        "KBM_TOOLS is on but Ollama reports no tools template for %s — "
                        "serving with tool calling DISABLED. Pick a model that supports "
                        "tools (qwen3:8b) or unset KBM_TOOLS.", OLLAMA_MODEL,
                    )
                else:
                    self.tools_enabled = True
                    # Bound once, at load, for the same reason the client itself is:
                    # bind_tools() is a pure Runnable wrapper, but building it per
                    # request would re-run schema conversion on every answer.
                    self.llm_tools = self.llm.bind_tools(agent.TOOL_SCHEMAS)
                    log.info("native tool calling enabled for %s (%s)", OLLAMA_MODEL,
                             ", ".join(sorted(agent.TOOL_NAMES)))

    def ensure_vision_llm(self) -> ChatOllama:
        """Build the captioning client on first use. Thread-safe, built once.

        Separate from load() because a chat-only process (no image ever uploaded)
        should never pay for a second Ollama client, let alone the VRAM a captioning
        call briefly needs.
        """
        with self._lock:
            if self.vision_llm is None:
                self.vision_llm = ChatOllama(
                    model=VISION_OLLAMA_MODEL,
                    base_url=OLLAMA_BASE_URL,
                    temperature=0,
                    num_predict=VISION_PROFILE.num_predict,
                    num_ctx=VISION_PROFILE.num_ctx,
                    # Short — captioning is infrequent (once per chat image), unlike
                    # every-request generation, so it must not sit resident in VRAM
                    # alongside the chat generator and reranker.
                    keep_alive="2m",
                )
            return self.vision_llm

    @property
    def ready(self) -> bool:
        # llm_tools is deliberately NOT in here: it is derived, and a model that simply
        # does not support tools would otherwise look like a failed load.
        return all(x is not None for x in (self.embeddings, self.reranker, self.llm))

    @property
    def protocol(self) -> str:
        """Which tool arm is actually live — for /healthz, and for telemetry.

        Reported rather than inferred because it is the product of a profile, two
        environment variables and a runtime probe, and 'which arm ran?' is the first
        question to ask of any answer during the bake-off.
        """
        if self.tools_enabled:
            return "tools"
        return "tir" if TIR_ENABLED else "none"


models = Models()


# ── Per-user index helpers ────────────────────────────────────────────────────

def bm25_path(user: str) -> str:
    return os.path.join(BM25_DIR, f"user_{user}.pkl")


def has_index(user: str) -> bool:
    return os.path.exists(bm25_path(user))


def index_summary(user: str) -> tuple[int, list[str]]:
    """(chunk count, distinct source basenames) from the BM25 pickle.

    Read from BM25 rather than Chroma because the pickle already holds the Document
    objects; asking Chroma would mean a collection scan for the same answer.
    """
    if not has_index(user):
        return 0, []
    with open(bm25_path(user), "rb") as f:
        data = pickle.load(f)
    chunks = data["chunks"]
    sources = sorted({os.path.basename(c.metadata.get("source", "unknown")) for c in chunks})
    return len(chunks), sources


def normalize_user(user: str) -> str:
    """Usernames are lowercased and stripped — the same rule app.py applied.

    This is the *entire* isolation mechanism (CLAUDE.md: "per-username directory naming,
    not real auth"), so it must be applied in exactly one place. Path separators are
    rejected because the username lands in a filename.
    """
    u = user.strip().lower()
    if not u:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Username is required.")
    # Chroma collection names must be [a-zA-Z0-9._-] and end alphanumeric ("user_" covers
    # the start); dots are excluded too because the name also lands in filenames. A space
    # used to pass here and then crash ingest after the BM25 pickle was already written.
    # Keep in sync with USER_RE in web/src/App.tsx.
    if not re.fullmatch(r"[a-z0-9_-]*[a-z0-9]", u):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Names can only use letters, numbers, - and _ (no spaces or accents), and must end with a letter or number.")
    return u


# ── Auth ──────────────────────────────────────────────────────────────────────

async def require_token(authorization: str = Header(default="")) -> None:
    """Shared-secret gate. See settings.API_TOKEN for what this does and does not buy.

    An unset token leaves the API open. That is intended for localhost development and
    is loudly warned about at startup — it must never be the state of a deployed pod.
    """
    if not API_TOKEN:
        return
    expected = f"Bearer {API_TOKEN}"
    # compare_digest, not `!=`: a plain string comparison returns as soon as it hits a
    # differing byte, so how long the check takes leaks how many leading characters the
    # guess got right. The constant-time compare costs nothing and removes the channel.
    #
    # Compare BYTES, not str. compare_digest on str requires both sides to be pure
    # ASCII and raises TypeError otherwise — and `authorization` is attacker-controlled,
    # so `Authorization: Bearer \xc3\xbc` would turn a clean 401 into an unhandled 500.
    # Encoding first makes the check total over any header a client can send.
    if not hmac.compare_digest(authorization.encode("utf-8"), expected.encode("utf-8")):
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "Invalid or missing bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
