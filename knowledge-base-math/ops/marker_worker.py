"""
ops/marker_worker.py - Marker as a RunPod Serverless worker (docker/Dockerfile.marker).

The GPU half of ingest, made stateless: a PDF comes in by URL, Markdown+LaTeX goes out
by URL, and nothing survives the call. That is what ends pod migrations for ingest — a
worker with no volume can start on any free GPU in RunPod's fleet.

Files travel through presigned URLs (made by extract._extract_remote), never in the job
payload: RunPod caps request/response bodies at ~10-20 MB, and a textbook plus its
base64 figures is routinely bigger.

    input:  {"pdf_url": GET url, "result_url": PUT url, "filename": "book.pdf"}
    result: gzip(JSON {"mmd": str, "images": [{"page", "bytes_b64"}]}) PUT to result_url
    output: {"chars": int, "images": int}

Raises on any failure, so RunPod marks the job FAILED and the caller's job ends FAILED
too. There is no fallback extractor (extract.py's docstring says why).

Local test (RunPod SDK's local mode, no endpoint needed):
    python -m ops.marker_worker --test_input '{"input": {"pdf_url": "...", "result_url": "...", "filename": "t.pdf"}}'
"""

import gzip
import json
import os
import tempfile

import httpx

from extract import extract_marker

TIMEOUT = httpx.Timeout(60.0, read=600.0)


def handler(job: dict) -> dict:
    inp = job["input"]
    # The basename is kept, not randomised: chunk ids are `<basename>::<n>`, so a random
    # name would turn every re-upload into a duplicate instead of a replacement.
    name = os.path.basename(inp.get("filename") or "document.pdf")
    with tempfile.TemporaryDirectory(prefix="marker_job_") as tmp:
        pdf = os.path.join(tmp, name)
        with httpx.stream("GET", inp["pdf_url"], timeout=TIMEOUT) as r:
            r.raise_for_status()
            with open(pdf, "wb") as f:
                for block in r.iter_bytes():
                    f.write(block)

        mmd_path, images = extract_marker(pdf, os.path.join(tmp, "out"))
        with open(mmd_path, encoding="utf-8") as f:
            mmd = f.read()

        body = gzip.compress(json.dumps({"mmd": mmd, "images": images}).encode("utf-8"))
        httpx.put(inp["result_url"], content=body, timeout=TIMEOUT).raise_for_status()
    return {"chars": len(mmd), "images": len(images)}


if __name__ == "__main__":
    import runpod  # only in the worker image; the API host never imports this module

    runpod.serverless.start({"handler": handler})
