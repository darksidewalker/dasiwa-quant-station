"""Batch wrapper for single-input adapter engines (normalize / MOSS convert).

The engines keep their single-input contract; this layer loops over
``payload["input_paths"]`` (or the legacy single ``input_path``), derives a
per-item output name next to each input when several files are queued, and
adds structured ``item_start``/``item_done``/``item_error``/``batch_done``
events so the UI can build a per-item report. A failing item never aborts
the batch: its error is reported and the run continues. The per-engine
``done``/``status`` events are swallowed so exactly one final ``done``
event closes the job.
"""

from __future__ import annotations

import os
from typing import Any, Callable, Dict, Iterable, Iterator, List


def _base_name(path: str) -> str:
    return os.path.basename(str(path).rstrip("/")) or str(path)


def run_batch(engine: Callable[[Dict[str, Any]], Iterable[Dict[str, Any]]],
              payload: Dict[str, Any], suffix: str = "norm") -> Iterator[Dict[str, Any]]:
    if "input_paths" in payload:
        raw_inputs = payload.get("input_paths") or []
    else:
        raw_inputs = [payload.get("input_path")]
    inputs = [str(p) for p in raw_inputs if str(p).strip()]
    if not inputs:
        raise ValueError("input_path/input_paths must contain at least one file")
    done = failed = 0
    for index, path in enumerate(inputs):
        item_payload = dict(payload)
        item_payload.pop("input_paths", None)
        item_payload["input_path"] = path
        # Outputs keep the adapter's own name plus a short suffix naming what
        # was done (…_norm / …_fused), written next to the input. An explicit
        # output_path/output_name in the payload still overrides.
        if not (item_payload.get("output_path") or item_payload.get("output_name")):
            stem = os.path.splitext(os.path.basename(path))[0]
            item_payload["output_name"] = f"{stem}_{suffix}.safetensors"
        yield {"type": "item_start", "data": {
            "index": index, "total": len(inputs), "name": _base_name(path), "path": path}}
        try:
            for event in engine(item_payload):
                etype = event.get("type")
                if etype == "done":
                    continue  # one batch-level done event at the end instead
                if etype == "status":
                    continue  # per-item status would flap the job status
                yield event
            done += 1
            yield {"type": "item_done", "data": {"index": index, "name": _base_name(path)}}
        except Exception as exc:  # keep going: the report shows the failure
            failed += 1
            yield {"type": "log", "text": f"ERROR: {path}: {exc}\n"}
            yield {"type": "item_error", "data": {"index": index, "name": _base_name(path), "error": str(exc)}}
    status = "finished" if failed == 0 else ("failed" if done == 0 else "finished with failures")
    yield {"type": "batch_done", "data": {"total": len(inputs), "done": done, "failed": failed}}
    yield {"type": "done", "status": status}
