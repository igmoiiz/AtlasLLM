"""Browser chat for a trained AtlasLLM checkpoint (stdlib HTTP server, no extra deps).

    python -m scripts.web_chat --checkpoint <ckpt> [--instruct] [--safety] \
        [--device cpu] [--host 127.0.0.1] [--port 8000]

then open http://127.0.0.1:8000. Routes:

    GET  /                    the single-page UI (scripts/web_chat.html): Chat, Neurons, Training
    GET  /api/info            model, checkpoint, and sampling defaults/limits (JSON)
    POST /api/generate        {"prompt": ..., sampling fields} -> NDJSON event stream
    POST /api/neurons         {"prompt"} -> MLP neurons, attention, residual norms per layer
    GET  /api/runs            run directories under --runs-root that have a metrics.jsonl
    GET  /api/training?run=   metrics curves + weight snapshots of one run (read-only)
    GET  /api/training/rows?run=&step=&matrix=   per-neuron (row) change of one matrix

Each request is one independent prompt (no multi-turn history): the base model
is a completion model. ``/api/generate`` streams one JSON object per line:

    {"type": "prompt",  "model_prompt", "tokens": [[id, text], ...], "dropped_tokens", "context_length"}
    {"type": "token",   "id", "text", "prob", "top": [[id, text, prob], ...]}
    {"type": "text",    "text"}       # safety mode: the whole filtered response
    {"type": "warning", "reason"}     # safety rule matched but did not block
    {"type": "done",    "stop", "prompt_tokens", "generated_tokens", "ttft_ms", "total_ms", "tokens_per_sec"}
    {"type": "error",   "error"}

One model serves every client, so generation is serialized with a lock. A
client that disconnects (the UI's Stop button) ends its generation at the next
token. Flags, loading, and prompt wrapping are shared with ``scripts/chat.py``.
"""

import argparse
import io
import json
import logging
import math
import threading
import time
from collections.abc import Iterator
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import torch

from inference.engine import InferenceEngine
from monitoring.inspection import RunWatcher, capture, read_metrics, safe_to_read
from safety.guardrails import Guardrails
from scripts.chat import add_model_args, generate_kwargs, load, safety_warnings, to_model_prompt

logger = logging.getLogger(__name__)

PAGE = Path(__file__).with_name("web_chat.html")
MAX_BODY_BYTES = 64_000
MAX_PROMPT_CHARS = 8_000
TOP_N = 5
NEURON_MAX_TOKENS = 64  # attention maps are L*H*T*T floats; keep the payload small
NEURONS_PER_LAYER = 48  # most active neurons per layer sent to the heatmap


class RequestError(ValueError):
    """Bad client input; reported as HTTP 400 with a JSON ``error``."""


def limits(engine: InferenceEngine) -> dict[str, tuple[float, float]]:
    """Inclusive bounds each sampling field is clamped into."""
    cfg = engine.model.config
    return {
        "max_new_tokens": (1, cfg.context_length - 1),
        "temperature": (0.0, 2.0),
        "top_k": (0, cfg.vocab_size),  # 0 = off
        "top_p": (0.01, 1.0),  # 1.0 = off; sampling requires p > 0
        "no_repeat_ngram_size": (0, 8),
        "seed": (0, 2**31 - 1),
    }


def parse_request(body: bytes, defaults: dict, bounds: dict) -> tuple[str, dict]:
    """Validate a generate request into ``(message, generate kwargs)``.

    Wrong types, unknown fields, and blank prompts are rejected; numbers that
    are merely out of range are clamped into ``bounds``.
    """
    try:
        data = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise RequestError(f"body is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise RequestError("body must be a JSON object")
    unknown = set(data) - {"prompt", *bounds}
    if unknown:
        raise RequestError(f"unknown fields: {sorted(unknown)}")
    message = data.get("prompt")
    if not isinstance(message, str) or not message.strip():
        raise RequestError("prompt must be a non-empty string")
    if len(message) > MAX_PROMPT_CHARS:
        raise RequestError(f"prompt is longer than {MAX_PROMPT_CHARS} characters")

    kwargs = {}
    for name, (low, high) in bounds.items():
        value = data.get(name, defaults.get(name))
        if value is None and name == "seed":
            kwargs[name] = None
            continue
        integer = name != "temperature" and name != "top_p"
        # bool is an int subclass; True is never a meaningful sampling value.
        if isinstance(value, bool) or not isinstance(value, int if integer else (int, float)):
            raise RequestError(f"{name} must be {'an integer' if integer else 'a number'}, got {value!r}")
        if not math.isfinite(value):
            raise RequestError(f"{name} must be finite")
        kwargs[name] = min(max(value, low), high)
    if kwargs["top_k"] == 0:
        kwargs["top_k"] = None
    return message, kwargs


def checkpoint_meta(checkpoint: dict) -> dict:
    """Step, metrics, and tokenizer path stored in a training checkpoint."""
    config = checkpoint.get("config") or {}
    return {
        "step": checkpoint.get("step"),
        "metrics": checkpoint.get("metrics") or {},
        "tokenizer": (config.get("data") or {}).get("tokenizer_path"),
    }


def describe(engine: InferenceEngine, checkpoint: str, meta: dict, *, instruct: bool, safety: bool) -> dict:
    """Static model/run facts for the UI's model panel."""
    cfg = engine.model.config
    params = next(engine.model.parameters())
    return {
        "checkpoint": str(checkpoint),
        **meta,
        "parameters": sum(p.numel() for p in engine.model.parameters()),
        "architecture": {
            "n_layers": cfg.n_layers, "d_model": cfg.d_model, "n_heads": cfg.n_heads,
            "d_ff": cfg.d_ff, "context_length": cfg.context_length, "vocab_size": cfg.vocab_size,
            "positional": cfg.positional, "tie_embeddings": cfg.tie_embeddings, "ffn": cfg.ffn,
        },
        "device": str(params.device),
        "dtype": str(params.dtype).removeprefix("torch."),
        "mode": "instruct" if instruct else "completion",
        "safety": safety,
    }


def _rounded(t: torch.Tensor) -> list:
    # float64 so the 3-decimal values serialize without float32 noise (0.1 -> 0.100000001).
    return (torch.round(t.double() * 1000) / 1000).tolist()


def neuron_view(engine: InferenceEngine, prompt: str, label) -> dict:
    """Activations of ``prompt`` (first NEURON_MAX_TOKENS tokens) for the Neurons page.

    For each layer only the NEURONS_PER_LAYER neurons with the largest |activation|
    anywhere in the prompt are sent, as a tokens x neurons matrix.
    """
    all_ids = engine.tokenizer.encode(prompt)
    if not all_ids:
        raise RequestError("prompt encodes to no tokens")
    ids = all_ids[:min(NEURON_MAX_TOKENS, engine.model.config.context_length)]
    acts = capture(engine.model, torch.tensor([ids], device=engine.device))
    layers = []
    for mlp, attention in zip(acts.mlp, acts.attention):
        k = min(NEURONS_PER_LAYER, mlp.size(1))
        top = mlp.abs().amax(dim=0).topk(k).indices
        layers.append({
            "neurons": top.tolist(),
            "values": _rounded(mlp[:, top]),  # [T, k]
            "active_fraction": (mlp > 0).float().mean().item(),
            "attention": _rounded(attention),  # [H, T, T]
        })
    return {
        "tokens": [label(i) for i in ids],
        "truncated": len(all_ids) > len(ids),
        "d_ff": acts.mlp[0].size(1),
        "layers": layers,
        "residual_norm": _rounded(acts.residual_norm),  # [L + 1, T]
    }


def list_runs(root: Path) -> list[str]:
    """Run directories (relative to ``root``) with a metrics.jsonl, newest first."""
    found = sorted(root.glob("**/metrics.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    return [p.parent.relative_to(root).as_posix() for p in found]


class ChatServer(ThreadingHTTPServer):
    """HTTP server owning the one engine and the lock that serializes it."""

    daemon_threads = True

    def __init__(self, address: tuple[str, int], engine: InferenceEngine, guardrails: Guardrails | None,
                 *, instruct: bool, defaults: dict, info: dict, runs_root: str | Path = "checkpoints"):
        super().__init__(address, ChatHandler)
        self.engine = engine
        self.guardrails = guardrails
        self.instruct = instruct
        self.bounds = limits(engine)
        self.defaults = defaults
        self.info = {**info, "defaults": defaults, "limits": self.bounds}
        self.lock = threading.Lock()
        self.runs_root = Path(runs_root)
        self.watcher: RunWatcher | None = None
        self.watcher_lock = threading.Lock()
        tok = engine.tokenizer
        self.special = {tok.eos_id: "<eos>", tok.bos_id: "<bos>", tok.pad_id: "<pad>", tok.unk_id: "<unk>"}

    def label(self, token_id: int) -> str:
        """Readable text of one token; special tokens decode to "" so use their name."""
        return self.engine.tokenizer.decode([token_id]) or self.special.get(token_id, f"<{token_id}>")

    def run_watcher(self, run: str) -> RunWatcher:
        """The watcher for ``run`` (one of :func:`list_runs`); switching runs drops the old one."""
        if run not in list_runs(self.runs_root):
            raise RequestError(f"unknown run {run!r}")
        with self.watcher_lock:
            if self.watcher is None or self.watcher.run_dir != self.runs_root / run:
                self.watcher = RunWatcher(self.runs_root / run)
            return self.watcher

    def training(self, run: str) -> dict:
        watcher = self.run_watcher(run)
        snapshots = watcher.refresh()
        return {
            "run": run,
            "metrics": read_metrics(watcher.run_dir / "metrics.jsonl"),
            "snapshots": [
                {"step": s["step"], "file": s["file"], "stats": s["stats"],
                 "relative": {k: v["relative"] for k, v in (s["change"] or {}).items()}}
                for s in snapshots
            ],
        }

    def row_change(self, run: str, step: int, matrix: str) -> dict:
        for snap in self.run_watcher(run).snapshots:
            if snap["step"] == step and snap["change"] and matrix in snap["change"]:
                return {"step": step, "matrix": matrix, "rows": [float(f"{x:.4g}") for x in snap["change"][matrix]["rows"].tolist()]}
        raise RequestError(f"no change recorded for {matrix!r} at step {step}")

    def events(self, message: str, kwargs: dict) -> Iterator[dict]:
        """Run one generation, yielding the NDJSON events described in the module doc."""
        tok = self.engine.tokenizer
        model_prompt = to_model_prompt(message, self.instruct)
        prompt_ids = self.engine.prompt_ids(model_prompt, kwargs["max_new_tokens"])
        yield {
            "type": "prompt", "model_prompt": model_prompt,
            "tokens": [[i, self.label(i)] for i in prompt_ids],
            # Oldest tokens dropped so prompt + max_new_tokens fits the context.
            "dropped_tokens": len(tok.encode(model_prompt)) - len(prompt_ids),
            "context_length": self.engine.model.config.context_length,
        }
        start = time.perf_counter()
        first = None
        generated, stop = 0, "max_tokens"
        if self.guardrails is not None:
            # Output filtering needs the whole response, so nothing streams.
            guarded = self.guardrails.complete(model_prompt, **kwargs)
            prefix = tok.decode(prompt_ids)
            text = guarded.text[len(prefix):] if guarded.text.startswith(prefix) else guarded.text
            first = time.perf_counter()
            for reason in safety_warnings(guarded):
                yield {"type": "warning", "reason": reason}
            yield {"type": "text", "text": text}
            generated = 0 if guarded.refused else len(tok.encode(text))
            stop = "refused" if guarded.refused else "complete"
        else:
            for step in self.engine.steps(model_prompt, top_n=TOP_N, **kwargs):
                first = first or time.perf_counter()
                generated += 1
                if step.token_id == tok.eos_id:
                    stop = "eos"
                yield {
                    "type": "token", "id": step.token_id, "text": step.text, "prob": step.prob,
                    "top": [[i, self.label(i), p] for i, p in step.top],
                }
        end = time.perf_counter()
        decode_s = end - (first or end)
        yield {
            "type": "done", "stop": stop, "prompt_tokens": len(prompt_ids), "generated_tokens": generated,
            "ttft_ms": round(((first or end) - start) * 1000, 1), "total_ms": round((end - start) * 1000, 1),
            # The first token's latency is the prefill; tokens/sec is decode speed.
            "tokens_per_sec": round((generated - 1) / decode_s, 2) if generated > 1 and decode_s > 0 else None,
        }


class ChatHandler(BaseHTTPRequestHandler):
    server: ChatServer

    def log_message(self, format: str, *args) -> None:  # noqa: A002 - stdlib signature
        logger.info("%s %s", self.address_string(), format % args)

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload: dict) -> None:
        self._send(status, json.dumps(payload).encode(), "application/json")

    def do_GET(self) -> None:
        url = urlsplit(self.path)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        srv = self.server
        try:
            if url.path == "/":
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/info":
                self._json(200, srv.info)
            elif url.path == "/api/runs":
                runs = list_runs(srv.runs_root)
                preferred = [r for r in runs if r.startswith("atlasbase_v3/")]
                self._json(200, {"runs": runs, "default": (preferred or runs or [None])[0]})
            elif url.path == "/api/training":
                self._json(200, srv.training(query.get("run", "")))
            elif url.path == "/api/training/rows":
                if not query.get("step", "").isdigit():
                    raise RequestError("step must be an integer")
                self._json(200, srv.row_change(query.get("run", ""), int(query["step"]), query.get("matrix", "")))
            else:
                self._json(404, {"error": f"no route {url.path}"})
        except RequestError as exc:
            self._json(400, {"error": str(exc)})

    def do_POST(self) -> None:
        if self.path not in ("/api/generate", "/api/neurons"):
            self._json(404, {"error": f"no route {self.path}"})
            return
        length = int(self.headers.get("Content-Length") or 0)
        if not 0 < length <= MAX_BODY_BYTES:
            self._json(400, {"error": f"body must be 1..{MAX_BODY_BYTES} bytes"})
            return
        try:
            message, kwargs = parse_request(self.rfile.read(length), self.server.defaults, self.server.bounds)
            if self.path == "/api/neurons":
                with self.server.lock:
                    view = neuron_view(self.server.engine, message, self.server.label)
                self._json(200, view)
                return
        except RequestError as exc:
            self._json(400, {"error": str(exc)})
            return

        # HTTP/1.0 without Content-Length: the response ends when the socket
        # closes, so lines can be written as they are produced.
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with self.server.lock, closing(self.server.events(message, kwargs)) as events:
            try:
                for event in events:
                    self.wfile.write((json.dumps(event) + "\n").encode())
            except ConnectionError:
                logger.info("client disconnected; generation stopped")
            except ValueError as exc:  # engine/sampling rejected the input after headers went out
                self.wfile.write((json.dumps({"type": "error", "error": str(exc)}) + "\n").encode())


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with a trained AtlasLLM checkpoint in the browser.")
    add_model_args(parser, device="cpu")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: localhost only)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--runs-root", default="checkpoints", help="Where the Training page looks for runs (read-only)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")

    # One short read, then parse from memory: --checkpoint may be a live run's
    # last.pt, which the trainer cannot replace while it is open (see read_checkpoint).
    while not safe_to_read(args.checkpoint):
        print("checkpoint belongs to a live run; waiting for its next save to read it safely…", flush=True)
        time.sleep(10)
    blob = Path(args.checkpoint).read_bytes()
    engine, guardrails = load(args, source=io.BytesIO(blob))
    meta = checkpoint_meta(torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True))
    del blob
    info = describe(engine, args.checkpoint, meta, instruct=args.instruct, safety=guardrails is not None)
    server = ChatServer((args.host, args.port), engine, guardrails,
                        instruct=args.instruct, defaults=generate_kwargs(args), info=info,
                        runs_root=args.runs_root)
    print(f"AtlasLLM web chat on http://{args.host}:{server.server_port} ({info['mode']} mode, "
          f"{info['device']}) - Ctrl-C to stop", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
