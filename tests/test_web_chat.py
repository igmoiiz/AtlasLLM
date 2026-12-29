"""Browser chat: engine.steps, request validation, and the HTTP server end-to-end (CPU)."""

import argparse
import http.client
import json
import os
import threading
import time
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from inference.engine import InferenceEngine
from monitoring.inspection import read_checkpoint
from safety.guardrails import Guardrails
from safety.policy import Policy, Rule
from scripts.chat import add_model_args, generate_kwargs, to_model_prompt
from scripts.web_chat import (
    ChatServer,
    RequestError,
    checkpoint_meta,
    describe,
    limits,
    parse_request,
)
from tests.test_generation import TOK_DIR, make_engine

DEFAULTS = {"max_new_tokens": 8, "temperature": 0.8, "top_k": 50, "top_p": 0.95,
            "seed": None, "no_repeat_ngram_size": 0}


# ---------------------------------------------------------------- engine.steps


def test_steps_sample_the_same_tokens_as_generate():
    engine = make_engine()
    kwargs = {"max_new_tokens": 10, "temperature": 0.9, "top_k": 20, "seed": 3}
    prompt = "Once upon a time"
    out = engine.generate(prompt, **kwargs)
    steps = list(engine.steps(prompt, top_n=5, **kwargs))
    assert [s.token_id for s in steps] == out.token_ids[out.prompt_tokens:]
    # Step text is only the completion: prompt + steps reassembles the full text.
    prefix = engine.tokenizer.decode(out.token_ids[:out.prompt_tokens])
    assert prefix + "".join(s.text for s in steps) == out.text


def test_steps_report_the_model_distribution():
    engine = make_engine()
    for step in engine.steps("hello world", max_new_tokens=5, temperature=1.0, seed=0, top_n=5):
        probs = [p for _, p in step.top]
        assert len(step.top) == 5
        assert probs == sorted(probs, reverse=True)
        assert 0.0 < step.prob <= probs[0] + 1e-6
        assert sum(probs) <= 1.0 + 1e-6


def test_prompt_ids_keep_the_newest_tokens_that_fit():
    engine = make_engine()  # context_length 32
    prompt = "one two three four five six seven eight nine ten " * 4
    ids = engine.tokenizer.encode(prompt)
    assert len(ids) > 22
    assert engine.prompt_ids(prompt, max_new_tokens=10) == ids[-22:]
    assert engine.prompt_ids(prompt, max_new_tokens=100) == ids[-1:]


# ---------------------------------------------------------- request validation


def parse(payload) -> tuple[str, dict]:
    return parse_request(json.dumps(payload).encode(), DEFAULTS, limits(make_engine()))


def test_parse_fills_defaults_and_turns_top_k_zero_off():
    message, kwargs = parse({"prompt": "hi", "top_k": 0})
    assert message == "hi"
    assert kwargs == {**DEFAULTS, "top_k": None}


def test_parse_clamps_out_of_range_numbers():
    _, kwargs = parse({"prompt": "hi", "max_new_tokens": 10_000, "temperature": 9.0,
                       "top_p": 0.0, "top_k": -4, "no_repeat_ngram_size": 50, "seed": -1})
    assert kwargs["max_new_tokens"] == 31  # context_length - 1
    assert kwargs["temperature"] == 2.0
    assert kwargs["top_p"] == 0.01
    assert kwargs["top_k"] is None
    assert kwargs["no_repeat_ngram_size"] == 8
    assert kwargs["seed"] == 0


@pytest.mark.parametrize("payload", [
    ["not", "an", "object"],
    {"prompt": "   "},
    {"prompt": 5},
    {"prompt": "x" * 8_001},
    {"prompt": "hi", "temperature": "hot"},
    {"prompt": "hi", "max_new_tokens": 2.5},
    {"prompt": "hi", "top_k": True},
    {"prompt": "hi", "bogus": 1},
])
def test_parse_rejects_bad_input(payload):
    with pytest.raises(RequestError):
        parse(payload)


def test_parse_rejects_non_finite_and_non_json():
    bounds = limits(make_engine())
    with pytest.raises(RequestError, match="finite"):
        parse_request(b'{"prompt": "hi", "temperature": NaN}', DEFAULTS, bounds)
    with pytest.raises(RequestError, match="JSON"):
        parse_request(b"{nope", DEFAULTS, bounds)


def test_chat_cli_flags_map_to_generate_kwargs():
    parser = argparse.ArgumentParser()
    add_model_args(parser, device="cpu")
    args = parser.parse_args(["--checkpoint", "x.pt", "--top-k", "7"])
    assert args.device == "cpu"
    assert generate_kwargs(args)["top_k"] == 7
    assert to_model_prompt("Say hi", instruct=False) == "Say hi"
    assert to_model_prompt("Say hi", instruct=True).startswith("### Instruction:\nSay hi")


# ------------------------------------------------------------------ server


@pytest.fixture
def checkpoint(tmp_path: Path) -> Path:
    model = make_engine().model
    path = tmp_path / "tiny.pt"
    torch.save({
        "step": 12,
        "metrics": {"val_loss": 3.5},
        "model_state": model.state_dict(),
        "config": {"model": asdict(model.config), "data": {"tokenizer_path": str(TOK_DIR)}},
    }, path)
    return path


def start(checkpoint: Path, guardrails_policy: Policy | None = None, instruct: bool = False) -> ChatServer:
    engine = InferenceEngine.from_checkpoint(checkpoint, device="cpu")
    guardrails = Guardrails(engine, guardrails_policy) if guardrails_policy else None
    info = describe(engine, str(checkpoint), checkpoint_meta(read_checkpoint(checkpoint)),
                    instruct=instruct, safety=guardrails is not None)
    server = ChatServer(("127.0.0.1", 0), engine, guardrails, instruct=instruct, defaults=DEFAULTS, info=info)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def request(server: ChatServer, method: str, path: str, body=None) -> tuple[int, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=30)
    data = body if isinstance(body, bytes) or body is None else json.dumps(body).encode()
    conn.request(method, path, body=data, headers={"Content-Type": "application/json"})
    response = conn.getresponse()
    payload = response.read()
    conn.close()
    return response.status, payload


@pytest.fixture
def server(checkpoint: Path):
    srv = start(checkpoint)
    yield srv
    srv.shutdown()
    srv.server_close()


def events(payload: bytes) -> list[dict]:
    return [json.loads(line) for line in payload.decode().splitlines()]


def test_page_and_info_are_served(server):
    status, page = request(server, "GET", "/")
    assert status == 200 and b"<title>AtlasLLM</title>" in page
    status, body = request(server, "GET", "/api/info")
    info = json.loads(body)
    assert status == 200
    assert info["step"] == 12 and info["metrics"] == {"val_loss": 3.5}
    assert info["mode"] == "completion" and info["safety"] is False
    assert info["device"] == "cpu" and info["architecture"]["context_length"] == 32
    assert info["limits"]["max_new_tokens"] == [1, 31]
    assert request(server, "GET", "/nope")[0] == 404


def test_generate_streams_prompt_tokens_and_stats(server):
    status, body = request(server, "POST", "/api/generate", {"prompt": "Once upon", "max_new_tokens": 6, "seed": 1})
    assert status == 200
    evs = events(body)
    assert evs[0]["type"] == "prompt" and evs[0]["model_prompt"] == "Once upon"
    assert evs[0]["dropped_tokens"] == 0
    tokens = [e for e in evs if e["type"] == "token"]
    assert 1 <= len(tokens) <= 6
    assert all(len(t["top"]) == 5 and 0 < t["prob"] <= 1 for t in tokens)
    done = evs[-1]
    assert done["type"] == "done"
    assert done["generated_tokens"] == len(tokens)
    assert done["prompt_tokens"] == len(evs[0]["tokens"])
    assert done["stop"] in {"eos", "max_tokens"}


def test_generate_rejects_bad_requests_with_json_errors(server):
    status, body = request(server, "POST", "/api/generate", {"prompt": ""})
    assert status == 400 and "prompt" in json.loads(body)["error"]
    status, body = request(server, "POST", "/api/generate", b"")
    assert status == 400 and "error" in json.loads(body)
    assert request(server, "POST", "/api/other", {"prompt": "x"})[0] == 404


def test_client_disconnect_releases_the_lock(server):
    conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=30)
    conn.request("POST", "/api/generate", body=json.dumps({"prompt": "hello", "max_new_tokens": 20}),
                 headers={"Content-Type": "application/json"})
    response = conn.getresponse()
    response.readline()
    response.close()  # the response holds the socket open until it is closed too
    conn.close()
    status, body = request(server, "POST", "/api/generate", {"prompt": "hello", "max_new_tokens": 3})
    assert status == 200 and events(body)[-1]["type"] == "done"


def test_instruct_and_safety_modes(checkpoint):
    policy = Policy(
        input_rules=(Rule(pattern=r"\bforbidden\b", action="block", reason="blocked word"),
                     Rule(pattern=r"\bcareful\b", action="warn", reason="sensitive")),
        output_rules=(), default_input="allow", default_output="allow", refusal="refused",
    )
    srv = start(checkpoint, guardrails_policy=policy, instruct=True)
    try:
        evs = events(request(srv, "POST", "/api/generate", {"prompt": "be careful", "max_new_tokens": 4})[1])
        assert evs[0]["model_prompt"].startswith("### Instruction:\nbe careful")
        assert {"type": "warning", "reason": "sensitive"} in evs
        assert any(e["type"] == "text" for e in evs) and evs[-1]["stop"] == "complete"

        evs = events(request(srv, "POST", "/api/generate", {"prompt": "forbidden thing"})[1])
        assert {"type": "text", "text": "refused"} in evs
        assert evs[-1]["stop"] == "refused" and evs[-1]["generated_tokens"] == 0
    finally:
        srv.shutdown()
        srv.server_close()


# ------------------------------------------------------ neurons and training


def test_neurons_endpoint_returns_per_layer_views(server):
    status, body = request(server, "POST", "/api/neurons", {"prompt": "Once upon a time there was"})
    view = json.loads(body)
    assert status == 200
    t = len(view["tokens"])
    assert len(view["layers"]) == 2 and view["d_ff"] == 128
    layer = view["layers"][0]
    assert len(layer["neurons"]) == 48 and len(layer["values"]) == t and len(layer["values"][0]) == 48
    assert len(layer["attention"]) == 4 and len(layer["attention"][0]) == t
    assert len(view["residual_norm"]) == 3 and len(view["residual_norm"][0]) == t
    assert request(server, "POST", "/api/neurons", {"prompt": " "})[0] == 400


def test_training_endpoints_read_a_run(tmp_path: Path, checkpoint: Path):
    run = tmp_path / "runs" / "demo" / "run_1"
    run.mkdir(parents=True)
    (run / "metrics.jsonl").write_text('{"step": 1, "train_loss": 4.0}\n{"step": 1, "val_loss": 4.2}\n')
    os.utime(run / "metrics.jsonl", (time.time() - 3600, time.time() - 3600))  # a finished run
    state = torch.load(checkpoint, weights_only=True)
    for name, step, age in (("best.pt", 10, 60), ("last.pt", 20, 30)):
        state["step"] = step
        state["model_state"] = {k: v + step * 1e-3 for k, v in state["model_state"].items()}
        torch.save(state, run / name)
        os.utime(run / name, (time.time() - age, time.time() - age))

    srv = start(checkpoint)
    srv.runs_root = tmp_path / "runs"
    try:
        runs = json.loads(request(srv, "GET", "/api/runs")[1])
        assert runs == {"runs": ["demo/run_1"], "default": "demo/run_1"}
        status, body = request(srv, "GET", "/api/training?run=demo/run_1")
        data = json.loads(body)
        assert status == 200 and len(data["metrics"]) == 2
        assert [s["step"] for s in data["snapshots"]] == [10, 20]
        assert data["snapshots"][0]["relative"] == {} and data["snapshots"][1]["relative"]["lm_head.weight"] > 0
        status, body = request(srv, "GET", "/api/training/rows?run=demo/run_1&step=20&matrix=lm_head.weight")
        assert status == 200 and len(json.loads(body)["rows"]) == srv.engine.model.config.vocab_size
        assert request(srv, "GET", "/api/training?run=../../etc")[0] == 400
        assert request(srv, "GET", "/api/training/rows?run=demo/run_1&step=x&matrix=a")[0] == 400
    finally:
        srv.shutdown()
        srv.server_close()
