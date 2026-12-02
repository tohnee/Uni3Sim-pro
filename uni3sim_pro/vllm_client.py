"""Loopback collector for the vLLM 0.11 completions streaming contract."""

from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
import re
from time import monotonic_ns, sleep

from .calibration import MODEL, token_ids
from .metrics import integer


def check_plan(plan, max_len, *, vocab_size=151936):
    seen = set()
    for r in plan["requests"]:
        key = r["id"]
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_]+", key) or key in seen:
            raise ValueError("invalid or repeated workload request ID")
        seen.add(key)
        integer(r["at_ns"], "arrival offset")
        integer(r["output_tokens"], "output tokens", 2)
        ids = token_ids(r["prompt_ids"])
        if not ids or max(ids) >= vocab_size or len(ids) + r["output_tokens"] > max_len:
            raise ValueError("invalid prompt or context length")
    if not seen:
        raise ValueError("empty workload")


def frames(response):
    parts = []
    for raw_line in response:
        line = raw_line.decode("utf-8").rstrip("\r\n")
        if line.startswith("data:"):
            parts.append(line[5:].lstrip(" "))
        elif not line and parts:
            instant = monotonic_ns()
            data = "\n".join(parts)
            parts.clear()
            yield instant, data if data == "[DONE]" else json.loads(data)
            if data == "[DONE]":
                return


def reduce_frames(stream, public_id, prompt_ids, expected):
    first = last = done = None
    usage = None
    chunks = []
    for now, frame in stream:
        if frame == "[DONE]":
            done = now
            break
        if frame.get("id") != public_id or "error" in frame:
            raise ValueError("unexpected vLLM completion ID or error")
        if frame.get("usage") is not None:
            usage = frame["usage"]
        choices = frame["choices"]
        if choices:
            if len(choices) != 1 or choices[0]["index"] != 0:
                raise ValueError("calibration requires one completion choice")
            if first is None:
                first = now
            last = now
            choice = choices[0]
            if choice.get("prompt_token_ids") is not None and choice["prompt_token_ids"] != prompt_ids:
                raise ValueError("server input token IDs differ")
            if choice.get("token_ids") is None:
                raise ValueError("vLLM did not provide streaming token IDs")
            ids = token_ids(choice["token_ids"])
            if ids:
                chunks.append([now, ids])
    count = sum(len(ids) for _, ids in chunks)
    if (
        done is None
        or first is None
        or usage is None
        or count != expected
        or usage["completion_tokens"] != count
        or usage["prompt_tokens"] != len(prompt_ids)
    ):
        raise ValueError("incomplete SSE, usage or token count mismatch")
    return dict(
        id=public_id + "-0",
        chunks=chunks,
        first_choice_ns=first,
        last_choice_ns=last,
        complete_ns=done,
        output_tokens=count,
        prompt_tokens=len(prompt_ids),
        prompt_ids=prompt_ids,
    )


def request_one(port, row, external_id, target_ns, timeout=180, *, model=MODEL):
    conn = HTTPConnection("127.0.0.1", port, timeout=timeout)
    body = json.dumps(
        dict(
            model=model,
            prompt=row["prompt_ids"],
            temperature=0,
            n=1,
            max_tokens=row["output_tokens"],
            min_tokens=row["output_tokens"],
            ignore_eos=True,
            add_special_tokens=False,
            stream=True,
            return_token_ids=True,
            stream_options={"include_usage": True},
        )
    ).encode()
    remaining = target_ns - monotonic_ns()
    if remaining > 0:
        sleep(remaining / 1e9)
    issued = monotonic_ns()
    try:
        conn.request(
            "POST",
            "/v1/completions",
            body,
            {"Content-Type": "application/json", "X-Request-Id": external_id},
        )
        response = conn.getresponse()
        if response.status != 200 or "text/event-stream" not in response.getheader("Content-Type", ""):
            raise ValueError(f"vLLM HTTP {response.status}: {response.read(1024)!r}")
        row = reduce_frames(
            frames(response), "cmpl-" + external_id, row["prompt_ids"], row["output_tokens"]
        )
        return dict(row, scheduled_ns=target_ns, issue_ns=issued)
    finally:
        conn.close()


def collect_workload(port, plan, run_id, *, model=MODEL):
    with ThreadPoolExecutor(max_workers=len(plan["requests"])) as pool:
        start = monotonic_ns()
        futures = [
            pool.submit(request_one, port, r, run_id + "-" + r["id"], start + r["at_ns"], model=model)
            for r in plan["requests"]
        ]
        requests = [future.result() for future in futures]
        stop = monotonic_ns()
    return dict(window_start_ns=start, window_end_ns=stop, requests=requests)
