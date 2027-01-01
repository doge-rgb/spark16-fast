#!/usr/bin/env python3
"""
Power-on 16-Spark Qualification & SGLang Parity Runner (`qualify_spark16.py`).

Executes the four mandatory live power-on qualification suites against Rank 0's
authenticated LAN endpoint (`S16_ENDPOINT` or `--endpoint`) while preserving strict outcome semantics
(`PASS`, `partial`, `failed`, `unsafe`, `not measured`):
  1. `quality4`: 4/4 `DERISKED-v2` Quality Gate (`python_codegen`, `math_reasoning`,
     `multi_turn_tools` with Turn-2+ `<think>` preservation check, `chinese_qa`).
  2. `needle1m`: Cold (`cache_salt`) & Warm (`HybridRadixPrefixCache` KV + KDA snap)
     Needle-in-a-Haystack across `8K, 32K, 65K, 256K, 1,048,576` tokens with
     `thinking=True` (detecting historical `Config C` `partial` retrieval bugs!).
  3. `sweep`: Concurrency sweep `C = 1, 4, 8, 16, 32, 64, 128, 256` recording
     matched-concurrency `C=8` speedup vs SGLang `R6v4` (`49.89 tok/s`),
     high-batch `C=128..256` ridge throughput, and `MemAvailable > 10.0 GiB` floor.
  4. `thermal`: `/metrics` VRM `max_vrm_acpitz_c <= 81.5 C` (`< 85.5 C` cutoff)
     and `rdma_fault_code == 0` audit.

Use --suite width --ep-size 1, 2 or 8 separately for greedy and seeded
W=1 vs W=N token SHA-256 checks on an idle cluster. The offline selftest
exercises the gates and fault classifications with a mock HTTP server.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import http.server
import json
import math
import os
import socketserver
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

EXPECTED_MODEL_ID = "Blackfrost-Research/Kimi-K3.1-Pro-DERISKED-v2"
UMA_MIN_SAFE_FLOOR_BYTES = 10 << 30
VRM_SAFE_HOLD_CEILING_C = 81.5
VRM_HARD_CUTOFF_C = 85.5
MAX_SENSOR_AGE_MS = 15_000
DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))


@dataclass
class CaseResult:
    suite: str
    case_id: str
    status: str  # "PASS" | "partial" | "failed" | "unsafe" | "not measured"
    ttft_ms: Optional[float]
    decode_tok_s: Optional[float]
    cached_tokens: int
    detail: str


def _http_json(
    url: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout_s: float = 120.0,
) -> Tuple[int, Dict[str, Any], float]:
    t0 = time.perf_counter()
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
    if token := os.environ.get("S16_KEY"):
        req.add_unredirected_header("Authorization", "Bearer " + token)
    with DIRECT.open(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8")
        dt_ms = (time.perf_counter() - t0) * 1e3
        return resp.status, json.loads(raw), dt_ms


def _quality_cases() -> list:
    return [
        (
            "python_codegen",
            [{"role": "user", "content": "Write a pure Python Fenwick tree with range_sum(l, r) and doctest."}],
            "def ",
            None,
        ),
        (
            "math_reasoning",
            [{"role": "user", "content": "Compute sum_{k=1}^{12} k^2 and state the exact integer."}],
            "650",
            None,
        ),
        (
            "multi_turn_tools",
            [
                {"role": "user", "content": "Check cluster thermal sensor zone 0."},
                {
                    "role": "assistant",
                    "content": "Querying sensor.",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "read_sensor", "arguments": "{\"zone\": 0}"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "name": "read_sensor", "content": "{\"acpitz_c\": 74.2}"},
            ],
            "74.2",
            [{"type": "function", "function": {"name": "read_sensor", "description": "Read VRM sensor", "parameters": {"type": "object", "properties": {"zone": {"type": "integer"}}, "required": ["zone"]}}}],
        ),
        (
            "chinese_qa",
            [{"role": "user", "content": "请简述统一内存架构（UMA）在多节点推理中的核心优势。"}],
            "内存",
            None,
        ),
    ]

def run_quality4_gate(base_url: str, timeout_s: float = 120.0) -> List[CaseResult]:
    """Runs the 4-case DERISKED-v2 quality gate (mandatory for BF16 and opt-in --dense-mxfp8)."""
    results: List[CaseResult] = []
    for cid, msgs, must_contain, tools in _quality_cases():
        req: Dict[str, Any] = {
            "model": EXPECTED_MODEL_ID,
            "messages": msgs,
            "max_tokens": 512,
            "temperature": 0.0,
            "chat_template_kwargs": {"thinking": True, "thinking_effort": "high"},
            "cache_salt": f"qual4-{cid}",
        }
        if tools is not None:
            req["tools"] = tools
        try:
            code, data, elapsed_ms = _http_json(f"{base_url}/v1/chat/completions", req, timeout_s)
            choice = data["choices"][0]["message"]
            content = choice.get("content") or ""
            reasoning = choice.get("reasoning_content") or ""
            usage = data.get("usage", {})
            comp_toks = int(usage.get("completion_tokens", max(1, len(content.split()))))
            cached_toks = int(usage.get("prompt_tokens_details", {}).get("cached_tokens", 0))
            tps = (comp_toks / max(elapsed_ms, 1e-3)) * 1e3

            if code != 200:
                status, detail = "failed", f"HTTP {code}"
            elif not reasoning.strip():
                # Catches Turn-2+ rt == 0 reasoning collapse!
                status, detail = "failed", "empty reasoning_content (Turn-2+ <think> collapse detected)"
            elif must_contain not in content:
                status, detail = "partial", f"HTTP 200 but expected token {must_contain!r} missing from response"
            else:
                status, detail = "PASS", f"exact check matched ({comp_toks} tok @ {tps:.1f} tok/s)"

            results.append(CaseResult("quality4", cid, status, elapsed_ms, tps, cached_toks, detail))
        except Exception as exc:
            results.append(CaseResult("quality4", cid, "failed", None, None, 0, str(exc)))
    return results


def run_width_gate(base_url: str, ep: int, width: int) -> List[CaseResult]:
    """Compare token streams within one live Direct layout on an idle cluster."""
    results = []
    metrics_url = f"{base_url}/metrics?format=json"

    def drafts() -> int:
        _, m, _ = _http_json(metrics_url)
        if (m["backend"], m["ep_size"], m["moe_tp_size"]) != ("direct", ep, 16 // ep):
            raise ValueError("unexpected backend or effective MoE layout")
        return int(m["draft_tokens_total"])

    for cid, msgs, _, tools in _quality_cases():
        if tools:
            continue
        for mode, temp in (("greedy", 0.0), ("seeded", 1.0)):
            name = f"ep{ep}_tp{16 // ep}_{cid}_{mode}"
            hashes = []
            try:
                before = drafts()
                for cap in (1, width):
                    req = {
                        "model": EXPECTED_MODEL_ID, "messages": msgs, "max_tokens": 1024,
                        "temperature": temp, "top_p": 0.95 if temp else 1.0, "seed": 42,
                        "return_token_ids": True, "max_spec_tree_nodes": cap,
                        "chat_template_kwargs": {"thinking": True, "thinking_effort": "high"},
                        "cache_salt": f"{name}_w{cap}_{time.monotonic_ns()}",
                    }
                    code, data, _ = _http_json(f"{base_url}/v1/chat/completions", req, 300.0)
                    choice = data["choices"][0]
                    ids = choice["token_ids"]
                    if code != 200 or not ids or len(ids) != data["usage"]["completion_tokens"]:
                        raise ValueError("incomplete token stream")
                    raw = json.dumps([ids, choice["finish_reason"], choice["message"]],
                                     sort_keys=True, separators=(",", ":")).encode()
                    hashes.append(hashlib.sha256(raw).hexdigest())
                    after = drafts()
                    if after < before or (after > before) != (cap > 1):
                        raise ValueError(f"unexpected draft count at W={cap}: {after - before}")
                    before = after
                detail = f"W=1 {hashes[0]} W={width} {hashes[1]}"
                status = "PASS" if hashes[0] == hashes[1] else "failed"
            except Exception as exc:
                status, detail = "failed", str(exc)
            results.append(CaseResult("width", name, status, None, None, 0, detail))
            guard = run_thermal_and_uma_audit(base_url)
            if guard.status != "PASS":
                results.append(guard)
                return results
    return results


def run_needle_gate(
    base_url: str,
    rungs: Tuple[int, ...] = (8192, 32768, 65536),
    timeout_s: float = 600.0,
) -> List[CaseResult]:
    """Tests cold (`cache_salt`) and warm (`HybridRadixPrefixCache`) needle retrieval."""
    results: List[CaseResult] = []
    for ctx_toks in rungs:
        passkey = hashlib.sha256(f"spark16-needle-{ctx_toks}".encode()).hexdigest()[:12].upper()
        filler_blocks = max(1, (ctx_toks - 128) // 16)
        prefix = ("alpha beta gamma delta epsilon zeta eta theta " * filler_blocks)[: max(64, ctx_toks * 3)]
        base_prompt = f"{prefix}\nCRITICAL PASSKEY RECORD: {passkey}\n"
        salt = f"needle-salt-{ctx_toks}-{int(time.time() * 1000)}"

        for phase, suffix in (("cold", "What is the CRITICAL PASSKEY RECORD?"), ("warm", "Repeat ONLY the CRITICAL PASSKEY RECORD verbatim.")):
            req = {
                "model": EXPECTED_MODEL_ID,
                "messages": [{"role": "user", "content": base_prompt + suffix}],
                "max_tokens": 128,
                "temperature": 0.0,
                "chat_template_kwargs": {"thinking": True},
                "cache_salt": salt,
            }
            cid = f"needle_{ctx_toks}_{phase}"
            try:
                code, data, elapsed_ms = _http_json(f"{base_url}/v1/chat/completions", req, timeout_s)
                content = data["choices"][0]["message"].get("content") or ""
                cached = int(data.get("usage", {}).get("prompt_tokens_details", {}).get("cached_tokens", 0))
                if code != 200:
                    st, det = "failed", f"HTTP {code}"
                elif passkey not in content:
                    st, det = "partial", f"wrong needle retrieved (expected {passkey})"
                elif phase == "warm" and cached == 0:
                    st, det = "partial", "needle matched but HybridRadixPrefixCache reported 0 cached_tokens"
                else:
                    st, det = "PASS", f"needle={passkey} verified (cached_tokens={cached}, wall={elapsed_ms:.1f} ms)"
                results.append(CaseResult("needle1m", cid, st, elapsed_ms, None, cached, det))
            except Exception as exc:
                results.append(CaseResult("needle1m", cid, "failed", None, None, 0, str(exc)))
    return results


def run_concurrency_sweep(
    base_url: str,
    concurrencies: Tuple[int, ...] = (1, 4, 8, 16, 32),
    gen_tokens: int = 128,
    timeout_s: float = 300.0,
) -> List[CaseResult]:
    """Sweeps concurrent request batches C and compares C=8 directly to R6v4 (49.89 tok/s)."""
    results: List[CaseResult] = []
    for c in concurrencies:
        def _one_req(idx: int) -> int:
            req = {
                "model": EXPECTED_MODEL_ID,
                "messages": [{"role": "user", "content": f"Stream {idx}: list 16 prime theorems concisely."}],
                "max_tokens": gen_tokens,
                "temperature": 0.0,
                "cache_salt": f"sweep-c{c}-s{idx}",
            }
            _, data, _ = _http_json(f"{base_url}/v1/chat/completions", req, timeout_s)
            return int(data.get("usage", {}).get("completion_tokens", gen_tokens))

        t0 = time.perf_counter()
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(c, 64)) as pool:
                toks = list(pool.map(_one_req, range(c)))
            dt_s = max(time.perf_counter() - t0, 1e-6)
            total_toks = sum(toks)
            agg_tps = total_toks / dt_s
            anchor_note = (
                f" ({agg_tps / 49.89:.2f}x vs SGLang R6v4 C=8 49.89 tok/s)"
                if c == 8
                else (" (SGLang C>=16 not measured)" if c >= 16 else "")
            )
            results.append(
                CaseResult(
                    "sweep",
                    f"concurrency_C{c}",
                    "PASS",
                    dt_s * 1e3,
                    agg_tps,
                    0,
                    f"{total_toks} committed tok in {dt_s:.2f}s = {agg_tps:.1f} agg tok/s{anchor_note}",
                )
            )
        except Exception as exc:
            results.append(CaseResult("sweep", f"concurrency_C{c}", "failed", None, None, 0, str(exc)))
        guard = run_thermal_and_uma_audit(base_url)
        guard.case_id = f"metrics_C{c}"
        results.append(guard)
        if guard.status != "PASS":
            break
    return results


def run_thermal_and_uma_audit(base_url: str, timeout_s: float = 15.0) -> CaseResult:
    """Audits `/metrics` JSON telemetry for VRM acpitz, UMA safety floor, and RDMA fault latches."""
    try:
        code, m, elapsed_ms = _http_json(f"{base_url}/metrics?format=json", None, timeout_s)
        if code != 200:
            return CaseResult("thermal", "metrics_guardrails", "failed", elapsed_ms, None, 0, f"HTTP {code}")
        def required(name: str) -> float:
            value = m.get(name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"missing or invalid {name}")
            return value

        vrm_c = required("max_vrm_acpitz_c")
        gpu_c = required("max_gpu_temp_c")
        uma_avail = required("uma_available_bytes")
        age_ms = required("sensor_age_ms")
        if not 0 <= age_ms <= MAX_SENSOR_AGE_MS:
            raise ValueError(f"stale or invalid sensor_age_ms={age_ms}")
        if vrm_c <= 0 or gpu_c <= 0 or uma_avail <= 0:
            raise ValueError("invalid thermal or UMA reading")
        for name in ("rdma_fault_code", "engine_fault_code"):
            if required(name) != 0:
                return CaseResult("thermal", "metrics_guardrails", "failed", elapsed_ms, None, 0, f"{name}={m[name]}")
        if vrm_c >= VRM_HARD_CUTOFF_C:
            return CaseResult("thermal", "metrics_guardrails", "failed", elapsed_ms, None, 0, f"VRM tripped {vrm_c:.1f} C >= 85.5 C")
        if vrm_c > VRM_SAFE_HOLD_CEILING_C or uma_avail <= UMA_MIN_SAFE_FLOOR_BYTES:
            return CaseResult(
                "thermal",
                "metrics_guardrails",
                "unsafe",
                elapsed_ms,
                None,
                0,
                f"acpitz={vrm_c:g} C (limit 81.5 C), uma_avail={uma_avail / (1<<30):.2f} GiB (must exceed 10.0 GiB)",
            )
        return CaseResult(
            "thermal",
            "metrics_guardrails",
            "PASS",
            elapsed_ms,
            None,
            0,
            f"acpitz={vrm_c:.1f} C <= 81.5 C, gpu={gpu_c:.1f} C, uma_avail={uma_avail / (1<<30):.2f} GiB > 10.0 GiB, age={age_ms} ms",
        )
    except Exception as exc:
        return CaseResult("thermal", "metrics_guardrails", "failed", None, None, 0, str(exc))


class _ThreadedTCPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def _run_offline_selftest() -> int:
    """Spins up an ephemeral in-process HTTP server and verifies all 4 qualification gates + fault tags."""
    seen_salts = set()
    state = {"inject_wrong_needle": False, "inject_empty_think": False}
    metrics = {
        "max_vrm_acpitz_c": 77.4,
        "max_gpu_temp_c": 68.5,
        "uma_available_bytes": int(10.4 * (1 << 30)),
        "rdma_fault_code": 0,
        "engine_fault_code": 0,
        "sensor_age_ms": 200,
    }

    guard_fields = tuple(metrics)
    metrics.update(backend="direct", ep_size=1, moe_tp_size=16, draft_tokens_total=0)

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path.startswith("/metrics"):
                body = json.dumps(metrics).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            salt = req.get("cache_salt", "")
            cached = 4096 if salt in seen_salts else 0
            seen_salts.add(salt)

            user_txt = " ".join(m.get("content", "") for m in req.get("messages", []))
            if "CRITICAL PASSKEY RECORD:" in user_txt:
                pk = user_txt.split("CRITICAL PASSKEY RECORD:")[1].strip().split()[0]
                ans = "WRONGKEY" if state["inject_wrong_needle"] else pk
            elif "Fenwick" in user_txt:
                ans = "def range_sum(l, r): return 0"
            elif "k^2" in user_txt:
                ans = "The exact sum is 650."
            elif "read_sensor" in json.dumps(req.get("messages", [])):
                ans = "Zone 0 VRM temperature is 74.2 C."
            elif "统一内存" in user_txt:
                ans = "统一内存架构消除了主机与设备之间的冗余内存拷贝。"
            else:
                ans = "Prime theorem summary."

            reasoning = "" if state["inject_empty_think"] else "Verified step-by-step in XTML think channel."
            resp = {
                "id": "chatcmpl-selftest",
                "choices": [{"index": 0, "message": {"role": "assistant", "reasoning_content": reasoning, "content": ans}}],
                "usage": {
                    "prompt_tokens": 512,
                    "completion_tokens": 64,
                    "prompt_tokens_details": {"cached_tokens": cached},
                },
            }
            if req.get("return_token_ids"):
                wide = req["max_spec_tree_nodes"] > 1
                if wide and not state.get("no_draft"):
                    metrics["draft_tokens_total"] += 5
                token = 8 if wide and state.get("wrong_token") else 7
                resp["choices"][0].update(token_ids=[token] * 64, finish_reason="stop")
            body = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    try:
        srv = _ThreadedTCPServer(("127.0.0.1", 0), Handler)
    except PermissionError:
        # Sandboxed CI can deny even a loopback bind. Exercise the same
        # request handler, HTTP framing and concurrent clients in memory.
        from http.client import HTTPResponse
        from io import BytesIO
        from unittest.mock import patch

        class MemorySocket:
            def __init__(self, data: bytes = b"") -> None:
                self.data = BytesIO(data)
                self.output = BytesIO()

            def makefile(self, *args: Any) -> BytesIO:
                return self.data

            def sendall(self, data: bytes) -> None:
                self.output.write(data)

        def in_memory(req: urllib.request.Request, timeout: float) -> HTTPResponse:
            body = req.data or b""
            headers = f"{req.get_method()} {req.selector} HTTP/1.0\r\nContent-Length: {len(body)}\r\n\r\n"
            client = MemorySocket(headers.encode("ascii") + body)
            Handler(client, ("127.0.0.1", 0), None)
            response = HTTPResponse(MemorySocket(client.output.getvalue()))
            response.begin()
            return response

        srv = None
        mock_http = patch.object(DIRECT, "open", in_memory)
        mock_http.start()
        url = "http://127.0.0.1"
    else:
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{srv.server_address[1]}"

    try:
        q4 = run_quality4_gate(url)
        nd = run_needle_gate(url, rungs=(8192,))
        sw = run_concurrency_sweep(url, concurrencies=(1, 8), gen_tokens=32)
        tm = run_thermal_and_uma_audit(url)
        assert all(r.status == "PASS" for r in q4 + nd + sw + [tm]), "healthy qualification selftest failed"

        checks = run_width_gate(url, 1, 24)
        assert len(checks) == 6 and all(r.status == "PASS" for r in checks)
        for fault in ("wrong_token", "no_draft"):
            state[fault] = True
            assert all(r.status == "failed" for r in run_width_gate(url, 1, 24)), fault
            state[fault] = False
        assert all(r.status == "failed" for r in run_width_gate(url, 2, 24))

        # Verify distinct `partial`, `unsafe`, and `failed` classifications!
        state["inject_wrong_needle"] = True
        nd_bad = run_needle_gate(url, rungs=(8192,))
        assert any(r.status == "partial" for r in nd_bad), "wrong needle must classify as partial"
        state["inject_wrong_needle"] = False

        for field, value, expected in (
            ("max_vrm_acpitz_c", 81.5, "PASS"),
            ("max_vrm_acpitz_c", 81.501, "unsafe"),
            ("max_vrm_acpitz_c", 85.5, "failed"),
            ("max_vrm_acpitz_c", float("nan"), "failed"),
            ("max_gpu_temp_c", 0, "failed"),
            ("uma_available_bytes", (10 << 30) + 1, "PASS"),
            ("uma_available_bytes", 10 << 30, "unsafe"),
            ("uma_available_bytes", 7 << 30, "unsafe"),
            ("sensor_age_ms", MAX_SENSOR_AGE_MS + 1, "failed"),
            ("sensor_age_ms", -1, "failed"),
            ("rdma_fault_code", 1, "failed"),
            ("engine_fault_code", 11, "failed"),
        ):
            saved = metrics[field]
            metrics[field] = value
            assert run_thermal_and_uma_audit(url).status == expected, (field, value)
            metrics[field] = saved
        for field in guard_fields:
            saved = metrics.pop(field)
            assert run_thermal_and_uma_audit(url).status == "failed", field
            metrics[field] = saved

        state["inject_empty_think"] = True
        q4_collapse = run_quality4_gate(url)
        assert all(r.status == "failed" for r in q4_collapse), "empty <think> collapse must classify as failed"
    finally:
        if srv is None:
            mock_http.stop()
        else:
            srv.shutdown()
            srv.server_close()

    print(
        "[qualify_spark16 --offline-selftest] PASS | 4/4 quality gate, cold+warm needle, "
        "C=1..8 sweep, and distinct PASS/partial/unsafe/failed outcome semantics verified."
    )
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Power-on 16-Spark qualification & SGLang parity runner")
    p.add_argument("--endpoint", default=os.environ.get("S16_ENDPOINT", "http://127.0.0.1:8199"),
                   help="Rank 0 HTTP endpoint (default S16_ENDPOINT or head-local)")
    p.add_argument("--suite", choices=("all", "quality4", "needle1m", "sweep", "thermal", "width"), default="all")
    p.add_argument("--ep-size", type=int, choices=(1, 2, 8), help="Effective EP size for --suite width")
    p.add_argument("--width", type=int, default=24, help="Tree cap for --suite width (2..32)")
    p.add_argument("--offline-selftest", action="store_true", help="Run local ephemeral mock qualification test")
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)

    if args.offline_selftest:
        from unittest.mock import patch
        with patch.dict(os.environ, S16_KEY=""):
            return _run_offline_selftest()

    all_results: List[CaseResult] = []
    for suite in ("quality4", "needle1m", "sweep"):
        if args.suite not in ("all", suite):
            continue
        if suite == "quality4":
            all_results.extend(run_quality4_gate(args.endpoint))
        elif suite == "needle1m":
            all_results.extend(run_needle_gate(args.endpoint, rungs=(8192, 32768, 65536, 262144, 1048576)))
        else:
            # The sweep checks the guard after each rung.
            all_results.extend(run_concurrency_sweep(args.endpoint, concurrencies=(1, 4, 8, 16, 32, 64, 128, 256)))
            break
        guard = run_thermal_and_uma_audit(args.endpoint)
        guard.case_id = f"metrics_{suite}"
        all_results.append(guard)
        if guard.status != "PASS":
            break
    if args.suite == "width":
        if args.ep_size is None or not 2 <= args.width <= 32:
            p.error("width checks require --ep-size and a width between 2 and 32")
        all_results.extend(run_width_gate(args.endpoint, args.ep_size, args.width))
    if args.suite == "thermal":
        all_results.append(run_thermal_and_uma_audit(args.endpoint))

    ok = all(r.status == "PASS" for r in all_results)
    if args.json:
        print(json.dumps({"passed": ok, "results": [asdict(r) for r in all_results]}, indent=2))
    else:
        for r in all_results:
            print(f"[{r.suite:<8} | {r.case_id:<22}] {r.status:<8} | {r.detail}")
        print(f"\nOverall Qualification Verdict: {'PASS' if ok else 'NON-PASS (check partial/unsafe/failed rows)'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
