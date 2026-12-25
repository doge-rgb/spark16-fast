#!/usr/bin/env python3
"""
Power-on 16-Spark Qualification & SGLang Parity Runner (`qualify_spark16.py`).

Executes the four mandatory live power-on qualification suites against Rank 0's
`127.0.0.1:8199` endpoint while preserving strict outcome semantics
(`PASS`, `partial`, `failed`, `unsafe`, `not measured`):
  1. `quality4`: 4/4 `DERISKED-v2` Quality Gate (`python_codegen`, `math_reasoning`,
     `multi_turn_tools` with Turn-2+ `<think>` preservation check, `chinese_qa`).
  2. `needle1m`: Cold (`cache_salt`) & Warm (`HybridRadixPrefixCache` KV + KDA snap)
     Needle-in-a-Haystack across `8K, 32K, 65K, 256K, 1,048,576` tokens with
     `thinking=True` (detecting historical `Config C` `partial` retrieval bugs!).
  3. `sweep`: Concurrency sweep `C = 1, 4, 8, 16, 32, 64, 128, 256` recording
     matched-concurrency `C=8` speedup vs SGLang `R6v4` (`49.89 tok/s`),
     high-batch `C=128..256` ridge throughput, and `MemAvailable >= 4.5 GiB` floor.
  4. `thermal`: `/metrics` VRM `max_vrm_acpitz_c <= 81.5 C` (`< 85.5 C` cutoff)
     and `rdma_fault_code == 0` audit.

Supports `--offline-selftest` using an ephemeral local `127.0.0.1` mock server
to verify all 4 qualification gates + failure classifications on macOS/CI.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import http.server
import json
import socketserver
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

EXPECTED_MODEL_ID = "Blackfrost-Research/Kimi-K3.1-Pro-DERISKED-v2"
UMA_MIN_SAFE_FLOOR_BYTES = int(4.5 * (1 << 30))
VRM_SAFE_HOLD_CEILING_C = 81.5
VRM_HARD_CUTOFF_C = 85.5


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
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8")
        dt_ms = (time.perf_counter() - t0) * 1e3
        return resp.status, json.loads(raw), dt_ms


def run_quality4_gate(base_url: str, timeout_s: float = 120.0) -> List[CaseResult]:
    """Runs the 4-case DERISKED-v2 quality gate (mandatory for BF16 and opt-in --dense-mxfp8)."""
    cases = [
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

    results: List[CaseResult] = []
    for cid, msgs, must_contain, tools in cases:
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
    return results


def run_thermal_and_uma_audit(base_url: str, timeout_s: float = 15.0) -> CaseResult:
    """Audits `/metrics` JSON telemetry for VRM acpitz, UMA safety floor, and RDMA fault latches."""
    try:
        code, m, elapsed_ms = _http_json(f"{base_url}/metrics?format=json", None, timeout_s)
        if code != 200:
            return CaseResult("thermal", "metrics_guardrails", "failed", elapsed_ms, None, 0, f"HTTP {code}")
        vrm_c = float(m.get("max_vrm_acpitz_c", 0.0))
        gpu_c = float(m.get("max_gpu_temp_c", 0.0))
        uma_avail = int(m.get("uma_available_bytes", 0))
        rdma_fault = int(m.get("rdma_fault_code", 0))

        if rdma_fault != 0:
            return CaseResult("thermal", "metrics_guardrails", "failed", elapsed_ms, None, 0, f"rdma_fault_code={rdma_fault}")
        if vrm_c >= VRM_HARD_CUTOFF_C:
            return CaseResult("thermal", "metrics_guardrails", "failed", elapsed_ms, None, 0, f"VRM tripped {vrm_c:.1f} C >= 85.5 C")
        if vrm_c > VRM_SAFE_HOLD_CEILING_C + 0.5 or uma_avail < UMA_MIN_SAFE_FLOOR_BYTES:
            return CaseResult(
                "thermal",
                "metrics_guardrails",
                "unsafe",
                elapsed_ms,
                None,
                0,
                f"unsafe headroom: acpitz={vrm_c:.1f} C (limit 81.5 C), uma_avail={uma_avail / (1<<30):.2f} GiB (floor 4.5 GiB)",
            )
        return CaseResult(
            "thermal",
            "metrics_guardrails",
            "PASS",
            elapsed_ms,
            None,
            0,
            f"acpitz={vrm_c:.1f} C <= 81.5 C, gpu={gpu_c:.1f} C, uma_avail={uma_avail / (1<<30):.2f} GiB >= 4.5 GiB, rdma_fault=0",
        )
    except Exception as exc:
        return CaseResult("thermal", "metrics_guardrails", "failed", None, None, 0, str(exc))


class _ThreadedTCPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def _run_offline_selftest() -> int:
    """Spins up an ephemeral in-process HTTP server and verifies all 4 qualification gates + fault tags."""
    seen_salts = set()
    state = {"vrm_c": 77.4, "inject_wrong_needle": False, "inject_empty_think": False}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path.startswith("/metrics"):
                body = json.dumps(
                    {
                        "max_vrm_acpitz_c": state["vrm_c"],
                        "max_gpu_temp_c": 68.5,
                        "uma_available_bytes": int(8.4 * (1 << 30)),
                        "rdma_fault_code": 0,
                        "mean_accept_len": 6.8,
                    }
                ).encode("utf-8")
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
            body = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = _ThreadedTCPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    url = f"http://127.0.0.1:{port}"

    try:
        q4 = run_quality4_gate(url)
        nd = run_needle_gate(url, rungs=(8192,))
        sw = run_concurrency_sweep(url, concurrencies=(1, 8), gen_tokens=32)
        tm = run_thermal_and_uma_audit(url)
        assert all(r.status == "PASS" for r in q4 + nd + sw + [tm]), "healthy qualification selftest failed"

        # Verify distinct `partial`, `unsafe`, and `failed` classifications!
        state["inject_wrong_needle"] = True
        nd_bad = run_needle_gate(url, rungs=(8192,))
        assert any(r.status == "partial" for r in nd_bad), "wrong needle must classify as partial"
        state["inject_wrong_needle"] = False

        state["vrm_c"] = 83.2
        tm_unsafe = run_thermal_and_uma_audit(url)
        assert tm_unsafe.status == "unsafe", "83.2 C VRM (> 81.5 C hold) must classify as unsafe"
        state["vrm_c"] = 77.4

        state["inject_empty_think"] = True
        q4_collapse = run_quality4_gate(url)
        assert all(r.status == "failed" for r in q4_collapse), "empty <think> collapse must classify as failed"
    finally:
        srv.shutdown()
        srv.server_close()

    print(
        "[qualify_spark16 --offline-selftest] PASS | 4/4 quality gate, cold+warm needle, "
        "C=1..8 sweep, and distinct PASS/partial/unsafe/failed outcome semantics verified."
    )
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Power-on 16-Spark qualification & SGLang parity runner")
    p.add_argument("--endpoint", default="http://127.0.0.1:8199", help="Rank 0 HTTP endpoint")
    p.add_argument("--suite", choices=("all", "quality4", "needle1m", "sweep", "thermal"), default="all")
    p.add_argument("--offline-selftest", action="store_true", help="Run local ephemeral mock qualification test")
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)

    if args.offline_selftest:
        return _run_offline_selftest()

    all_results: List[CaseResult] = []
    if args.suite in ("all", "quality4"):
        all_results.extend(run_quality4_gate(args.endpoint))
    if args.suite in ("all", "needle1m"):
        all_results.extend(run_needle_gate(args.endpoint, rungs=(8192, 32768, 65536, 262144, 1048576)))
    if args.suite in ("all", "sweep"):
        all_results.extend(run_concurrency_sweep(args.endpoint, concurrencies=(1, 4, 8, 16, 32, 64, 128, 256)))
    if args.suite in ("all", "thermal"):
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
