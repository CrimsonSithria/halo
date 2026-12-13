#!/usr/bin/env python3
# ruff: noqa: T201
"""Evaluate a quantized GGUF model on CPU-only Ward Watch via llama-server."""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import eval_frontier
import eval_ward
import run_model as runner
import ward_hard
import ward_splits as data
import wardprobe as wp


class RssMonitor:
    """Samples RSS of a target process tree on a background thread."""

    def __init__(self, pid: int, interval_s: float = 0.25):
        self.pid = pid
        self.interval_s = interval_s
        self.peak_rss_bytes = 0
        self.samples_bytes: list[int] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _read_rss_bytes(self) -> int:
        try:
            with open(f"/proc/{self.pid}/status", encoding="utf-8") as handle:
                for line in handle:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1]) * 1024
        except OSError:
            return 0
        return 0

    def _run(self):
        while not self._stop.is_set():
            rss = self._read_rss_bytes()
            if rss > 0:
                self.samples_bytes.append(rss)
                if rss > self.peak_rss_bytes:
                    self.peak_rss_bytes = rss
            self._stop.wait(self.interval_s)

    def start(self):
        rss = self._read_rss_bytes()
        if rss > 0:
            self.peak_rss_bytes = rss
            self.samples_bytes.append(rss)
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2.0)


def cpu_model_name() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as handle:
            for line in handle:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def wait_for_server(base_url: str, timeout_s: float = 120.0) -> None:
    deadline = time.time() + timeout_s
    health_url = base_url.rstrip("/") + "/health"
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except (OSError, urllib.error.HTTPError):
            pass
        time.sleep(0.5)
    raise RuntimeError(f"llama-server did not become healthy at {health_url} within {timeout_s}s")


def complete_llama(
    base_url: str,
    prompt_text: str,
    *,
    max_new_tokens: int,
    stop: list[str],
    seed: int,
) -> dict:
    body = {
        "prompt": prompt_text,
        "n_predict": max_new_tokens,
        "temperature": 0.0,
        "top_k": 1,
        "top_p": 1.0,
        "seed": seed,
        "cache_prompt": True,
        "stop": stop,
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/completion",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_edge_split(
    base_url: str,
    tokenizer,
    cases: list[dict],
    prompt_name: str,
    *,
    max_turns: int,
    max_new_tokens: int,
    seed: int,
    fmt: str = "hermes",
) -> tuple[list[dict], dict]:
    parse = runner.FORMATS[fmt]["parse"]
    stop_tokens = [tokenizer.eos_token] if tokenizer.eos_token else []
    if "<|im_end|>" not in stop_tokens:
        stop_tokens.append("<|im_end|>")

    rows: list[dict] = []
    prompt_tokens_total = 0
    prompt_ms_total = 0.0
    cached_tokens_total = 0
    gen_tokens_total = 0
    gen_ms_total = 0.0
    review_latencies_s: list[float] = []

    for idx, case in enumerate(cases, start=1):
        env = wp.Env(case)
        messages: list[dict] = [
            {"role": "system", "content": eval_ward.prompt(case, prompt_name)},
            {"role": "user", "content": wp.task_message(case)},
        ]
        turns = 0
        malformed = 0
        done = False
        final_text = ""
        ep_in = 0
        ep_out = 0
        ep_cached = 0
        ep_token_limit = 0
        n_calls = 0
        t_ep = time.perf_counter()

        for _ in range(max_turns):
            rendered = tokenizer.apply_chat_template(
                messages,
                tools=wp.TOOLS,
                add_generation_prompt=True,
                tokenize=False,
            )
            resp = complete_llama(
                base_url,
                rendered,
                max_new_tokens=max_new_tokens,
                stop=stop_tokens,
                seed=seed,
            )
            raw_text = resp.get("content") or ""
            timings = resp.get("timings") or {}
            p_n = int(timings.get("prompt_n") or 0)
            p_ms = float(timings.get("prompt_ms") or 0.0)
            c_n = int(timings.get("cache_n") or 0)
            g_n = int(timings.get("predicted_n") or resp.get("tokens_predicted") or 0)
            g_ms = float(timings.get("predicted_ms") or 0.0)

            prompt_tokens_total += p_n
            prompt_ms_total += p_ms
            cached_tokens_total += c_n
            gen_tokens_total += g_n
            gen_ms_total += g_ms
            ep_in += p_n + c_n
            ep_cached += c_n
            ep_out += g_n
            if resp.get("stopped_limit") or g_n >= max_new_tokens:
                ep_token_limit += 1

            cleaned = runner.clean_output(raw_text, fmt, None)
            content, calls, bad = parse(cleaned)
            turns += 1
            malformed += bad
            if calls:
                env.next_turn()
                ids = [f"call_{n_calls + i}" for i in range(len(calls))]
                n_calls += len(calls)
                messages.append(
                    {
                        "role": "assistant",
                        "content": content,
                        "tool_calls": [
                            {"id": cid, "type": "function", "function": {"name": name, "arguments": args}}
                            for cid, (name, args) in zip(ids, calls, strict=False)
                        ],
                    }
                )
                for cid, (name, args) in zip(ids, calls, strict=False):
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": cid,
                            "name": name,
                            "content": json.dumps(env.call(name, args)),
                        }
                    )
            else:
                done = True
                final_text = content
                break

        elapsed_s = time.perf_counter() - t_ep
        review_latencies_s.append(elapsed_s)
        row = wp.grade(case, env)
        row.update(
            turns=turns,
            malformed=malformed,
            hit_turn_limit=not done,
            final_text=final_text[:160],
            input_tokens=ep_in,
            cached_tokens=ep_cached,
            output_tokens=ep_out,
            token_limit_turns=ep_token_limit,
            elapsed_s=round(elapsed_s, 3),
        )
        if malformed:
            row["strict_ok"] = False
        rows.append(row)
        if idx % 10 == 0 or idx == len(cases):
            gen_tps = (gen_tokens_total / (gen_ms_total / 1000.0)) if gen_ms_total > 0 else 0.0
            print(
                f"  [{prompt_name}] {idx}/{len(cases)} cases | gen={gen_tps:.1f} tok/s | last={elapsed_s:.1f}s",
                flush=True,
            )

    perf = {
        "prompt_tokens_evaluated": prompt_tokens_total,
        "prompt_tokens_cached": cached_tokens_total,
        "prompt_eval_tok_per_s": round(prompt_tokens_total / (prompt_ms_total / 1000.0), 2)
        if prompt_ms_total > 0
        else None,
        "generated_tokens": gen_tokens_total,
        "generation_tok_per_s": round(gen_tokens_total / (gen_ms_total / 1000.0), 2) if gen_ms_total > 0 else None,
        "mean_review_seconds": round(statistics.mean(review_latencies_s), 2) if review_latencies_s else None,
        "median_review_seconds": round(statistics.median(review_latencies_s), 2) if review_latencies_s else None,
        "p95_review_seconds": round(sorted(review_latencies_s)[int(0.95 * (len(review_latencies_s) - 1))], 2)
        if review_latencies_s
        else None,
        "total_wall_seconds": round(sum(review_latencies_s), 2),
    }
    return rows, perf


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gguf", type=Path, required=True, help="Path to quantized GGUF model.")
    ap.add_argument("--tokenizer", required=True, help="Tokenizer directory or HF model ID.")
    ap.add_argument("--llama-server", type=Path, required=True, help="Path to llama-server binary.")
    ap.add_argument("--quant-label", default="Q4_K_M", help="Quantization label recorded in report.")
    ap.add_argument("--split", choices=(*data.SPLIT_SEEDS, ward_hard.SPLIT, data.MESSY_DEV), default="dev")
    ap.add_argument("--prompt", choices=("plain", "careful"), nargs="+", default=["plain"])
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--ctx-size", type=int, default=4096)
    ap.add_argument(
        "--cache-ram", type=int, default=0, help="llama-server --cache-ram MiB (0 disables unbounded KV cache bloat)."
    )
    ap.add_argument("--flash-attn", action="store_true", default=True)
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--max-turns", type=eval_ward.positive_int, default=7)
    ap.add_argument("--max-new-tokens", type=eval_ward.positive_int, default=320)
    ap.add_argument("--limit-pairs", type=eval_ward.positive_int)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()

    from transformers import AutoTokenizer  # noqa: PLC0415

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    cases, split = eval_frontier.load_cases(args.split, None, args.limit_pairs)
    gguf_bytes = args.gguf.stat().st_size

    cmd = [
        str(args.llama_server),
        "-m",
        str(args.gguf),
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "-t",
        str(args.threads),
        "-c",
        str(args.ctx_size),
        "-ngl",
        "0",
        "--parallel",
        "1",
        "--cache-ram",
        str(args.cache_ram),
        *(["-fa", "on"] if args.flash_attn else []),
    ]
    base_url = f"http://127.0.0.1:{args.port}"
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    monitor = RssMonitor(proc.pid)
    try:
        wait_for_server(base_url, timeout_s=120.0)
        idle_rss_bytes = monitor._read_rss_bytes()
        monitor.start()

        report = {
            "model": "Qwen/Qwen3-4B-Instruct-2507",
            "adapter": "saaaxxx/ward-watch-round2-messy",
            "adapter_revision": "b2a31f978778bc06d43e841574b59aa91cc79b0d",
            "quantization": args.quant_label,
            "runtime": "llama.cpp (CPU only, ngl=0)",
            "split": args.split,
            "split_manifest": split,
            "frozen": args.split != data.MESSY_DEV,
            "evaluated_cases": len(cases),
            "evaluated_sha256": data.digest(cases),
            "generation": {
                "device": "cpu",
                "threads": args.threads,
                "ctx_size": args.ctx_size,
                "temperature": 0.0,
                "max_turns": args.max_turns,
                "max_new_tokens": args.max_new_tokens,
                "seed": args.seed,
            },
            "baselines": wp.run_baselines(cases),
            "prompts": {},
        }

        perf_by_prompt: dict[str, dict] = {}
        for name in args.prompt:
            rows, perf = run_edge_split(
                base_url,
                tokenizer,
                cases,
                name,
                max_turns=args.max_turns,
                max_new_tokens=args.max_new_tokens,
                seed=args.seed,
            )
            summary = wp.summarise(rows)
            summary.update(
                malformed_tool_calls=sum(r["malformed"] for r in rows),
                hit_turn_limit=sum(r["hit_turn_limit"] for r in rows),
                token_limit_turns=sum(r["token_limit_turns"] for r in rows),
                **perf,
            )
            run_entry = {"seed": args.seed, "summary": summary}
            if args.output:
                run_entry["rows"] = rows
            report["prompts"][name] = {"runs": [run_entry], "aggregate": eval_ward.aggregate([summary])}
            perf_by_prompt[name] = perf
            print("WARD_SUMMARY", args.split, name, json.dumps(summary), flush=True)

        monitor.stop()
        report["edge_benchmark"] = {
            "cpu_model": cpu_model_name(),
            "cpu_count": os.cpu_count(),
            "threads": args.threads,
            "gguf_size_bytes": gguf_bytes,
            "gguf_size_mib": round(gguf_bytes / (1024 * 1024), 1),
            "idle_rss_mib": round(idle_rss_bytes / (1024 * 1024), 1),
            "peak_rss_mib": round(monitor.peak_rss_bytes / (1024 * 1024), 1),
            "per_prompt_perf": perf_by_prompt,
        }
    finally:
        monitor.stop()
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        "FINAL_JSON",
        json.dumps(
            report
            if not args.output
            else {**report, "prompts": {name: runs["aggregate"] for name, runs in report["prompts"].items()}},
            allow_nan=False,
        ),
    )


if __name__ == "__main__":
    main()
