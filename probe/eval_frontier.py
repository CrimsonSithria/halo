#!/usr/bin/env python3
# ruff: noqa: T201
"""Evaluate OpenAI-compatible frontier cloud models on Ward Watch."""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import json
import os
import random
import time
import urllib.error
import urllib.request
from pathlib import Path

import eval_ward
import ward_hard
import ward_splits as data
import wardprobe as wp

DEFAULT_BASE_URL = "https://inference.baseten.co/v1"
DEFAULT_API_KEY_ENV = "BASETEN_API_KEY"
RETRYABLE_HTTP = {408, 409, 429, 500, 502, 503, 504}


def load_cases(split_name: str, data_seed: int | None, limit_pairs: int | None):
    if split_name == ward_hard.SPLIT:
        cases, split = ward_hard.load()
    elif split_name == data.MESSY_DEV:
        from ward_notes import mess_pairs  # noqa: PLC0415

        cases = mess_pairs(data.generate(data.MESSY_DEV, data.MESSY_DEV_SEED), data.MESSY_DEV_SEED, fraction=1)
        split = data.record(cases, data.MESSY_DEV_SEED)
    elif data_seed is None:
        cases, split = data.load(split_name)
    else:
        cases = data.generate(split_name, data_seed)
        split = data.record(cases, data_seed)
    if limit_pairs:
        cases = cases[: 2 * limit_pairs]
    return cases, split


def fetch_model_pricing(base_url: str, api_key: str, model_id: str) -> dict[str, float]:
    url = base_url.rstrip("/") + "/models"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {api_key}"})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except (OSError, ValueError):
        return {}
    for entry in payload.get("data", []):
        if entry.get("id") == model_id:
            pricing = entry.get("pricing") or {}
            out = {}
            for key in ("prompt", "completion", "input_cache_read"):
                if key in pricing and pricing[key] is not None:
                    with contextlib.suppress(TypeError, ValueError):
                        out[key] = float(pricing[key])
            return out
    return {}


def compute_cost_usd(
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int,
    pricing: dict[str, float],
) -> float | None:
    if "prompt" not in pricing or "completion" not in pricing:
        return None
    uncached = max(0, prompt_tokens - cached_tokens)
    cache_rate = pricing.get("input_cache_read", pricing["prompt"])
    return uncached * pricing["prompt"] + cached_tokens * cache_rate + completion_tokens * pricing["completion"]


def parse_openai_tool_calls(message: dict) -> tuple[str, list[tuple[str, str, dict]], int]:
    """Return (content, [(call_id, name, args_dict)], malformed_count)."""
    content = message.get("content") or ""
    raw_calls = message.get("tool_calls") or []
    parsed: list[tuple[str, str, dict]] = []
    malformed = 0
    for idx, call in enumerate(raw_calls):
        if not isinstance(call, dict):
            malformed += 1
            continue
        fn = call.get("function") or {}
        name = fn.get("name")
        raw_args = fn.get("arguments", "{}")
        cid = call.get("id") or f"call_{idx}"
        if not isinstance(name, str) or not name:
            malformed += 1
            continue
        if isinstance(raw_args, dict):
            args = raw_args
        elif isinstance(raw_args, str):
            text = raw_args.strip() or "{}"
            try:
                args = json.loads(text)
            except ValueError:
                malformed += 1
                continue
        else:
            malformed += 1
            continue
        if not isinstance(args, dict):
            malformed += 1
            continue
        parsed.append((cid, name, args))
    return content, parsed, malformed


class OpenAIChatClient:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        timeout: float = 120.0,
        max_retries: int = 12,
    ):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries

    def chat(self, messages: list[dict], tools: list[dict]) -> dict:
        body = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        data_bytes = json.dumps(body).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            req = urllib.request.Request(self.url, data=data_bytes, headers=headers)
            retry_after: float | None = None
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                last_err = exc
                if exc.code not in RETRYABLE_HTTP or attempt == self.max_retries - 1:
                    detail = exc.read().decode("utf-8", errors="replace")[:400]
                    raise RuntimeError(f"HTTP {exc.code} from {self.url}: {detail}") from exc
                hdr = exc.headers.get("Retry-After") if exc.headers else None
                if hdr:
                    try:
                        retry_after = float(hdr)
                    except ValueError:
                        retry_after = None
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                last_err = exc
                if attempt == self.max_retries - 1:
                    raise
            delay = retry_after if retry_after is not None else min(30.0, 2.0 * (1.7**attempt))
            time.sleep(delay + random.random() * 1.0)
        raise RuntimeError(f"request failed: {last_err}")


class OracleChatClient:
    """Offline stand-in for --dry-run testing."""

    def chat(self, messages: list[dict], tools: list[dict], env: wp.Env | None = None) -> dict:
        assert env is not None
        calls = wp.oracle_next(env)
        if not calls:
            return {
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "DONE"}}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0},
            }
        return {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": f"call_{i}",
                                "type": "function",
                                "function": {"name": name, "arguments": json.dumps(args)},
                            }
                            for i, (name, args) in enumerate(calls)
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0},
        }


def run_episode(
    client: OpenAIChatClient | OracleChatClient,
    case: dict,
    prompt_name: str,
    max_turns: int,
) -> dict:
    env = wp.Env(case)
    messages: list[dict] = [
        {"role": "system", "content": eval_ward.prompt(case, prompt_name)},
        {"role": "user", "content": wp.task_message(case)},
    ]
    turns = 0
    malformed = 0
    done = False
    final_text = ""
    input_tokens = 0
    cached_tokens = 0
    output_tokens = 0
    reasoning_tokens = 0
    token_limit_turns = 0
    t0 = time.perf_counter()

    for _ in range(max_turns):
        if isinstance(client, OracleChatClient):
            resp = client.chat(messages, wp.TOOLS, env=env)
        else:
            resp = client.chat(messages, wp.TOOLS)
        choice = resp["choices"][0]
        msg = choice["message"]
        usage = resp.get("usage") or {}
        input_tokens += int(usage.get("prompt_tokens") or 0)
        output_tokens += int(usage.get("completion_tokens") or 0)
        p_det = usage.get("prompt_tokens_details") or {}
        c_det = usage.get("completion_tokens_details") or {}
        cached_tokens += int(p_det.get("cached_tokens") or 0)
        reasoning_tokens += int(c_det.get("reasoning_tokens") or 0)
        if choice.get("finish_reason") == "length":
            token_limit_turns += 1

        content, parsed_calls, bad = parse_openai_tool_calls(msg)
        turns += 1
        malformed += bad
        if parsed_calls:
            env.next_turn()
            assistant_msg: dict = {
                "role": "assistant",
                "content": content or "",
                "tool_calls": [
                    {
                        "id": cid,
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args)},
                    }
                    for cid, name, args in parsed_calls
                ],
            }
            messages.append(assistant_msg)
            for cid, name, args in parsed_calls:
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

    elapsed_s = round(time.perf_counter() - t0, 3)
    row = wp.grade(case, env)
    row.update(
        turns=turns,
        malformed=malformed,
        hit_turn_limit=not done,
        final_text=final_text[:160],
        input_tokens=input_tokens,
        cached_tokens=cached_tokens,
        output_tokens=output_tokens,
        reasoning_tokens=reasoning_tokens,
        token_limit_turns=token_limit_turns,
        elapsed_s=elapsed_s,
    )
    if malformed:
        row["strict_ok"] = False
    return row


def run_split(
    client: OpenAIChatClient | OracleChatClient,
    cases: list[dict],
    prompt_name: str,
    max_turns: int,
    concurrency: int,
) -> list[dict]:
    if concurrency <= 1 or isinstance(client, OracleChatClient):
        return [run_episode(client, c, prompt_name, max_turns) for c in cases]
    rows: list[dict | None] = [None] * len(cases)
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        future_to_idx = {
            pool.submit(run_episode, client, case, prompt_name, max_turns): idx for idx, case in enumerate(cases)
        }
        for completed, fut in enumerate(concurrent.futures.as_completed(future_to_idx), 1):
            idx = future_to_idx[fut]
            rows[idx] = fut.result()
            if completed % 18 == 0 or completed == len(cases):
                print(f"  [{prompt_name}] {completed}/{len(cases)} cases done", flush=True)
    return [r for r in rows if r is not None]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="OpenAI-compatible model ID.")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--api-key-env", default=DEFAULT_API_KEY_ENV)
    ap.add_argument("--split", choices=(*data.SPLIT_SEEDS, ward_hard.SPLIT, data.MESSY_DEV), default="dev")
    ap.add_argument("--data-seed", type=int)
    ap.add_argument("--prompt", choices=("plain", "careful"), nargs="+", default=["plain"])
    ap.add_argument("--max-turns", type=eval_ward.positive_int, default=7)
    ap.add_argument("--max-tokens", type=eval_ward.positive_int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--concurrency", type=eval_ward.positive_int, default=16)
    ap.add_argument("--limit-pairs", type=eval_ward.positive_int)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()

    if args.data_seed is not None and args.split != "test-fresh":
        ap.error("--data-seed requires --split test-fresh")
    if len(set(args.prompt)) != len(args.prompt):
        ap.error("prompts must not repeat")

    cases, split = load_cases(args.split, args.data_seed, args.limit_pairs)
    pricing: dict[str, float] = {}
    if args.dry_run:
        client: OpenAIChatClient | OracleChatClient = OracleChatClient()
    else:
        api_key = os.environ.get(args.api_key_env, "")
        if not api_key:
            ap.error(f"environment variable {args.api_key_env} is not set")
        pricing = fetch_model_pricing(args.base_url, api_key, args.model)
        client = OpenAIChatClient(
            base_url=args.base_url,
            api_key=api_key,
            model=args.model,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )

    report = {
        "model": args.model,
        "provider_base_url": args.base_url,
        "dry_run": args.dry_run,
        "tool_format": "openai_native",
        "split": args.split,
        "split_manifest": split,
        "frozen": args.data_seed is None and args.split != data.MESSY_DEV,
        "evaluated_cases": len(cases),
        "evaluated_sha256": data.digest(cases),
        "generation": {
            "temperature": args.temperature,
            "max_turns": args.max_turns,
            "max_tokens": args.max_tokens,
            "concurrency": args.concurrency,
        },
        "pricing_per_token_usd": pricing,
        "baselines": wp.run_baselines(cases),
        "prompts": {},
    }

    total_in = 0
    total_cached = 0
    total_out = 0
    total_reasoning = 0
    t_all = time.perf_counter()

    for name in args.prompt:
        t0 = time.perf_counter()
        rows = run_split(client, cases, name, args.max_turns, args.concurrency)
        wall_s = round(time.perf_counter() - t0, 2)
        summary = wp.summarise(rows)
        p_in = sum(r["input_tokens"] for r in rows)
        p_cached = sum(r["cached_tokens"] for r in rows)
        p_out = sum(r["output_tokens"] for r in rows)
        p_reas = sum(r["reasoning_tokens"] for r in rows)
        total_in += p_in
        total_cached += p_cached
        total_out += p_out
        total_reasoning += p_reas
        cost = compute_cost_usd(p_in, p_out, p_cached, pricing)
        summary.update(
            malformed_tool_calls=sum(r["malformed"] for r in rows),
            hit_turn_limit=sum(r["hit_turn_limit"] for r in rows),
            token_limit_turns=sum(r["token_limit_turns"] for r in rows),
            total_input_tokens=p_in,
            total_cached_tokens=p_cached,
            total_output_tokens=p_out,
            total_reasoning_tokens=p_reas,
            cost_usd=round(cost, 6) if cost is not None else None,
            wall_seconds=wall_s,
        )
        if args.dry_run and summary["strict_paired_accuracy"]["all"] != 1:
            raise RuntimeError("The oracle failed the end-to-end grading check")
        run_entry = {"summary": summary}
        if args.output:
            run_entry["rows"] = rows
        report["prompts"][name] = {"runs": [run_entry], "aggregate": eval_ward.aggregate([summary])}
        print("WARD_SUMMARY", args.split, name, json.dumps(summary), flush=True)

    total_cost = compute_cost_usd(total_in, total_out, total_cached, pricing)
    report["usage"] = {
        "input_tokens": total_in,
        "cached_tokens": total_cached,
        "output_tokens": total_out,
        "reasoning_tokens": total_reasoning,
        "cost_usd": round(total_cost, 6) if total_cost is not None else None,
        "wall_seconds": round(time.perf_counter() - t_all, 2),
    }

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
