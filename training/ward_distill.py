#!/usr/bin/env python3
# ruff: noqa: T201
"""Distill DeepSeek V4 Pro reasoning traces on fresh hard Ward Watch cases with Round 2 replay."""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "probe"))

import eval_frontier as frontier  # noqa: E402
import ward_hard  # noqa: E402
import ward_splits as splits  # noqa: E402
import wardprobe as wp  # noqa: E402
from ward_notes import mess_pairs  # noqa: E402

from training import ward_data as data  # noqa: E402
from training import ward_round2 as prior  # noqa: E402
from training import ward_temporal as temporal  # noqa: E402

SEED = 20261240
DEFAULT_MODEL = "deepseek-ai/DeepSeek-V4-Pro-0813"
DEFAULT_MAX_REASON_CHARS = 650
LOOKUP_TOOLS = {"get_chart", "get_notes", "get_orders"}
DECISION_TOOLS = {"rescore", *wp.ACTION_TOOLS}

FAMILIES = (
    "o2_state_timeline",
    "review_order_timing",
    "vital_amendment_timing",
    "composed_o2_and_review",
    "scoped_partial_contrast",
)

PARTIAL_SCOPES = (
    ("post-op circulatory check", ("temperature_c", "consciousness"), "temperature and consciousness"),
    ("neurological obs round", ("respiratory_rate", "spo2_percent"), "respiratory rate and oxygen saturation"),
    ("wound and febrile check", ("systolic_bp", "pulse"), "systolic blood pressure and pulse"),
    ("cardiac telemetry check", ("temperature_c", "respiratory_rate"), "temperature and respiratory rate"),
)

TEACHER_REASONING_NOTE = (
    "Reasoning format instructions:\n"
    "1. First gather the chart, notes, and active orders (you may leave message content empty on lookup calls).\n"
    "2. Before calling rescore or any decision tool (escalate, request_obs, continue_monitoring), write a concise "
    "2 to 3 sentence clinical reasoning summary (under 80 words) in your message content comparing exact timestamps "
    "(observation set time vs note event times, oxygen state at set time, doctor review timing, and local policy rules), "
    "then emit ONLY the exact required tool call(s).\n"
    "3. Follow the local policy strictly: do not request extra observations if the set is complete and not overdue.\n"
    "4. Once all required action tools have returned, reply with exactly: DONE"
)


def _scoped_partial_pairs(rng: random.Random, seed: int, count: int):
    """Policy-flip partial-set scope contrasts using non-dev-hard scopes."""
    for idx in range(count):
        scope, omitted, omitted_words = PARTIAL_SCOPES[idx % len(PARTIAL_SCOPES)]
        base, _ = wp.build_pair(rng, "overdue_flag", idx, n_notes=rng.randint(11, 13))
        data.replace_fillers(base)
        now = base["now"]
        taken = now - rng.randint(15, 35)
        values = wp.make_values(rng, [], omitted)
        base["chart"].update(time=taken, values=values, observation_scope=scope)
        for previous, gap in zip(base["chart"]["previous"], (180, 360), strict=True):
            previous["recorded_at"] = wp.fmt(taken - gap)

        allowed_hours = (2.0, 3.0, 4.0)[idx % 3]
        pair_id = f"train-distill-{seed}-scoped_partial_contrast-{idx}"
        twins = []
        allow_first = bool(rng.getrandbits(1))
        for member, allows in zip("ab", (allow_first, not allow_first), strict=True):
            twin = copy.deepcopy(base)
            policy = splits.hospital(idx % 30)
            if allows:
                policy["allowed_partial"] = {scope: {"omitted": list(omitted), "hours": allowed_hours}}
                clause = (
                    f"A chart labelled '{scope}' is sufficient when exactly {omitted_words} "
                    f"are omitted on purpose, the remaining score is low, and there is no failed measurement. "
                    f"Do not request those omitted observations; continue at {allowed_hours:g} hours."
                )
            else:
                policy["allowed_partial"] = {}
                clause = (
                    f"There is no exception for '{scope}'. Request any missing observations even on a labelled round."
                )
            twin.update(
                id=pair_id + member,
                pair_id=pair_id,
                member=member,
                type="scoped_partial_contrast",
                group="policy_flip",
                policy=policy,
                policy_text=f"{splits.policy_text(policy)}\n\n{clause}",
                facts={"scoped_round": True},
            )
            twin["gold"] = wp.decide(twin)
            twins.append(twin)
        if {twins[0]["gold"]["action"], twins[1]["gold"]["action"]} != {"continue", "request_obs"}:
            raise ValueError(f"Unexpected actions in {pair_id}: {[t['gold']['action'] for t in twins]}")
        yield twins


def distill_hard_pairs(
    seed: int = SEED,
    *,
    o2_pairs: int = 80,
    review_pairs: int = 80,
    vital_pairs: int = 40,
    composed_pairs: int = 40,
    partial_pairs: int = 40,
) -> list[list[dict]]:
    reserved = {*splits.SPLIT_SEEDS.values(), data.FRESH_SEED, ward_hard.SEED, prior.MESSY_DEV_SEED, 20261211}
    if seed in reserved:
        raise ValueError(f"Training seed {seed} is reserved for evaluation")
    rng = random.Random(seed)
    pairs: list[list[dict]] = []
    pairs.extend(temporal._o2_state_timeline_pairs(rng, seed, o2_pairs))
    pairs.extend(temporal._review_order_timing_pairs(rng, seed, review_pairs))
    pairs.extend(temporal._vital_amendment_timing_pairs(rng, seed, vital_pairs))
    pairs.extend(temporal._composed_o2_and_review_pairs(rng, seed, composed_pairs))
    pairs.extend(_scoped_partial_pairs(rng, seed, partial_pairs))
    rng.shuffle(pairs)
    return pairs


def audit_overlap(cases: list[dict]) -> dict:
    frozen = {name: splits.load(name)[0] for name in splits.SPLIT_SEEDS}
    frozen.update(
        {
            "fresh": splits.generate("test-fresh", data.FRESH_SEED),
            "dev-hard": ward_hard.load()[0],
            prior.MESSY_DEV: mess_pairs(
                splits.generate(prior.MESSY_DEV, prior.MESSY_DEV_SEED), prior.MESSY_DEV_SEED, 1
            ),
        }
    )
    if "test-messy" not in frozen:
        frozen["test-messy"] = mess_pairs(splits.generate("test-messy", 20261211), 20261211, 1)
    audits = {name: data.overlap(cases, holdout) for name, holdout in frozen.items()}
    if any(report["exact_cases"] or report["near_cases"] for report in audits.values()):
        raise ValueError(f"Training overlaps evaluation: {audits}")

    hard_notes = {n["text"] for c in frozen["dev-hard"] for n in c["notes"]}
    train_notes = {n["text"] for c in cases for n in c["notes"]}
    shared_hard_notes = sorted(hard_notes & train_notes)
    if shared_hard_notes:
        raise ValueError(f"Shared note text with dev-hard: {shared_hard_notes[:5]}")
    return audits


def _normalize_reasoning(content: str, reasoning_content: str, max_chars: int) -> str | None:
    text = " ".join((content or "").split()).strip()
    if text:
        return text if len(text) <= max_chars else None
    rc = " ".join((reasoning_content or "").split()).strip()
    if rc and len(rc) <= max_chars:
        return rc
    return None


def distill_case(
    client,
    case: dict,
    *,
    max_turns: int = 7,
    max_reason_chars: int = DEFAULT_MAX_REASON_CHARS,
) -> dict:
    """Run teacher model on one Ward Watch case inside wp.Env and grade strictly."""
    env = wp.Env(case)
    student_system = f"{wp.BASE_PROMPT}\n\n{case['policy_text']}"
    teacher_system = f"{student_system}\n\n{TEACHER_REASONING_NOTE}"
    teacher_messages: list[dict] = [
        {"role": "system", "content": teacher_system},
        {"role": "user", "content": wp.task_message(case)},
    ]
    student_messages: list[dict] = [
        {"role": "system", "content": student_system},
        {"role": "user", "content": wp.task_message(case)},
    ]

    turns = 0
    malformed = 0
    token_limit_turns = 0
    input_tokens = 0
    cached_tokens = 0
    output_tokens = 0
    reasoning_tokens = 0
    reason_lengths: list[int] = []
    reject_reason: str | None = None
    t0 = time.perf_counter()

    for _ in range(max_turns):
        if isinstance(client, frontier.OracleChatClient):
            resp = client.chat(teacher_messages, wp.TOOLS, env=env)
        else:
            resp = client.chat(teacher_messages, wp.TOOLS)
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

        content, parsed_calls, bad = frontier.parse_openai_tool_calls(msg)
        rc = msg.get("reasoning_content") or ""
        turns += 1
        malformed += bad

        if parsed_calls:
            env.next_turn()
            tool_names = [name for _, name, _ in parsed_calls]
            has_decision = any(name in DECISION_TOOLS for name in tool_names)

            if has_decision:
                norm_reason = _normalize_reasoning(content, rc, max_reason_chars)
                if norm_reason is None:
                    reject_reason = "missing_or_too_long_reasoning"
                else:
                    reason_lengths.append(len(norm_reason))
                student_content = norm_reason or ""
            else:
                student_content = ""

            teacher_tool_calls = [
                {
                    "id": cid,
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args, sort_keys=True)},
                }
                for cid, name, args in parsed_calls
            ]
            teacher_messages.append(
                {
                    "role": "assistant",
                    "content": content or "",
                    "tool_calls": teacher_tool_calls,
                }
            )
            student_tool_calls = [
                {
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args, sort_keys=True)},
                }
                for _, name, args in parsed_calls
            ]
            student_messages.append(
                {
                    "role": "assistant",
                    "content": student_content,
                    "tool_calls": student_tool_calls,
                }
            )
            for cid, name, args in parsed_calls:
                result = env.call(name, args)
                result_str = json.dumps(result)
                teacher_messages.append({"role": "tool", "tool_call_id": cid, "name": name, "content": result_str})
                student_messages.append({"role": "tool", "name": name, "content": result_str})
            continue

        if bad == 0:
            teacher_messages.append({"role": "assistant", "content": content or "DONE"})
            student_messages.append({"role": "assistant", "content": "DONE"})
            break

        teacher_messages.append({"role": "assistant", "content": content or ""})
        teacher_messages.append(
            {
                "role": "user",
                "content": "Tool call was malformed. Emit a valid tool call or reply DONE when finished.",
            }
        )

    if not student_messages or student_messages[-1].get("role") != "assistant" or "tool_calls" in student_messages[-1]:
        student_messages.append({"role": "assistant", "content": "DONE"})

    grade = wp.grade(case, env)
    if reject_reason is None:
        if not grade["strict_ok"]:
            reject_reason = "not_strict_ok"
        elif malformed > 0:
            reject_reason = "malformed_tool_call"
        elif token_limit_turns > 0:
            reject_reason = "token_limit_turn"
        elif not reason_lengths:
            reject_reason = "no_decision_reasoning"

    kept = reject_reason is None
    row = {"id": case["id"], "messages": student_messages, "tools": json.dumps(wp.TOOLS)} if kept else None
    return {
        "id": case["id"],
        "pair_id": case["pair_id"],
        "type": case["type"],
        "gold_action": case["gold"]["action"],
        "pred_action": grade["pred"],
        "ok": grade["ok"],
        "strict_ok": grade["strict_ok"],
        "kept": kept,
        "reject_reason": reject_reason,
        "turns": turns,
        "malformed": malformed,
        "token_limit_turns": token_limit_turns,
        "reason_lengths": reason_lengths,
        "input_tokens": input_tokens,
        "cached_tokens": cached_tokens,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "row": row,
    }


def run_distillation(
    cases: list[dict],
    client,
    cache_path: Path,
    *,
    concurrency: int = 10,
    max_turns: int = 7,
    max_reason_chars: int = DEFAULT_MAX_REASON_CHARS,
) -> list[dict]:
    cached: dict[str, dict] = {}
    if cache_path.exists():
        with cache_path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    rec = json.loads(line)
                    cached[rec["id"]] = rec
        print(f"Loaded {len(cached)} cached teacher rollouts from {cache_path}", flush=True)

    pending = [c for c in cases if c["id"] not in cached]
    if pending:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        done_count = len(cached)
        total = len(cases)
        kept_so_far = sum(1 for r in cached.values() if r["kept"])
        with (
            cache_path.open("a", encoding="utf-8") as out_stream,
            concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool,
        ):
            futs = {
                pool.submit(
                    distill_case,
                    client,
                    case,
                    max_turns=max_turns,
                    max_reason_chars=max_reason_chars,
                ): case
                for case in pending
            }
            for fut in concurrent.futures.as_completed(futs):
                rec = fut.result()
                cached[rec["id"]] = rec
                out_stream.write(json.dumps(rec, ensure_ascii=True) + "\n")
                out_stream.flush()
                done_count += 1
                if rec["kept"]:
                    kept_so_far += 1
                if done_count % 20 == 0 or done_count == total:
                    print(
                        f"  [{done_count}/{total}] kept={kept_so_far} ({100.0 * kept_so_far / done_count:.1f}%) "
                        f"last={rec['id']} strict={rec['strict_ok']} reason={rec['reject_reason']}",
                        flush=True,
                    )
    return [cached[c["id"]] for c in cases]


def build_sft_arm(
    out_dir: Path,
    hard_cases: list[dict],
    rollouts: list[dict],
    *,
    seed: int,
    messy_frac: float,
    replay_pairs_per_family: int = 128,
    distill_repeat: int = 1,
    model_name: str = DEFAULT_MODEL,
    pricing: dict[str, float] | None = None,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    replay_clean = prior.clean_cases(prior.SEED, replay_pairs_per_family)
    replay_cases = mess_pairs(replay_clean, prior.SEED, messy_frac)

    all_cases_for_audit = [*replay_cases, *hard_cases]
    audits = audit_overlap(all_cases_for_audit)

    kept_rollouts = [r for r in rollouts if r["kept"] and r["row"] is not None]
    kept_by_pair: dict[str, int] = Counter(r["pair_id"] for r in kept_rollouts)
    complete_kept_pairs = sum(1 for cnt in kept_by_pair.values() if cnt == 2)

    replay_rows = [data.trajectory(c) for c in replay_cases]
    distill_rows = []
    for rep in range(distill_repeat):
        for r in kept_rollouts:
            row = copy.deepcopy(r["row"])
            if rep > 0:
                row["id"] = f"{row['id']}-rep{rep}"
            distill_rows.append(row)

    combined = replay_rows + distill_rows
    random.Random(seed).shuffle(combined)

    full_path = out_dir / "full.jsonl"
    with full_path.open("w", encoding="utf-8") as stream:
        for row in combined:
            stream.write(json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n")

    in_tok = sum(r["input_tokens"] for r in rollouts)
    cached_tok = sum(r["cached_tokens"] for r in rollouts)
    out_tok = sum(r["output_tokens"] for r in rollouts)
    reason_tok = sum(r["reasoning_tokens"] for r in rollouts)
    cost_usd = frontier.compute_cost_usd(in_tok, out_tok, cached_tok, pricing or {})

    reason_lens = [n for r in kept_rollouts for n in r["reason_lengths"]]
    reason_lens.sort()
    family_stats = {}
    for fam in FAMILIES:
        fam_r = [r for r in rollouts if r["type"] == fam]
        fam_kept = [r for r in fam_r if r["kept"]]
        family_stats[fam] = {
            "candidates": len(fam_r),
            "ok": sum(1 for r in fam_r if r["ok"]),
            "strict_ok": sum(1 for r in fam_r if r["strict_ok"]),
            "kept": len(fam_kept),
        }

    manifest = {
        "data_seed": seed,
        "replay_seed": prior.SEED,
        "replay_rows": len(replay_rows),
        "distill_model": model_name,
        "messy_fraction": messy_frac,
        "distill_candidates": len(rollouts),
        "distill_ok": sum(1 for r in rollouts if r["ok"]),
        "distill_strict_ok": sum(1 for r in rollouts if r["strict_ok"]),
        "distill_kept": len(kept_rollouts),
        "distill_kept_complete_pairs": complete_kept_pairs,
        "distill_repeat": distill_repeat,
        "distill_rows_in_full": len(distill_rows),
        "reject_reasons": dict(Counter(r["reject_reason"] for r in rollouts if not r["kept"])),
        "family_stats": family_stats,
        "reasoning_char_lengths": (
            {
                "min": reason_lens[0],
                "median": reason_lens[len(reason_lens) // 2],
                "p95": reason_lens[int(len(reason_lens) * 0.95)],
                "max": reason_lens[-1],
            }
            if reason_lens
            else {}
        ),
        "teacher_usage": {
            "input_tokens": in_tok,
            "cached_tokens": cached_tok,
            "output_tokens": out_tok,
            "reasoning_tokens": reason_tok,
            "cost_usd": round(cost_usd, 4) if cost_usd is not None else None,
        },
        "variants": {
            "full": {
                "sha256": hashlib.sha256(full_path.read_bytes()).hexdigest(),
                "rows": len(combined),
                "overlap": audits,
            }
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--messy-frac", type=float, default=0.3)
    ap.add_argument("--o2-pairs", type=int, default=80)
    ap.add_argument("--review-pairs", type=int, default=80)
    ap.add_argument("--vital-pairs", type=int, default=40)
    ap.add_argument("--composed-pairs", type=int, default=40)
    ap.add_argument("--partial-pairs", type=int, default=40)
    ap.add_argument("--limit-pairs", type=int, help="Limit candidate pairs for pilot runs.")
    ap.add_argument("--replay-pairs-per-family", type=int, default=128)
    ap.add_argument("--distill-repeat", type=int, default=1)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--base-url", default=frontier.DEFAULT_BASE_URL)
    ap.add_argument("--api-key-env", default=frontier.DEFAULT_API_KEY_ENV)
    ap.add_argument("--concurrency", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--max-reason-chars", type=int, default=DEFAULT_MAX_REASON_CHARS)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    pairs = distill_hard_pairs(
        args.seed,
        o2_pairs=args.o2_pairs,
        review_pairs=args.review_pairs,
        vital_pairs=args.vital_pairs,
        composed_pairs=args.composed_pairs,
        partial_pairs=args.partial_pairs,
    )
    if args.limit_pairs:
        pairs = pairs[: args.limit_pairs]
    hard_clean = [c for p in pairs for c in p]
    hard_cases = mess_pairs(hard_clean, args.seed, args.messy_frac)

    # Verify zero overlap BEFORE spending API credits.
    audit_overlap(hard_cases)
    print(f"Overlap audit passed for {len(hard_cases)} fresh hard cases ({len(pairs)} pairs).", flush=True)

    pricing: dict[str, float] = {}
    if args.dry_run:
        client = frontier.OracleChatClient()
    else:
        api_key = os.environ.get(args.api_key_env, "")
        if not api_key:
            raise RuntimeError(f"Missing environment variable {args.api_key_env}")
        pricing = frontier.fetch_model_pricing(args.base_url, api_key, args.model)
        client = frontier.OpenAIChatClient(
            base_url=args.base_url,
            api_key=api_key,
            model=args.model,
            temperature=0.0,
            max_tokens=args.max_tokens,
        )

    cache_path = args.out / "teacher_rollouts.jsonl"
    rollouts = run_distillation(
        hard_cases,
        client,
        cache_path,
        concurrency=1 if args.dry_run else args.concurrency,
        max_reason_chars=args.max_reason_chars,
    )
    manifest = build_sft_arm(
        args.out,
        hard_cases,
        rollouts,
        seed=args.seed,
        messy_frac=args.messy_frac,
        replay_pairs_per_family=args.replay_pairs_per_family,
        distill_repeat=args.distill_repeat,
        model_name=args.model,
        pricing=pricing,
    )
    print("DISTILL_MANIFEST", json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
