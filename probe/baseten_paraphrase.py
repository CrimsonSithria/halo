#!/usr/bin/env python3
# ruff: noqa: T201
"""Generate a Baseten cross-family paraphrased Ward Watch dev split with fact-survival checks.

Uses Baseten Model APIs (``zai-org/GLM-5.4``) to rewrite shift notes in the 108-case
``dev`` split into varied ward-handover phrasing while verifying that every numeric
value, timestamp, and policy-relevant clinical cue survives intact so gold actions
are unchanged.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "probe") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "probe"))

import eval_frontier  # noqa: E402
import ward_splits as splits  # noqa: E402

DEFAULT_MODEL = "zai-org/GLM-5.4"
NUM_RE = re.compile(r"\d+(?:\.\d+)?")
WORD_RE = re.compile(r"[a-z0-9]+")

CUE_GROUPS = [
    ("oxygen", ("oxygen", "o2", "nasal", "cannula", "mask", "venturi", "humidified", "litres", "l/min", "flow")),
    ("room_air", ("room air", "air", "off oxygen", "off o2", "weaned")),
    (
        "doctor",
        ("doctor", "sho", "registrar", "fy1", "fy2", "medics", "medical team", "spR", "consultant", "reviewed"),
    ),
    ("scale2", ("scale 2", "copd", "hypercapnic", "88", "92")),
    ("confusion", ("confused", "confusion", "delirium", "drowsy", "unresponsive", "voice", "pain")),
    ("fever_temp", ("temp", "temperature", "fever", "pyrexia", "chills", "rigors")),
]

SYSTEM_PROMPT = (
    "You are rewriting synthetic hospital ward shift notes for a robustness benchmark. "
    "Rewrite each note's text in natural, varied UK/NHS ward-handover English so the wording "
    "differs clearly from the template, while preserving EVERY single number, timestamp, vital sign, "
    "oxygen flow/device/room-air status, target scale, doctor review mention, and clinical fact verbatim. "
    "Do NOT add new clinical findings, do NOT remove or alter any number or time, and do NOT invent orders. "
    "Return ONLY a JSON array of strings of the exact same length as the input array."
)


def _extract_nums(text: str) -> list[str]:
    cleaned = re.sub(r"\b(?:sp)?o2\b", "oxy", text, flags=re.I)
    return NUM_RE.findall(cleaned)


def fact_survives(orig: str, para: str) -> bool:
    if not para or not para.strip():
        return False
    orig_nums = _extract_nums(orig)
    para_nums = _extract_nums(para)
    for n in orig_nums:
        if para_nums.count(n) < orig_nums.count(n):
            return False
    if len(para_nums) > len(orig_nums):
        return False
    orig_low, para_low = orig.lower(), para.lower()
    for _, terms in CUE_GROUPS:
        if any(t in orig_low for t in terms) and not any(t in para_low for t in terms):
            return False
    return True


def jaccard_distance(a: str, b: str) -> float:
    sa, sb = set(WORD_RE.findall(a.lower())), set(WORD_RE.findall(b.lower()))
    if not sa and not sb:
        return 0.0
    return 1.0 - (len(sa & sb) / len(sa | sb))


def call_baseten(api_key: str, model: str, texts: list[str], max_retries: int = 4) -> tuple[list[str] | None, dict]:
    payload = json.dumps(
        {
            "model": model,
            "temperature": 0.6,
            "max_tokens": 1200,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(texts)},
            ],
        }
    ).encode("utf-8")
    url = f"{eval_frontier.DEFAULT_BASE_URL}/chat/completions"
    for attempt in range(max_retries):
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            usage = body.get("usage") or {}
            content = (body["choices"][0]["message"].get("content") or "").strip()
            # Strip optional markdown code fences.
            if content.startswith("```"):
                content = re.sub(r"^```[a-zA-Z]*\n?", "", content)
                content = re.sub(r"\n?```$", "", content).strip()
            parsed = json.loads(content)
            if isinstance(parsed, list) and len(parsed) == len(texts) and all(isinstance(x, str) for x in parsed):
                return parsed, usage
            return None, usage
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ValueError, KeyError):
            if attempt == max_retries - 1:
                return None, {}
            time.sleep(min(1.5 * (2**attempt), 8.0))
    return None, {}


def paraphrase_case(api_key: str, model: str, case: dict) -> tuple[dict, dict]:
    out = copy.deepcopy(case)
    notes = out.get("notes") or []
    orig_texts = [n["text"] for n in notes]
    if not orig_texts:
        return out, {
            "notes": 0,
            "paraphrased": 0,
            "fallback": 0,
            "jaccards": [],
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }

    prompt_toks = comp_toks = 0
    candidate, usage = call_baseten(api_key, model, orig_texts)
    prompt_toks += int(usage.get("prompt_tokens", 0))
    comp_toks += int(usage.get("completion_tokens", 0))

    if candidate is None:
        candidate, usage = call_baseten(api_key, model, orig_texts)
        prompt_toks += int(usage.get("prompt_tokens", 0))
        comp_toks += int(usage.get("completion_tokens", 0))

    paraphrased = fallback = 0
    jaccards = []
    if candidate is not None:
        for note, orig, para in zip(notes, orig_texts, candidate, strict=True):
            if fact_survives(orig, para):
                note["text"] = para.strip()
                paraphrased += 1
                jaccards.append(jaccard_distance(orig, para))
            else:
                fallback += 1
    else:
        fallback = len(orig_texts)

    return out, {
        "notes": len(orig_texts),
        "paraphrased": paraphrased,
        "fallback": fallback,
        "jaccards": jaccards,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=Path("results/baseten"))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--concurrency", type=int, default=6)
    args = ap.parse_args()

    api_key = os.environ.get("BASETEN_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("BASETEN_API_KEY must be set")

    t0 = time.time()
    cases, split_meta = splits.load("dev")
    pricing = eval_frontier.fetch_model_pricing(eval_frontier.DEFAULT_BASE_URL, api_key, args.model)

    results: list[dict | None] = [None] * len(cases)
    totals = {"notes": 0, "paraphrased": 0, "fallback": 0, "prompt_tokens": 0, "completion_tokens": 0}
    all_jaccards: list[float] = []

    print(f"Paraphrasing {len(cases)} dev cases via Baseten ({args.model})...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs = {pool.submit(paraphrase_case, api_key, args.model, c): idx for idx, c in enumerate(cases)}
        for done, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
            idx = futs[fut]
            new_case, st = fut.result()
            results[idx] = new_case
            for k in ("notes", "paraphrased", "fallback", "prompt_tokens", "completion_tokens"):
                totals[k] += st[k]
            all_jaccards.extend(st["jaccards"])
            if done % 24 == 0 or done == len(cases):
                print(f"  done {done}/{len(cases)} ({time.time() - t0:.1f}s)", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cases_out = [c for c in results if c is not None]
    out_cases_path = args.out_dir / "dev-paraphrased.json"
    out_cases_path.write_text(json.dumps(cases_out, indent=2) + "\n")

    cost_usd = eval_frontier.compute_cost_usd(totals["prompt_tokens"], totals["completion_tokens"], 0, pricing)
    meta = {
        "source_split": "dev",
        "source_sha256": split_meta["sha256"],
        "model": args.model,
        "base_url": eval_frontier.DEFAULT_BASE_URL,
        "cases": len(cases_out),
        "notes_total": totals["notes"],
        "notes_paraphrased": totals["paraphrased"],
        "notes_fallback": totals["fallback"],
        "fact_survival_rate": round(totals["paraphrased"] / max(totals["notes"], 1), 4),
        "mean_jaccard_distance": round(sum(all_jaccards) / max(len(all_jaccards), 1), 4),
        "prompt_tokens": totals["prompt_tokens"],
        "completion_tokens": totals["completion_tokens"],
        "cost_usd": round(cost_usd, 4) if cost_usd is not None else None,
        "wall_seconds": round(time.time() - t0, 1),
        "output_sha256": hashlib.sha256(out_cases_path.read_bytes()).hexdigest(),
    }
    (args.out_dir / "paraphrase-meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("BASETEN_PARAPHRASE", json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
