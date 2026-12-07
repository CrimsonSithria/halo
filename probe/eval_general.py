# ruff: noqa: T201
"""Fixed base-versus-adapter capability checks for the Ward Watch SFT gate."""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from string import ascii_uppercase
from urllib.request import urlopen

from eval_ward import DEFAULT_MODEL, MODEL_REVISIONS
from run_model import FORMATS, HFModel, parse_hermes, tool_format_for

SEED = 20261213
IFEVAL = "966cd89545d6b6acfd7638bc708b98261ca58e84"
MMLU = "b189ec765aa7ed75c8acfea42df31fdae71f97be"
GSM = "740312add88f781978c0658806c59bc2815b9866"
BFCL = "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda"
SCORER = "452749513f817315042df9286241a61051392470"
LIMITS = {"ifeval": 768, "mmlu-pro": 12, "gsm8k": 768, "bfcl-v3-simple": 256}


def read_jsonl(repo, revision, path):
    url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}"
    with urlopen(url, timeout=90) as response:
        return [json.loads(line) for line in response if line.strip()]


def bfcl_score(text, gold, parse=parse_hermes):
    _, calls, malformed = parse(text)
    if malformed or len(calls) != 1:
        return False
    name, args = calls[0]
    expected = gold.get(name)
    return (
        expected is not None
        and not args.keys() - expected.keys()
        and all(args.get(k, "") in options for k, options in expected.items())
    )


def gsm_answer(text):
    match = re.search(r"####\s*([+-]?\d[\d,]*(?:\.\d+)?)", text)
    return match.group(1).replace(",", "") if match else None


def mmlu_answer(text):
    match = re.fullmatch(r"\s*(?:answer:\s*)?\(?([A-J])\)?[.\s]*", text, re.IGNORECASE)
    return ascii_uppercase.index(match.group(1).upper()) if match else None


def cases():
    from datasets import load_dataset  # noqa: PLC0415

    rng = random.Random(SEED)
    yield "ifeval", read_jsonl("google/IFEval", IFEVAL, "ifeval_input_data.jsonl")
    mmlu = load_dataset("TIGER-Lab/MMLU-Pro", revision=MMLU, split="test")
    categories = {}
    for row in mmlu:
        categories.setdefault(row["category"], []).append(row)
    yield "mmlu-pro", [row for name in sorted(categories) for row in rng.sample(categories[name], 20)]
    gsm = load_dataset("openai/gsm8k", "main", revision=GSM, split="test")
    yield "gsm8k", [{**gsm[i], "id": i} for i in rng.sample(range(len(gsm)), 200)]
    repo = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
    bfcl = read_jsonl(repo, BFCL, "BFCL_v3_simple.json")
    answers = {row["id"]: row["ground_truth"] for row in read_jsonl(repo, BFCL, "possible_answer/BFCL_v3_simple.json")}
    yield "bfcl-v3-simple", [{**row, "gold": answers[row["id"]][0]} for row in rng.sample(bfcl, 100)]


def messages(name, row):
    if name == "bfcl-v3-simple":
        tools = [
            {"type": "function", "function": {**fn, "parameters": {**fn["parameters"], "type": "object"}}}
            for fn in row["function"]
        ]
        return row["question"][0], tools
    if name == "mmlu-pro":
        options = "\n".join(
            f"{letter}. {option}" for letter, option in zip(ascii_uppercase, row["options"], strict=False)
        )
        prompt = f"{row['question']}\n\n{options}\n\nReply with just the option letter."
    elif name == "gsm8k":
        prompt = row["question"] + "\nShow your work and give the final numeric answer after ####."
    else:
        prompt = row["prompt"]
    return [{"role": "user", "content": prompt}], None


def score(name, row, response, parse=parse_hermes):
    if name == "ifeval":
        from lm_eval.tasks.ifeval.utils import process_results  # noqa: PLC0415

        values = process_results(row, [response])
        return {"correct": values["prompt_level_strict_acc"], **values}
    if name == "mmlu-pro":
        return {"correct": mmlu_answer(response) == row["answer_index"]}
    if name == "gsm8k":
        answer = gsm_answer(response)
        return {"correct": answer is not None and answer == gsm_answer(row["answer"])}
    return {"correct": bfcl_score(response, row["gold"], parse)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision")
    ap.add_argument("--adapter")
    ap.add_argument("--adapter-revision")
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    if args.adapter_revision and not args.adapter:
        ap.error("--adapter-revision requires --adapter")
    import nltk  # noqa: PLC0415
    from transformers import set_seed  # noqa: PLC0415

    for name in ("punkt", "punkt_tab"):
        nltk.download(name, quiet=True, raise_on_error=True)
    set_seed(SEED)
    fmt = tool_format_for(args.model)
    revision = args.revision or MODEL_REVISIONS.get(args.model)
    model = HFModel(
        args.model, 32, fmt, revision=revision, adapter=args.adapter, adapter_revision=args.adapter_revision
    )
    report = {
        "seed": SEED,
        "model": args.model,
        "revision": revision,
        "adapter": args.adapter,
        "batch_size": 32,
        "do_sample": False,
        "max_new_tokens": LIMITS,
        "scorer": SCORER,
        "dataset_revisions": {"ifeval": IFEVAL, "mmlu-pro": MMLU, "gsm8k": GSM, "bfcl-v3-simple": BFCL},
        "checks": {},
    }
    if args.adapter_revision:
        report["adapter_revision"] = args.adapter_revision
    for label, rows in cases():
        prompts = [model.render(*messages(label, row)) for row in rows]
        responses = model.generate(prompts, LIMITS[label])
        results = [
            {
                "id": row.get("id", row.get("question_id", row.get("key"))),
                "response": response,
                **score(label, row, response, FORMATS[fmt]["parse"]),
            }
            for row, response in zip(rows, responses, strict=True)
        ]
        correct = sum(row["correct"] for row in results)
        summary = {"correct": correct, "count": len(rows), "accuracy": correct / len(rows)}
        if label == "ifeval":
            for arm in ("strict", "loose"):
                items = [value for row in results for value in row[f"inst_level_{arm}_acc"]]
                summary[f"instruction_{arm}"] = sum(items) / len(items)
                summary[f"prompt_{arm}"] = sum(row[f"prompt_level_{arm}_acc"] for row in results) / len(rows)
        print("GENERAL_SUMMARY", label, json.dumps(summary), flush=True)
        report["checks"][label] = {**summary, "rows": results}
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
