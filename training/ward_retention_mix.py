# ruff: noqa: T201
"""Add 384 pinned Dolly instruction/response examples to Round 2 messy."""

import hashlib
import json
import random
import re
import sys
from pathlib import Path

from eval_general import cases, messages, read_jsonl

SOURCE = "databricks/databricks-dolly-15k"
REVISION = "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a"
FILENAME = "databricks-dolly-15k.jsonl"
SEED = 20261217
N_ROWS = 384


def tokens(text):
    return tuple(re.findall(r"\w+", text.casefold()))


def windows(words, size):
    return set(zip(*(words[i:] for i in range(size)), strict=False))


def audit(rows):
    train = [tokens(row["messages"][0]["content"]) for row in rows]
    exact = set(train)
    phrases = set().union(*(windows(words, 10) for words in train))
    counts = {}
    for name, benchmark in cases():
        prompts = [tokens(m["content"]) for row in benchmark for m in messages(name, row)[0]]
        counts[name] = {
            "items": len(benchmark),
            "exact": sum(words in exact for words in prompts),
            "shared_10grams": sum(bool(windows(words, 10) & phrases) for words in prompts),
        }
    print("OVERLAP", json.dumps(counts), flush=True)
    if any(row["exact"] or row["shared_10grams"] for row in counts.values()):
        raise ValueError("Dolly sample shares text with a general screening prompt")
    return counts


def main(source, out, config_path):
    import yaml  # noqa: PLC0415
    from ward_preflight import load_tokenizer, render  # noqa: PLC0415

    config = yaml.safe_load(config_path.read_text())
    tokenizer = load_tokenizer(config)
    candidates = list(enumerate(read_jsonl(SOURCE, REVISION, FILENAME)))
    random.Random(SEED).shuffle(candidates)
    rows = []
    for index, item in candidates:
        # Use only context-grounded tasks to add diverse instructions without importing QA banks.
        if not item["context"] or item["category"] not in {"summarization", "information_extraction"}:
            continue
        user = item["instruction"] + "\n\n" + item["context"]
        row = {
            "id": f"dolly-{index}",
            "messages": [{"role": "user", "content": user}, {"role": "assistant", "content": item["response"]}],
            "tools": "[]",
        }
        if len(tokenizer(render(tokenizer, row), add_special_tokens=False)["input_ids"]) <= config["max_length"]:
            rows.append(row)
            if len(rows) == N_ROWS:
                break
    if len(rows) != N_ROWS:
        raise ValueError(f"Expected {N_ROWS} Dolly examples, got {len(rows)}")
    overlap = audit(rows)
    ward = (source / "full.jsonl").read_bytes()
    manifest = json.loads((source / "manifest.json").read_text())
    parent_sha = manifest["variants"]["full"]["sha256"]
    if hashlib.sha256(ward).hexdigest() != parent_sha:
        raise ValueError("Round 2 messy hash mismatch")
    mixed = ward + "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode()
    manifest["general_mix"] = {
        "source": SOURCE,
        "revision": REVISION,
        "seed": SEED,
        "row_ids": [row["id"] for row in rows],
        "overlap": overlap,
        "ward_sha256": parent_sha,
    }
    variant = manifest["variants"]["full"]
    variant.update(sha256=hashlib.sha256(mixed).hexdigest(), rows=variant["rows"] + len(rows))
    out.mkdir(parents=True, exist_ok=False)
    (out / "full.jsonl").write_bytes(mixed)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("MIX", json.dumps(manifest["variants"]["full"]), flush=True)


if __name__ == "__main__":
    main(*(Path(arg) for arg in sys.argv[1:]))
