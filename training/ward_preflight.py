# ruff: noqa: T201
"""Check Qwen render lengths and, inside Halo, audit actual completion-only labels."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from transformers import AutoTokenizer

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
ASSISTANT = "<|im_start|>assistant\n"


def render(tok, row):
    return tok.apply_chat_template(
        row["messages"], tools=json.loads(row["tools"]), tokenize=False, add_generation_prompt=False
    )


def lengths(tok, path, max_length):
    counts = []
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            text = render(tok, row)
            assistant_text = text[text.index(ASSISTANT) :]
            if assistant_text.count("<tool_call>") != sum(len(m.get("tool_calls", ())) for m in row["messages"]):
                raise ValueError(f"Tool calls lost on render in {row['id']}")
            counts.append(len(tok(text, add_special_tokens=False)["input_ids"]))
    counts.sort()
    if counts[-1] > max_length:
        raise ValueError(f"{path.name}: max rendered length {counts[-1]} exceeds {max_length}")
    return {
        "rows": len(counts),
        "min": counts[0],
        "median": counts[len(counts) // 2],
        "p95": counts[int(len(counts) * 0.95)],
        "max": counts[-1],
        "max_length": max_length,
    }


def mask_audit(tok, row):
    from halo.data.chat_render import render_conversation  # noqa: PLC0415
    from halo.data.collators.packing import DataCollatorForCompletionOnlyLMWithPacking  # noqa: PLC0415

    text = render_conversation(tok, row["messages"], row, conversation_field="messages", tools_field="tools")
    tokens = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = tokens["input_ids"]
    collate = DataCollatorForCompletionOnlyLMWithPacking(ASSISTANT, tok)
    batch = collate([{"input_ids": ids, "seq_lengths": [len(ids)]}])
    labels = batch["labels"].reshape(-1).tolist()
    if len(labels) != len(ids):
        raise ValueError("Packed collation changed the token count for the audited row")

    def check(tag, expect_mask):
        sizes = []
        for m in re.finditer(rf"<{tag}>.+?</{tag}>", text, re.DOTALL):
            if m.start() < text.index(ASSISTANT):
                continue
            indices = [
                i for i, (start, end) in enumerate(tokens["offset_mapping"]) if m.start() <= start < end <= m.end()
            ]
            if not indices or not all((labels[i] == -100) == expect_mask for i in indices):
                raise ValueError(f"Incorrect loss mask on rendered {tag} in {row['id']}")
            sizes.append(len(indices))
        if not sizes:
            raise ValueError(f"No {tag} spans found in {row['id']}")
        return sum(sizes)

    result = {
        "row": row["id"],
        "tool_call_tokens_trained": check("tool_call", False),
        "tool_response_tokens_masked": check("tool_response", True),
    }
    reasons = {
        message["content"]
        for message in row["messages"]
        if message["role"] == "assistant"
        and (
            message["content"].startswith("Observation set: ")
            or message["content"].startswith("Timeline:\n")
            or message["content"].startswith("After rescore: ")
        )
    }
    if reasons:
        indices = []
        for reason in reasons:
            for match in re.finditer(re.escape(reason), text):
                indices.extend(
                    i
                    for i, (start, end) in enumerate(tokens["offset_mapping"])
                    if match.start() <= start < end <= match.end()
                )
            if reason not in text:
                raise ValueError(f"Reasoning checkpoint lost on render in {row['id']}")
        if not indices or any(labels[i] == -100 for i in indices):
            raise ValueError(f"Incorrect loss mask on reasoning checkpoint in {row['id']}")
        result["reasoning_tokens_trained"] = len(indices)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--tokenizer")
    ap.add_argument("--max-length", type=int, default=4096)
    ap.add_argument("--halo-mask", action="store_true")
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.tokenizer or MODEL, revision=None if args.tokenizer else REVISION)
    for path in sorted(args.data.glob("*.jsonl")):
        print(path.name, json.dumps(lengths(tok, path, args.max_length)), flush=True)
    if args.halo_mask:
        with (args.data / "full.jsonl").open() as stream:
            row = json.loads(next(stream))
        print("mask audit:", json.dumps(mask_audit(tok, row)), flush=True)


if __name__ == "__main__":
    main()
