# ruff: noqa: T201
"""Check Qwen render lengths and, inside Halo, audit actual completion-only labels."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import yaml
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "probe"))
from run_model import MISTRAL_RESPONSE_MARKER, MISTRAL_TOOL_CALL, mistral_ward_template, tool_format_for

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
ASSISTANT = "<|im_start|>assistant\n"


def uses_mistral(config):
    return tool_format_for(config["model_name_or_path"]) == "mistral"


def load_tokenizer(config):
    tokenizer = AutoTokenizer.from_pretrained(config["model_name_or_path"], revision=config.get("model_revision"))
    if uses_mistral(config):
        tokenizer.chat_template = config.get("chat_template") or mistral_ward_template(tokenizer.chat_template)
    return tokenizer


def render(tok, row):
    return tok.apply_chat_template(
        row["messages"], tools=json.loads(row["tools"]), tokenize=False, add_generation_prompt=False
    )


def lengths(tok, path, max_length, assistant=ASSISTANT, call_tag="<tool_call>"):
    counts = []
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            text = render(tok, row)
            assistant_text = text[text.index(assistant) :]
            if assistant_text.count(call_tag) != sum(len(m.get("tool_calls", ())) for m in row["messages"]):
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
        if message["role"] == "assistant" and message["content"].startswith("Observation set: ")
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


def mistral_mask_audit(config, row):
    from transformers import AutoConfig, AutoProcessor, GenerationConfig  # noqa: PLC0415

    from halo.data.collators.vlm import VLMDataCollator  # noqa: PLC0415

    model = config["model_name_or_path"]
    revision = config["model_revision"]
    processor = AutoProcessor.from_pretrained(model, revision=revision)
    tok = load_tokenizer(config)
    processor.chat_template = tok.chat_template
    collate = VLMDataCollator(
        processor,
        processor.tokenizer,
        config["max_length"],
        train_on_completions_only=config["train_on_completions_only"],
        response_prompt_template=config["assistant_message_template"],
        model_config=AutoConfig.from_pretrained(model, revision=revision),
        generation_config=GenerationConfig.from_pretrained(model, revision=revision),
    )
    example = {"history": row["messages"], "tools_json": row["tools"]}
    text = collate._render(row["messages"], example)
    tokens = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    batch = collate([example])
    if batch["input_ids"][0].tolist() != tokens["input_ids"]:
        raise ValueError("Ministral VLM collation changed the audited token sequence")
    labels = batch["labels"][0].tolist()
    continuation = re.compile(r"\[/TOOL_RESULTS\]\[/INST\](.*?)(?=</s>)", re.DOTALL)

    def count_tokens(spans, need_mask):
        count = 0
        for start, end in spans:
            positions = [i for i, (left, right) in enumerate(tokens["offset_mapping"]) if start <= left < right <= end]
            if not positions or any((labels[i] == -100) != need_mask for i in positions):
                raise ValueError(f"Incorrect loss mask in {row['id']} at characters {start}:{end}")
            count += len(positions)
        return count

    calls = re.compile(r"\[TOOL_CALLS\].*?(?=\[TOOL_CALLS\]|</s>)", re.DOTALL)
    results = re.compile(r"\[TOOL_RESULTS\].*?\[/TOOL_RESULTS\]", re.DOTALL)
    call_spans = [match.span() for match in calls.finditer(text)]
    result_spans = [match.span() for match in results.finditer(text)]
    post_tool_calls = [match.span(1) for match in continuation.finditer(text) if MISTRAL_TOOL_CALL in match.group(1)]
    expected_calls = sum(len(message.get("tool_calls", ())) for message in row["messages"])
    expected_results = sum(message["role"] == "tool" for message in row["messages"])
    if len(call_spans) != expected_calls or len(result_spans) != expected_results or not post_tool_calls:
        raise ValueError(f"Expected a full multi-call trajectory with post-tool calls in {row['id']}")
    return {
        "row": row["id"],
        "tool_calls": len(call_spans),
        "tool_call_tokens_trained": count_tokens(call_spans, False),
        "post_tool_call_turns": len(post_tool_calls),
        "post_tool_assistant_tokens_trained": count_tokens(post_tool_calls, False),
        "tool_responses": len(result_spans),
        "tool_response_tokens_masked": count_tokens(result_spans, True),
    }


def audit_configured_mask(config, row):
    if uses_mistral(config):
        return mistral_mask_audit(config, row)
    return mask_audit(load_tokenizer(config), row)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--tokenizer")
    ap.add_argument("--config", type=Path)
    ap.add_argument("--max-length", type=int, default=4096)
    ap.add_argument("--halo-mask", action="store_true")
    args = ap.parse_args()
    if args.config and args.tokenizer:
        ap.error("--config and --tokenizer are mutually exclusive")
    config = (
        yaml.safe_load(args.config.read_text())
        if args.config
        else {"model_name_or_path": args.tokenizer or MODEL, "model_revision": None if args.tokenizer else REVISION}
    )
    tok = load_tokenizer(config)
    max_length = min(args.max_length, config.get("max_length", args.max_length))
    marker, call_tag = (
        (MISTRAL_RESPONSE_MARKER, MISTRAL_TOOL_CALL) if uses_mistral(config) else (ASSISTANT, "<tool_call>")
    )
    for path in sorted(args.data.glob("*.jsonl")):
        print(path.name, json.dumps(lengths(tok, path, max_length, marker, call_tag)), flush=True)
    if args.halo_mask:
        with (args.data / "full.jsonl").open() as stream:
            row = json.loads(next(stream))
        print("mask audit:", json.dumps(audit_configured_mask(config, row)), flush=True)


if __name__ == "__main__":
    main()
