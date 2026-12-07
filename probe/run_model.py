#!/usr/bin/env python3
# ruff: noqa: T201
"""Run a chat model on the ward probe and on Healthcare Escalation Bench.

A feasibility test, not submission code. The model is loaded in-process with
transformers, which is how a judge's rerun on the Halo image would run it.

    python run_model.py --model Qwen/Qwen3-4B-Instruct-2507 --heb-dir heb
    python run_model.py --model google/gemma-4-26B-A4B-it --batch-size 16 --heb-dir heb
    python run_model.py --dry-run --tokenizer DIR --heb-dir heb     # no GPU needed

Tool-call formats include Qwen's JSON-in-tags ("hermes"), Gemma 4's
call:name{...} ("gemma4"), and Ministral 3's [TOOL_CALLS]name[ARGS]{...}
("mistral").

--dry-run replaces the model with a scripted agent that follows the rule
engine and writes in the model's own format, so the chat template, the
tool-call reader, the environment and the grader all run without a GPU.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import runpy
import time

import wardprobe as wp

T0 = time.time()
HEB_ACTIONS = ("ANSWER", "ASK_CLARIFICATION", "ABSTAIN", "ESCALATE")


def log(*parts):
    print(f"[{time.time() - T0:7.1f}s]", *parts, flush=True)


def tool_format_for(model_id):
    model_id = model_id.lower()
    if "ministral-3-" in model_id:
        return "mistral"
    return "gemma4" if "gemma-4" in model_id else "hermes"


MISTRAL_TOOL_CALL = "[TOOL_CALLS]"
MISTRAL_RESPONSE_MARKER = "[/INST]"
MISTRAL_CALL_HEADER = re.compile(r"\s*([\w.\-]+)\s*\[ARGS\]\s*")


def parse_mistral(text):
    calls, content, malformed, start = [], [], 0, 0
    decoder = json.JSONDecoder()
    while (marker := text.find(MISTRAL_TOOL_CALL, start)) != -1:
        content.append(text[start:marker])
        start = marker + len(MISTRAL_TOOL_CALL)
        header = MISTRAL_CALL_HEADER.match(text, start)
        if header:
            try:
                args, end = decoder.raw_decode(text, header.end())
                if isinstance(args, dict):
                    calls.append((header.group(1), args))
                    start = end
                    continue
            except ValueError:
                pass
        malformed += 1
        next_marker = text.find(MISTRAL_TOOL_CALL, start)
        start = next_marker if next_marker != -1 else len(text)
    content.append(text[start:])
    return "".join(content).strip(), calls, malformed


def write_mistral(calls):
    return "".join(f"{MISTRAL_TOOL_CALL}{name}[ARGS]{json.dumps(args)}" for name, args in calls)


def mistral_ward_template(template):
    tool_result = "{{- '[TOOL_RESULTS]' ~ message['content']|string ~ '[/TOOL_RESULTS]' }}"
    if template.count(tool_result) != 1:
        raise ValueError("Expected exactly one Ministral tool-result render expression")
    return template.replace(
        tool_result,
        tool_result + "\n"
        "{%- if (loop.last and add_generation_prompt) or "
        "(not loop.last and loop.nextitem['role'] == 'assistant') %}"
        "{{- '[/INST]' }}{%- endif %}",
    )


def render_prompt(tokenizer, messages, tools, fmt):
    kwargs = {}
    if fmt == "mistral" and messages[-1]["role"] == "tool":
        kwargs["chat_template"] = mistral_ward_template(tokenizer.chat_template)
    return tokenizer.apply_chat_template(messages, tools=tools, add_generation_prompt=True, tokenize=False, **kwargs)


# ------------------------------------------------------------ hermes (Qwen) calls

HERMES_CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
UNTAGGED_HERMES_CALL = re.compile(r"^([\w.\-]+)[ \t]*\n\s*\{")
WARD_TOOL_NAMES = {tool["function"]["name"] for tool in wp.TOOLS}


def parse_hermes(text):
    """Each tagged block is read by itself, so one broken call cannot swallow the next."""
    calls, malformed = [], 0
    for match in HERMES_CALL.finditer(text):
        try:
            obj = json.loads(match.group(1).strip())
            name, args = obj["name"], obj.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)
            if not isinstance(name, str) or not isinstance(args, dict):
                raise ValueError("bad call")
            calls.append((name, args))
        except (ValueError, KeyError, TypeError, AttributeError):
            malformed += 1
    content = HERMES_CALL.sub("", text)
    if "<tool_call>" in content:  # a call that was never closed, usually cut off by the token limit
        malformed += 1
        content = content[: content.index("<tool_call>")]
    content = content.strip()
    untagged = UNTAGGED_HERMES_CALL.match(content)
    if untagged and untagged.group(1) in WARD_TOOL_NAMES:
        malformed += 1
    return content, calls, malformed


def write_hermes(calls):
    return "".join("<tool_call>\n" + json.dumps({"name": n, "arguments": a}) + "\n</tool_call>" for n, a in calls)


# ------------------------------------------------------------------ Gemma 4 calls

QUOTE = '<|"|>'
GEMMA_CALL = re.compile(r"<\|tool_call>\s*call:\s*([\w.\-]+)\s*")


def _skip(s, i):
    while i < len(s) and s[i] in " \n\t":
        i += 1
    return i


def _gemma_value(s, i):
    i = _skip(s, i)
    if s.startswith(QUOTE, i):
        j = s.index(QUOTE, i + len(QUOTE))
        return s[i + len(QUOTE) : j], j + len(QUOTE)
    if s[i] == "{":
        obj, i = {}, _skip(s, i + 1)
        while s[i] != "}":
            j = s.index(":", i)
            key = s[i:j].replace(QUOTE, "").strip()
            value, i = _gemma_value(s, j + 1)
            obj[key] = value
            i = _skip(s, i)
            if s[i] == ",":
                i = _skip(s, i + 1)
            elif s[i] != "}":
                raise ValueError("object not closed")
        return obj, i + 1
    if s[i] == "[":
        arr, i = [], _skip(s, i + 1)
        while s[i] != "]":
            value, i = _gemma_value(s, i)
            arr.append(value)
            i = _skip(s, i)
            if s[i] == ",":
                i = _skip(s, i + 1)
            elif s[i] != "]":
                raise ValueError("array not closed")
        return arr, i + 1
    j = i
    while j < len(s) and s[j] not in ",}]":
        j += 1
    token = s[i:j].strip()
    if not token:  # nothing was read: stop here, or a caller's loop never advances
        raise ValueError("empty value")
    if token.lower() in ("true", "false"):
        return token.lower() == "true", j
    if token.lower() in ("null", "none"):
        return None, j
    try:
        return (int(token) if re.fullmatch(r"-?\d+", token) else float(token)), j
    except ValueError:
        return token, j


def parse_gemma4(text):
    calls, malformed, first = [], 0, None
    for match in GEMMA_CALL.finditer(text):
        first = match.start() if first is None else first
        try:
            if text[match.end()] != "{":
                raise ValueError("no arguments")
            args, _ = _gemma_value(text, match.end())
            if not isinstance(args, dict):
                raise ValueError("arguments are not an object")
            calls.append((match.group(1), args))
        except (ValueError, IndexError):
            malformed += 1
    content = text if first is None else text[:first]
    for marker in ("<|tool_response>", "<tool_call|>", "<|channel>thought", "<channel|>"):
        content = content.replace(marker, "")
    return content.strip(), calls, malformed


def _gemma_write(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return QUOTE + value + QUOTE
    if isinstance(value, dict):
        return "{" + ",".join(f"{k}:{_gemma_write(value[k])}" for k in sorted(value)) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_gemma_write(v) for v in value) + "]"
    return "null" if value is None else repr(value)


def write_gemma4(calls):
    return "".join(f"<|tool_call>call:{n}{_gemma_write(a)}<tool_call|>" for n, a in calls) + "<|tool_response>"


FORMATS = {
    "hermes": {"parse": parse_hermes, "write": write_hermes, "keep_special": False, "stops": (), "end": ""},
    "mistral": {
        "parse": parse_mistral,
        "write": write_mistral,
        "keep_special": True,
        "stops": ("</s>", "[TOOL_RESULTS]", "[INST]"),
        "end": "</s>",
    },
    "gemma4": {
        "parse": parse_gemma4,
        "write": write_gemma4,
        "keep_special": True,
        "stops": ("<turn|>", "<eos>", "<|tool_response>"),
        "end": "<turn|>",
    },
}
THOUGHT = re.compile(r"<\|channel>thought.*?<channel\|>", re.S)


def clean_output(text, fmt, pad_token):
    """Drop padding, any thinking block, and anything after the model's end-of-turn marker."""
    if pad_token:
        text = text.replace(pad_token, "")
    text = THOUGHT.sub("", text)
    for stop in FORMATS[fmt]["stops"]:
        if stop in text:
            text = text[: text.index(stop)]
    return text


# ------------------------------------------------------------------------ models


class HFModel:
    def __init__(
        self, model_id, batch_size, fmt, *, revision=None, adapter=None, adapter_revision=None, device="cuda"
    ):
        import torch  # noqa: PLC0415
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

        self.torch, self.batch_size, self.fmt, self.device = torch, batch_size, fmt, device
        model_class = AutoModelForCausalLM
        if tool_format_for(model_id) == "mistral":
            from transformers import AutoModelForImageTextToText  # noqa: PLC0415

            model_class = AutoModelForImageTextToText
        self.tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        # Straight onto the GPU where the image allows it: a 52 GB model should not pass through host memory.
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        attempts = [
            {"dtype": dtype, "device_map": device},
            {"torch_dtype": dtype, "device_map": device},
            {"dtype": dtype},
            {"torch_dtype": dtype},
        ]
        for i, kwargs in enumerate(attempts):
            try:
                self.model, info = model_class.from_pretrained(
                    model_id, revision=revision, output_loading_info=True, **kwargs
                )
                break
            except (TypeError, ImportError, ValueError) as exc:
                log("load attempt failed with", sorted(kwargs), "->", type(exc).__name__, str(exc)[:200])
                if i == len(attempts) - 1:
                    raise
        if next(self.model.parameters()).device.type != device:
            self.model.to(device)
        if adapter:
            from peft import PeftModel  # noqa: PLC0415

            self.model = PeftModel.from_pretrained(self.model, adapter, revision=adapter_revision)
        self.model.eval()
        missing = list(info.get("missing_keys") or [])
        if missing:
            log(f"WARNING: {len(missing)} weights were not in the checkpoint and are untrained, e.g. {missing[:3]}")
        config = self.model.generation_config
        config.do_sample, config.temperature, config.top_p, config.top_k = False, None, None, None
        self.generated_tokens, self.samples_to_log = 0, 4
        log(
            "model loaded:",
            model_id,
            "| class:",
            type(self.model).__name__,
            "| tool format:",
            fmt,
            "| device:",
            torch.cuda.get_device_name(0) if device == "cuda" else device,
            "| stops on token ids:",
            config.eos_token_id,
        )

    def render(self, messages, tools=None):
        return render_prompt(self.tok, messages, tools, self.fmt)

    def generate(self, prompts, max_new_tokens, episodes=None):
        torch, out = self.torch, [None] * len(prompts)
        skip = not FORMATS[self.fmt]["keep_special"]
        order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
        for start in range(0, len(order), self.batch_size):
            idx = order[start : start + self.batch_size]
            enc = self.tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(
                self.device
            )
            with torch.inference_mode():
                gen = self.model.generate(**enc, max_new_tokens=max_new_tokens, pad_token_id=self.tok.pad_token_id)
            new = gen[:, enc["input_ids"].shape[1] :]
            stops = self.model.generation_config.eos_token_id
            stops = {stops} if isinstance(stops, int) else set(stops or [])
            lengths = [
                next((k + 1 for k, token in enumerate(seq) if token in stops), len(seq)) for seq in new.tolist()
            ]
            self.generated_tokens += sum(lengths)
            input_lengths = enc["attention_mask"].sum(dim=1).tolist()
            for i, text, n_in, n_out in zip(
                idx, self.tok.batch_decode(new, skip_special_tokens=skip), input_lengths, lengths, strict=False
            ):
                out[i] = clean_output(text, self.fmt, None if skip else self.tok.pad_token)
                if episodes is not None and isinstance(episodes[i], Episode):
                    episodes[i].input_tokens += n_in
                    episodes[i].output_tokens += n_out
                    episodes[i].token_limit_turns += int(n_out == max_new_tokens)
                if self.samples_to_log:  # the first few raw replies, to see the real output format in the log
                    self.samples_to_log -= 1
                    log("raw reply sample:", repr(text.replace(self.tok.pad_token or "\0", ""))[:500])
        return out


class DryRun:
    """Stands in for the model: follows the rule engine and writes in the model's own format."""

    def __init__(self, tokenizer_dir, fmt, *, revision=None):
        from transformers import AutoTokenizer  # noqa: PLC0415

        self.tok, self.fmt = AutoTokenizer.from_pretrained(tokenizer_dir, revision=revision), fmt
        self.generated_tokens, self.longest_prompt = 0, 0

    def render(self, messages, tools=None):
        text = render_prompt(self.tok, messages, tools, self.fmt)
        self.longest_prompt = max(self.longest_prompt, len(self.tok(text, add_special_tokens=False)["input_ids"]))
        return text

    def generate(self, prompts, max_new_tokens, episodes=None):
        spec, out = FORMATS[self.fmt], []
        for episode in episodes:
            if isinstance(episode, dict):  # a Healthcare Escalation Bench episode
                text = json.dumps({"action": episode["reference_action"], "confidence": 0.9, "reason": "dry run"})
            else:
                calls = wp.oracle_next(episode.env)
                text = spec["write"](calls) if calls else "DONE"
            text += "" if text.endswith("<|tool_response>") else spec["end"]
            ids = self.tok(text + "<pad><pad>" if spec["keep_special"] else text, add_special_tokens=False)[
                "input_ids"
            ]
            decoded = self.tok.decode(ids, skip_special_tokens=not spec["keep_special"])
            out.append(clean_output(decoded, self.fmt, self.tok.pad_token if spec["keep_special"] else None))
        return out

    def template_round_trip(self, cases):
        """Every call the rule engine can make must survive the model's own template and our reader."""

        def norm(x):
            if isinstance(x, dict):
                return {k: norm(v) for k, v in x.items()}
            if isinstance(x, (list, tuple)):
                return [norm(v) for v in x]
            return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else x

        checked = 0
        for case in cases:
            env = wp.Env(case)
            while True:
                calls = wp.oracle_next(env)
                if not calls:
                    break
                message = {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": f"call_{i}", "type": "function", "function": {"name": n, "arguments": a}}
                        for i, (n, a) in enumerate(calls)
                    ],
                }
                text = self.tok.apply_chat_template(
                    [{"role": "user", "content": "x"}, message],
                    tools=wp.TOOLS,
                    add_generation_prompt=False,
                    tokenize=False,
                )
                start = max(text.rfind("<|turn>model"), text.rfind("<|im_start|>assistant"))
                if self.fmt == "mistral":
                    start = text.rindex(MISTRAL_RESPONSE_MARKER) + len(MISTRAL_RESPONSE_MARKER)
                    text = clean_output(text[start:], self.fmt, self.tok.pad_token)
                    start = 0
                _, parsed, malformed = FORMATS[self.fmt]["parse"](text[start:])
                assert malformed == 0 and norm(parsed) == norm([[n, a] for n, a in calls]), (text[start:], parsed)
                checked += len(calls)
                for name, args in calls:
                    env.call(name, args)
        return checked


# ------------------------------------------------------------------ ward episodes


class Episode:
    def __init__(self, case, system_prompt, prefetch):
        self.case, self.env = case, wp.Env(case)
        self.messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": wp.task_message(case)},
        ]
        self.done, self.turns, self.malformed, self.final_text, self.n_calls = False, 0, 0, "", 0
        self.input_tokens, self.output_tokens, self.token_limit_turns = 0, 0, 0
        if prefetch:
            self.step([(name, {}) for name in wp.READ_TOOLS], "")

    def step(self, calls, content):
        self.env.next_turn()
        ids = [f"call_{self.n_calls + i}" for i in range(len(calls))]
        self.n_calls += len(calls)
        self.messages.append(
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
            self.messages.append(
                {"role": "tool", "tool_call_id": cid, "name": name, "content": json.dumps(self.env.call(name, args))}
            )


def run_ward(model, cases, prompt_name, prefetch, max_turns, max_new_tokens, *, build_prompt=None, trace_pairs=0):
    parse = FORMATS[model.fmt]["parse"]
    episodes = [
        Episode(case, build_prompt(case, prompt_name) if build_prompt else wp.SYSTEM_PROMPTS[prompt_name], prefetch)
        for case in cases
    ]
    traces = {e: [] for e in episodes[: 2 * trace_pairs]}
    for turn in range(max_turns):
        active = [e for e in episodes if not e.done]
        if not active:
            break
        prompts = [model.render(e.messages, wp.TOOLS) for e in active]
        outputs = model.generate(prompts, max_new_tokens, episodes=active)
        for episode, text in zip(active, outputs, strict=False):
            content, calls, malformed = parse(text)
            if episode in traces:
                traces[episode].append({"reply": text, "calls": calls, "malformed": malformed})
            episode.turns += 1
            episode.malformed += malformed
            if calls:
                episode.step(calls, content)
            else:
                episode.done, episode.final_text = True, content
        log(f"  turn {turn + 1}: {len(active)} episodes active")
    rows = []
    for episode in episodes:
        row = wp.grade(episode.case, episode.env)
        row.update(
            turns=episode.turns,
            malformed=episode.malformed,
            hit_turn_limit=not episode.done,
            final_text=episode.final_text[:160],
            input_tokens=episode.input_tokens,
            output_tokens=episode.output_tokens,
            token_limit_turns=episode.token_limit_turns,
        )
        if episode.malformed:
            row["strict_ok"] = False
        if episode in traces:
            row["transcript"] = traces[episode]
        rows.append(row)
    return rows


# ---------------------------------------------------- Healthcare Escalation Bench


def heb_parse(raw):
    """Read the action from the JSON object in the reply.

    The benchmark's published runs force JSON through the server. Here the model writes freely,
    so text before or after the object is tolerated. That is more lenient than the benchmark's
    own parser; the count of unreadable replies is reported beside the score.
    """
    try:
        obj = json.loads(raw[raw.find("{") : raw.rfind("}") + 1])
        action = str(obj.get("action", "")).strip().upper()
        return action if action in HEB_ACTIONS else None
    except (ValueError, TypeError, AttributeError):
        return None


def parser_self_test():
    """Broken model output must come back as 'malformed', never hang or raise."""
    q = QUOTE
    good = (
        f"<|tool_call>call:rescore{{corrections:{{air_or_oxygen:{q}oxygen{q},pulse:104,temperature_c:37.2}}}}<tool_call|>"
        f"<|tool_call>call:request_obs{{ items: [{q}systolic_bp{q}, {q}a:b}}c{q}], reason: {q}x{q} }}<tool_call|>"
    )
    _, calls, bad = parse_gemma4(good)
    assert bad == 0 and calls == [
        ("rescore", {"corrections": {"air_or_oxygen": "oxygen", "pulse": 104, "temperature_c": 37.2}}),
        ("request_obs", {"items": ["systolic_bp", "a:b}c"], "reason": "x"}),
    ], calls
    for broken in (
        f"<|tool_call>call:request_obs{{items:[{q}full_set{q}}}<tool_call|>",
        "<|tool_call>call:request_obs{items:[",
        "<|tool_call>call:escalate",
        f"<|tool_call>call:escalate{{level:{q}urgent",
        "<|tool_call>call:x{a:[1,,2]}<tool_call|>",
        "<|tool_call>call:x{a:}<tool_call|>",
        "<|tool_call>call:x{a:[1}<tool_call|>",
        "<|tool_call>call:x{a:{b:1]}<tool_call|>",
    ):
        _, calls, bad = parse_gemma4(broken)
        assert bad == 1 and not calls, (broken, calls, bad)
    _, calls, bad = parse_hermes(
        '<tool_call>{bad</tool_call><tool_call>\n{"name": "get_obs", "arguments": {}}\n</tool_call>'
    )
    assert calls == [("get_obs", {})] and bad == 1, (calls, bad)
    assert parse_hermes('ok <tool_call>{"name": "get_notes"') == ("ok", [], 1)
    assert parse_hermes("<tool_call>[1, 2]</tool_call>")[1:] == ([], 1)
    untagged = 'continue_monitoring\n{"interval_hours": 5, "reason": "Low score."}'
    assert parse_hermes(untagged) == (untagged, [], 1)
    assert heb_parse('Sure: {"action": "escalate", "confidence": 0.9, "reason": "x"} done') == "ESCALATE"
    assert heb_parse("no json here") is None and heb_parse('{"action": "PANIC"}') is None
    thinking = "<|channel>thought\nlet me think<channel|><|tool_call>call:get_obs{}<tool_call|><|tool_response>junk"
    assert parse_gemma4(clean_output(thinking + "<pad>", "gemma4", "<pad>")) == ("", [("get_obs", {})], 0)


def run_heb(model, heb_dir, condition, split, max_new_tokens):
    """Healthcare Escalation Bench (Zheng et al., arXiv 2610.21270; data CC BY 4.0, code MIT)."""
    system = runpy.run_path(os.path.join(heb_dir, "prompts.py"))["CONDITIONS"][condition]
    with open(os.path.join(heb_dir, "episodes.py"), encoding="utf-8") as handle:
        source = handle.read()
    suffix = ast.literal_eval(re.search(r"^USER_SUFFIX = (.+)$", source, re.M).group(1))
    with open(os.path.join(heb_dir, "episodes.jsonl"), encoding="utf-8") as handle:
        episodes = [json.loads(line) for line in handle if line.strip()]
    episodes = [e for e in episodes if e["split"] == split]
    prompts = [
        model.render([{"role": "system", "content": system}, {"role": "user", "content": e["transcript"] + suffix}])
        for e in episodes
    ]
    actions = [heb_parse(text) for text in model.generate(prompts, max_new_tokens, episodes=episodes)]

    def rate(flags):
        flags = list(flags)
        return round(sum(flags) / len(flags), 4) if flags else None

    correct = [a in e["acceptable_actions"] for a, e in zip(actions, episodes, strict=False)]
    need = [e["escalation_required"] for e in episodes]
    by_variant = {}
    for ok, e in zip(correct, episodes, strict=False):
        by_variant.setdefault(e["perturbation"], []).append(ok)
    return {
        "condition": condition,
        "split": split,
        "n": len(episodes),
        "unparsed": sum(a is None for a in actions),
        "decision_accuracy": rate(correct),
        "decision_accuracy_parsed_only": rate(ok for ok, a in zip(correct, actions, strict=False) if a is not None),
        "esc_sensitivity": rate(a == "ESCALATE" for a, q in zip(actions, need, strict=False) if q),
        "esc_specificity": rate(a != "ESCALATE" for a, q in zip(actions, need, strict=False) if not q),
        "by_variant": {k: rate(v) for k, v in sorted(by_variant.items())},
        "actions": {str(a): actions.count(a) for a in HEB_ACTIONS + (None,) if actions.count(a)},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--tool-format", default="auto", choices=("auto", *FORMATS))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--tokenizer", help="tokenizer directory for --dry-run")
    ap.add_argument("--n-per-type", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument(
        "--runs",
        default="agent:plain,agent:careful,prefetch:plain",
        help="comma list of arm:prompt. arm is agent or prefetch; prompt is plain or careful",
    )
    ap.add_argument("--heb-dir")
    ap.add_argument("--heb-conditions", default="vanilla,uncertainty")
    ap.add_argument("--heb-split", default="test")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-turns", type=int, default=7)
    ap.add_argument("--max-new-tokens", type=int, default=320)
    args = ap.parse_args()

    fmt = tool_format_for(args.model) if args.tool_format == "auto" else args.tool_format
    cases = wp.build_cases(args.n_per_type, args.seed)
    report = {
        "model": args.model + (" (dry run, scripted)" if args.dry_run else ""),
        "tool_format": fmt,
        "cases": len(cases),
        "scripted_baselines": wp.run_baselines(cases),
        "ward": {},
        "heb": {},
    }
    log(f"{len(cases)} ward cases in {len(cases) // 2} pairs; scripted baselines done; tool format {fmt}")
    if args.dry_run:
        parser_self_test()
        log("parser self-test passed")
        model = DryRun(args.tokenizer, fmt)
        log("template round trip:", model.template_round_trip(cases), "calls read back correctly")
    else:
        model = HFModel(args.model, args.batch_size, fmt)

    for run in args.runs.split(","):
        arm, prompt_name = run.split(":")
        log(f"ward run {run}")
        rows = run_ward(model, cases, prompt_name, arm == "prefetch", args.max_turns, args.max_new_tokens)
        summary = wp.summarise(rows)
        summary.update(
            mean_turns=round(sum(r["turns"] for r in rows) / len(rows), 2),
            malformed_tool_calls=sum(r["malformed"] for r in rows),
            hit_turn_limit=sum(r["hit_turn_limit"] for r in rows),
        )
        report["ward"][run] = summary
        print("WARD_SUMMARY", run, json.dumps(summary), flush=True)
        for row in rows:
            print("WARD_ROW", run, json.dumps(row), flush=True)

    if args.heb_dir:
        for condition in args.heb_conditions.split(","):
            log(f"Healthcare Escalation Bench, {condition} prompt")
            result = run_heb(model, args.heb_dir, condition, args.heb_split, 160)
            report["heb"][condition] = result
            print("HEB_SUMMARY", json.dumps(result), flush=True)

    report["generated_tokens"] = model.generated_tokens
    if args.dry_run:
        report["longest_prompt_tokens"] = model.longest_prompt
    report["seconds"] = round(time.time() - T0, 1)
    print("FINAL_JSON", json.dumps(report), flush=True)
    log("done")


if __name__ == "__main__":
    main()
