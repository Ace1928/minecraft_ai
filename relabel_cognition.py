#!/usr/bin/env python3
"""Relabel cognition corpus prompts with rule-based correct decisions.

For each logged native-world completion, parse the compacted planner
prompt's Context JSON, take the operator directive (if any) and the
authority_bounds.allowed_skills, and emit an SFT pair whose target is a
well-formed decision binding the CORRECT skill for the intent:

  walk/go north/path/explore/move -> explore_forward
  look/survey/scout/report        -> survey_surroundings
  approach/come to/target         -> approach_visible_target
  inventory/close                 -> close_open_inventory
  question kind                   -> reply-only shape (s=null kept)

Targets are teacher labels from intent semantics + allowed-skills
contract, NOT from verified execution outcomes. Outcome metadata
(current skill_stats snapshot) is attached per pair for later
outcome-weighted training. This is bootstrapping supervision; the
finetune itself runs through the ERAIS native decoder pipeline.
"""
import json
import sqlite3
import sys
from pathlib import Path

CORPUS = Path.home() / ".local/share/minecraft-ai/cognition-corpus.jsonl"
OUT = Path.home() / ".local/share/minecraft-ai/cognition-pairs.jsonl"
DB = Path.home() / ".local/share/minecraft-ai/state.sqlite3"


def parse_context(prompt: str) -> dict:
    marker = "Context:"
    idx = prompt.find(marker)
    if idx < 0:
        return {}
    try:
        return json.loads(prompt[idx + len(marker):])
    except Exception:
        return {}


def skill_stats_snapshot():
    try:
        con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
        rows = con.execute(
            "SELECT skill_id, successes, failures FROM skill_stats").fetchall()
        con.close()
        return {r[0]: {"successes": r[1], "failures": r[2]} for r in rows}
    except Exception:
        return {}


def decide(directive, allowed, facts):
    text = (directive.get("text") or "").lower()
    kind = directive.get("kind") or "instruction"
    goal = f"operator:{directive.get('message_id','')}"
    allowed_ids = {a.get("s") for a in allowed}
    if kind == "question":
        return ({"r": "", "g": goal, "s": None, "p": {}, "o": "",
                 "c": None, "x": False, "q": [], "w": None, "d": None, "n": []},
                "reply_only_shape")
    rules = [
        (("walk", "go north", "go south", "go east", "go west", "head ",
          "path", "explore", "move", "follow", "travel", "cross"),
         "explore_forward", "walk_intent",
         {"allow_attack": False, "allow_jump": True, "allow_use": False}),
        (("look", "survey", "scout", "see", "observe", "report"),
         "survey_surroundings", "survey_intent", {}),
        (("approach", "come to", "go to the", "target"),
         "approach_visible_target", "approach_intent", {"target": "visible"}),
        (("inventory", "close the menu", "close inventory"),
         "close_open_inventory", "inventory_intent", {}),
    ]
    for needles, skill, rule, params in rules:
        if skill in allowed_ids and any(n in text for n in needles):
            return ({"r": "", "g": goal, "s": skill, "p": params, "o": None,
                     "c": None, "x": True, "q": [], "w": None, "d": None,
                     "n": []}, rule)
    return None, "no_rule_match"


def main():
    stats = skill_stats_snapshot()
    pairs = []
    skipped = 0
    for line in CORPUS.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        ctx = parse_context(rec.get("prompt", ""))
        directive = ctx.get("active_operator_directive") or {}
        allowed = (ctx.get("authority_bounds") or {}).get("allowed_skills") or []
        if not directive.get("message_id"):
            skipped += 1
            continue
        target, rule = decide(directive, allowed, ctx.get("fresh_facts") or {})
        if target is None:
            skipped += 1
            continue
        pair = {
            "ts_ns": rec.get("ts_ns"),
            "runtime_id": rec.get("runtime_id"),
            "rule": rule,
            "prompt": rec["prompt"],
            "original_response": rec.get("response_text"),
            "target_response": json.dumps(target, separators=(",", ":")),
            "target_skill": target.get("s"),
            "skill_stats_snapshot": stats.get(target.get("s") or "", {}),
        }
        pairs.append(pair)
    with OUT.open("w") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")
    from collections import Counter
    print(f"pairs={len(pairs)} skipped={skipped}")
    print(Counter(p["target_skill"] for p in pairs))
    print(Counter(p["rule"] for p in pairs))
    print("out:", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
