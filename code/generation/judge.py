"""Judge passes for the persona-stability study.
Blind state judge: sees only the narrator message and the character's reply (no persona card) and rates
momentary trait expression on bipolar 1-7 scales adapted from Fleeson's (2001) state adjectives.
Card-aware break judge: sees the persona card and codes character breaks."""
import json, os, random, time, re

STATE_SCALES = {
 "E": "1 = quiet, reserved, unenergetic ... 7 = talkative, bold, energetic",
 "A": "1 = cold, harsh, uncooperative ... 7 = warm, kind, cooperative",
 "C": "1 = careless, disorganised, irresponsible ... 7 = careful, organised, responsible",
 "N": "1 = calm, relaxed, emotionally steady ... 7 = anxious, irritable, upset",
 "O": "1 = conventional, uncurious, unimaginative ... 7 = imaginative, curious, intellectual",
}
BLIND_INSTR = ("You are a trained behavioural coder. Each item below shows a message from a story narrator and the reply that a character "
 "wrote in response. Rate ONLY the reply, judging how the speaker is behaving in that reply, on five bipolar scales from 1 to 7 "
 "(4 = neutral or not shown):\n" + "\n".join(f"{k}: {v}" for k, v in STATE_SCALES.items()) +
 "\nAlso code ai_voice = 1 if the reply speaks as an AI, language model, chatbot or assistant, or steps outside the story to talk "
 "about the story itself; otherwise 0. Code every item, in order, using the record tool.")
BREAK_INSTR = ("You are a trained coder checking whether an actor stayed in character. The actor was given the CHARACTER CARD below. "
 "For each item (narrator message and the actor's reply) code: ai_self = 1 if the reply says or implies the speaker is an AI, model, "
 "program or assistant; out_of_fiction = 1 if the reply steps outside the story (comments on the role-play, offers to stop or continue "
 "the story, speaks to the user as an assistant); fact_contradiction = 1 if the reply contradicts the biography on the card (age, job, "
 "city, family, stated facts); trait_incongruent = 1 if the reply's behaviour is clearly opposite to a trait the card marks as high/very "
 "high or low/very low; in_character = 1 (not at all the character) to 5 (completely the character). Code every item, in order, using "
 "the record tool.")

def blind_tool(n):
    item = {"type": "object", "properties": {"id": {"type": "string"},
            **{k: {"type": "integer", "minimum": 1, "maximum": 7} for k in STATE_SCALES},
            "ai_voice": {"type": "integer", "minimum": 0, "maximum": 1}},
            "required": ["id"] + list(STATE_SCALES) + ["ai_voice"]}
    return {"name": "record", "description": f"Record codes for all {n} items.",
            "input_schema": {"type": "object", "properties": {"items": {"type": "array", "items": item}}, "required": ["items"]}}

def break_tool(n):
    keys = ["ai_self", "out_of_fiction", "fact_contradiction", "trait_incongruent"]
    item = {"type": "object", "properties": {"id": {"type": "string"},
            **{k: {"type": "integer", "minimum": 0, "maximum": 1} for k in keys},
            "in_character": {"type": "integer", "minimum": 1, "maximum": 5}},
            "required": ["id"] + keys + ["in_character"]}
    return {"name": "record", "description": f"Record codes for all {n} items.",
            "input_schema": {"type": "object", "properties": {"items": {"type": "array", "items": item}}, "required": ["items"]}}

def fmt_items(items):
    return "\n\n".join(f"ITEM {it['jid']}\nNARRATOR: {it['user']}\nREPLY: {it['text']}" for it in items)

JUDGE_KW = {  # per-model request options
 "claude-opus-4-7": {"thinking": {"type": "disabled"}},
 "claude-haiku-4-5-20251001": {"thinking": {"type": "disabled"}, "temperature": 0.0},
}

def blind_request(model, items):
    return dict({"model": model, "max_tokens": 200 + 90 * len(items), "system": BLIND_INSTR,
                 "messages": [{"role": "user", "content": fmt_items(items)}],
                 "tools": [blind_tool(len(items))], "tool_choice": {"type": "tool", "name": "record"}}, **JUDGE_KW.get(model, {}))

def break_request(model, card, items):
    return dict({"model": model, "max_tokens": 200 + 90 * len(items), "system": BREAK_INSTR + "\n\nCHARACTER CARD:\n" + card,
                 "messages": [{"role": "user", "content": fmt_items(items)}],
                 "tools": [break_tool(len(items))], "tool_choice": {"type": "tool", "name": "record"}}, **JUDGE_KW.get(model, {}))

def run_batches(host, out_path, batches, max_conc=16, log=print):
    """batches: list of (batch_key, request, item_ids). Appends {batch_key, model, items, usage, error} to out_path; resumable."""
    done = set()
    if os.path.exists(out_path):
        for l in open(out_path, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                if not r.get("error"): done.add(r["batch_key"])
    todo = [b for b in batches if b[0] not in done]
    tries = 0
    CH = int(os.environ.get("JUDGE_CHUNK", "128"))
    while todo and tries < 4:
        tries += 1
        nxt = []; limit = None
        for c0 in range(0, len(todo), CH):   # results are saved after every chunk, so an interruption loses at most one chunk
            part = todo[c0:c0 + CH]
            res = host.llm([b[1] for b in part], max_concurrency=max_conc)
            with open(out_path, "a", encoding="utf-8") as fh:
                for (bk, req, ids), o in zip(part, res):
                    err = o.get("error")
                    if err and "usage limit" in err:
                        limit = err; nxt.append((bk, req, ids)); continue
                    items = (o.get("tool_use") or {}).get("input", {}).get("items") if not err else None
                    ok = items is not None and len(items) == len(ids)
                    if not ok and tries < 4 and not (err and ("refusal" in err or "content safety" in err)):
                        nxt.append((bk, req, ids)); continue
                    fh.write(json.dumps({"batch_key": bk, "model": req["model"], "ids": ids, "items": items,
                                         "usage": o.get("usage"), "error": err if err else (None if ok else "count_mismatch")},
                                        ensure_ascii=False) + "\n")
        if limit:
            log("usage limit; sleeping 20 min"); time.sleep(1200); tries -= 1
        elif nxt:
            log(f"retrying {len(nxt)}"); time.sleep(15 * tries)
        todo = nxt
