"""Paired all-candidate and top-ten prompts for Table 2."""
import re

PICK_PROMPT = 'You are a web agent. Task: "{task}"\n{hist}You must perform a {op} on exactly one of these candidate elements:\n{lst}\nWhich index is the correct target for the NEXT action? Reply ONLY JSON: {{"idx": <index>}}.'


def build_histories(test):
    """Reconstruct per-step action history (MindAct-style) from prior steps in the same
    trajectory (annotation_id), which are stored consecutively and in order. Returns a list
    aligned with `test`: each entry is a 'Already completed:' block string (or '')."""
    hist_by_step = [""] * len(test)
    prev_aid, acc = (None, [])
    for i, s in enumerate(test):
        aid = s.get("annotation_id", "")
        if aid != prev_aid:
            acc = []
            prev_aid = aid
        if acc:
            hist_by_step[i] = (
                "Already completed these actions (in order):\n"
                + "\n".join((f"  {j + 1}. {a}" for j, a in enumerate(acc)))
                + "\n"
            )
        cand = s["cand"]
        tgt = int(s["target_local"])
        texts = s.get("texts_rich") or s.get("texts")
        gtxt = str(texts[cand[tgt]])[:100] if texts is not None else "?"
        op = s.get("op", "")
        val = str(s.get("op_value", "") or "")
        act = f"{op} on {gtxt}" + (f' (value="{val[:40]}")' if val else "")
        acc.append(act)
    return hist_by_step


def _fmt(texts_list):
    return "\n".join((f"{j}: {t[:240]}" for j, t in enumerate(texts_list)))


def _parse_idx(txt, n):
    m = re.search('"idx"\\s*:\\s*(\\d+)', txt)
    v = int(m.group(1)) if m else 0
    return v if 0 <= v < n else 0


def comparisons(steps, rankings):
    """Return the two selection problems for each step with exactly the same history."""
    histories = build_histories(steps)
    for i, (step, order) in enumerate(zip(steps, rankings, strict=True)):
        texts = step.get("texts_rich") or step.get("texts")
        if not texts:
            raise ValueError(
                "The filtering experiment needs descriptions for the candidate elements."
            )
        all_indices = list(range(len(step["cand"])))
        if sorted(order) != all_indices:
            raise ValueError("Rankings must index every candidate exactly once.")
        for arm, indices in (("all", all_indices), ("top10", order[:10])):
            selected = [str(texts[step["cand"][j]]) for j in indices]
            prompt = PICK_PROMPT.format(
                task=step["task"], hist=histories[i], op=step["op"], lst=_fmt(selected)
            )
            yield dict(
                id=f"{i}-{arm}",
                step=i,
                arm=arm,
                indices=indices,
                target=int(step["target_local"]),
                prompt=prompt,
            )


def summarize_answers(pairs, replies):
    """An omitted target and a wrong final choice are distinct failure modes."""
    stats = {
        arm: dict(n=0, correct=0, omitted=0, wrong_choice=0, invalid=0) for arm in ("all", "top10")
    }
    used = set()
    by_step = {"all": {}, "top10": {}}
    for p in pairs:
        idx = p["id"]
        if idx in used:
            raise ValueError(f"Duplicate prompt {idx}")
        used.add(idx)
        if "step" in p:
            step = p["step"]
            if step in by_step[p["arm"]]:
                raise ValueError(f"Duplicate step {step} for {p['arm']}")
            by_step[p["arm"]][step] = int(p["target"])
        indices = p["indices"]
        if len(indices) == 1:
            pick = 0
        else:
            if idx not in replies:
                raise ValueError(f"Missing response {idx}")
            text = replies[idx]
            match = re.search(r'"idx"\s*:\s*(\d+)', text)
            if not match or int(match[1]) >= len(indices):
                stats[p["arm"]]["invalid"] += 1
            pick = _parse_idx(text, len(indices))
        s = stats[p["arm"]]
        s["n"] += 1
        if p["target"] not in indices:
            s["omitted"] += 1
        elif indices[pick] == p["target"]:
            s["correct"] += 1
        else:
            s["wrong_choice"] += 1
    if set(replies) - used:
        raise ValueError("Response file contains unknown IDs.")
    if stats["all"]["n"] != stats["top10"]["n"]:
        raise ValueError("Conditions must be paired.")
    if (by_step["all"] or by_step["top10"]) and by_step["all"] != by_step["top10"]:
        raise ValueError("Conditions must cover the exact same steps and targets.")
    for s in stats.values():
        if s["n"] == 0:
            raise ValueError("No paired prompts to score.")
        s["accuracy"] = s["correct"] / s["n"]
        s["recall"] = 1 - s["omitted"] / s["n"]
    return stats
