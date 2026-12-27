"""Compare click policies on seeded local MiniWoB++ tasks (Table 4)."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import torch

from .agent import click_prompt, predict_actions
from .engine import load_checkpoint
from .features import ENCODER_ID, MiniLM, gt_lines, seg_of
from .protocols import PROTOCOLS
from .tracking import environment, file_digest

TASKS = [
    "click-button",
    "click-link",
    "click-tab",
    "click-tab-2",
    "click-checkboxes",
    "click-checkboxes-soft",
    "click-collapsible",
    "click-collapsible-2",
    "navigate-tree",
    "click-menu",
]

ACTION_ROLES = {
    "button",
    "link",
    "tab",
    "checkbox",
    "radio",
    "menuitem",
    "menuitemcheckbox",
    "menuitemradio",
    "treeitem",
    "option",
}

ATTRS = {
    "focused",
    "required",
    "expanded",
    "checked",
    "selected",
    "disabled",
    "hasPopup",
    "multiselectable",
    "pressed",
    "readonly",
    "invalid",
    "level",
    "orientation",
    "value",
}


class BrowserEnv:
    def __init__(self, browser, task, seed, html):
        if task not in TASKS:
            raise ValueError(task)
        self.context = browser.new_context(viewport={"width": 800, "height": 700})
        self.page = self.context.new_page()
        self.cdp = self.context.new_cdp_session(self.page)
        self.page.goto((Path(html).resolve() / f"{task}.html").as_uri(), wait_until="load")
        self.page.wait_for_function("typeof core!=='undefined' && typeof genProblem==='function'")
        self.page.evaluate(
            "seed => {Math.seedrandom(String(seed));core.EPISODE_MAX_TIME=100000000;core.startEpisodeReal();}",
            seed,
        )
        self.page.wait_for_timeout(350)
        self.goal = self.page.locator("#query").inner_text()
        self.initial_hash = hashlib.sha256(
            (self.goal + "\n" + self.page.locator("#area").inner_html()).encode()
        ).hexdigest()

    def observe(self):
        doc = self.cdp.send("DOM.getDocument", {"depth": 0})["root"]["nodeId"]
        area = self.cdp.send("DOM.querySelector", {"nodeId": doc, "selector": "#area"})["nodeId"]
        backend = self.cdp.send("DOM.describeNode", {"nodeId": area})["node"]["backendNodeId"]
        ax = self.cdp.send("Accessibility.getFullAXTree")["nodes"]
        by = {n["nodeId"]: n for n in ax}
        surface = next((n for n in ax if n.get("backendDOMNodeId") == backend), None)
        if surface is None:
            raise RuntimeError("Task area missing from AX tree")
        lines = ["[0] RootWebArea 'MiniWoB task'"]
        nodes = []
        actions = []

        def walk(n, depth):
            role = n.get("role", {}).get("value", "generic")
            bid = n.get("backendDOMNodeId")
            keep = not n.get("ignored") and role != "InlineTextBox" and (bid is not None)
            if keep:
                name = n.get("name", {}).get("value", "")
                props = {
                    x["name"]: x.get("value", {}).get("value")
                    for x in n.get("properties", [])
                    if x["name"] in ATTRS
                }
                attrs = []
                for k, v in props.items():
                    if v is True or v == "true":
                        v = "True"
                    elif v is False or v == "false":
                        v = "False"
                    attrs.append(f"{k}: {v}")
                line = f"[{bid}] {role} {name!r}" + (" " + " ".join(attrs) if attrs else "")
                lines.append("\t" * depth + line)
                nodes.append({"id": bid, "role": role, "name": name, "line": line})
                if not props.get("disabled", False):
                    obj = self.cdp.send("DOM.resolveNode", {"backendNodeId": bid})["object"].get(
                        "objectId"
                    )
                    if obj:
                        ans = self.cdp.send(
                            "Runtime.callFunctionOn",
                            {
                                "objectId": obj,
                                "functionDeclaration": "function(id,semantic){if(this.nodeType!==1)return null;const r=this.getBoundingClientRect();const s=getComputedStyle(this);if(r.width<=0||r.height<=0||s.visibility==='hidden'||s.display==='none')return null;if(!semantic&&s.cursor!=='pointer')return null;this.setAttribute('data-webgnn-bid',String(id));return {text:(this.innerText||this.textContent||'').slice(0,100)};}",
                                "arguments": [{"value": bid}, {"value": role in ACTION_ROLES}],
                                "returnByValue": True,
                            },
                        )
                        info = ans.get("result", {}).get("value")
                        if info is not None:
                            label = name or info.get("text", "").strip()
                            actions.append(
                                {
                                    "id": bid,
                                    "role": role,
                                    "name": label,
                                    "line": line
                                    + (f" visible text: {label!r}" if not name and label else ""),
                                }
                            )
            for child in n.get("childIds", []):
                if child in by:
                    walk(by[child], depth + int(keep))

        walk(surface, 1)
        return ("\n".join(lines), nodes, actions[:25])

    def step(self, action):
        err = None
        try:
            self.page.locator(f"""[data-webgnn-bid="{action['id']}"]""").click(timeout=1800)
        except Exception as e:
            err = f"{type(e).__name__}: {str(e)[:180]}"
        self.page.wait_for_timeout(300)
        status = self.page.evaluate(
            "() => ({done:!!WOB_DONE_GLOBAL,reward:Number(WOB_REWARD_GLOBAL),raw:Number(WOB_RAW_REWARD_GLOBAL)})"
        )
        return (status, err)

    def close(self):
        self.context.close()


ARMS = ("current_only", "main_mutation", "rlvr_consequence")
SEEDS = tuple(range(1000, 1005))


def pick_index(reply):
    match = re.search(r'"index"\s*:\s*(\d+)', reply)
    return int(match[1]) if match else None


def parse_expert(text):
    """Convert the generated line lists to the same display format as a GNN forecast."""
    body = text.rsplit("</think>", 1)[-1]
    sections = seg_of(body)
    entries = [
        {"label": label, "before": line}
        for key, label in [
            ("New items", "new"),
            ("Deleted items", "delete"),
            ("Updated items", "modify"),
        ]
        for line in gt_lines(sections.get(key, ""))
    ]
    if not entries and not any(
        h in text for h in ("New items:", "Deleted items:", "Updated items:")
    ):
        entries.append({"label": "unavailable", "before": "no formatted forecast returned"})
    return entries


class LocalGenerator:
    """Greedy inference with a user-supplied local model. No remote calls."""

    def __init__(self, path, device, *, expert=False):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="left")
        if expert or self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.device = device
        dtype = torch.bfloat16 if torch.device(device).type == "cuda" else "auto"
        self.model = (
            AutoModelForCausalLM.from_pretrained(path, local_files_only=True, dtype=dtype)
            .to(device)
            .eval()
        )

    @torch.inference_mode()
    def __call__(self, prompts, limit):
        text = [
            self.tok.apply_chat_template(
                [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
            )
            for p in prompts
        ]
        inputs = self.tok(text, return_tensors="pt", padding=True).to(self.device)
        ids = self.model.generate(
            **inputs, max_new_tokens=limit, do_sample=False, pad_token_id=self.tok.eos_token_id
        )
        return self.tok.batch_decode(
            ids[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )


def forecast_prompt(arm, env, tree, clicks, history, *, gnn=None, expert=None):
    pred = None
    scope = "existing page nodes"
    if arm == "main_mutation":
        model, protocol, encoder = gnn
        actions = [{"op": "click", "id": a["id"]} for a in clicks]
        pred = predict_actions(model, protocol, encoder, tree, actions)
    elif arm == "rlvr_consequence":
        generate, template = expert
        questions = [
            template.format(
                url=env.page.url,
                objective=env.goal,
                previous_action=history[-1] if history else "None",
                observation=tree,
                current_action=f'click [{a["id"]}] where {a["line"]}',
            )
            for a in clicks
        ]
        responses = generate(questions, 2048)
        pred = [
            dict(action={"op": "click", "id": a["id"]}, changes=parse_expert(raw))
            for a, raw in zip(clicks, responses, strict=True)
        ]
        scope = "the page"
    elif arm != "current_only":
        raise ValueError(arm)
    return click_prompt(env.goal, tree, history, clicks, pred, scope=scope)


def success(row):
    """The criterion in Table 4 is a final *raw* reward of exactly one."""
    steps = row["steps"]
    return bool(steps and steps[-1].get("status", {}).get("raw") == 1)


def summarize(rows, *, tasks=TASKS, seeds=SEEDS, arms=ARMS):
    """Check that every condition starts from the same page for each task and seed."""
    tasks, seeds, arms = list(tasks), list(seeds), list(arms)
    if not tasks or not seeds or not arms:
        raise ValueError("Expected non-empty tasks, seeds and arms.")
    if any(len(v) != len(set(v)) for v in (tasks, seeds, arms)):
        raise ValueError("Duplicate tasks, seeds or arms.")
    expected = {(t, s, a) for t in tasks for s in seeds for a in arms}
    found = set()
    starts = {}
    counts = {t: {a: 0 for a in arms} for t in tasks}
    for row in rows:
        t, s, a = row["task"], row["seed"], row["arm"]
        key = (t, s, a)
        if key not in expected or key in found:
            raise ValueError(f"Unexpected or repeated trial {key}")
        found.add(key)
        signature = (row["goal"], row["initial_hash"])
        if starts.setdefault((t, s), signature) != signature:
            raise ValueError(f"Mismatched starting pages for {t} seed {s}")
        counts[t][a] += int(success(row))
    if found != expected:
        raise ValueError(f"Missing {len(expected-found)} trials.")
    n = len(tasks) * len(seeds)
    totals = {a: sum(by_arm[a] for by_arm in counts.values()) for a in arms}
    return {
        "episodes_per_arm": n,
        "by_task": counts,
        "successes": totals,
        "success_rate": {k: v / n for k, v in totals.items()},
    }


def episode(env, task, seed, arm, picker, **models):
    row = dict(
        task=task, seed=seed, arm=arm, goal=env.goal, initial_hash=env.initial_hash, steps=[]
    )
    history = []
    for _ in range(8):
        tree, _, clicks = env.observe()
        if not clicks:
            row["failure"] = "no_candidate"
            break
        prompt = forecast_prompt(arm, env, tree, clicks, history, **models)
        reply = picker([prompt], 48)[0]
        index = pick_index(reply)
        step = {
            "choice": index,
            "candidates": len(clicks),
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        }
        row["steps"].append(step)
        if index is None or index >= len(clicks):
            row["failure"] = "invalid_choice"
            break
        status, err = env.step(clicks[index])
        step.update(status=status, click_error=bool(err))
        history.append(clicks[index]["line"])
        if status["done"]:
            break
    else:
        row["failure"] = "step_limit"
    row["success"] = success(row)
    return row


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--html",
        required=True,
        type=Path,
        help="Directory containing click-button.html and the other MiniWoB++ tasks",
    )
    p.add_argument("--chromium", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arms", choices=ARMS, nargs="+", default=list(ARMS[:2]))
    p.add_argument("--tasks", choices=TASKS, nargs="+", default=TASKS)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--picker", type=Path, help="Local Qwen3-4B-Instruct-2507 model directory")
    p.add_argument("--gnn", type=Path, help="Disjoint structural checkpoint from seed 0")
    p.add_argument(
        "--allow-other-gnn-seed",
        action="store_true",
        help="Allow a disjoint checkpoint from a seed other than 0.",
    )
    p.add_argument("--encoder", default=ENCODER_ID)
    p.add_argument("--expert", type=Path, help="Local RLVR-World expert model directory")
    p.add_argument(
        "--template",
        type=Path,
        help="Official RLVR-World JSON prompt file containing the template field",
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Reset the browser and check the first click without calling any model",
    )
    args = p.parse_args(argv)
    from playwright.sync_api import sync_playwright

    if torch.device(args.device).type == "cuda":
        torch.set_num_threads(1)
    if any(len(v) != len(set(v)) for v in [args.arms, args.seeds, args.tasks]):
        p.error("Duplicate argument entries.")
    for task in args.tasks:
        if not (args.html / (task + ".html")).is_file():
            p.error(f"Missing task {task}.html")
    models = {}
    if not args.smoke:
        if not args.picker:
            p.error("Supply --picker for the browser experiment.")
        if "main_mutation" in args.arms:
            if not args.gnn:
                p.error("Supply --gnn for the main_mutation arm.")
            model, name, seed = load_checkpoint(args.gnn, args.device, name="disjoint")
            if not args.allow_other_gnn_seed and seed != 0:
                p.error(
                    "Use seed 0 for the published browser protocol "
                    "(or pass --allow-other-gnn-seed)."
                )
            models["gnn"] = (model, PROTOCOLS[name], MiniLM(args.encoder, args.device))
        if "rlvr_consequence" in args.arms:
            if not args.expert or not args.template:
                p.error("Supply --expert and --template for RLVR-World.")
            template = json.loads(args.template.read_text())["template"]
            models["expert"] = (LocalGenerator(args.expert, args.device, expert=True), template)
        picker = LocalGenerator(args.picker, args.device)
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    with sync_playwright() as play:
        browser = play.chromium.launch(
            headless=True, executable_path=str(args.chromium) if args.chromium else None
        )
        settings = {
            "browser": browser.version,
            "environment": environment(args.device),
            "html_sha256": {t: file_digest(args.html / (t + ".html")) for t in args.tasks},
            "gnn_sha256": file_digest(args.gnn) if "gnn" in models else None,
            "template_sha256": file_digest(args.template) if "expert" in models else None,
            "tasks": args.tasks,
            "seeds": args.seeds,
            "smoke": args.smoke,
            "arms": args.arms if not args.smoke else [],
            "max_steps": 8,
            "candidate_limit": 25,
        }
        (args.out / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
        try:
            for ti, task in enumerate(args.tasks):
                for seed in args.seeds:
                    order = [a for a in ARMS[:2] if a in args.arms]
                    if (ti + seed) % 2:
                        order.reverse()
                    if "rlvr_consequence" in args.arms:
                        order.append("rlvr_consequence")
                    for arm in ["smoke"] if args.smoke else order:
                        env = BrowserEnv(browser, task, seed, args.html)
                        try:
                            if args.smoke:
                                _, _, clicks = env.observe()
                                if not clicks:
                                    raise RuntimeError(f"No clicks for {task}")
                                _, err = env.step(clicks[0])
                                if err:
                                    raise RuntimeError(err)
                                row = dict(
                                    task=task,
                                    seed=seed,
                                    initial_hash=env.initial_hash,
                                    candidates=len(clicks),
                                )
                            else:
                                row = episode(env, task, seed, arm, picker, **models)
                        finally:
                            env.close()
                        rows.append(row)
                        (args.out / f"{task}_{seed}_{arm}.json").write_text(
                            json.dumps(row, indent=2) + "\n"
                        )
        finally:
            browser.close()
    result = (
        {"smoke_resets": len(rows)}
        if args.smoke
        else summarize(rows, tasks=args.tasks, seeds=args.seeds, arms=args.arms)
    )
    (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
