"""RLVR-World input processing and node features (Appendix A.2, Table 10)."""
import re

import numpy as np

ROLES = [
    "link",
    "button",
    "StaticText",
    "generic",
    "textbox",
    "menuitem",
    "img",
    "heading",
    "menu",
    "menubar",
    "tab",
    "tabpanel",
    "table",
    "row",
    "gridcell",
    "columnheader",
    "checkbox",
    "list",
    "listitem",
    "main",
    "contentinfo",
    "RootWebArea",
    "group",
    "combobox",
    "option",
    "spinbutton",
    "separator",
    "LayoutTable",
    "navigation",
    "other",
]

RIDX = {r: i for i, r in enumerate(ROLES)}

LINE = re.compile("^(\\t*)\\[(\\d+)\\]\\s+(\\S+)\\s*(.*)$")


def parse_tree(block):
    """Build parent indices from indentation. Preserve the input lines for exact scoring."""
    nodes = []
    stack = []
    for raw in block.splitlines():
        r = raw.rstrip()
        m = LINE.match(r)
        if not m:
            continue
        depth = len(m.group(1))
        nid = int(m.group(2))
        role = m.group(3)
        rest = m.group(4)
        nm = ""
        q = re.search("'(.*?)'", rest)
        if q:
            nm = q.group(1)
        idx = len(nodes)
        while stack and stack[-1][0] >= depth:
            stack.pop()
        parent = stack[-1][1] if stack else -1
        nodes.append(
            {
                "id": nid,
                "role": role,
                "name": nm,
                "depth": depth,
                "parent": parent,
                "line": r.lstrip("\t"),
            }
        )
        stack.append((depth, idx))
    return nodes


def gt_lines(seg_text):
    out = []
    for ln in str(seg_text).splitlines():
        ln = ln.strip()
        if ln and ln != "None":
            out.append(ln)
    return out


def build_edges(nodes):
    """Emit both directions of parent/child and adjacent sibling edges."""
    edges = []
    by_parent = {}
    for i, n in enumerate(nodes):
        p = n["parent"]
        if p >= 0:
            edges.append((p, i, 1))
            edges.append((i, p, 0))
        by_parent.setdefault(p, []).append(i)
    for p, kids in by_parent.items():
        for a in range(len(kids) - 1):
            edges.append((kids[a], kids[a + 1], 2))
            edges.append((kids[a + 1], kids[a], 2))
    return edges


def seg_of(gt):
    parts = re.split("(New items:|Deleted items:|Updated items:)", gt)
    d = {}
    for i in range(1, len(parts) - 1, 2):
        d[parts[i].strip(":").strip()] = parts[i + 1]
    return d


def ids_in(s):
    return [int(x) for x in re.findall(r"(?m)^\s*\[(\d+)\]", str(s))]


def get_before_and_action(q):
    """Parse the observation and the action using the training format."""
    m = re.search("CURRENT OBSERVATION:(.*?)CURRENT ACTION:", q, re.S)
    before = m.group(1) if m else ""
    am = re.search("CURRENT ACTION:.*?\\[(\\d+)\\]", q)
    tgt = int(am.group(1)) if am else -1
    op = "CLICK"
    typed = ""
    if re.search("CURRENT ACTION:\\s*type", q):
        op = "TYPE"
        tm = re.search(
            "CURRENT ACTION:\\s*type\\s*\\[\\d+\\]\\s*\\[(.*?)(?:\\]\\s*where|\\bwhere\\b|$)", q
        )
        if tm:
            typed = tm.group(1).strip().rstrip("]")
    elif re.search("CURRENT ACTION:\\s*select", q):
        op = "SELECT"
    return (before, tgt, op, typed)


def role1h(r):
    v = np.zeros(len(ROLES), np.float32)
    v[RIDX.get(r, RIDX["other"])] = 1.0
    return v


_STATE_ATTRS = [
    "focused",
    "required",
    "expanded",
    "checked",
    "selected",
    "disabled",
    "hasPopup",
    "multiselectable",
    "pressed",
    "haschecked",
    "readonly",
    "invalid",
]

_STATE_DIM = len(_STATE_ATTRS) + 1


def state_feats(line):
    v = np.zeros(_STATE_DIM, np.float32)
    for k, a in enumerate(_STATE_ATTRS):
        m = re.search(f"\\b{a}:\\s*(True|False)", line)
        if m:
            v[k] = 1.0 if m.group(1) == "True" else -1.0
    q = re.search("'(.*?)'", line)
    nm = q.group(1) if q else ""
    v[-1] = min(len(nm), 60) / 60.0
    return v


OP_IDX = {"CLICK": 0, "TYPE": 1, "SELECT": 2, "": 3}

FEATURE_DIM = 812
ENCODER_ID = "sentence-transformers/all-MiniLM-L6-v2"


class MiniLM:
    """Freeze the sentence encoder and reuse embeddings of identical strings in memory."""

    def __init__(self, model=ENCODER_ID, device="cpu"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model, device=str(device))
        if self.model.get_embedding_dimension() != 384:
            raise ValueError("The input projection requires 384-dimensional text vectors.")
        self.cache = {}

    def __call__(self, texts):
        texts = list(texts)
        if not texts:
            return np.empty((0, 384), dtype=np.float32)
        missing = list(dict.fromkeys(text for text in texts if text not in self.cache))
        if missing:
            values = self.model.encode(
                missing, normalize_embeddings=True, batch_size=256, show_progress_bar=False
            )
            self.cache.update(zip(missing, np.asarray(values, dtype=np.float32)))
        return np.stack([self.cache[text] for text in texts])


def graph(tree, target_id, operation, encoder, text=""):
    """Build a single action-conditioned input. No after-state or labels are needed."""
    nodes = parse_tree(tree)
    if not nodes:
        raise ValueError("Expected an accessibility tree with [id] role 'name' entries.")
    op = operation.upper()
    if op not in ("CLICK", "TYPE", "SELECT"):
        raise ValueError("Expected click, type or select.")
    target = next((i for i, n in enumerate(nodes) if n["id"] == target_id), -1)
    target_name = nodes[target]["name"] if target >= 0 else ""
    action = f"{op.lower()} '{target_name[:60]}'"
    if text:
        action += f" text '{text[:60]}'"
    embeddings = encoder([n["line"][:160] for n in nodes])
    action_vector = encoder([action])[0]
    x = np.empty((len(nodes), FEATURE_DIM), np.float32)
    for i, node in enumerate(nodes):
        x[i] = np.concatenate(
            [
                role1h(node["role"]),
                embeddings[i],
                [min(node["depth"], 20) / 20],
                state_feats(node["line"]),
                action_vector,
            ]
        )
    return dict(
        X=x,
        edges=np.asarray(build_edges(nodes), np.int64).reshape(-1, 3),
        tgt=target,
        op=op,
        node_ids=[n["id"] for n in nodes],
        node_lines=[n["line"] for n in nodes],
    )
