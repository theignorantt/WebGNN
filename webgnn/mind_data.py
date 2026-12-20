"""Prepare Mind2Web demonstration graphs from local train and test files."""
import json
import re
from itertools import islice
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from lxml import etree

TAGS = [
    "a",
    "button",
    "input",
    "select",
    "textarea",
    "label",
    "div",
    "span",
    "li",
    "td",
    "th",
    "option",
    "img",
    "svg",
    "p",
    "h",
    "form",
    "other",
]

TAG_IDX = {t: i for i, t in enumerate(TAGS)}


def _parse_bbox(attrs, W=1280.0, H=900.0):
    bb = attrs.get("bounding_box_rect", "")
    if isinstance(bb, str) and bb.count(",") == 3:
        try:
            x, y, w, h = (float(v) for v in bb.split(","))
            return (
                np.array([x / W, y / H, w / W, h / H], np.float32),
                (x + w / 2) / W,
                (y + h / 2) / H,
            )
        except (TypeError, ValueError):
            pass
    return (np.zeros(4, np.float32), -1.0, -1.0)


def _attr_text(attrs, tag, text):
    parts = [
        attrs.get(k, "")
        for k in (
            "value",
            "aria_label",
            "aria-label",
            "placeholder",
            "title",
            "alt",
            "name",
            "id",
            "type",
            "role",
            "label",
        )
    ]
    parts.append(text or "")
    s = " ".join((p for p in parts if p))
    return re.sub("\\s+", " ", s).strip()[:160]


def _node_text_from_el(el):
    """cleaned_html stores visible text in <text> child nodes; gather them."""
    parts = []
    if el.text and el.text.strip():
        parts.append(el.text.strip())
    for ch in el.iter():
        if isinstance(ch.tag, str) and ch.tag == "text" and ch.text:
            parts.append(ch.text.strip())
    s = " ".join((p for p in parts if p))
    return re.sub("\\s+", " ", s).strip()[:160]


def _norm_cand(c):
    """Normalize a candidate that may be a dict (osunlp/Mind2Web) or a JSON string
    (osunlp/Multimodal-Mind2Web). Returns a dict with at least backend_node_id, tag,
    is_original_target, attributes(str)."""
    if isinstance(c, str):
        try:
            c = json.loads(c)
        except json.JSONDecodeError:
            return {}
    return c


def parse_step(cleaned_html, pos_candidates, neg_candidates, max_cand=80, max_nodes=1200, *, rng):
    """Return graph dict {nodes, edges, cand(node idx list), target(node idx or -1)} or None.

    Mind2Web's cleaned_html elements carry ONLY backend_node_id (+ rare aria_label).
    The rich attributes (bounding_box_rect, class, name, id, ...) live in the candidate
    records' `attributes` JSON. We therefore merge candidate attributes onto their nodes,
    so candidate nodes (the ones we score) get bbox + identifying text.

    Candidates may be dicts (osunlp/Mind2Web) or JSON strings (Multimodal-Mind2Web).
    """
    pos_candidates = [_norm_cand(c) for c in pos_candidates]
    neg_candidates = [_norm_cand(c) for c in neg_candidates]
    try:
        root = etree.fromstring(
            cleaned_html.encode("utf-8"), parser=etree.HTMLParser(no_network=True)
        )
    except (etree.LxmlError, ValueError):
        return None
    if root is None:
        return None
    bid2attrs = {}
    for c in list(pos_candidates) + list(neg_candidates):
        b = str(c.get("backend_node_id"))
        try:
            bid2attrs[b] = (
                json.loads(c["attributes"])
                if isinstance(c.get("attributes"), str)
                else c.get("attributes") or {}
            )
        except json.JSONDecodeError:
            bid2attrs[b] = {}
    elems = []
    bid2idx = {}
    for el in root.iter():
        if not isinstance(el.tag, str) or el.tag == "text":
            continue
        bid = el.get("backend_node_id")
        if bid is None or bid in bid2idx:
            continue
        bid2idx[bid] = len(elems)
        elems.append(el)
        if len(elems) >= max_nodes:
            break
    if len(elems) < 2:
        return None
    target_bid = None
    for c in pos_candidates:
        if c.get("is_original_target"):
            target_bid = str(c.get("backend_node_id"))
    if target_bid is None and pos_candidates:
        target_bid = str(pos_candidates[0].get("backend_node_id"))
    if target_bid is None or target_bid not in bid2idx:
        return None
    cand_bids, seen = ([], set())
    for c in list(pos_candidates) + list(neg_candidates):
        b = str(c.get("backend_node_id"))
        if b in bid2idx and b not in seen:
            seen.add(b)
            cand_bids.append(b)
    if target_bid not in cand_bids:
        return None
    if len(cand_bids) > max_cand:
        negs = [b for b in cand_bids if b != target_bid][: max_cand - 1]
        cand_bids = [target_bid] + negs
    # The target must not occupy a fixed position in the candidate list.
    rng.shuffle(cand_bids)
    cand_idx = [bid2idx[b] for b in cand_bids]
    target_idx = bid2idx[target_bid]
    nodes, centers = ([], [])
    for el in elems:
        bid = el.get("backend_node_id")
        rich = bid2attrs.get(bid, {})
        inline = dict(el.attrib)
        attrs = {**inline, **rich}
        bb, cx, cy = _parse_bbox(attrs)
        tag = el.tag.lower()
        txt = _attr_text(attrs, tag, _node_text_from_el(el))
        d = 0
        p = el.getparent()
        while p is not None and isinstance(p.tag, str):
            d += 1
            p = p.getparent()
        nodes.append(
            {
                "tag": tag,
                "text": txt,
                "bbox": bb.tolist(),
                "cx": cx,
                "cy": cy,
                "depth": d,
                "n_children": sum((1 for _ in el)),
                "backend_node_id": bid,
                "is_label": tag == "label",
                "label_for": attrs.get("for", "") if tag == "label" else "",
                "el_id": attrs.get("id", ""),
                "editable": tag in ("input", "textarea", "select"),
                "role": (attrs.get("role", "") or "").lower(),
                "is_clickable": 1.0
                if str(attrs.get("is_clickable", "")).lower() == "true"
                else 0.0,
                "itype": (attrs.get("type", "") or "").lower(),
            }
        )
        centers.append((cx, cy))
    edges = []
    children = {}
    for i, el in enumerate(elems):
        p = el.getparent()
        while (
            p is not None and isinstance(p.tag, str) and (p.get("backend_node_id") not in bid2idx)
        ):
            p = p.getparent()
        if p is not None and isinstance(p.tag, str):
            pj = bid2idx.get(p.get("backend_node_id"))
            if pj is not None and pj != i:
                edges.append((pj, i, "parent"))
                edges.append((i, pj, "child"))
                children.setdefault(pj, []).append(i)
    for pj, kids in children.items():
        for a in range(len(kids)):
            for b in range(a + 1, len(kids)):
                edges.append((kids[a], kids[b], "sibling"))
                edges.append((kids[b], kids[a], "sibling"))
    valid = [i for i, (cx, cy) in enumerate(centers) if cx >= 0]
    if len(valid) >= 2:
        pts = np.array([centers[i] for i in valid])
        for a, i in enumerate(valid):
            d = np.hypot(pts[:, 0] - pts[a, 0], pts[:, 1] - pts[a, 1])
            order = np.argsort(d)[1:5]
            for b in order:
                j = valid[b]
                edges.append((i, j, "spatial"))
                edges.append((j, i, "spatial"))
    id2idx = {nodes[i]["el_id"]: i for i in range(len(nodes)) if nodes[i]["el_id"]}
    inputs = [i for i in range(len(nodes)) if nodes[i]["editable"]]
    for i in range(len(nodes)):
        if not nodes[i]["is_label"]:
            continue
        lf = nodes[i]["label_for"]
        if lf and lf in id2idx:
            edges.append((i, id2idx[lf], "label_ctrl"))
            edges.append((id2idx[lf], i, "label_ctrl"))
            continue
        if nodes[i]["cx"] < 0 or not inputs:
            continue
        best, bd = (None, 1000000000.0)
        for j in inputs:
            if nodes[j]["cx"] < 0:
                continue
            dx = abs(nodes[i]["cx"] - nodes[j]["cx"])
            dy = nodes[j]["cy"] - nodes[i]["cy"]
            d = abs(dx) + (dy if dy >= -0.02 else 5.0) + abs(dy) * 0.5
            if d < bd:
                bd, best = (d, j)
        if best is not None and bd < 0.6:
            edges.append((i, best, "label_ctrl"))
            edges.append((best, i, "label_ctrl"))
    return {
        "nodes": nodes,
        "edges": edges,
        "cand": cand_idx,
        "target": target_idx,
        "target_in_cand": cand_idx.index(target_idx),
    }


def rich_node_text(n):
    """Describe the tag, salient attributes and visible text for the picker."""
    tag = str(n.get("tag", "") or "")
    bits = [f"<{tag}"]
    rid = str(n.get("el_id", "") or "").strip()
    if rid:
        bits.append(f'id="{rid[:30]}"')
    role = str(n.get("role", "") or "").strip()
    if role:
        bits.append(f"role={role}")
    itype = str(n.get("itype", "") or "").strip()
    if itype:
        bits.append(f"type={itype}")
    if str(n.get("editable", "")).lower() in ("true", "1", "1.0"):
        bits.append("editable")
    head = " ".join(bits) + ">"
    txt = str(n.get("text", "") or "").strip()
    return (head + " " + txt).strip() if txt else head


ETYPES = ["parent", "child", "sibling", "spatial", "label_ctrl"]

ET_IDX = {e: i for i, e in enumerate(ETYPES)}


def op_hint(op):
    return {"CLICK": "click", "TYPE": "type into", "SELECT": "select"}.get(op, "")


def own_text(n):
    parts = [
        n.get("placeholder", ""),
        n.get("aria_label", ""),
        n.get("name", ""),
        n.get("type", ""),
        n.get("text", ""),
    ]
    return " ".join((p for p in parts if p)).strip()


def node_text(n):
    return n.get("text", "") if n.get("tag") == "label" else own_text(n)


SPLITS = ("test_task", "test_website", "test_domain")
FEATURES = len(TAGS) + 384 + 6


def raw_rows(files):
    """Read native JSON arrays or Hugging Face Arrow, Parquet and JSONL exports in shard order."""
    for filename in sorted(map(Path, files)):
        if filename.suffix == ".json":
            # Original Mind2Web training shards contain one array of demonstrations each.
            with filename.open(encoding="utf-8") as f:
                tasks = json.load(f)
            if not isinstance(tasks, list):
                raise ValueError("Expected a JSON array of Mind2Web demonstrations.")
            yield from tasks
            del tasks
            continue
        if filename.suffix == ".jsonl":
            with filename.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        yield json.loads(line)
            continue
        if filename.suffix == ".parquet":
            source = pq.ParquetFile(filename)
            columns = [c for c in source.schema_arrow.names if c != "screenshot"]
            for b in source.iter_batches(batch_size=8, columns=columns):
                yield from b.to_pylist()
        elif filename.suffix == ".arrow":
            with pa.memory_map(str(filename), "r") as f:
                for b in pa.ipc.open_stream(f):
                    b = b.select([c for c in b.schema.names if c != "screenshot"])
                    for i in range(0, len(b), 8):
                        yield from b.slice(i, 8).to_pylist()
        else:
            raise ValueError(f"Unknown file extension {filename.suffix}")


def steps(rows, split, *, limit=None):
    """Training uses nested actions. The three evaluation splits contain flat steps."""
    if split not in ("train", *SPLITS):
        raise ValueError(split)
    rng = np.random.default_rng(0)
    for record in islice(rows, limit):
        for a in record["actions"] if split == "train" else [record]:
            if not a["pos_candidates"]:
                continue
            g = parse_step(a["cleaned_html"], a["pos_candidates"], a["neg_candidates"], rng=rng)
            if g is None:
                continue
            op = a["operation"]
            if isinstance(op, str):
                try:
                    op = json.loads(op)
                except json.JSONDecodeError:
                    op = {}
            yield (
                dict(
                    task=record["confirmed_task"],
                    annotation_id=record["annotation_id"],
                    op=op.get("op", ""),
                    op_value=op.get("value", "") or "",
                ),
                g,
            )


def encode_step(meta, graph, encoder):
    """Produce a 408-dimensional feature vector per element and one query per step."""
    nodes = graph["nodes"]
    x = np.zeros((len(nodes), FEATURES), np.float32)
    x[:, len(TAGS) : len(TAGS) + 384] = encoder([node_text(n) for n in nodes])
    for i, node in enumerate(nodes):
        tag = node["tag"]
        if tag not in TAG_IDX:
            tag = "h" if tag[:1] == "h" and tag[1:].isdigit() else "other"
        x[i, TAG_IDX[tag]] = 1
        x[i, -6:-2] = node["bbox"]
        x[i, -2:] = [min(node["depth"], 40) / 40, min(node["n_children"], 30) / 30]
    edges = np.asarray(
        [[a, b, ET_IDX[t]] for a, b, t in graph["edges"] if t in ET_IDX], np.int32
    ).reshape(-1, 3)
    q = encoder([f"{op_hint(meta['op'])}: {meta['task']}"])[0]
    return dict(
        meta,
        X=x,
        q=q.astype(np.float32),
        edges=edges,
        cand=np.asarray(graph["cand"], np.int32),
        target_local=graph["target_in_cand"],
        texts_rich=[rich_node_text(n) for n in nodes],
    )


SCHEMA = pa.schema(
    [(k, pa.string()) for k in ("task", "annotation_id", "op", "op_value")]
    + [
        ("target_local", pa.int32()),
        ("texts_rich", pa.list_(pa.string())),
        ("X", pa.binary()),
        ("edges", pa.binary()),
        ("q", pa.binary()),
        ("cand", pa.binary()),
    ]
)


def write_steps(path, examples):
    """A portable cache with numeric buffers, strings and no pickled Python objects."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".partial")
    if path.exists() or temp.exists():
        raise FileExistsError(path)
    count = 0
    with pq.ParquetWriter(temp, SCHEMA, compression="zstd") as writer:
        block = []
        for sample in examples:
            row = {k: sample[k] for k in SCHEMA.names}
            for k in ("X", "edges", "q", "cand"):
                row[k] = np.asarray(row[k], dtype="<f4" if k in ("X", "q") else "<i4").tobytes()
            block.append(row)
            count += 1
            if len(block) == 32:
                writer.write_table(pa.Table.from_pylist(block, schema=SCHEMA))
                block = []
        if block:
            writer.write_table(pa.Table.from_pylist(block, schema=SCHEMA))
    if count == 0:
        temp.unlink()
        raise ValueError("No usable demonstrations. Check the split and input schema.")
    temp.rename(path)
    return count


def load_steps(path, limit=None):
    for b in pq.ParquetFile(path).iter_batches(batch_size=16):
        for step in b.to_pylist():
            for key in ("X", "edges", "q", "cand"):
                step[key] = np.frombuffer(
                    step[key], dtype="<f4" if key in ("X", "q") else "<i4"
                ).copy()
            step["X"] = step["X"].reshape(-1, FEATURES)
            step["edges"] = step["edges"].reshape(-1, 3)
            yield step
            if limit is not None:
                limit -= 1
                if limit == 0:
                    return
