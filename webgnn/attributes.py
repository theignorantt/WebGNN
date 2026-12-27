"""Attribute vocabulary, targets and reconstruction (Appendix A.2, Table 9)."""
import re

import numpy as np

ATTR_SLOTS = [
    "focused",
    "required",
    "checked",
    "expanded",
    "disabled",
    "hidden",
    "hasPopup",
    "selected",
    "describedby",
    "controls",
    "autocomplete",
    "orientation",
    "multiselectable",
    "valuemin",
    "valuemax",
    "owns",
    "live",
    "atomic",
    "relevant",
    "pressed",
    "readonly",
    "invalid",
    "for",
    "busy",
    "level",
    "haschecked",
]

ATTR_VALUES = {
    "focused": ["True"],
    "required": ["False", "True"],
    "checked": ["false", "true"],
    "expanded": ["False", "True"],
    "disabled": ["True"],
    "hidden": ["True"],
    "hasPopup": ["menu", "listbox", "dialog", "true", "grid"],
    "selected": ["False", "True"],
    "autocomplete": ["both", "list", "none", "inline"],
    "orientation": ["horizontal", "vertical"],
    "multiselectable": ["False", "True"],
    "valuemin": ["0"],
    "valuemax": ["0"],
    "live": ["polite", "assertive", "off"],
    "atomic": ["False", "True"],
    "relevant": ["additions", "additions text"],
    "pressed": ["false", "true", "mixed"],
    "readonly": ["True"],
    "invalid": ["true", "false", "spelling", "grammar"],
    "busy": ["1", "true"],
    "level": ["1", "2", "3", "4", "5", "6"],
    "haschecked": ["False", "True"],
}

# Reordering either the slots or their choices would invalidate the trained heads.
SLOT_VOCAB = {a: ["__ABSENT__", "__COPY__"] + ATTR_VALUES.get(a, []) for a in ATTR_SLOTS}
SLOT_IDX = {a: {v: i for i, v in enumerate(SLOT_VOCAB[a])} for a in ATTR_SLOTS}

# Retained verbatim for exact checkpoint parity with the paper's Table 5a/5b models
# (single-quoted prefix match and whitespace-delimited attribute tokens).
ATTR_LINE_RE = re.compile("(\\w+):\\s*(\\S+)")

_PFX_Q = re.compile("(\\[\\d+\\]\\s*\\S+\\s*'[^']*')(.*)")

_PFX_NQ = re.compile("(\\[\\d+\\]\\s*\\S+)(.*)")


def split_prefix_attrs(line):
    m = _PFX_Q.match(line)
    if m:
        return (m.group(1), m.group(2).strip())
    m = _PFX_NQ.match(line)
    if m:
        return (m.group(1), m.group(2).strip())
    return (line, "")


def parse_attrs(attr_str):
    out = {}
    for k, v in ATTR_LINE_RE.findall(attr_str):
        if k not in out:
            out[k] = v
    return out


def build_after_line(before_line, slot_values):
    """Keep the ID, role and name, and emit attributes in training vocabulary order."""
    pfx, before_attr_str = split_prefix_attrs(before_line)
    before_attrs = parse_attrs(before_attr_str)
    parts = []
    for a in ATTR_SLOTS:
        v = slot_values.get(a)
        if v is None:
            continue
        if v == "__COPY__":
            bv = before_attrs.get(a)
            if bv is None:
                continue
            v = bv
        parts.append(f"{a}: {v}")
    return pfx + (" " + " ".join(parts) if parts else "")


def canonical_before(line: str) -> str:
    return build_after_line(line, {a: "__COPY__" for a in ATTR_SLOTS})


def line_from_codes(before_line: str, codes) -> str:
    values = {}
    for a, code in zip(ATTR_SLOTS, codes):
        token = SLOT_VOCAB[a][int(code)]
        values[a] = None if token == "__ABSENT__" else token
    return build_after_line(before_line, values)


def attribute_codes(before_line: str, after_line: str) -> np.ndarray:
    before = parse_attrs(split_prefix_attrs(before_line)[1])
    after = parse_attrs(split_prefix_attrs(after_line)[1])
    codes = np.zeros(len(ATTR_SLOTS), dtype=np.int64)
    for k, a in enumerate(ATTR_SLOTS):
        if a not in after:
            token = "__ABSENT__"
        elif before.get(a) == after[a]:
            token = "__COPY__"
        elif after[a] in SLOT_IDX[a]:
            token = after[a]
        elif a in before:
            token = "__COPY__"
        else:
            token = "__ABSENT__"
        codes[k] = SLOT_IDX[a][token]
    return codes


def decode_content(loc_pred, content_logits, samples):
    """Decode updates and deletions from the input nodes and predicted scores alone."""
    slot_pred = [cl.argmax(1).cpu().numpy() for cl in content_logits]
    out = []
    off = 0
    for s in samples:
        n = len(s["node_lines"])
        del_lines, upd_lines = ([], [])
        for i in range(n):
            gi = off + i
            p = int(loc_pred[gi])
            if p == 2:
                del_lines.append(s["node_lines"][i])
            elif p == 1:
                slot_values = {}
                for ki, a in enumerate(ATTR_SLOTS):
                    vi = int(slot_pred[ki][gi])
                    vtok = SLOT_VOCAB[a][vi]
                    slot_values[a] = None if vtok == "__ABSENT__" else vtok
                upd_lines.append(build_after_line(s["node_lines"][i], slot_values))
        out.append({"del": del_lines, "upd": upd_lines, "new": []})
        off += n
    return out
