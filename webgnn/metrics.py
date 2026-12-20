"""Per-transition scoring in Appendix A.5. Average scores only after matching."""


def structural_f1(predicted, reference):
    if len(predicted) != len(reference):
        raise ValueError("Expected one predicted label per input node.")

    def changed(labels):
        return {(i, int(label)) for i, label in enumerate(labels) if label != 0}

    p, g = changed(predicted), changed(reference)
    return 2 * len(p & g) / (len(p) + len(g)) if p or g else 1.0


def full_f1(predicted, reference):
    """Match whole entries inside each section. An empty list contributes one sentinel."""

    def entries(groups):
        return {
            (section, line)
            for section in ("new", "del", "upd")
            for line in (groups[section] or [None])
        }

    p, g = entries(predicted), entries(reference)
    return 2 * len(p & g) / (len(p) + len(g))
