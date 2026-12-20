"""Action-conditioned GNN with structural and optional parallel attribute heads."""
import torch
from torch import nn

from .attributes import ATTR_SLOTS, SLOT_VOCAB

ETYPES = ["parent", "child", "sibling", "spatial", "label_ctrl"]


# The last two relation slots are kept for checkpoint compatibility. The tree
# supplies edges only for parent, child and sibling relations.
class RelConv(nn.Module):
    """Gate incoming messages and normalize by the in-degree plus the self term."""

    def __init__(self, h, backbone="sage"):
        super().__init__()
        self.backbone = backbone
        self.self = nn.Linear(h, h)
        self.rel = nn.ModuleDict({e: nn.Linear(h, h) for e in ETYPES})
        if backbone == "gatv2":
            self.att = nn.ModuleDict({e: nn.Linear(2 * h, 1) for e in ETYPES})
        self.norm = nn.LayerNorm(h)

    def forward(self, x, by):
        out = self.self(x)
        deg = torch.ones(x.size(0), 1, device=x.device)
        for e in ETYPES:
            ei = by[e]
            if ei is None or ei.shape[1] == 0:
                continue
            src, dst = (ei[0], ei[1])
            m = self.rel[e](x)[src]
            if self.backbone == "gatv2":
                a = torch.cat([x[dst], x[src]], -1)
                w = torch.sigmoid(self.att[e](torch.nn.functional.leaky_relu(a, 0.2)))
                m = m * w
            out = out.index_add(0, dst, m)
            deg = deg.index_add(0, dst, torch.ones(dst.size(0), 1, device=x.device))
        return self.norm(x + out / deg)


class Encoder(nn.Module):
    """The target receives a learned operation vector before message passing."""

    def __init__(self, F, h, layers):
        super().__init__()
        self.inp = nn.Linear(F, h)
        self.op_emb = nn.Embedding(4, h)
        self.convs = nn.ModuleList([RelConv(h, "gatv2") for _ in range(layers)])

    def encode(self, x, edges, targets, ops):
        z = torch.relu(self.inp(x))
        valid = targets >= 0
        ids = targets[valid]
        z = z.clone()
        z[ids] = z[ids] + self.op_emb(ops[valid])
        for layer in self.convs:
            z = layer(z, edges)
        return z


class NodeGNN(Encoder):
    """Eight-layer structural predictor for keep, modify and delete."""

    def __init__(self, F=812, h=256, layers=8):
        super().__init__(F, h, layers)
        self.head = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 3))

    def forward(self, x, edges, targets, ops):
        return self.head(self.encode(x, edges, targets, ops)), None


class NARDiffGenerator(Encoder):
    """Shared encoder with a node classifier and parallel attribute classifiers."""

    def __init__(self, F=812, h=256, layers=6, *, matched=False):
        super().__init__(F, h, layers)
        # In Table 5a all three variants have the same two learned node scores.
        self.loc = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 2 if matched else 3))
        self.content = nn.ModuleList([nn.Linear(h, len(SLOT_VOCAB[a])) for a in ATTR_SLOTS])

    def forward(self, x, edges, targets, ops):
        z = self.encode(x, edges, targets, ops)
        return self.loc(z), [head(z) for head in self.content]
