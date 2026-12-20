"""The separate element selector in Table 2, without access to the target at inference."""
import numpy as np
import torch
from torch import nn


class CandidateMLP(nn.Module):
    def __init__(self, width=408, h=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(width + 384, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1)
        )

    def forward(self, x, edges, candidates, query):
        inputs = torch.cat([x[candidates], query.expand(len(candidates), -1)], -1)
        return self.net(inputs).squeeze(-1)


class Selector(nn.Module):
    """Two message-passing layers with a skip connection from the raw candidate features."""

    def __init__(self, width=408, h=256):
        super().__init__()
        self.inp = nn.Linear(width, h)
        self.c1 = nn.ModuleDict({"self": nn.Linear(h, h), "all": nn.Linear(h, h)})
        self.c2 = nn.ModuleDict({"self": nn.Linear(h, h), "all": nn.Linear(h, h)})
        self.head = nn.Sequential(nn.Linear(h + width + 384, h), nn.ReLU(), nn.Linear(h, 1))

    def forward(self, x, edges, candidates, query):
        h = self.inp(x).relu()
        for layer in (self.c1, self.c2):
            out = layer["self"](h)
            if edges.numel():
                src, dst = edges
                # All relations share weights in the Mind2Web selector.
                messages = layer["all"](h)[src]
                out = out.index_add(0, dst, messages)
                degree = h.new_ones((len(h), 1)).index_add(0, dst, h.new_ones((len(dst), 1)))
                out = out / degree
            h = out.relu()
        inputs = torch.cat([h[candidates], x[candidates], query.expand(len(candidates), -1)], -1)
        return self.head(inputs).squeeze(-1)


def inputs(step, device):
    return (
        torch.as_tensor(step["X"], dtype=torch.float32, device=device),
        torch.as_tensor(step["edges"].reshape(-1, 3)[:, :2].T, dtype=torch.long, device=device),
        torch.as_tensor(step["cand"], dtype=torch.long, device=device),
        torch.as_tensor(step["q"], dtype=torch.float32, device=device).unsqueeze(0),
    )


def train_selector(train, kind, seed, device, epochs=4):
    if not train or epochs <= 0:
        raise ValueError("Training requires data and a positive epoch count.")
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    model = {"gnn": Selector, "mlp": CandidateMLP}[kind]().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.00001)
    order = list(range(len(train)))
    for _ in range(epochs):
        model.train()
        rng.shuffle(order)
        for i in order:
            step = train[i]
            logits = model(*inputs(step, device))
            label = torch.tensor([int(step["target_local"])], device=device)
            loss = nn.functional.cross_entropy(logits.unsqueeze(0), label)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model.eval()


def load_selector(file, device):
    checkpoint = torch.load(file, map_location="cpu", weights_only=True)
    if "state_dict" in checkpoint:
        if checkpoint["kind"] != "gnn":
            raise ValueError("Filtering requires a GNN selector.")
        checkpoint = checkpoint["state_dict"]
    model = Selector()
    model.load_state_dict(checkpoint, strict=True)
    return model.to(device).eval()


@torch.inference_mode()
def rank(model, step):
    model.eval()
    scores = model(*inputs(step, next(model.parameters()).device))
    return np.argsort(-scores.cpu().numpy()).tolist()


def accuracy(model, steps):
    n = correct = 0
    for s in steps:
        correct += int(rank(model, s)[0] == int(s["target_local"]))
        n += 1
    if n == 0:
        raise ValueError("Empty test split.")
    return {"steps": n, "correct": correct, "accuracy": correct / n}
