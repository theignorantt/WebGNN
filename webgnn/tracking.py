"""Record numerical settings and experiment fingerprints without recording paths or raw pages."""
import hashlib
import os
import sys

import numpy as np
import torch


def configure(deterministic):
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False


def environment(device):
    d = torch.device(device)
    return dict(
        python=sys.version.split()[0],
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        numpy=np.__version__,
        device=torch.cuda.get_device_name(d) if d.type == "cuda" else d.type,
        threads=torch.get_num_threads(),
        deterministic=torch.are_deterministic_algorithms_enabled(),
    )


def fingerprint(samples):
    """Hash row order, features, edge ordering, targets and node labels."""
    h = hashlib.sha256()
    for sample in samples:
        h.update(f"{sample['row']}:{sample['op']}:{sample['tgt']}|".encode())
        for key in ("X", "edges", "labels"):
            v = sample[key]
            h.update(str(v.shape).encode())
            h.update(v.tobytes())
    return h.hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for part in iter(lambda: fh.read(1048576), b""):
            h.update(part)
    return h.hexdigest()


def row_digest(rows):
    """SHA-256 over the exact ordered Parquet row positions, as little-endian int64."""
    return hashlib.sha256(np.asarray([r["row"] for r in rows], dtype="<i8").tobytes()).hexdigest()
