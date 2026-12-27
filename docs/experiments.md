# Experiment guide

This guide covers the RLVR-World DOM mutation protocols (Tables 1, 5, and 6b in the paper). External LLM fine-tuning baselines, the Table 6a backbone ablation, latency profiling scripts (Table 3), and WebWorldData (Appendix B.4) are outside this release.

Each protocol selects a model, a split, and a training objective. Replace **full** in the training command with one of the names below and choose a fresh output directory.

| Protocol | Correspondence | Training split | Layers | Epochs | Batch | Seeds |
|---|---|---|---:|---:|---:|---:|
| official | Table 1a, structural F1 | official | 8 | 100 | 16 | 5 |
| disjoint | Task overlap check | disjoint | 8 | 100 | 16 | 3 |
| heldout | Table 1b, unseen tasks | heldout | 8 | 60 | 32 | 3 |
| full | Tables 1a and 5b, attribute prediction | disjoint | 6 | 30 | 16 | 3 |
| direct | Table 5a, predict the next attributes of each surviving node | disjoint | 6 | 30 | 16 | 3 |
| factorized_all | Table 5a, add a node classifier | disjoint | 6 | 30 | 16 | 3 |
| factorized_modified | Table 5a, restrict the attribute loss to changed nodes | disjoint | 6 | 30 | 16 | 3 |
| edges | Table 6b, original edges | heldout | 8 | 60 | 16 | 3 |
| rewired | Table 6b, random neighbors within each relation | heldout | 8 | 60 | 16 | 3 |
| no_edges | Table 6b, no messages from neighbors | heldout | 8 | 60 | 16 | 3 |

The three Table 5a models start from identical weights for each seed, use the same batch order, and have 2,688,903 parameters each. Training uses Adam with a learning rate of 0.001, weight decay of 0.00001, gradient norm clipping at 2, and final-epoch evaluation.

To run the matched factorization comparison from the project root:

~~~bash
for name in direct factorized_all factorized_modified; do
  python -m webgnn train --protocol "$name" --all-seeds \
    --data data/rlvr --out "runs/$name"
done
~~~

## How to read the scores

**Structural F1** matches the input node and its label (modify or delete). If both sets are empty, the score is 1. The metric **changed_structural_f1** restricts the average to transitions with at least one affected input node.

**Full F1** requires an exact entry match within the addition, deletion, or update list, with each empty list contributing a single sentinel. In the worked example in Appendix A.1 (Table 8), both predicted updates and the empty deletion list match while both additions are missed, yielding 3 matched entries out of 4 predicted and 5 reference entries (Full F1 = 6/9). Both metrics are computed per transition and averaged equally.

**Table 5a** holds the model size and output vocabulary fixed. All three variants report an update when the reconstructed attributes differ from the canonical input attributes; a name-only edit leaves those attributes unchanged. **Table 5b** uses the original modification labels: the full model emits an update whenever its structural head predicts modify, and comparing **full_f1** against **copy_full_f1** holds those predicted labels fixed while substituting input attributes. Both parts score the original reference entries.

**Table 6b** shuffles source indices independently within each relation inside each graph, keeping destination indices and per-relation in-degree and out-degree fixed. Rewiring uses NumPy `default_rng(1000 + seed)` once per run. The Table 6b edge experiments use batch size 16, whereas the unseen-task protocol in Table 1b uses batch size 32.

## Reproducing the task overlap check

These are the **paper values** for the eight-layer structural GNN. Both protocols evaluate on the same 71 official test transitions using the same metric.

| Table 1a | Protocol | Train transitions | Seeds | Structural F1 |
|---|---|---:|---:|---:|
| Main result | official | 6,118 | 0–4 | 0.843 |
| Caption, exclude all test tasks | disjoint | 5,175 | 0–2 | 0.842 |

Run the following from the repository root. The preflight checks the original Parquet files byte for byte; repacked files can fail the raw file check even when rows match (use `python -m webgnn splits` to inspect row hashes independently).

~~~bash
python examples/check_disjoint.py --data data/rlvr
python -m webgnn train --protocol disjoint --data data/rlvr --all-seeds --out runs/disjoint
python examples/check_disjoint.py runs/disjoint
~~~

The model uses 812 input features, 256 hidden units, and eight message-passing layers. Each seed trains for 100 epochs with 324 batches per epoch (including the final partial batch). The keep/modify/delete node counts are 296,001, 6,059, and 41,791, with class weights proportional to $1/(\text{count}[c]+1)$ normalized to mean 1. Each epoch shuffles the previous order in place, and the final epoch determines the score.

The [reference file](../examples/disjoint_reference.json) records fingerprints for the dataset split, initial weights, class counts, and shuffle schedule. The preflight compares all three initializations and batch orders; the post-run check validates checkpoint hashes and test order before reporting measured F1.

### Reproduction and run-to-run variation

The paper reports a structural F1 of 0.842 ± 0.027 across three seeds on the 71 official test examples after excluding overlapping tasks from training. A separate three-seed training run using the same split and schedule achieved 0.826 overall and 0.909 on the 55 examples with changes to existing nodes, compared with 0.911 in the paper.

Most of the difference comes from the 16 test examples with no changes to existing nodes, where a single false positive reduces structural F1 from 1 to 0. Because only aggregate metrics were archived for the original overlap-check run, the exact source of the run-to-run variation remains unresolved.

For new comparisons, keep the software, hardware, and thread count fixed and report all seeds. Passing **--deterministic** enables deterministic PyTorch operations (including CUDA scatter/index additions) and sets one CPU thread; the original experiments used default PyTorch settings.

### Saved outputs and validation

Each training directory stores **settings.json** (environment, data/graph hashes, and optimizer settings), **seedN-audit.json** (initial weights hash, epoch order hash, checkpoint hash, epoch losses, and per-transition scores), and **metrics.json** (per-seed values, mean, and population standard deviation).

Offline evaluation of archived checkpoints with this codebase reproduced the reported Full F1 scores for the main two-head model (`0.586`, copy control `0.481`) and all three matched factorization variants (`0.591`, `0.600`, `0.612`). The synthetic offline test suite covers all ten protocols, label-free inference, and metric scoring.
