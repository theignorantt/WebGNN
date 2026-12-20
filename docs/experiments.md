# Experiment guide

Each protocol selects a model, a split and a training objective. Replace **full** in the training command with one of the names below and choose a fresh output directory.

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

The three Table 5a models start from identical weights for each seed. They use the same order of batches and have 2,688,903 parameters each. Training uses Adam with a learning rate of 0.001 and weight decay of 0.00001. The gradient norm limit is 2. Each run evaluates the final checkpoint.

To run the matched comparison, execute the following commands from the project root.

~~~bash
for name in direct factorized_all factorized_modified; do
  python -m webgnn train --protocol "$name" --all-seeds \
    --data data/rlvr --out "runs/$name"
done
~~~

## How to read the scores

**Structural F1** matches the input node and its label, either modify or delete. If both sets are empty, the score is one. The metric named **changed_structural_f1** restricts the average to transitions with at least one affected input node.

**Full F1** requires an exact entry match within the addition, deletion or update list. Each empty list contributes a single sentinel. In the example in Appendix A.5 the two predicted updates match, the deletion list is empty on both sides and two new nodes are missing. Three of the four predicted entries match the five reference entries, giving a score of 6/9. Both F1 scores are computed per transition and averaged.

**Table 5a** holds the model size and output vocabulary fixed. All three variants report an update when the reconstructed attributes differ from the original ones. A change to the name alone leaves those attributes unchanged. **Table 5b** uses the original modification labels. The full model reports an update whenever its structural head predicts modify. Comparing **full_f1** and **copy_full_f1** holds the predicted labels fixed while changing how the attribute values are obtained. Both parts score the original reference entries.

**Table 6b** shuffles sources independently for each relation inside each graph. The destination indices and the in-degree and out-degree for every node and relation stay fixed. Rewiring uses NumPy default_rng(1000 + seed) once per run. The original edges experiment uses batches of 16, whereas the unseen-task comparison in Table 1b uses batches of 32.

## Reproducing the task overlap check

These are the **paper values** for the eight-layer GNN. Both protocols evaluate the same 71 test transitions and use the same metric.

| Table 1a | Protocol | Train transitions | Seeds | Structural F1 |
|---|---|---:|---:|---:|
| Main result | official | 6,118 | 0–4 | 0.843 |
| Caption, exclude all test tasks | disjoint | 5,175 | 0–2 | 0.842 |

Run the following from the repository root. The preflight checks the original Parquet files byte for byte. A repacked file can fail this check even when the selected rows match. Use the **splits** command to inspect the row hashes independently.

~~~bash
python examples/check_disjoint.py --data data/rlvr
python -m webgnn train --protocol disjoint --data data/rlvr --all-seeds --out runs/disjoint
python examples/check_disjoint.py runs/disjoint
~~~

The model uses 812 input features, 256 hidden units and eight message-passing layers. Each seed trains for 100 epochs with 324 batches per epoch, including the last partial batch. The three label counts in keep/modify/delete order are 296,001, 6,059 and 41,791. The weight of class c is proportional to 1/(count[c]+1). Each epoch shuffles the previous order in place. The final epoch determines the score.

The [reference file](../examples/disjoint_reference.json) records fingerprints reconstructed with the original training code and the retained data. The preflight compares all three initializations and the order of all batches. The run check also validates checkpoint hashes and per-row test order. It computes F1 from the new records. Configuration agreement alone cannot establish identical weights after training.

### Why a later run gave a different score

The original run is preserved as aggregate metrics. A later retraining with the same split and schedule saved weights and per-transition predictions. The following breakdown isolates where the scores differ.

| Run | Structural F1, all 71 | F1 on 55 transitions with input-node edits | Correct on 16 with no input-node edits, summed over three seeds |
|---|---:|---:|---:|
| Paper, task overlap check | 0.8422 | 0.9114 | 29/48 |
| Later retraining | 0.8260 | 0.9087 | 26/48 |

On an empty structural reference, one false positive changes the entire transition score from one to zero. The difference of three correct predictions across 213 seed–transition pairs accounts for 0.0141 of the 0.0162 difference. The original count of 29 follows from the unrounded means, using 3 × (71 × overall F1 − 55 × F1 on edited inputs). The later count comes directly from the predictions. The original weights and individual predictions are unavailable, so we cannot identify specific cases or establish what changed during training.

For new comparisons, **--deterministic** requests deterministic PyTorch operations and one CPU thread. The original experiments did not request this mode. [PyTorch documents the behavior of CUDA index addition](https://docs.pytorch.org/docs/2.6/generated/torch.use_deterministic_algorithms.html). Keep the software, device and thread count fixed. Record the environment and all seeds, including runs whose scores differ from the paper.

### Saved outputs and validation

**settings.json** includes software and hardware information, data and graph hashes and the optimizer settings. Each **seedN-audit.json** includes hashes of the initial weights, sample order and final checkpoint, epoch losses and per-transition scores. **metrics.json** reports each seed, the mean and the population standard deviation.

We compared the release against 15 saved checkpoints on 71 inputs each. The three disjoint checkpoints reproduce the later run above. The other twelve give the following three-seed means.

| Configuration | Full F1 |
|---|---:|
| direct | 0.591 |
| factorized_all | 0.600 |
| factorized_modified | 0.612 |
| full, copy original attributes | 0.481 |
| full, predict attributes | 0.586 |

With the saved feature vectors and one CPU thread, the original structural model and this implementation gave identical logits, losses and updated parameters on the first eight batches of each seed. These checks cover checkpoint evaluation and the start of training. A new 100-epoch run may produce different scores.
