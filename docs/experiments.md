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

## Validation against saved runs

During packaging, we rebuilt the 71 evaluation inputs and compared forecasts with archived outputs for three seeds per configuration. The following values are means from checkpoint evaluation. The saved weights and evaluation records are not distributed here.

| Configuration | Metric | Mean |
|---|---|---:|
| direct | Full F1 | 0.591 |
| factorized_all | Full F1 | 0.600 |
| factorized_modified | Full F1 | 0.612 |
| full, copy original attributes | Full F1 | 0.481 |
| full, predict attributes | Full F1 | 0.586 |
| disjoint, later retraining | Structural F1 | 0.826 |

The original task overlap check in Table 1a reports 0.842. The last row above comes from a separate three-seed retraining run. Its seed 0 checkpoint was also used for the browser experiment. We have not isolated the cause of the difference. The official five-seed model uses a different training split.

The offline tests cover every protocol, the fixed-label comparison, missing additions, degree preservation and checkpoint round trips. The real-data packaging checks used existing checkpoints and short training runs. They do not measure training variance or inference latency.
