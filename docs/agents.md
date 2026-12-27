# Reproducing the agent experiments

## Mind2Web (Table 2)

The Mind2Web experiment trains a separate two-layer GNN element selector conditioned on the task and operation type (distinct from the eight-layer DOM mutation model used for MiniWoB++). Accuracy is measured per step against the demonstration target element.

| Split | Direct steps | MLP | GNN | Filtering steps | Recall@10 | GPT-4.1 all → top 10 | Gemini 2.5 Flash | Claude Opus 4.6 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Cross-task | 1,137 | 46.1 | 50.0 | 838 | 84.5 | 55.3 → 63.2 | 59.8 → 60.7 | 68.4 → 66.3 |
| Cross-website | 906 | 35.9 | 36.6 | 899 | 74.3 | 58.8 → 56.3 | 63.5 → 55.6 | 67.5 → 58.5 |
| Cross-domain | 3,670 | 29.5 | 30.2 | 937 | 68.9 | 58.6 → 54.1 | 61.4 → 52.9 | 70.7 → 57.7 |

All percentages above are paper values. Direct selection averages five seeds; filtering uses one fixed GNN across all three LLMs. If the GNN omits the target from the top-10 shortlist, the downstream LLM cannot recover it.

### Prepare the data

For exact tie-order parity with the paper (when spatial distances or candidate scores tie), use Python 3.10 with NumPy 2.2.6 via [constraints-mind2web.txt](../constraints-mind2web.txt) and pass **--strict-reproduction**. Without that flag, other NumPy versions run with a warning.

~~~bash
python3.10 -m venv .venv-mind
source .venv-mind/bin/activate
python -m pip install -c constraints-mind2web.txt -e ".[mind2web]"
~~~

Obtain the dataset snapshots separately under the providers' terms and point **MIND_TRAIN** and **MIND_TEST** at the local snapshot directories:

| Input | Hugging Face repository | Revision | Files |
|---|---|---|---|
| Training | osunlp/Mind2Web | 17ece8eb89862368edc0cc806acee6fca5163474 | **data/train/train_*.json** |
| Evaluation | osunlp/Multimodal-Mind2Web | 1b4c6a8cf9f77b7a5e0d641959935c80c4a05889 | **data/test_*.parquet** |
| Frozen encoder | sentence-transformers/all-MiniLM-L6-v2 | 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 | pass local snapshot via **--encoder** |

Training reads all 1,009 task demonstrations (nested actions) and yields 6,651 steps. Training JSON shards sort lexicographically (`train_10.json` before `train_2.json`); Arrow stream or JSONL exports in the same order also work.

Test files contain one step per record. Direct evaluation reads all 1,339, 1,019, and 4,060 raw steps across the three splits. Filtering reads the first 1,009 raw steps per split before applying the same parsing rules (up to 1,200 nodes and 80 candidates including the target, shuffled candidates, discarding steps without a usable target in the tree).

~~~bash
python -m webgnn.mind2web prepare --split train --files "$MIND_TRAIN"/data/train/train_*.json \
  --out data/direct/train.parquet
for split in test_task test_website test_domain; do
  python -m webgnn.mind2web prepare --split "$split" --files "$MIND_TEST"/data/"$split"-*.parquet \
    --out "data/direct/$split.parquet"
  python -m webgnn.mind2web prepare --split "$split" --files "$MIND_TEST"/data/"$split"-*.parquet \
    --filter --out "data/filter/$split.parquet"
done
~~~

### Rank and select candidates

The first command trains both MLP and GNN rankers for four epochs across seeds 0–4. The second generates paired all-candidate and top-10 prompts using identical demonstration histories and reports Recall@10 before any LLM calls:

~~~bash
python -m webgnn.mind2web train --data data/direct --all-seeds --out runs/rankers
ranker=runs/rankers/gnn-0.pt
for split in test_task test_website test_domain; do
  python -m webgnn.mind2web prompts --data "data/filter/$split.parquet" \
    --checkpoint "$ranker" --out "runs/prompts/$split"
done
~~~

The published filtering numbers use a single fixed GNN checkpoint shared across all three language models. The example above trains a new selector with seeded initialization; its rankings and Recall@10 may differ slightly from the published values. The original filtering checkpoint is not distributed with this release, and the LLM percentages in the table above come from the original API evaluations.

### Optional LLM calls

Each prompt directory contains **requests.jsonl** (IDs and prompts) and **labels.jsonl** (local scoring metadata). Only **requests.jsonl** is sent for inference; single-candidate steps are selected automatically.

> Requests contain webpage element text, task descriptions, and prior action histories. Use an endpoint authorized to process these data, and check provider terms and cost before running.

Provide your API key via `OPENAI_API_KEY` and write to one fresh output file per model and split:

~~~bash
python -m pip install -c constraints-mind2web.txt -e ".[mind2web,picker]"
d=runs/prompts/test_task
python examples/answer_mind2web.py --base-url "$OPENAI_BASE_URL" --model "$MODEL" \
  --requests "$d/requests.jsonl" --out "$d/replies.jsonl"
python -m webgnn.mind2web score --labels "$d/labels.jsonl" --responses "$d/replies.jsonl"
~~~

You can also score a locally generated JSONL file whose entries contain **id** and **reply**. Matching the paper parser, missing or out-of-range indices fall back to index 0, and `score` reports invalid replies, missed targets, and wrong choices separately.

## MiniWoB++ (Table 4)

Use the RLVR-World Python environment described in the README. Obtain the MiniWoB++ HTML task suite (`click-button.html` and the other nine tasks together with their JS/CSS assets) separately under its upstream license and set `MINIWOB_HTML` to the directory containing `click-button.html`. Pass **--chromium** to specify a Chromium binary if needed.

~~~bash
python -m pip install -c constraints.txt -e ".[miniwob]"
python -m playwright install chromium
python -m webgnn.miniwob --html "$MINIWOB_HTML" --out runs/check-pages --smoke
~~~

The smoke test resets all 50 starting states (10 tasks × seeds 1000–1004) and checks the first click without loading any models.

For closed-loop evaluation, prepare local snapshots of:
- **Picker (`$PICKER`)**: `Qwen/Qwen3-4B-Instruct-2507`
- **WebGNN (`--gnn`)**: a seed-0 eight-layer GNN trained with `--protocol disjoint` (pass `--allow-other-gnn-seed` to evaluate other seeds)
- **RLVR-World expert (`$EXPERT`, optional third condition)**: `thuml/webarena-world-model-rlvr` together with its official prompt JSON (`$TEMPLATE`) containing a `"template"` format string accepting `{url}`, `{objective}`, `{previous_action}`, `{observation}`, and `{current_action}`

To compare the no-forecast baseline against WebGNN forecasts (no RL expert required):

~~~bash
python -m webgnn.miniwob --html "$MINIWOB_HTML" --out runs/browser-gnn \
  --picker "$PICKER" --gnn runs/disjoint/seed0.pt \
  --arms current_only main_mutation
~~~

To run all three conditions including the RLVR-World expert, then rescore the saved trials:

~~~bash
python -m webgnn.miniwob --html "$MINIWOB_HTML" --out runs/browser \
  --picker "$PICKER" --gnn runs/disjoint/seed0.pt --expert "$EXPERT" --template "$TEMPLATE" \
  --arms current_only rlvr_consequence main_mutation
python examples/rescore_miniwob.py runs/browser/*.json
~~~

At each state, every arm observes the same goal, accessibility tree, action history, and up to 25 candidate clicks, for up to 8 steps per episode. The scorer verifies paired starting states, rejects missing or duplicate trials, and counts an episode as successful only when the final raw reward equals 1. Add `--tasks click-button --seeds 1000` for a quick single-episode check.

| Forecast shown to the picker | Condition | Paper successes |
|---|---|---:|
| None | current_only | 36/50 |
| RLVR-World RL expert | rlvr_consequence | 32/50 |
| Eight-layer mutation GNN | main_mutation | 37/50 |

The paper uses a seed-0 eight-layer GNN trained on the task-disjoint RLVR-World split; original checkpoints and saved trajectories are not distributed in this repository. Browser builds, task assets, checkpoints, and local serving stacks can affect fresh episode outcomes.
