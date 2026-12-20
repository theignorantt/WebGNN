# Reproducing the agent experiments

## Mind2Web (Table 2)

The two-layer GNN ranks candidate elements using the task and operation type. This is a separate model from the eight-layer mutation predictor used for MiniWoB++. The target is the element in a recorded demonstration. Accuracy is measured per step.

| Split | Direct steps | MLP | GNN | Filtering steps | Recall@10 | GPT-4.1 all → top 10 | Gemini 2.5 Flash | Claude Opus 4.6 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Cross-task | 1,137 | 46.1 | 50.0 | 838 | 84.5 | 55.3 → 63.2 | 59.8 → 60.7 | 68.4 → 66.3 |
| Cross-website | 906 | 35.9 | 36.6 | 899 | 74.3 | 58.8 → 56.3 | 63.5 → 55.6 | 67.5 → 58.5 |
| Cross-domain | 3,670 | 29.5 | 30.2 | 937 | 68.9 | 58.6 → 54.1 | 61.4 → 52.9 | 70.7 → 57.7 |

All percentages above are paper values. Direct selection averages five seeds. Filtering uses one fixed GNN for all three LLMs. If the GNN drops the target, the picker cannot recover it.

### Prepare the data

Use a separate environment. NumPy 2.2.6 matches the original sort order when spatial distances or ranking scores tie. Run these commands from the repository root.

~~~bash
python3.10 -m venv .venv-mind
source .venv-mind/bin/activate
python -m pip install -c constraints-mind2web.txt -e ".[mind2web]"
~~~

The following revisions come from the cached dataset manifests. Obtain the files separately under the providers' terms. Point **MIND_TRAIN** and **MIND_TEST** at the two snapshot roots.

| Input | Hugging Face repository | Revision | Files |
|---|---|---|---|
| Training | osunlp/Mind2Web | 17ece8eb89862368edc0cc806acee6fca5163474 | **data/train/train_*.json** |
| Evaluation | osunlp/Multimodal-Mind2Web | 1b4c6a8cf9f77b7a5e0d641959935c80c4a05889 | **data/test_*.parquet** |
| Frozen encoder | sentence-transformers/all-MiniLM-L6-v2 | 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 | supply a local snapshot with **--encoder** |

Training uses all 1,009 task records with nested actions and yields 6,651 steps. The original JSON files sort lexicographically, so train_10.json comes before train_2.json. The reader loads one JSON array at a time. Arrow stream or JSONL exports with the same order also work.

Test files contain one step per record. Direct evaluation reads all 1,339, 1,019 and 4,060 raw steps in the three test splits. Filtering reads only the first 1,009 raw steps of each split before the same parsing rules. The parser keeps up to 1,200 nodes and 80 supplied candidates including the target, shuffles candidates and discards steps without a usable target in the tree.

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

The first command trains both the MLP and GNN for four epochs with seeds 0–4. The second prepares the all-candidate and top-ten prompts for the same steps, using the same demonstration history up to the previous action. It also computes recall before any LLM calls.

~~~bash
python -m webgnn.mind2web train --data data/direct --all-seeds --out runs/rankers
ranker=runs/rankers/gnn-0.pt
for split in test_task test_website test_domain; do
  python -m webgnn.mind2web prompts --data "data/filter/$split.parquet" \
    --checkpoint "$ranker" --out "runs/prompts/$split"
done
~~~

The example uses a newly trained ranker. For exact replay, set **ranker** to the archived **n8sweep_gnn_F408.pt** before running the loop. The original filtering script constructed the network before setting the training shuffle seed. The new trainer seeds initialization as well. A new seed-0 model need not match the archived checkpoint. The release accepts both formats and records the checkpoint hash in **recall.json**.

With the archived ranker we recovered 708/838, 668/899 and 646/937 targets. Re-encoding the raw steps and using the archived features gave the same ordered top ten at all 2,674 steps on CPU. We also compared both prompt variants with the original prompt code. The LLM results in the table come from the original calls.

### Optional LLM calls

Each output folder contains **requests.jsonl** (IDs and prompts) and **labels.jsonl** (local scoring information). Only the first file is needed for inference. A single candidate is selected automatically. The optional example below sends prompts to the specified endpoint. Check data permissions, model availability and cost before using it. Provide the key via OPENAI_API_KEY in the environment. Use one output file per model and split.

~~~bash
python -m pip install -c constraints-mind2web.txt -e ".[mind2web,picker]"
d=runs/prompts/test_task
python examples/answer_mind2web.py --base-url "$OPENAI_BASE_URL" --model "$MODEL" \
  --requests "$d/requests.jsonl" --out "$d/replies.jsonl"
python -m webgnn.mind2web score --labels "$d/labels.jsonl" --responses "$d/replies.jsonl"
~~~

You can also supply a local response file with one JSON object per line, containing **id** and **reply**. The original parser uses index zero when the returned index is missing or out of bounds. The score reports these cases, missed targets and incorrect choices separately. Model revisions and the serving backend can affect replies.

## MiniWoB++ (Table 4)

Use the RLVR-World environment described in the README. Supply the original MiniWoB++ HTML tree with its companion JavaScript and CSS files. Set MINIWOB_HTML to the directory containing click-button.html. Use **--chromium** to select a specific Chromium executable if needed.

~~~bash
python -m pip install -c constraints.txt -e ".[miniwob]"
python -m playwright install chromium
python -m webgnn.miniwob --html "$MINIWOB_HTML" --out runs/check-pages --smoke
~~~

The smoke test resets each of the 50 starting states and tries the first click. For the full experiment set PICKER to a local **Qwen3-4B-Instruct-2507** directory, EXPERT to the RLVR-World RL checkpoint directory and TEMPLATE to the original RLVR-World prompt JSON with a **template** field. The structural model is the seed-0 task-disjoint GNN. The example uses a new checkpoint. Supply the archived browser checkpoint for replay.

~~~bash
python -m webgnn.miniwob --html "$MINIWOB_HTML" --out runs/browser \
  --picker "$PICKER" --gnn runs/disjoint/seed0.pt --expert "$EXPERT" --template "$TEMPLATE" \
  --arms current_only rlvr_consequence main_mutation
python examples/rescore_miniwob.py runs/browser/*.json
~~~

The agent sees the same goal, page, history and candidate clicks in each condition at a given state. It can take up to eight clicks, choosing among at most 25 candidates per step. Each condition starts from the same ten tasks and seeds 1000–1004. The scorer verifies paired starts, detects missing or repeated trials and counts a success only when the final raw reward equals one. For a short test, add **--tasks click-button --seeds 1000** to both commands.

| Forecast shown to the picker | Condition | Paper successes |
|---|---|---:|
| None | current_only | 36/50 |
| RLVR-World RL expert | rlvr_consequence | 32/50 |
| Eight-layer mutation GNN | main_mutation | 37/50 |

The release scorer reproduced these counts from the 150 saved trajectories. We checked the planner prompts at all 315 decisions and ran a fresh three-condition trial on click-button. The full scores come from the saved episodes. The browser build, task files, local model versions and generation backend can affect a fresh run.

### Archived file fingerprints

Use SHA-256 to identify archived inputs if available. The repository does not redistribute model weights or benchmark files.

| Input | SHA-256 |
|---|---|
| Mind2Web filtering GNN | e8202af9bdac7e43c53b44effc516834a856669a228855610c74dabf99f5a12b |
| MiniWoB++ mutation GNN | 7aed93d39182baba1e2f5976907182ecff706fed1842ba4054f42be8e11f888e |
| RLVR-World prompt file | eb1e187d2ef449e0aa44723f6331f767c08dd745feb363e73dadd020e1486117 |
