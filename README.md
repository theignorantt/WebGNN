# WebGNN

**Structural-Content Decoupled Graph Neural Network for Efficient Web Agent World Modeling**

Given the current page and a candidate action, WebGNN predicts which existing elements will change or disappear. A second head can also predict new values for 26 attributes. An agent can use these one-step predictions to compare clicks before executing one in the browser.

The [mutation experiments](docs/experiments.md) cover RLVR-World, the matched GNN controls and the edge ablations. The [agent experiments](docs/agents.md) cover both parts of Mind2Web Table 2 and the three MiniWoB++ conditions in Table 4. Mind2Web trains a separate element selector. MiniWoB++ feeds the mutation model's forecasts to a click planner.

## Install and test

Use Python 3.10 or newer. The tests use small invented pages and a deterministic stand-in for the sentence encoder. They need no checkpoints, API keys or benchmark files.

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints.txt -e ".[test]"
python -m pytest -q
python -m webgnn --help
~~~

The [tested versions](constraints.txt) describe the environment used for the CPU checks. For an existing PyTorch installation, select the build appropriate for your hardware.

## Prepare the data

Place the RLVR-World training and test files in a local directory as **train.parquet** and **test.parquet**. The experiments use the WebArena world model data identified as **thuml/webarena-world-model-cot** in the original project. The [data guide](docs/data.md) describes the required columns, tree format and split checks. Obtain the data separately under the provider's terms.

~~~bash
python -m webgnn splits --data data/rlvr
~~~

This check reads the Parquet files without loading a text encoder. Model commands use **sentence-transformers/all-MiniLM-L6-v2**. They can obtain the encoder on first use. To use local files, pass the encoder directory via **--encoder**.

## Train and evaluate

Train the six-layer model with the structural and attribute heads, then evaluate the saved weights.

~~~bash
python -m webgnn train --data data/rlvr --protocol full --out runs/full
python -m webgnn evaluate --data data/rlvr --checkpoint runs/full/seed0.pt
~~~

Each training command writes a new directory with the schedule, the final weights and aggregate scores. By default it uses seed 0. Add **--all-seeds** to run the full schedule, or **--epochs 1** for a development run. The command selects CUDA when available. Pass **--device cpu** for CPU execution.

To train the eight-layer structural model while excluding training examples from official test tasks, use the following command.

~~~bash
python examples/check_disjoint.py --data data/rlvr
python -m webgnn train --data data/rlvr --protocol disjoint --all-seeds --out runs/disjoint
python examples/check_disjoint.py runs/disjoint
~~~

The paper reports **0.842 structural F1** for this check. The first command verifies the original files, row order, class counts, initial weights and the full shuffle schedule before training. The last one checks the new run and reports its measured scores. See the [replication notes](docs/experiments.md#reproducing-the-task-overlap-check) for the difference between the paper and a later run.

## Compare actions on one page

The [example page](examples/page.json) specifies an accessibility tree and three candidate actions. Run this command after training the full model.

~~~bash
python -m webgnn predict --input examples/page.json --checkpoint runs/full/seed0.pt
~~~

Each output lists the input nodes predicted to change. The full model also returns three edit lists. It can update attributes and delete existing nodes. It keeps their names and returns an empty addition list. The full F1 metric still evaluates additions.

For a click planner, [examples/planner.py](examples/planner.py) builds the input with or without structural forecasts. It prints the prompt locally.

~~~bash
python examples/planner.py --checkpoint runs/disjoint/seed0.pt
~~~

## Run the agent experiments

See the [Mind2Web and MiniWoB++ instructions](docs/agents.md) for the data layout, optional dependencies and commands. The examples include an optional API client for Mind2Web and an offline scorer for saved browser episodes.

This repository contains code and synthetic examples. Obtain the datasets, browser tasks, language models and model weights separately. Keep local runs and credentials out of version control.
