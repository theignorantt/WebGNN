# WebGNN

**Structural-Content Decoupled Graph Neural Network for Efficient Web Agent World Modeling**

Jiayuan Zhang, Zhangcheng Wang, Kaiquan Chen, Juncheng Hu, Zhenji Li, Guotao Liang, Rijie Zeng, Jing Zhang

Given the current webpage and a candidate action, WebGNN predicts which existing DOM elements will change or disappear, and a parallel head predicts updated values for 26 accessibility attributes. An agent can evaluate multiple candidate clicks in one batched forward pass before acting in the browser.

## Experiment coverage

This release implements:
- **RLVR-World DOM mutation prediction** ([docs/experiments.md](docs/experiments.md)): official and task-disjoint splits (Table 1a), unseen-task evaluation (Table 1b), matched structural–content factorization controls (Tables 5a and 5b), and DOM edge ablations (Table 6b).
- **Web agent evaluations** ([docs/agents.md](docs/agents.md)): Mind2Web element ranking and top-10 candidate filtering (Table 2), and closed-loop MiniWoB++ click selection (Table 4).

External LLM baseline fine-tuning, the Table 6a backbone ablation, latency profiling scripts (Table 3), and Appendix B.4 (WebWorldData) are outside the current release.

## Install and test

WebGNN supports Python 3.10 or newer. The CPU validation constraints in [constraints.txt](constraints.txt) were tested with Python 3.11 (use Python 3.10 with [constraints-mind2web.txt](constraints-mind2web.txt) for exact Mind2Web tie-order replay). The offline test suite uses synthetic pages and a deterministic stub encoder; it requires no checkpoints, API keys, or benchmark files.

~~~bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints.txt -e ".[test]"
python -m pytest -q
python -m webgnn --help
~~~

For GPU execution, install a PyTorch build matching your CUDA version before installing the package.

## Prepare the data

Place the RLVR-World training and test files in a local directory as **train.parquet** and **test.parquet** (from **thuml/webarena-world-model-cot**). The [data guide](docs/data.md) describes the required columns, tree format, and split checks. Obtain the dataset separately under the provider's terms.

~~~bash
python -m webgnn splits --data data/rlvr
~~~

This check inspects the Parquet files without loading a text encoder. Model commands use **sentence-transformers/all-MiniLM-L6-v2** (or a local snapshot passed via **--encoder**).

## Train and evaluate

Train the six-layer model with both structural and attribute heads, then evaluate the saved checkpoint:

~~~bash
python -m webgnn train --data data/rlvr --protocol full --out runs/full
python -m webgnn evaluate --data data/rlvr --checkpoint runs/full/seed0.pt
~~~

Each training run writes a new directory containing the configuration, final weights, and aggregate metrics. By default it trains seed 0; add **--all-seeds** for the full multi-seed schedule, **--epochs 1** for a quick smoke run, or **--device cpu** for CPU execution.

To run the task-disjoint overlap check (eight-layer structural model excluding all official test tasks from training):

~~~bash
python examples/check_disjoint.py --data data/rlvr
python -m webgnn train --data data/rlvr --protocol disjoint --all-seeds --out runs/disjoint
python examples/check_disjoint.py runs/disjoint
~~~

The paper reports a mean structural F1 of **0.842** across three seeds on this split. The first command verifies the dataset files, row order, class counts, initial weights, and shuffle schedule before training; the last validates the completed run and reports measured scores. See the [reproduction notes](docs/experiments.md#reproducing-the-task-overlap-check) for reference checks and run-to-run variation.

## Compare actions on one page

The [example page](examples/page.json) defines a small accessibility tree and three candidate actions. After training the full model, run:

~~~bash
python -m webgnn predict --input examples/page.json --checkpoint runs/full/seed0.pt
~~~

Each output lists the input nodes predicted to change along with the predicted edit lists (attribute updates and deletions of existing nodes; the addition list remains empty while Full F1 still scores additions).

To build a click-selection prompt with or without structural forecasts locally:

~~~bash
python examples/planner.py --checkpoint runs/disjoint/seed0.pt
~~~

## Run the agent experiments

See [docs/agents.md](docs/agents.md) for Mind2Web (Table 2) and MiniWoB++ (Table 4) data layouts, optional dependencies, and commands.

## Citation

If you find this repository useful in your research, please cite:

~~~bibtex
@misc{zhang2026webgnn,
  title  = {Structural-Content Decoupled Graph Neural Network for Efficient Web Agent World Modeling},
  author = {Zhang, Jiayuan and Wang, Zhangcheng and Chen, Kaiquan and Hu, Juncheng and Li, Zhenji and Liang, Guotao and Zeng, Rijie and Zhang, Jing},
  year   = {2026},
  url    = {https://github.com/theignorantt/WebGNN}
}
~~~

## License

This repository's source code is released under the [MIT License](LICENSE). Third-party benchmarks, browser tasks, pretrained models, and external datasets remain subject to their respective licenses and terms of use. Keep local runs, datasets, and credentials out of version control.
