# Input format and splits

## Parquet schema

Each row represents one transition. The reader uses only these fields.

| Column | Contents |
|---|---|
| task_id | Integer task identifier used for splitting |
| question | String containing CURRENT OBSERVATION and CURRENT ACTION |
| reward_model | Struct with a ground_truth string containing three edit lists |

For example, the observation may describe a form with two fields. The indentation below uses tab characters.

~~~text
CURRENT OBSERVATION:
[1] RootWebArea 'Draft'
	[2] textbox 'Title' focused: True
	[3] textbox 'Body'
CURRENT ACTION: click [3]
~~~

The following reference moves focus from Title to Body.

~~~text
New items:
None

Deleted items:
None

Updated items:
[2] textbox 'Title'
[3] textbox 'Body' focused: True
~~~

The training parser reads bracketed target IDs. It appends a typed payload only when the training pattern extracts it. In the JSON prediction interface, pass an explicit **text** field for a type action. Each inference input needs a tree and an ordered list of actions. Each action has an integer **id** and an **op** of click, type or select.

## Split checks

Run the **splits** command in the README before training. The following are counts of transitions after the input tree size filter. The final column counts distinct tasks in the evaluation subset.

| Split | Training | Evaluation | With a modification or deletion | Evaluation tasks |
|---|---:|---:|---:|---:|
| official | 6,118 | 71 | 55 | 66 |
| disjoint | 5,175 | 71 | 55 | 66 |
| heldout | 4,324 | 1,439 | 1,439 | 171 |

The official split contains ten exact input and reference pairs in both training and test. The disjoint split excludes training transitions for every task in the raw test file before filtering test inputs with fewer than three nodes. This removes 943 training transitions.

The heldout split uses the filtered training file. Sort the 636 task IDs and shuffle them with NumPy default_rng(0). Reserve the first 190 tasks. Of the 1,794 reserved transitions, 1,439 modify or delete at least one input node. We evaluate that subset.

## Features

Each input node combines a 30-way role indicator, a 384-dimensional embedding of the first 160 characters of its entry, normalized depth and 13 state features. A shared 384-dimensional action vector brings the total to 812. The target also receives a learned operation embedding. The frozen encoder sees at most 60 characters each of the target name and any extracted typed text. The tree supplies parent, child and adjacent sibling edges.

The encoder caches text vectors in memory for the current process. The loader builds the graphs in memory once for training and reuses them across epochs. Avoid committing raw pages, predictions or checkpoints.
