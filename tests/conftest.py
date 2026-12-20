"""Tiny invented pages keep the tests offline and independent of any benchmark."""
import numpy as np
import pytest

TREE = "[1] RootWebArea 'Draft'\n\t[2] textbox 'Title' focused: True\n\t[3] textbox 'Body'\n\t[4] button 'Preview'"


@pytest.fixture
def encoder():
    def embed(texts):
        x = np.zeros((len(texts), 384), dtype=np.float32)
        for i, text in enumerate(texts):
            x[i, 0] = len(text) / 100.0
        return x

    return embed


@pytest.fixture
def row():
    return {
        "row": 0,
        "task_id": 0,
        "question": f"CURRENT OBSERVATION:\n{TREE}\nCURRENT ACTION: click [3]",
        "reward_model": {
            "ground_truth": "New items:\n[5] heading 'Preview'\n[6] text 'Hi'\n\n"
            "Deleted items:\nNone\n\nUpdated items:\n[2] textbox 'Title'\n[3] textbox 'Body' focused: True"
        },
    }
