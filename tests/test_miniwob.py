from types import SimpleNamespace

import pytest

from webgnn.miniwob import ARMS, episode, forecast_prompt, parse_expert, success, summarize


class Trial:
    goal = "Open preview"
    initial_hash = "example"
    page = SimpleNamespace(url="local-page")

    def observe(self):
        return "[1] button 'Preview'", [], [dict(id=1, line="[1] button 'Preview'")]

    def step(self, action):
        return {"raw": 1, "done": True, "reward": 0.95}, None


def test_raw_reward_and_pairs():
    rows = [
        dict(
            task="t",
            seed=0,
            goal="goal",
            initial_hash="page",
            arm=arm,
            steps=[{"status": {"reward": 0.5, "raw": raw}}],
        )
        for arm, raw in zip(ARMS, [1, 0.5, 0])
    ]
    totals = summarize(rows, tasks=["t"], seeds=[0])
    assert totals["successes"] == dict(zip(ARMS, [1, 0, 0]))
    with pytest.raises(ValueError, match="Missing"):
        summarize(rows[:-1], tasks=["t"], seeds=[0])
    with pytest.raises(ValueError, match="repeated"):
        summarize(rows + [rows[0]], tasks=["t"], seeds=[0])
    rows[-1]["initial_hash"] = "other"
    with pytest.raises(ValueError, match="Mismatched"):
        summarize(rows, tasks=["t"], seeds=[0])
    with pytest.raises(ValueError, match="Duplicate"):
        summarize(rows, tasks=["t"], seeds=[0, 0])


def test_click_and_invalid_choice():
    def picker(prompts, limit):
        assert limit == 48 and "Predicted effects" not in prompts[0]
        return ['{"index":0}']

    ok = episode(Trial(), "test", 1, "current_only", picker)
    assert success(ok)
    invalid = episode(Trial(), "test", 1, "current_only", lambda *_: ['{"index":3}'])
    assert invalid["failure"] == "invalid_choice" and not success(invalid)


def test_expert_decode():
    env = Trial()
    tree, _, clicks = env.observe()

    def generate(prompts, limit):
        assert limit == 2048 and "click [1]" in prompts[0]
        return ["New items:\n[2] heading 'Hi'\nDeleted items:\nNone\nUpdated items:\nNone"]

    s = forecast_prompt(
        "rlvr_consequence", env, tree, clicks, [], expert=(generate, "{current_action}")
    )
    assert "Action 0: new: [2] heading" in s
    assert not parse_expert("New items:\nNone\nDeleted items:\nNone\nUpdated items:\nNone")
    assert parse_expert("wrong format")[0]["label"] == "unavailable"
