import csv

import numpy as np
import pytest

from examples.libero.router_trace import RouterTrace


def test_episode_summary_and_task_order(tmp_path):
    metadata = {"router_groups": ["language", "action"], "expert_task_ids": [5, 8, 7]}
    trace = RouterTrace(tmp_path, metadata, 8)
    first = {"router_coefficients": [[1.5, 0.5, 0], [0, 0, 0]]}
    second = {"router_coefficients": [[0, 1, 0], [1, 0, 1]]}
    trace.record(first, 0)
    trace.record(second, 5)
    trace.finish_episode(0, success=True)
    trace.record(first, 0)
    trace.finish_episode(1, success=True)
    trace.record(second, 0)
    trace.finish_episode(2, success=False)
    folder = tmp_path / "task_08"
    with (folder / "episode_000.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 12
    assert [row["expert_task_id"] for row in rows[:3]] == ["5", "8", "7"]
    assert float(rows[0]["coefficient"]) == 1.5
    assert [float(row["share_pct"]) for row in rows[:6]] == [75, 25, 0, 0, 0, 0]
    assert rows[6]["step"] == "5"
    with (folder / "summary.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 12
    assert rows[0]["success"] == "1"
    assert rows[0]["episodes"] == "2"
    assert float(rows[0]["mean_share_pct"]) == (37.5 + 75) / 2
    assert float(rows[0]["active_pct"]) == 75
    assert rows[6]["success"] == "0"
    assert float(rows[6]["mean_share_pct"]) == 0


def test_router_panel_and_validation(tmp_path):
    with pytest.raises(ValueError, match="Missing DMPEL"):
        RouterTrace(tmp_path, {}, 1)
    metadata = {"router_groups": ["vision", "language", "action", "projection"], "expert_task_ids": list(range(10))}
    trace = RouterTrace(tmp_path, metadata, 8)
    waiting = trace.panel(0)
    with pytest.raises(ValueError, match="Invalid"):
        trace.record({"router_coefficients": np.full((4, 10), np.nan)}, 0)
    with pytest.raises(ValueError, match="Invalid"):
        trace.record({"router_coefficients": np.ones((4, 5))}, 0)
    trace.record({"router_coefficients": np.eye(4, 10)}, 0)
    active = trace.panel(0)
    assert active.shape == waiting.shape
    assert not np.array_equal(active, waiting)
