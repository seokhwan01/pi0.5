"""Per-chunk DMPEL routing diagnostics for the LIBERO rollout client."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

GROUP_LABELS = {"vision": "SigLIP", "language": "Gemma", "action": "Action Expert", "projection": "Projection"}


class RouterTrace:
    def __init__(self, root, metadata, task_id):
        self.groups = metadata.get("router_groups", [])
        self.experts = metadata.get("expert_task_ids", [])
        if not self.groups or not self.experts:
            raise ValueError("Missing DMPEL metadata. Start the server with --policy.router-trace.")
        if task_id not in self.experts or len(set(self.experts)) != len(self.experts):
            raise ValueError("Evaluation task and DMPEL expert order disagree")
        self.task_id = task_id
        self.directory = Path(root) / f"task_{task_id:02d}"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.samples = []
        self.outcomes = {True: [], False: []}

    def record(self, result, step):
        raw = np.asarray(result["router_coefficients"], dtype=np.float64)
        if raw.shape != (len(self.groups), len(self.experts)) or not np.isfinite(raw).all() or (raw < 0).any():
            raise ValueError("Invalid DMPEL router coefficients")
        total = raw.sum(axis=1, keepdims=True)
        pct = np.divide(raw * 100, total, out=np.zeros_like(raw), where=total > 0)
        self.samples.append((step, raw, pct))

    def _rows(self, values):
        for group_idx, group in enumerate(self.groups):
            for expert, task_id in enumerate(self.experts):
                yield [group, expert, task_id, *values[:, group_idx, expert]]

    def finish_episode(self, episode, success):
        if not self.samples:
            raise ValueError("No DMPEL inference requests recorded for episode")
        fields = ["group", "expert", "expert_task_id"]
        with (self.directory / f"episode_{episode:03d}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["task_id", "episode", "success", "step", *fields, "coefficient", "share_pct"])
            for step, raw, pct in self.samples:
                for row in self._rows(np.stack([raw, pct])):
                    writer.writerow([self.task_id, episode, int(success), step, *row])

        # Give each episode equal weight even when failed rollouts last longer.
        values = np.array([[raw, pct, (raw > 0) * 100] for _, raw, pct in self.samples])
        self.outcomes[bool(success)].append(values.mean(axis=0))
        self.samples.clear()
        with (self.directory / "summary.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                ["task_id", "success", "episodes", *fields, "mean_coefficient", "mean_share_pct", "active_pct"]
            )
            for outcome, episodes in self.outcomes.items():
                if episodes:
                    for row in self._rows(np.mean(episodes, axis=0)):
                        writer.writerow([self.task_id, int(outcome), len(episodes), *row])

    def panel(self, episode):
        """Build an RGB panel only when a new chunk arrives or an episode starts."""
        import cv2

        width = max(680, 164 + 98 * len(self.experts))
        canvas = np.full((640, width, 3), (16, 23, 35), np.uint8)
        ink, muted, accent = (241, 245, 251), (162, 180, 203), (87, 224, 189)
        colors = [(93, 205, 246), (169, 152, 255), (255, 183, 98), (87, 224, 189)]
        font = cv2.FONT_HERSHEY_SIMPLEX

        def text(label, x, y, scale=0.5, color=ink, *, center=False, weight=1):
            if center:
                x -= cv2.getTextSize(label, font, scale, weight)[0][0] // 2
            cv2.putText(canvas, label, (x, y), font, scale, color, weight, cv2.LINE_AA)

        text("DMPEL", 24, 40, 0.83, accent, weight=2)
        text("Router weights", 132, 40, 0.75, weight=2)
        text(f"Task {self.task_id}   /   Trial {episode + 1}", width - 191, 39, 0.57)
        if not self.samples:
            text("Waiting for first prediction...", width // 2, 320, 0.67, muted, center=True)
            return canvas

        step, raw, pct = self.samples[-1]
        text(f"Query step {step}    /    Group share (%) above each bar, raw weight below", 24, 77, 0.47, muted)
        cell = (width - 164) // len(self.experts)
        height = 430 // len(self.groups)
        for e, task in enumerate(self.experts):
            left = 146 + cell * e
            cx = left + cell // 2
            if task == self.task_id:
                canvas[98:595, left + 2 : left + cell - 2] = (25, 53, 60)
            text(f"E{e}", cx, 124, 0.6, ink, center=True, weight=2)
            text(f"Task {task}", cx, 146, 0.47, accent if task == self.task_id else muted, center=True)

        for i, group in enumerate(self.groups):
            color = colors[i]
            y = 162 + i * height
            canvas[y, 20:-20] = (51, 65, 82)
            y += height // 2
            text(GROUP_LABELS[group], 20, y + 5, 0.57, color)
            for e, value in enumerate(raw[i]):
                cx = 146 + e * cell + cell // 2
                length = cell - 24
                start = cx - length // 2
                canvas[y - 3 : y + 5, start : start + length] = (48, 64, 82)
                canvas[y - 3 : y + 5, start : start + round(length * pct[i, e] / 100)] = color
                text(f"{pct[i, e]:.1f}%", cx, y - 15, 0.62, ink if value else muted, center=True)
                text(f"{value:.4f}", cx, y + 29, 0.49, muted, center=True)
        text("Highlighted column = expert added for the evaluation task", 24, 621, 0.47, accent)
        return canvas
