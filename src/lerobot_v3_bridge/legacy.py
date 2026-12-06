"""Readers for the v2.x JSON Lines metadata files (no external deps)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .constants import (
    LEGACY_EPISODES_PATH,
    LEGACY_EPISODES_STATS_PATH,
    LEGACY_TASKS_PATH,
)
from .stats import cast_stats_to_numpy


def load_jsonlines(fpath: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with open(fpath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def legacy_load_episodes(root: Path) -> dict[int, dict[str, Any]]:
    """meta/episodes.jsonl -> {episode_index: {"episode_index", "tasks", "length"}}"""
    items = load_jsonlines(root / LEGACY_EPISODES_PATH)
    return {item["episode_index"]: item for item in sorted(items, key=lambda x: x["episode_index"])}


def legacy_load_episodes_stats(root: Path) -> dict[int, dict[str, dict]]:
    """meta/episodes_stats.jsonl -> {episode_index: {feature: {stat: np.ndarray}}}"""
    items = load_jsonlines(root / LEGACY_EPISODES_STATS_PATH)
    return {
        item["episode_index"]: cast_stats_to_numpy(item["stats"])
        for item in sorted(items, key=lambda x: x["episode_index"])
    }


def legacy_has_episodes_stats(root: Path) -> bool:
    return (root / LEGACY_EPISODES_STATS_PATH).exists()


def legacy_load_tasks(root: Path) -> tuple[dict[int, str], dict[str, int]]:
    """meta/tasks.jsonl -> ({task_index: task}, {task: task_index})"""
    items = load_jsonlines(root / LEGACY_TASKS_PATH)
    tasks = {item["task_index"]: item["task"] for item in sorted(items, key=lambda x: x["task_index"])}
    task_to_task_index = {task: idx for idx, task in tasks.items()}
    return tasks, task_to_task_index
