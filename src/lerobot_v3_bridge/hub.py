"""Hugging Face Hub download/upload helpers (all free-tier operations)."""

from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

from .constants import V30


def download_dataset(repo_id: str, revision: str | None, local_dir: str | Path) -> Path:
    """Download a dataset repo snapshot into ``local_dir``."""
    path = snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        revision=revision,
        local_dir=str(local_dir),
    )
    return Path(path)


def push_dataset(
    local_dir: str | Path,
    repo_id: str,
    private: bool = False,
    commit_message: str = "Convert dataset to LeRobot v3.0 with lerobot-v3-bridge",
) -> str:
    """Upload a converted dataset folder and tag the revision ``v3.0``.

    Auth: ``HF_TOKEN`` env var, or an existing ``huggingface-cli login``.
    Returns the repo URL.
    """
    token = os.environ.get("HF_TOKEN") or None
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(local_dir),
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=commit_message,
    )
    api.create_tag(repo_id=repo_id, tag=V30, repo_type="dataset")
    return f"https://huggingface.co/datasets/{repo_id}"
