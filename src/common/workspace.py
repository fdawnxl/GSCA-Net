"""On-disk layout shared by every stage: one directory per model, named by its hash and described by a manifest."""

import json
import os
import random
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

MANIFEST_NAME = "manifest.json"
MODEL_FILES = {"obj": "model.obj", "glb": "model.glb"}


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_manifest(directory: Path) -> dict | None:
    try:
        manifest = json.loads((directory / MANIFEST_NAME).read_text())
    except (OSError, ValueError):
        return None
    return manifest if isinstance(manifest, dict) else None


def write_manifest(directory: Path, manifest: dict) -> None:
    (directory / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n")


def load_model_manifest(model_dir: Path) -> dict:
    manifest = read_manifest(model_dir)
    if manifest is None:
        raise RuntimeError(f"missing or unreadable {MANIFEST_NAME} in {model_dir}")
    model_format = manifest.get("format")
    if manifest.get("hash") != model_dir.name or model_format not in MODEL_FILES:
        raise RuntimeError(f"invalid workspace manifest in {model_dir}")
    if not (model_dir / MODEL_FILES[model_format]).is_file():
        raise RuntimeError(f"missing model file in {model_dir}")
    return manifest


def list_models(workspace: Path) -> list[str]:
    return sorted(
        path.name for path in workspace.iterdir() if not path.name.startswith(".") and (path / MANIFEST_NAME).is_file()
    )


def parse_model_list(text: str, known: list[str]) -> list[str]:
    picked = [name.strip() for name in text.split(",") if name.strip()]
    unknown = [name for name in picked if name not in known]
    if unknown:
        raise ValueError(f"unknown model hashes: {', '.join(unknown)}")
    if not picked:
        raise ValueError("empty model list")
    return picked


def sample_models(known: list[str], ratio: float | None, count: int | None, seed: int) -> list[str]:
    if ratio is not None:
        if not 0 < ratio <= 1:
            raise ValueError("--ratio must be in (0, 1]")
        count = max(1, round(len(known) * ratio))
    elif count is None:
        return known
    elif not 1 <= count <= len(known):
        raise ValueError(f"--count must be in [1, {len(known)}]")
    return known if count == len(known) else sorted(random.Random(seed).sample(known, count))


@contextmanager
def replace_directory(target: Path) -> Iterator[Path]:
    """Yield a staging directory that takes the place of target only if the block succeeds."""
    staging = target.parent / f".tmp-{target.name}-{os.getpid()}"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    try:
        yield staging
        if target.exists():
            shutil.rmtree(target)
        staging.rename(target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
