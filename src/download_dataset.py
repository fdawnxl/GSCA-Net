import argparse
import shutil
import sys
import tempfile
import zipfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from common.workspace import timestamp, write_manifest

REPO_TYPE = "dataset"


def download_file(repo_id: str, filename: str, staging: Path, retries: int, token: str | None) -> Path:
    last_exc: Exception | None = None
    for _ in range(max(1, retries)):
        try:
            return Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename=filename,
                    repo_type=REPO_TYPE,
                    local_dir=str(staging),
                    token=token,
                )
            )
        except Exception as exc:
            last_exc = exc
    raise last_exc  # type: ignore[misc]


def check_members(members: list[str], out_root: Path, archive_name: str) -> None:
    for member in members:
        dest = (out_root / member).resolve()
        if not dest.is_relative_to(out_root):
            raise RuntimeError(f"unsafe path in {archive_name}: {member}")


def flatten_single_dir(out_dir: Path) -> None:
    entries = list(out_dir.iterdir())
    if len(entries) == 1 and entries[0].is_dir():
        nested = entries[0]
        for item in nested.iterdir():
            shutil.move(str(item), out_dir / item.name)
        nested.rmdir()


def fetch_object_zips(args: argparse.Namespace, staging: Path) -> list[str]:
    repo_id = "sapien-sim/PartNetMobility"
    names = sorted(f for f in HfApi().list_repo_files(repo_id, repo_type=REPO_TYPE) if f.endswith(".zip"))
    if args.objects:
        wanted = {f"{o.strip()}.zip" for o in args.objects.split(",") if o.strip()}
        missing = wanted - set(names)
        if missing:
            raise ValueError(f"object ids not found in {repo_id}: {sorted(missing)}")
        names = sorted(wanted)
    if args.limit is not None:
        names = names[: args.limit]
    if not names:
        return []

    failures: list[tuple[str, str]] = []
    processed = 0

    def download(name: str) -> str:
        nonlocal processed
        download_file(repo_id, name, staging, args.retries, args.token)
        processed += 1
        if processed % 50 == 0 or processed == len(names):
            print(f"progress: {processed}/{len(names)}")
        return name

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download, name): name for name in names}
        for future in as_completed(futures):
            name = futures[future]
            try:
                future.result()
            except Exception as exc:
                failures.append((name, str(exc)))
                print(f"[failed] {name}: {exc}", file=sys.stderr)
    if failures:
        failed_names = ", ".join(n for n, _ in failures[:20])
        raise RuntimeError(f"{len(failures)}/{len(names)} downloads failed: {failed_names} | {failures[0][1]}")
    return [Path(n).stem for n in names]


def extract_object_zips(args: argparse.Namespace, staging: Path, target: Path) -> list[str]:
    object_ids = [p.stem for p in sorted(staging.glob("*.zip"))]
    for zip_path in sorted(staging.glob("*.zip")):
        model_id = zip_path.stem
        out_dir = target / model_id
        out_dir.mkdir(parents=True, exist_ok=True)
        out_root = out_dir.resolve()
        with zipfile.ZipFile(zip_path) as zf:
            check_members(zf.namelist(), out_root, zip_path.name)
            zf.extractall(out_dir)
        flatten_single_dir(out_dir)
        zip_path.unlink()
    return object_ids


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    source: dict
    postprocess: str
    objects_dir: str
    supports_subset: bool
    fetch: Callable[[argparse.Namespace, Path], list[str]]
    process: Callable[[argparse.Namespace, Path, Path], list[str]]


SPECS = {
    spec.name: spec
    for spec in [
        DatasetSpec(
            name="partnet-mobility",
            source={
                "type": "hf_object_zips",
                "repo_id": "sapien-sim/PartNetMobility",
            },
            postprocess="extract_object_zips",
            objects_dir=".",
            supports_subset=True,
            fetch=fetch_object_zips,
            process=extract_object_zips,
        ),
    ]
}


def write_dataset_manifest(target: Path, spec: DatasetSpec, args: argparse.Namespace, object_ids: list[str]) -> None:
    manifest = {
        "schema_version": 1,
        "dataset": spec.name,
        "source": spec.source,
        "postprocess": spec.postprocess,
        "params": {"limit": args.limit, "objects": args.objects} if spec.supports_subset else {},
        "fetched_at": timestamp(),
        "object_count": len(object_ids),
        "object_ids": object_ids,
        "objects_dir": spec.objects_dir,
    }
    write_manifest(target, manifest)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download a dataset into <root>/<dataset>/. The dataset name selects the "
        "download method and postprocess method and names the subdirectory.",
    )
    parser.add_argument("--root", type=Path, required=True, help="dataset root directory")
    parser.add_argument(
        "--dataset",
        required=True,
        choices=sorted(SPECS),
        help="dataset spec; decides download method, postprocess method, and subdirectory name",
    )
    parser.add_argument("--limit", type=int, default=None, help="download only the first N objects (where supported)")
    parser.add_argument(
        "--objects",
        type=str,
        default=None,
        help="comma-separated object ids to download, e.g. 100013,100015 (where supported)",
    )
    parser.add_argument("--token", type=str, default=None, help="HuggingFace access token (or set HF_TOKEN)")
    parser.add_argument("--workers", type=int, default=8, help="parallel download workers")
    parser.add_argument("--retries", type=int, default=5, help="per-file download retries")
    args = parser.parse_args()

    spec = SPECS[args.dataset]
    if not spec.supports_subset and (args.limit is not None or args.objects is not None):
        print(f"note: --limit/--objects are ignored for {spec.name}", file=sys.stderr)
        args.limit = None
        args.objects = None

    args.root.mkdir(parents=True, exist_ok=True)
    target = args.root / spec.name
    target.mkdir(parents=True, exist_ok=True)
    print(f"dataset: {spec.name} | root: {args.root}", flush=True)

    staging = Path(tempfile.mkdtemp(dir=args.root, prefix=f".{spec.name}-staging-"))
    try:
        artifacts = spec.fetch(args, staging)
        if not artifacts:
            print("nothing to download", file=sys.stderr)
            return
        object_ids = spec.process(args, staging, target)
    except Exception as exc:
        print(f"[failed] {exc}", file=sys.stderr)
        if "401" in str(exc) or "gated" in str(exc).lower():
            print(
                "hint: the repo may be gated. Request access at "
                f"https://huggingface.co/datasets/{spec.source['repo_id']} , then run `hf auth login` "
                "or pass --token / set HF_TOKEN.",
                file=sys.stderr,
            )
        sys.exit(1)
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    write_dataset_manifest(target, spec, args, object_ids)
    print(f"finished: {len(object_ids)} objects -> {target}")


if __name__ == "__main__":
    main()
