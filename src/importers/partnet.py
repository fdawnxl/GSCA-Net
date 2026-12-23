"""Reader for the PartNet-Mobility object layout."""

import json
import xml.etree.ElementTree as ElementTree
from pathlib import Path


def locate_geometry(model_dir: Path) -> tuple[str, list[Path]]:
    objs = sorted((model_dir / "textured_objs").glob("*.obj"))
    if objs:
        return "obj", objs
    glbs = sorted(model_dir.glob("*.glb"))
    if len(glbs) == 1:
        return "glb", glbs
    raise RuntimeError(f"no supported geometry found in {model_dir}")


def load_category(model_dir: Path) -> tuple[str | None, str | None]:
    meta_path = model_dir / "meta.json"
    if not meta_path.is_file():
        return None, None
    try:
        meta = json.loads(meta_path.read_text())
    except Exception:
        return None, None
    return meta.get("model_cat"), meta.get("model_name")


def load_parts(model_dir: Path, geometry: list[Path]) -> list[dict]:
    """Origin of each merged file; list position matches the partNNN material prefix written by merge_objs."""
    known: dict[str, dict] = {}
    urdf = model_dir / "mobility.urdf"
    if urdf.is_file():
        root = ElementTree.parse(urdf).getroot()
        joints = {j.find("child").get("link"): j.get("type") for j in root.findall("joint")}
        for link in root.findall("link"):
            for visual in link.findall("visual"):
                label = visual.get("name") or ""
                name, _, part_id = label.rpartition("-")
                known[Path(visual.find("geometry/mesh").get("filename")).name] = {
                    "part_id": int(part_id) if part_id.isdigit() else None,
                    "name": name or label,
                    "link": link.get("name"),
                    "joint": joints.get(link.get("name")),
                }
    unknown = {"part_id": None, "name": None, "link": None, "joint": None}
    return [{"file": path.name, **known.get(path.name, unknown)} for path in sorted(geometry)]
