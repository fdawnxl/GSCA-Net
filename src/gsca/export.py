import json
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import quoteattr

import numpy as np
from scipy.spatial import ConvexHull, QhullError


@dataclass(frozen=True)
class Hull:
    vertices: np.ndarray
    faces: np.ndarray
    volume: float
    existence: float
    confidence: float
    support: int


def build_hull(points: np.ndarray, existence: float, confidence: float, support: int) -> Hull | None:
    try:
        hull = ConvexHull(points)
    except QhullError:
        return None
    remap = np.full(len(points), -1)
    remap[hull.vertices] = np.arange(len(hull.vertices))
    faces = remap[hull.simplices]
    vertices = points[hull.vertices]
    corners = vertices[faces]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    flipped = np.einsum("ij,ij->i", normals, hull.equations[:, :3]) < 0
    faces[flipped] = faces[flipped][:, ::-1]
    return Hull(vertices, faces, float(hull.volume), existence, confidence, support)


def _obj_text(hulls: list[Hull], first: int = 0) -> str:
    lines, offset = [], 1
    for number, hull in enumerate(hulls, start=first):
        lines.append(f"o hull_{number:03d}")
        lines += [f"v {x:.8g} {y:.8g} {z:.8g}" for x, y, z in hull.vertices]
        lines += [f"f {a} {b} {c}" for a, b, c in hull.faces + offset]
        offset += len(hull.vertices)
    return "\n".join(lines) + "\n"


def export_collider(hulls: list[Hull], out_dir: Path, name: str = "collider") -> None:
    if not hulls:
        raise ValueError("no valid hulls to export")
    out_dir = Path(out_dir)
    parts = out_dir / "hulls"
    parts.mkdir(parents=True, exist_ok=True)
    for stale in parts.glob("hull_*.obj"):
        stale.unlink()
    files = [f"hulls/hull_{number:03d}.obj" for number in range(len(hulls))]
    for number, (file, hull) in enumerate(zip(files, hulls)):
        (out_dir / file).write_text(_obj_text([hull], number))
    (out_dir / "collider.obj").write_text(_obj_text(hulls))

    title = quoteattr(name)
    collisions = "\n".join(
        f'    <collision><geometry><mesh filename="{file}"/></geometry></collision>' for file in files
    )
    (out_dir / "collider.urdf").write_text(
        f'<?xml version="1.0"?>\n<robot name={title}>\n  <link name="base">\n{collisions}\n  </link>\n</robot>\n'
    )
    assets = "\n".join(f'    <mesh name="hull_{n:03d}" file="{file}"/>' for n, file in enumerate(files))
    geoms = "\n".join(f'      <geom type="mesh" mesh="hull_{n:03d}"/>' for n in range(len(files)))
    (out_dir / "collider.xml").write_text(
        f"<mujoco model={title}>\n  <asset>\n{assets}\n  </asset>\n  <worldbody>\n"
        f'    <body name="base">\n      <freejoint/>\n{geoms}\n    </body>\n  </worldbody>\n</mujoco>\n'
    )
    summary = [
        {
            "file": file,
            "vertices": len(hull.vertices),
            "volume": hull.volume,
            "existence": hull.existence,
            "confidence": hull.confidence,
            "supporting_gaussians": hull.support,
        }
        for file, hull in zip(files, hulls)
    ]
    (out_dir / "collider.json").write_text(json.dumps({"schema_version": 1, "hulls": summary}, indent=2) + "\n")
