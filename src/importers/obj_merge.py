"""Merge the per-part OBJ files of one object into a single model with collision-free material and texture names."""

import re
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_MATERIAL = ["Kd 0.8 0.8 0.8"]


@dataclass
class MergedObj:
    obj_bytes: bytes = b""
    materials: dict[str, list[str]] = field(default_factory=dict)
    material_order: list[str] = field(default_factory=list)
    texture_files: dict[str, bytes] = field(default_factory=dict)


def parse_obj(path: Path) -> dict:
    verts: list[str] = []
    vts: list[str] = []
    vns: list[str] = []
    faces: list[tuple[str | None, list[tuple[int, int | None, int | None]]]] = []
    mtllibs: list[str] = []
    mat: str | None = None
    for line in path.read_text(errors="replace").splitlines():
        parts = line.strip().split(maxsplit=1)
        if not parts:
            continue
        key = parts[0]
        rest = parts[1] if len(parts) > 1 else ""
        if key == "v":
            verts.append(rest)
        elif key == "vt":
            vts.append(rest)
        elif key == "vn":
            vns.append(rest)
        elif key == "mtllib":
            mtllibs.extend(rest.split())
        elif key == "usemtl":
            mat = rest
        elif key == "f":
            corners = []
            for tok in rest.split():
                comps = tok.split("/")
                vi = int(comps[0])
                vti = int(comps[1]) if len(comps) > 1 and comps[1] else None
                vni = int(comps[2]) if len(comps) > 2 and comps[2] else None
                if vi < 0:
                    vi = len(verts) + vi + 1
                if vti is not None and vti < 0:
                    vti = len(vts) + vti + 1
                if vni is not None and vni < 0:
                    vni = len(vns) + vni + 1
                corners.append((vi, vti, vni))
            faces.append((mat, corners))
    return {"verts": verts, "vts": vts, "vns": vns, "faces": faces, "mtllibs": mtllibs}


def parse_mtl(path: Path) -> dict[str, list[str]]:
    mats: dict[str, list[str]] = {}
    cur: str | None = None
    for line in path.read_text(errors="replace").splitlines():
        stripped = line.strip()
        parts = stripped.split(maxsplit=1)
        if not parts:
            continue
        if parts[0] == "newmtl":
            cur = parts[1] if len(parts) > 1 else ""
            mats.setdefault(cur, [])
        elif cur is not None:
            mats[cur].append(stripped)
    return mats


def sanitize(name: str) -> str:
    return re.sub(r"\W+", "_", name).strip("_") or "material"


def local_texture_name(basename: str, taken: dict[str, bytes]) -> str:
    if basename not in taken:
        return basename
    stem, dot, ext = basename.partition(".")
    k = 1
    while f"{stem}_{k}{dot}{ext}" in taken:
        k += 1
    return f"{stem}_{k}{dot}{ext}"


def rewrite_map_line(line: str, mtl_dir: Path, taken: dict[str, bytes]) -> str:
    toks = line.split()
    src = mtl_dir / toks[-1]
    base = Path(toks[-1]).name
    if src.is_file():
        local = local_texture_name(base, taken)
        if local not in taken:
            taken[local] = src.read_bytes()
    else:
        local = base
    toks[-1] = local
    return " ".join(toks)


def is_textured(lines: list[str]) -> bool:
    return any(line.split(maxsplit=1)[0] == "map_Kd" for line in lines)


def materials_without_usable_uvs(data: dict, mtl_mats: dict[str, list[str]]) -> set[str | None]:
    """Untextured materials whose faces mostly map to a single texture point, so a texture would look flat."""
    total: dict[str | None, int] = {}
    flat: dict[str | None, int] = {}
    uvs = [tuple(float(x) for x in line.split()[:2]) for line in data["vts"]]
    for mat, corners in data["faces"]:
        if is_textured(mtl_mats.get(mat, [])):
            continue
        total[mat] = total.get(mat, 0) + 1
        picked = [uvs[vti - 1] for _, vti, _ in corners if vti is not None]
        area = 0.0
        if len(picked) == len(corners):
            (u0, v0), rest = picked[0], picked[1:]
            area = sum(abs((a[0] - u0) * (b[1] - v0) - (b[0] - u0) * (a[1] - v0)) for a, b in zip(rest, rest[1:]))
        if area < 1e-12:
            flat[mat] = flat.get(mat, 0) + 1
    return {mat for mat, count in total.items() if flat.get(mat, 0) * 2 > count}


def merge_objs(part_paths: list[Path]) -> MergedObj:
    build = MergedObj()
    out_verts: list[str] = []
    out_vts: list[str] = []
    out_vns: list[str] = []
    faces_by_mat: dict[str, list[str]] = {}
    vo = to = no = 0
    for idx, part in enumerate(sorted(part_paths)):
        data = parse_obj(part)
        part_tag = f"part{idx:03d}"
        mat_map: dict[str, str] = {}
        mtl_mats: dict[str, list[str]] = {}
        for mtl_name in data["mtllibs"]:
            mtl_path = part.parent / mtl_name
            if mtl_path.is_file():
                for mat_name, lines in parse_mtl(mtl_path).items():
                    mat_map.setdefault(mat_name, f"{part_tag}_{sanitize(mat_name)}")
                    mtl_mats.setdefault(mat_name, []).extend(lines)
        for mat_key, uni in mat_map.items():
            build.material_order.append(uni)
            rewritten = []
            for line in mtl_mats[mat_key]:
                if line.split(maxsplit=1)[0].startswith("map_"):
                    line = rewrite_map_line(line, part.parent, build.texture_files)
                rewritten.append(line)
            build.materials[uni] = rewritten
        default_mat = f"{part_tag}_default"
        out_verts.extend(data["verts"])
        out_vts.extend(data["vts"])
        out_vns.extend(data["vns"])
        drop_uvs = materials_without_usable_uvs(data, mtl_mats)
        for mat, corners in data["faces"]:
            if mat in drop_uvs:
                corners = [(vi, None, vni) for vi, _, vni in corners]
            uni = default_mat if mat is None else mat_map.get(mat, f"{part_tag}_{sanitize(mat)}")
            if uni not in faces_by_mat:
                faces_by_mat[uni] = []
            if uni not in build.material_order:
                build.material_order.append(uni)
                build.materials.setdefault(uni, [])
            toks = []
            for vi, vti, vni in corners:
                v = str(vi + vo)
                if vti is not None and vni is not None:
                    toks.append(f"{v}/{vti + to}/{vni + no}")
                elif vti is not None:
                    toks.append(f"{v}/{vti + to}")
                elif vni is not None:
                    toks.append(f"{v}//{vni + no}")
                else:
                    toks.append(v)
            faces_by_mat[uni].append("f " + " ".join(toks))
        vo += len(data["verts"])
        to += len(data["vts"])
        no += len(data["vns"])
    lines = ["mtllib model.mtl", "o model"]
    lines += [f"v {t}" for t in out_verts]
    lines += [f"vt {t}" for t in out_vts]
    lines += [f"vn {t}" for t in out_vns]
    for uni in build.material_order:
        if uni in faces_by_mat:
            lines.append(f"usemtl {uni}")
            lines.extend(faces_by_mat.pop(uni))
    for uni, flines in faces_by_mat.items():
        lines.append(f"usemtl {uni}")
        lines.extend(flines)
    build.obj_bytes = ("\n".join(lines) + "\n").encode()
    return build


def untextured_materials(build: MergedObj) -> list[str]:
    return [uni for uni in build.material_order if not is_textured(build.materials.get(uni, []))]


def write_obj_model(build: MergedObj, generic_texture: tuple[str, bytes] | None) -> tuple[dict[str, bytes], str]:
    """Files of the finished model and its texture mode; untextured materials get the generic texture."""
    texture_mode = "original"
    untextured = untextured_materials(build)
    if untextured and generic_texture is not None:
        texture_mode = "mixed" if len(untextured) < len(build.material_order) else "generic"
        name, data = generic_texture
        name = local_texture_name(name, build.texture_files)
        build.texture_files[name] = data
        for material in untextured:
            body = build.materials.get(material) or DEFAULT_MATERIAL
            build.materials[material] = [*body, f"map_Kd {name}"]
    elif not build.texture_files:
        texture_mode = "none"
    lines = []
    for material in build.material_order:
        lines += [f"newmtl {material}", *(build.materials.get(material) or DEFAULT_MATERIAL), ""]
    files = {"model.obj": build.obj_bytes, "model.mtl": ("\n".join(lines) + "\n").encode(), **build.texture_files}
    return files, texture_mode
