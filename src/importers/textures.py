import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

TEXTURE_SOURCES = {
    "Concrete049": "https://ambientcg.com/get?file=Concrete049_1K-JPG.zip",
    "Fabric087": "https://ambientcg.com/get?file=Fabric087_1K-JPG.zip",
    "Facade021A": "https://ambientcg.com/get?file=Facade021A_1K-JPG.zip",
    "Metal064": "https://ambientcg.com/get?file=Metal064_1K-JPG.zip",
    "Sign031A": "https://ambientcg.com/get?file=Sign031A_1K-JPG.zip",
    "Wood099": "https://ambientcg.com/get?file=Wood099_1K-JPG.zip",
}


def ensure_texture_pool(texture_dir: Path) -> list[Path]:
    texture_dir.mkdir(parents=True, exist_ok=True)
    pool: list[Path] = []
    for asset_id, url in sorted(TEXTURE_SOURCES.items()):
        target = texture_dir / f"{asset_id}_1K-JPG_Color.jpg"
        if not target.is_file():
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    zip_path = Path(tmp) / "tex.zip"
                    request = urllib.request.Request(url, headers={"User-Agent": "gsca-net-dataset-import/0.1"})
                    with urllib.request.urlopen(request, timeout=60) as resp, open(zip_path, "wb") as out:
                        shutil.copyfileobj(resp, out)
                    with zipfile.ZipFile(zip_path) as zf:
                        member = next(m for m in zf.namelist() if m.endswith("_Color.jpg"))
                        target.write_bytes(zf.read(member))
            except Exception as exc:
                print(f"[warn] texture {asset_id} unavailable: {exc}", file=sys.stderr)
                continue
        pool.append(target)
    if not pool:
        raise RuntimeError(f"no generic textures available in {texture_dir}")
    return pool
