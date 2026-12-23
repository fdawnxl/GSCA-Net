from pathlib import Path

import numpy as np

SH_C0 = 0.28209479177387814


class SplatTable:
    """Raw per-gaussian properties of a splat ply: log scales, logit opacities, SH coefficients."""

    def __init__(self, path: Path):
        self.path = Path(path)
        raw = self.path.read_bytes()
        marker = b"end_header\n"
        end = raw.find(marker)
        if not raw.startswith(b"ply") or end < 0:
            raise ValueError(f"not a ply file: {path}")
        header = raw[:end].decode("ascii").splitlines()
        if "format binary_little_endian 1.0" not in header:
            raise ValueError(f"only binary little-endian ply is supported: {path}")
        count = next(int(line.split()[2]) for line in header if line.startswith("element vertex"))
        properties = [line.split() for line in header if line.startswith("property")]
        if any(kind != "float" for _, kind, *_ in properties):
            raise ValueError(f"only float properties are supported: {path}")
        self.names = [fields[-1] for fields in properties]
        self.values = np.frombuffer(
            raw, dtype="<f4", count=count * len(self.names), offset=end + len(marker)
        ).reshape(count, len(self.names))

    def columns(self, *wanted: str) -> np.ndarray:
        missing = [name for name in wanted if name not in self.names]
        if missing:
            raise ValueError(f"missing properties {missing} in {self.path}")
        return self.values[:, [self.names.index(name) for name in wanted]].astype(np.float32)

    def numbered(self, prefix: str) -> np.ndarray:
        return self.columns(*(name for name in self.names if name.startswith(prefix)))
