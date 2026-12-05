"""Build a source-only upload with Unix line endings; never package credentials/data."""
from __future__ import annotations

import io
import tarfile
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent.parent
    output = root / "work" / "farmshare_code.tar.gz"
    output.parent.mkdir(exist_ok=True)
    paths = [root / "README.md"]
    for folder in ("src", "tests", "scripts", "farmshare"):
        paths.extend(p for p in (root / folder).iterdir()
                     if p.is_file() and p.suffix in (".py", ".sh", ".sbatch", ".md", ".ps1"))
    with tarfile.open(output, "w:gz") as archive:
        for path in sorted(paths):
            payload = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n").encode()
            info = tarfile.TarInfo(path.relative_to(root).as_posix())
            info.size = len(payload)
            info.mode = 0o755 if path.suffix in (".sh", ".sbatch") else 0o644
            archive.addfile(info, io.BytesIO(payload))
    print(output)


if __name__ == "__main__":
    main()
