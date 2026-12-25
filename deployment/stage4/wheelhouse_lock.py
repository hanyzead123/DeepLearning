"""Bind every Linux wheel to an exact name/version/hash; no training imports."""
import email
import hashlib
from pathlib import Path
import sys
import zipfile
folder = Path(sys.argv[1])
rows, seen = [], set()
for path in sorted(folder.glob("*.whl")):
    with zipfile.ZipFile(path) as archive:
        metadata, = [n for n in archive.namelist() if n.endswith(".dist-info/METADATA")]
        message = email.message_from_bytes(archive.read(metadata))
    key = message["Name"].lower().replace("_", "-")
    if key in seen:
        raise ValueError(f"Multiple wheels for {key}; use a new wheelhouse")
    seen.add(key)
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    rows.append(f'{message["Name"]}=={message["Version"]} --hash=sha256:{checksum}')
with (folder / "linux-lock-hashed.txt").open("x") as stream:
    stream.write("\n".join(rows) + "\n")
