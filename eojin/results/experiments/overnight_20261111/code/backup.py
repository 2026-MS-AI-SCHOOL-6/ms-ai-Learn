#!/usr/bin/env python
"""Copy the new experiment results (not the old ones) to a separate backup folder, archive and verify.

Excluded: stage2/*/checkpoints/last.pt (resume-only duplicates; best.pt is kept) and smoke/.
Existing backups (/home/azureuser/hairseg_backup_20261111*) are never touched.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

from common import EXP_DIR, log, now, write_json

HOME = Path(os.environ.get("BACKUP_HOME", "/home/azureuser"))
DEST_ROOT = HOME / "hairseg_overnight_backup_20261111"
ARCHIVE = HOME / "hairseg_overnight_backup_20261111.tar.gz"
for p in (DEST_ROOT, ARCHIVE):
    if p.exists():
        raise FileExistsError(f"{p} already exists; not overwriting")

dest = DEST_ROOT / EXP_DIR.name
dest.parent.mkdir(parents=True)
subprocess.run(["rsync", "-a", "--exclude", "checkpoints/last.pt", "--exclude", "smoke/", "--exclude", "__pycache__/",
                f"{EXP_DIR}/", f"{dest}/"], check=True)


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


files = sorted(f for f in dest.rglob("*") if f.is_file())
lines, mismatches = [], []
for f in files:
    rel = f.relative_to(dest)
    s = sha(f)
    if sha(EXP_DIR / rel) != s:
        mismatches.append(str(rel))
    lines.append(f"{s}  {EXP_DIR.name}/{rel}")
if mismatches:
    raise RuntimeError(f"copy mismatch: {mismatches[:5]}")
(DEST_ROOT / "SHA256SUMS").write_text("\n".join(lines) + "\n")
total = sum(f.stat().st_size for f in files)

subprocess.run(f"tar -C {HOME} -cf - {DEST_ROOT.name} | pigz -6 > {ARCHIVE}", shell=True, check=True)
subprocess.run(["pigz", "-t", str(ARCHIVE)], check=True)
listed = subprocess.run(f"tar -tzf {ARCHIVE} | grep -v '/$' | wc -l", shell=True, check=True, capture_output=True, text=True).stdout.strip()
arch_sha = sha(ARCHIVE)
(HOME / (ARCHIVE.name + ".sha256")).write_text(f"{arch_sha}  {ARCHIVE.name}\n")
info = {"made_utc": now(), "backup_dir": str(DEST_ROOT), "files": len(files), "bytes": total, "copy_verified_sha256": True,
        "archive": str(ARCHIVE), "archive_bytes": ARCHIVE.stat().st_size, "archive_sha256": arch_sha,
        "archive_files_listed": int(listed), "expected_archive_files": len(files) + 1, "gzip_test": "ok",
        "excluded": ["stage2/*/checkpoints/last.pt (resume copies)", "smoke/ (pre-run checks)"],
        "mac_commands": [f"rsync -avP -e \"ssh -p 50000 -i ~/.ssh/<키파일>\" azureuser@<VM_IP>:{ARCHIVE} /Users/ieojin/Downloads/",
                         f"echo \"{arch_sha}  {ARCHIVE.name}\" | shasum -a 256 -c",
                         f"tar -xzf {ARCHIVE.name} && cd {DEST_ROOT.name} && shasum -a 256 -c SHA256SUMS --quiet && echo OK"]}
if info["archive_files_listed"] != info["expected_archive_files"]:
    raise RuntimeError(f"archive lists {listed} files, expected {info['expected_archive_files']}")
write_json(EXP_DIR / "backup_info.json", info)
write_json(DEST_ROOT / "backup_info.json", info)
log(f"backup ok: {info['files']} files, {total/1e9:.2f} GB, archive {info['archive_bytes']/1e9:.2f} GB sha256 {arch_sha}")
