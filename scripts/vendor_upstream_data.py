"""Copy the tau2-bench data files our airline text experiments need.

Usage (only needed when bumping the upstream pin):

    git clone https://github.com/sierra-research/tau2-bench /tmp/tau2-bench
    git -C /tmp/tau2-bench checkout <commit>
    python scripts/vendor_upstream_data.py /tmp/tau2-bench

The script copies the files in FILES into ./data (same relative layout as
upstream), writes data/MANIFEST.sha256, and copies upstream's LICENSE.
Files are copied byte-for-byte and never edited.
"""

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA = REPO_ROOT / "data"

# Paths relative to the upstream repository's data/ directory.
FILES = [
    "tau2/domains/airline/db.json",
    "tau2/domains/airline/policy.md",
    "tau2/domains/airline/tasks.json",
    "tau2/domains/airline/split_tasks.json",
    # tau2 v2 resolves every run through a language pack; English is canonical.
    "tau2/multilingual/en/pack.yaml",
    "tau2/multilingual/en/airline_metadata_en.json",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(upstream: Path) -> None:
    commit = subprocess.check_output(
        ["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True
    ).strip()
    lines = []
    for rel in FILES:
        src = upstream / "data" / rel
        dst = DATA / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        lines.append(f"{sha256(dst)}  {rel}")
    (DATA / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")
    shutil.copyfile(upstream / "LICENSE", DATA / "LICENSE-tau2-bench")
    print(f"Vendored {len(FILES)} files from upstream commit {commit}")
    print("Remember to update the commit in pyproject.toml, src/evalaware/__init__.py "
          "and data/UPSTREAM.md, then run the test suite.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
