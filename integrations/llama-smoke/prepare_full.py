"""Build an isolated CPU-only source copy from a trusted llama.cpp checkout."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    root = args.source.resolve(strict=True)
    target = args.destination.resolve()
    prepare = Path(__file__).resolve().parents[1] / "llama.cpp" / "prepare.py"
    subprocess.run(
        [sys.executable, "-B", str(prepare), str(root), str(target), "--enable-private-fq"],
        check=True,
    )
    for name in ("cmake", "include", "src", "vendor"):
        shutil.copytree(root / name, target / name, ignore=shutil.ignore_patterns(".git", "build"))
    shutil.copyfile(root / "CMakeLists.txt", target / "CMakeLists.txt")


if __name__ == "__main__":
    main()
