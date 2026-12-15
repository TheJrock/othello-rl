"""Build Edax and check our wrapper against its known answers (spec §4.8, E11): `make edax`.

Edax (Richard Delorme, GPL-3.0) isn't in this repository. This downloads the pinned release's source,
which includes its evaluation weights, into data/cache/edax/ (gitignored), checks its SHA-256, and
builds it there for Apple silicon. Only src/othello_rl/edax.py, which runs the built program, is
committed.

The build needs one flag the release doesn't pass: util.h uses time_t without including <time.h>,
which Linux headers supply indirectly and macOS's don't. `-include time.h` adds it on the command
line; no source file changes.

The check: Edax's own benchmark positions (bin/problem/fforum-1-19.obf and fforum-20-39.obf, 14-24
empty squares, 27 with Black to move and 12 with White) are read into our engine's states, sent back
through the wrapper at level 60 (an exact search to the end), and each move it returns must be one of
the file's best-scoring moves. That checks the board format both ways, the side to move, the square
names and the parsing of Edax's output against answers the wrapper didn't produce.

    .venv/bin/python scripts/edax.py            # build if needed, then check (~1 min)
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from othello_rl import edax

URL = f"https://github.com/abulmo/edax-reversi/archive/refs/tags/v{edax.VERSION}.tar.gz"
SHA256 = "ea540c71435b795499825e0ab16b41db5f04a5915fb39d40c883ba95241cbbe7"
TARBALL = edax.CACHE / f"edax-v{edax.VERSION}.tar.gz"
CHECK_FILES = ("fforum-1-19.obf", "fforum-20-39.obf")
CHECK_LEVEL = 60


def build(download: bool = True) -> Path:
    """Download (if missing), verify, extract and build. Returns the binary's path."""
    exe = edax.binary_path()
    if exe.exists():
        return exe
    edax.CACHE.mkdir(parents=True, exist_ok=True)
    if not TARBALL.exists():
        if not download:
            raise FileNotFoundError(f"{TARBALL} is missing")
        with urllib.request.urlopen(URL, timeout=60) as r:
            TARBALL.write_bytes(r.read())
    digest = hashlib.sha256(TARBALL.read_bytes()).hexdigest()
    if digest != SHA256:
        raise RuntimeError(f"{TARBALL}: SHA-256 {digest}, expected {SHA256}")
    with tarfile.open(TARBALL) as tar:
        tar.extractall(edax.CACHE, filter="data")
    src = edax.BIN.parent / "src"
    subprocess.run(
        ["make", "build", "ARCH=armv8.5-a", "OS=osx", "DFLAGS=-include time.h"],
        cwd=src,
        check=True,
        capture_output=True,
        text=True,
    )
    if not exe.exists():
        raise RuntimeError(f"the build didn't produce {exe}")
    return exe


def best_scoring(line: str) -> set[int]:
    """The problem line's moves with the highest listed score (`A1:+8; B2:+8; ...`)."""
    scored = [m.strip().split(":") for m in line.split(";")[1:] if ":" in m]
    best = max(int(score) for _, score in scored)
    return {edax.square_index(sq) for sq, score in scored if int(score) == best}


def check() -> list[str]:
    """Every benchmark position through the wrapper at CHECK_LEVEL; raises on a wrong move."""
    lines = []
    for name in CHECK_FILES:
        problems = [ln for ln in (edax.BIN / "problem" / name).read_text().splitlines() if ln.strip()]
        states = [edax.from_obf(ln) for ln in problems]
        for ln, s in zip(problems, states):
            if edax.to_obf(s) != " ".join(ln.split()[:2]):
                raise AssertionError(f"to_obf(from_obf(line)) differs: {ln[:70]}")
        t0 = time.time()
        moves = edax.best_moves(states, CHECK_LEVEL)
        wrong = [i + 1 for i, (ln, a) in enumerate(zip(problems, moves)) if a not in best_scoring(ln)]
        if wrong:
            raise AssertionError(f"{name}: not a best move in problems {wrong}")
        white = sum(not s.black_to_move for s in states)
        lines.append(
            f"{name}: {len(states)} positions ({white} with White to move), every move a best one "
            f"({time.time() - t0:.1f} s)"
        )
    return lines


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.parse_args(argv)
    print(f"built: {build()}")
    print("\n".join(check()))


if __name__ == "__main__":
    main()
