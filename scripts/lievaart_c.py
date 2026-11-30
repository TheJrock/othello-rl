"""Build Lievaart's original C program and check the Python port against it (spec §4.8, E9 step 3).

The source, `lievaart2.c`, is downloaded from the IOCCC winner repository into data/cache/lievaart/
(gitignored), checked against a pinned SHA-256, and compiled there. Only the port,
src/othello_rl/lievaart.py, is committed.

The check plays games from the standard start: a Black player of ours against the original, which
always plays White. In every position where White is to move, the port is asked for its move and
value, and both must equal what the original prints ("move:" and "Value:"). Games run to the end.
Once fewer than 15 squares are empty the original deepens its search on each move, and the port is
given the same deepened level, so the endgame (passes, finished games inside the search) is checked
too.

Usage:
    python scripts/lievaart_c.py                        # levels 0-6, 10 random-Black games each
    python scripts/lievaart_c.py --agents runs/e6-8x8/env-pool/seed0 runs/e6-8x8/negamax-naive/seed1  # ~10 min
    python scripts/lievaart_c.py --levels 0 1 2 --games 3
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import select
import shutil
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import numpy as np

from othello_rl import lievaart
from othello_rl.engine import initial, is_terminal, step
from othello_rl.players import Player, RandomPlayer

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache" / "lievaart"
SOURCE_URL = "https://raw.githubusercontent.com/ioccc-src/winner/master/1987/lievaart/lievaart2.c"
SOURCE_SHA256 = "100a9caaf0b6e79cb9cd9e4efe07e60925cc5d194c1100b3859658310034c819"
BINARY = "lievaart2"

# Force-included ahead of the 1987 source, which declares nothing. The prototypes keep printf's
# variadic calling convention right on arm64, and the constructor makes stdout unbuffered so every
# prompt reaches the pipe as soon as it is printed. Nothing in the source itself changes.
PRELUDE = """\
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
__attribute__((constructor)) static void lievaart_unbuffered(void) { setvbuf(stdout, NULL, _IONBF, 0); }
"""

ENDGAME_EMPTIES = 15  # the original deepens once fewer than this many squares are empty
MAX_LEVEL = 10  # ... adding 2 per move while its level is below this
BLACK_PASS = "99"  # what the original reads as a pass; it prints 0 for its own
REPLY = re.compile(rb"Value:(-?\d+)\s+move: (\d+)\r?\n")


def binary_path(cache: Path = CACHE) -> Path:
    return cache / BINARY


def build(cache: Path = CACHE, download: bool = True) -> Path:
    """Download (if missing), verify and compile the original. Returns the binary's path."""
    out = binary_path(cache)
    if out.exists():
        return out
    cache.mkdir(parents=True, exist_ok=True)
    source = cache / "lievaart2.c"
    if not source.exists():
        if not download:
            raise FileNotFoundError(f"{source} is missing")
        with urllib.request.urlopen(SOURCE_URL, timeout=30) as r:
            source.write_bytes(r.read())
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != SOURCE_SHA256:
        raise RuntimeError(f"{source} has SHA-256 {digest}, expected {SOURCE_SHA256}")
    cc = os.environ.get("CC", "cc")
    if shutil.which(cc) is None:
        raise RuntimeError(f"no C compiler ({cc}) on PATH")
    prelude = cache / "prelude.h"
    prelude.write_text(PRELUDE)
    # -std=gnu89 as in the IOCCC's own Makefile; -w because 1987 C warns about nearly everything.
    subprocess.run(
        [cc, "-std=gnu89", "-w", "-include", str(prelude), "-o", str(out), str(source)], check=True
    )
    return out


class Original:
    """The compiled program at one level, playing White against moves fed to it as Black's."""

    def __init__(self, binary: Path, level: int, timeout: float = 120.0):
        self.timeout = timeout
        self.proc = subprocess.Popen([str(binary)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.buf = b""
        self._send(str(level))

    def _send(self, line: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(line.encode() + b"\n")
        self.proc.stdin.flush()

    def reply(self, black: int) -> tuple[int, int]:
        """Play Black's move (our action, lievaart.PASS for a pass) and return White's reply as
        (move, value), with the move as our action (lievaart.PASS when it passes)."""
        self._send(BLACK_PASS if black == lievaart.PASS else str(lievaart.c_square(black)))
        assert self.proc.stdout is not None
        fd = self.proc.stdout.fileno()
        deadline = time.monotonic() + self.timeout
        while (m := REPLY.search(self.buf)) is None:
            ready, _, _ = select.select([fd], [], [], max(0.0, deadline - time.monotonic()))
            if not ready:
                raise TimeoutError(f"no reply from the original within {self.timeout} s")
            chunk = os.read(fd, 65536)
            if not chunk:
                raise RuntimeError("the original exited")
            self.buf += chunk
        self.buf = self.buf[m.end() :]
        z = int(m.group(2))
        return (lievaart.PASS if z == 0 else lievaart.from_c_square(z)), int(m.group(1))

    def close(self) -> None:
        self.proc.kill()
        self.proc.wait()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


@dataclass
class GameCheck:
    compared: int  # White moves compared
    deepened: int  # ... of which at a deepened level
    mismatch: str | None  # the first difference, if any


def check_game(binary: Path, level: int, black: Player, rng: np.random.Generator) -> GameCheck:
    """One game from the standard start to the end: `black` against the original at `level`, with
    the port asked for White's move and value in every position the original moves in."""
    s = initial(lievaart.N)
    u = level  # the original's current level
    compared = deepened = 0
    with Original(binary, level) as original:
        while not is_terminal(s):
            a = black.act([s], rng)[0]
            s, _, done = step(s, a)
            if done:
                break
            empties = 64 - (s.me | s.opp).bit_count()
            if empties < ENDGAME_EMPTIES and u < MAX_LEVEL:
                u += 2  # the original's endgame deepening, done after Black's move as in its loop
            want = original.reply(a)
            got = lievaart.search(s, u)
            if got != want:
                where = f"level {u}, {empties} empty squares"
                return GameCheck(compared, deepened, f"{where}: original (move, value) {want}, port {got}")
            compared += 1
            deepened += u != level
            s = step(s, want[0])[0]
    return GameCheck(compared, deepened, None)


def _agent(run: str) -> Player:
    from othello_rl import nets, rundir
    from othello_rl.players import NetPlayer

    cfg = rundir.load_run_config(run)
    net = nets.load_net(rundir.checkpoint_path(run, cfg.games), cfg)
    return NetPlayer(net, name=run)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--levels", type=int, nargs="+", default=list(range(7)))
    p.add_argument("--games", type=int, default=10, help="random-Black games per level (default 10)")
    p.add_argument("--agents", nargs="*", default=[], help="run dirs whose final nets also play Black")
    args = p.parse_args(argv)

    binary = build()
    blacks: list[tuple[str, Player, np.random.Generator]] = [
        (f"random seed {i}", RandomPlayer(), np.random.default_rng(i)) for i in range(args.games)
    ]
    blacks += [(run, _agent(run), np.random.default_rng(0)) for run in args.agents]
    failures = 0
    for level in args.levels:
        t = time.time()
        totals = [0, 0]
        for name, black, rng in blacks:
            g = check_game(binary, level, black, rng)
            totals[0] += g.compared
            totals[1] += g.deepened
            if g.mismatch:
                failures += 1
                print(f"MISMATCH level {level}, Black = {name}: {g.mismatch}")
        print(
            f"level {level}: {totals[0]} White moves compared ({totals[1]} deepened) over {len(blacks)} games, "
            f"{time.time() - t:.1f} s",
            flush=True,
        )
    print("all moves and values match" if failures == 0 else f"{failures} games with a mismatch")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
