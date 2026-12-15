"""runs/ → figures/ and tables/ (spec §4.9). Never trains, so it is safe to re-run after every rsync.

    python scripts/analyze.py --exp e1-4x4 e2-6x6
    python scripts/analyze.py --exp pilot-6x6        # works on runs that are still going, and on 1 seed

Figures that aren't implemented yet are reported as [todo], and ones whose data isn't there yet as
[skip], so this is usable from day one.

Output names are the contract with report/main.tex, which includes them by path (figures/<exp>/f*.pdf,
tables/<exp>/t1_summary.tex). Save figures as PDF, sized for the report's 5.5 in text width
and at most 1.6-1.7 in tall (figures count toward the page limit; see report/main.tex).

Curves are the mean over seeds with a band from the lowest to the highest seed, over the eval points
every seed has reached (so a run that is still going shortens its condition's curve, never distorts it).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # files only, no window
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MultipleLocator

from othello_rl import regret, rundir
from othello_rl.evaluate import FINAL_POINTS, block_means, summarize_run

ROOT = Path(__file__).resolve().parents[1]
Condition = tuple[str, str]  # (target, sampling)
Logs = dict[Condition, list[list[dict[str, Any]]]]  # condition -> one log (list of rows) per seed

TARGETS = ("env", "negamax")
SAMPLINGS = ("naive", "pool")
TARGET_TITLES = {"env": "env target (A)", "negamax": "negamax target (N)"}
LATEX_NAMES = {"env": r"\envT{}", "negamax": r"\negT{}", "naive": r"\naiveS{}", "pool": r"\poolS{}"}

# Style (dataviz skill, reference palette, light mode on white paper): categorical slots 1-2 for the
# two samplers (validated: CVD ΔE 24.7, normal-vision ΔE 33.6, both ≥ 3:1 on white), text in ink
# tokens, recessive hairline grid, thin lines, bands as light fills of the series colour.
COLORS = {"naive": "#2a78d6", "pool": "#eb6834"}
INK, INK_2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
WIDTH = 5.5  # in: the report's text width
STYLE = {
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "text.color": INK,
    "axes.labelcolor": INK_2,
    "axes.edgecolor": MUTED,
    "axes.linewidth": 0.6,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "grid.linestyle": "-",
    "lines.linewidth": 1.4,
    "legend.frameon": False,
    "pdf.fonttype": 42,  # embed TrueType, so text stays text in the PDF
    "svg.hashsalt": "othello-rl",  # fixed element ids, so a redrawn unchanged SVG is unchanged
}
EXTERNAL = {4: ("accuracy_4x4", "optimal-move accuracy"), 6: ("score_positional", "score vs positional")}


WEB_FIGURES: Path | None = None  # --web: also save each figure here as SVG, for the demo site


def _save(fig: plt.Figure, path: Path) -> None:
    """Save without a creation date, so redrawing unchanged data leaves the committed PDF unchanged.
    With --web, the same figure also goes to <web>/<exp>/<name>.svg for the demo's "I'm a Nerd"
    section (spec §5.1 item 6), so the site and the report show the same figures."""
    fig.savefig(path, metadata={"CreationDate": None})
    if WEB_FIGURES is not None:
        web = WEB_FIGURES / path.parent.name / path.with_suffix(".svg").name
        web.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(web, metadata={"Date": None})


class Skip(Exception):
    """The data a figure needs isn't there yet (reported as [skip], not as an error)."""


def load_experiment(exp: str, root: Path) -> tuple[int | None, Logs]:
    """(board size, logs grouped by condition) for every finished-or-running run of one experiment."""
    logs: Logs = defaultdict(list)
    board = None
    for run in rundir.find_runs(root, exp):
        if not (run / rundir.LOG_FILE).exists():
            continue
        target, sampling, _ = rundir.run_condition(run)
        logs[(target, sampling)].append(rundir.read_log(run))
        board = rundir.load_run_config(run).board
    return board, dict(logs)


def external_metric(board: int) -> tuple[str, str]:
    """(log key, axis label) of the metric H1 is judged on: exact accuracy on 4×4, score vs
    positional on 6×6 and 8×8."""
    return EXTERNAL.get(board, EXTERNAL[6])


# --- curves -----------------------------------------------------------------------------------------


def curve(runs: Sequence[Sequence[dict[str, Any]]], key: str) -> tuple[np.ndarray, np.ndarray]:
    """(games, values[seed, point]) over the eval points where every seed has `key`."""
    per_seed = [{r["games"]: r[key] for r in rows if key in r} for rows in runs]
    common = sorted(set.intersection(*(set(d) for d in per_seed))) if per_seed else []
    return np.array(common), np.array([[d[g] for g in common] for d in per_seed])


def _thousands(ax: plt.Axes) -> None:
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: "0" if x == 0 else f"{x / 1000:g}k"))


def _plot_condition(ax: plt.Axes, runs, key: str, color: str, **line) -> int:
    """Mean line plus a min–max band over seeds; returns the number of seeds."""
    games, y = curve(runs, key)
    if not len(games):
        return 0
    ax.plot(games, y.mean(axis=0), color=color, **line)
    if len(y) > 1 and line.get("linestyle", "-") == "-":
        ax.fill_between(games, y.min(axis=0), y.max(axis=0), color=color, alpha=0.18, linewidth=0)
    return len(y)


def _reference_line(ax: plt.Axes, y: float, label: str, left: bool = False) -> None:
    """A labelled horizontal reference (chance, or an even score) in muted ink: dotted, so it never
    reads as the dashed self-play series, and labelled just under its right end, where the curves
    (which rise above chance and hover above an even score) leave room. `left` puts the label under
    the left end instead, for curves that start far from the line and end on it."""
    ax.axhline(y, color=MUTED, linewidth=1.0, linestyle=(0, (1, 1.5)), zorder=1)
    if not label:
        return
    ax.annotate(
        label,
        (0.0 if left else 1.0, y),
        xycoords=("axes fraction", "data"),
        xytext=(2 if left else -2, -2),
        textcoords="offset points",
        ha="left" if left else "right",
        va="top",
        fontsize=6.5,
        color=INK_2,
    )


def _legend(fig: plt.Figure, axes, handles: list | None = None, in_title_row: bool = False) -> None:
    """One legend for the whole figure, placed where it can't cover data: in the empty right end
    of the top-right panel's title row (in_title_row, for a short legend; the titles are left-aligned),
    or else in its own row above the panels."""
    if handles is None:
        seen: dict[str, Any] = {}
        for ax in np.ravel(axes):
            for h, label in zip(*ax.get_legend_handles_labels()):
                seen.setdefault(label, h)
        handles = [seen[s] for s in SAMPLINGS if s in seen]
    if in_title_row:
        np.atleast_2d(axes)[0, -1].legend(  # top row, rightmost panel
            handles=handles,
            loc="lower right",
            bbox_to_anchor=(1.0, 1.0),
            ncols=len(handles),
            handlelength=1.8,
            columnspacing=1.2,
            borderaxespad=0.1,
        )
        return
    fig.legend(
        handles=handles,
        loc="outside upper right",
        ncols=len(handles),
        handlelength=1.8,
        columnspacing=1.2,
        borderaxespad=0.2,
    )


def two_panel(
    logs: Logs,
    key: str,
    ylabel: str,
    out: Path,
    height: float = 1.6,
    reference: tuple[float, str] | None = None,
    ylim: tuple[float, float] | None = None,
    xlabel: str = "training games",
    reference_left: bool = False,
    thousands: bool = True,
    yticks: Sequence[tuple[float, str]] | None = None,
) -> None:
    """The F1/F2/F5 layout: env | negamax panels, naive vs pool, seed bands, shared y axis.
    `thousands` labels the x axis in k (training games); turn it off for other x values. `yticks`
    sets the y ticks and their labels, e.g. to name what a value means."""
    if not any(curve(runs, key)[0].size for runs in logs.values()):
        raise Skip(f"no runs have {key!r} yet")
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(WIDTH, height), sharey=True, layout="constrained")
        for ax, target in zip(axes, TARGETS):
            for sampling in SAMPLINGS:
                _plot_condition(ax, logs.get((target, sampling), []), key, COLORS[sampling], label=sampling)
            if reference:
                _reference_line(ax, *reference, left=reference_left)
            ax.set_title(TARGET_TITLES[target], loc="left", color=INK)
            ax.set_xlabel(xlabel)
            if thousands:
                _thousands(ax)
        axes[0].set_ylabel(ylabel)
        if ylim:
            axes[0].set_ylim(*ylim)
        if yticks:
            axes[0].set_yticks([y for y, _ in yticks], [label for _, label in yticks])
        _legend(fig, axes, in_title_row=True)
        _save(fig, out)
        plt.close(fig)


def chance_4x4() -> float | None:
    """Expected accuracy of a uniformly random mover on the 4×4 eval set (None without the table)."""
    from othello_rl import solver

    path = ROOT / "data" / "cache" / "solve4x4.npz"
    if not path.exists():
        return None
    table = solver.load_table(path)
    return solver.chance_accuracy(table, solver.eval_positions_4x4(table))


def chance_endgame() -> float | None:
    """The same for the 6×6 endgame set."""
    path = ROOT / "data" / "endgame6.jsonl"
    if not path.exists():
        return None
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    legal = [[v for v in r["values"] if v is not None] for r in records]
    return float(np.mean([v.count(max(v)) / len(v) for v in legal]))


# --- figures (spec §4.9). Each writes one file into `out`. ----------------------------------------


def fig_accuracy_4x4(logs: Logs, out: Path) -> None:
    """F1: optimal-move accuracy vs games. Two panels (env, negamax), naive vs pool, seed bands, plus a
    chance-accuracy line. Writes f1_accuracy.pdf."""
    chance = chance_4x4()
    two_panel(
        logs,
        "accuracy_4x4",
        "optimal-move accuracy",
        out / "f1_accuracy.pdf",
        reference=(chance, f"chance {chance:.1%}") if chance else None,
    )


def fig_scores_6x6(logs: Logs, out: Path) -> None:
    """F2: score vs positional, same two-panel layout as F1, with an even-score line. Also writes
    the appendix version with random and greedy (f2_scores_appendix.pdf). Writes f2_scores.pdf."""
    two_panel(
        logs,
        "score_positional",
        "score vs positional",
        out / "f2_scores.pdf",
        reference=(0.5, "even"),
        ylim=(0, 1),
    )
    with plt.rc_context(STYLE):
        refs = ("random", "greedy", "positional")
        fig, axes = plt.subplots(3, 2, figsize=(WIDTH, 4.2), sharex=True, sharey=True, layout="constrained")
        for row, ref in zip(axes, refs):
            for ax, target in zip(row, TARGETS):
                for sampling in SAMPLINGS:
                    _plot_condition(
                        ax, logs.get((target, sampling), []), f"score_{ref}", COLORS[sampling], label=sampling
                    )
                _reference_line(ax, 0.5, "even")
                if ref == refs[0]:
                    ax.set_title(TARGET_TITLES[target], loc="left", color=INK)
                _thousands(ax)
            row[0].set_ylabel(f"score vs {ref}")
        for ax in axes[-1]:
            ax.set_xlabel("training games")
        axes[0, 0].set_ylim(0, 1)
        _legend(fig, axes, in_title_row=True)
        _save(fig, out / "f2_scores_appendix.pdf")
        plt.close(fig)


def fig_selfplay_vs_external(logs: Logs, out: Path, board: int = 6) -> None:
    """F3 (headline figure): self-play score and external score on the same axes.
    Writes f3_selfplay_vs_external.pdf.

    Solid: the external metric (score vs positional; exact accuracy on 4×4), mean with seed bands.
    Dashed: the self-play score (vs the previous checkpoint, D5), mean only. Colour = sampler."""
    key, label = external_metric(board)
    if not any(curve(runs, "score_selfplay")[0].size for runs in logs.values()):
        raise Skip("no runs have score_selfplay yet")
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 1.7), sharey=True, layout="constrained")
        for ax, target in zip(axes, TARGETS):
            for sampling in SAMPLINGS:
                runs = logs.get((target, sampling), [])
                _plot_condition(ax, runs, key, COLORS[sampling])
                _plot_condition(
                    ax, runs, "score_selfplay", COLORS[sampling], linestyle=(0, (3, 2)), linewidth=1.1
                )
            _reference_line(ax, 0.5, "even")
            ax.set_title(TARGET_TITLES[target], loc="left", color=INK)
            ax.set_xlabel("training games")
            _thousands(ax)
        axes[0].set_ylabel("score" if board != 4 else "score / accuracy")
        axes[0].set_ylim(0, 1)
        handles = [Line2D([], [], color=COLORS[s], label=s) for s in SAMPLINGS] + [
            Line2D([], [], color=INK_2, label=label),
            Line2D([], [], color=INK_2, linestyle=(0, (3, 2)), linewidth=1.1, label="vs previous checkpoint"),
        ]
        _legend(fig, axes, handles)
        _save(fig, out / "f3_selfplay_vs_external.pdf")
        plt.close(fig)


# Cross-play (F4). Diverging colours, from the dataviz reference palette: blue <-> red with a neutral
# grey midpoint, so an even score reads as "nothing". Blue = the row player scores more than half,
# red = less. The blue arm is the palette's sequential ramp (steps 200, 450, 650); the red arm was
# picked to match it in OKLab lightness at every step (0.81, 0.58, 0.39), so neither side looks bigger.
DIVERGING = ["#7a1c1c", "#cf3f3d", "#f2aaa6", "#f0efec", "#9ec5f4", "#2a78d6", "#104281"]
SHORT = {"env": "A", "negamax": "N"}  # condition names as the spec's tables write them: A-naive, N-pool


def _cond_name(cond: Condition | str) -> str:
    target, sampling = cond.split("-", 1) if isinstance(cond, str) else cond
    return f"{SHORT[target]}-{sampling}"


def load_crossplay(exp: str, root: Path) -> dict[Condition, list[dict[str, Any]]]:
    """Within-run round robins (scripts/crossplay.py) by condition, one per seed that has one."""
    results: dict[Condition, list[dict[str, Any]]] = defaultdict(list)
    for run in rundir.find_runs(root, exp):
        path = run / rundir.CROSSPLAY_FILE
        if path.exists():
            target, sampling, _ = rundir.run_condition(run)
            results[(target, sampling)].append(json.loads(path.read_text()))
    return dict(results)


def crossplay_mean(results: Sequence[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    """(checkpoint games, score matrices stacked over seeds). The seeds of a condition share their
    eval schedule, so they played the same checkpoints and their matrices line up cell for cell."""
    games = {tuple(p["games"] for p in r["players"]) for r in results}
    if len(games) != 1:
        raise ValueError(f"seeds of one condition played different checkpoints: {sorted(games)}")
    return np.array(games.pop()), np.stack([np.array(r["score"], dtype=float) for r in results])


def final_vs_earlier(games: np.ndarray, stack: np.ndarray) -> list[list[dict[str, Any]]]:
    """Each seed's final checkpoint against each earlier one (the matrices' bottom rows, without the
    diagonal), as rows shaped like log rows ({"games", "final_vs"}), so two_panel can draw them."""
    return [
        [{"games": int(g), "final_vs": float(x)} for g, x in zip(games[:-1], m[-1, :-1], strict=True)]
        for m in stack
    ]


def _diverging(vlim: float):
    """The colormap and its (vmin, vmax), symmetric around an even score. NaN cells (a player
    against itself) are left white."""
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("crossplay", DIVERGING).with_extremes(bad="white")
    return cmap, 0.5 - vlim, 0.5 + vlim


def _vlim(*matrices: np.ndarray) -> float:
    """Half-width of the colour scale: the largest distance from 0.5, rounded up to 0.05."""
    dev = max(float(np.nanmax(np.abs(m - 0.5))) for m in matrices)
    return max(0.05, math.ceil(dev * 20 - 1e-9) / 20)


def _heatmap_axes(ax: plt.Axes) -> None:
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0, pad=1.5)


def _colorbar(fig: plt.Figure, image, axes, vmin: float, vmax: float, label: str) -> None:
    bar = fig.colorbar(image, ax=axes, ticks=[vmin, 0.5, vmax], fraction=0.04, pad=0.02, aspect=15)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=6.5)
    bar.set_label(label, fontsize=7, color=INK_2)


def fig_crossplay(exp: str, root: Path, out: Path) -> None:
    """F4: within-run cross-play (spec §4.7, E3), from runs/<exp>/*/seed*/crossplay.json.

    f4_crossplay.pdf          one heatmap per condition: cell (i, j) = checkpoint i's score against
                              checkpoint j, mean over seeds. Rows and columns run from the first
                              trained checkpoint (top, left) to the final one (bottom, right).
    f4_final_vs_earlier.pdf   the heatmaps' bottom rows as curves: the final checkpoint's score
                              against each earlier one, F1's layout (mean, min-max band over seeds).
                              Below 0.5 means an earlier checkpoint beats the final one (H2)."""
    results = load_crossplay(exp, root)
    if not results:
        raise Skip(f"no crossplay.json in {exp}'s runs (make crossplay EXPS={exp})")
    conds = [(t, s) for t in TARGETS for s in SAMPLINGS if (t, s) in results]
    data = {c: crossplay_mean(results[c]) for c in conds}
    means = {c: m.mean(axis=0) for c, (_, m) in data.items()}
    cmap, vmin, vmax = _diverging(_vlim(*means.values()))

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(conds), figsize=(WIDTH, 1.7), layout="constrained", squeeze=False)
        axes = axes[0]
        for ax, cond in zip(axes, conds):
            games, stack = data[cond]
            image = ax.imshow(means[cond], cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
            ticks = sorted({0, (len(games) - 1) // 2, len(games) - 1})  # first, middle, final
            labels = [f"{games[i] / 1000:g}k" for i in ticks]
            ax.set_xticks(ticks, labels)
            ax.set_yticks(ticks, labels if ax is axes[0] else [])
            n = len(stack)
            ax.set_title(f"{_cond_name(cond)} ({n} seed{'s' if n > 1 else ''})", loc="left", color=INK)
            _heatmap_axes(ax)
        axes[0].set_ylabel("checkpoint")
        fig.supxlabel("opponent checkpoint (training games)", fontsize=8, color=INK_2)
        _colorbar(fig, image, list(axes), vmin, vmax, "row's score")
        _save(fig, out / "f4_crossplay.pdf")
        plt.close(fig)

    two_panel(
        {cond: final_vs_earlier(games, stack) for cond, (games, stack) in data.items()},
        "final_vs",
        "final checkpoint's score",
        out / "f4_final_vs_earlier.pdf",
        reference=(0.5, "even"),
        xlabel="earlier checkpoint (training games)",
        reference_left=True,  # the curves end on the line, so its label goes where they start, high above
    )


def finals_measures(result: dict[str, Any]) -> list[dict[str, Any]]:
    """The across-run file's matrices, each with what F4 draws from it: the opening-bank one, then
    (file format 2 on) the start-position one. Each: title, matrix m, groups (each run's
    condition), names and blocks (evaluate.block_means), vs_others (each run's mean score against
    every run of the other conditions)."""
    groups = [p["run"].split("/")[0] for p in result["players"]]
    matrices = [
        (
            f"From the opening bank: final checkpoints, {result['games_per_pair']} games a pair",
            result["score"],
        )
    ]
    if "start" in result:
        start = result["start"]
        title = (
            f"From the starting position: each run's last {len(start['players'])} checkpoints, "
            f"{start['games_per_pair']} games a pair"
        )
        matrices.append((title, start["score"]))
    measures = []
    groups_arr = np.array(groups)
    for title, score in matrices:
        m = np.array(score, dtype=float)
        names, blocks = block_means(m, groups)
        vs_others = np.array([m[i, groups_arr != g].mean() for i, g in enumerate(groups)])
        measures.append(
            {
                "title": title,
                "m": m,
                "groups": groups,
                "names": names,
                "blocks": blocks,
                "vs_others": vs_others,
            }
        )
    return measures


def crossplay_start_scores(exp: str, root: Path) -> tuple[dict[Condition, np.ndarray], int] | None:
    """T1's "From start" column: each run's start-position score against every run of the other
    conditions (finals_measures' vs_others, F4's bottom-right panel), by condition in seed order,
    and how many checkpoints of each run it averages. None without crossplay_finals.json or
    without a start matrix in it (files from before Nov 27)."""
    path = root / exp / rundir.CROSSPLAY_FINALS_FILE
    if not path.exists():
        return None
    result = json.loads(path.read_text())
    if "start" not in result:
        return None
    vs_others = finals_measures(result)[1]["vs_others"]
    by_cond: dict[Condition, list[tuple[int, float]]] = defaultdict(list)
    for player, value in zip(result["players"], vs_others, strict=True):
        target, sampling, seed = rundir.run_condition(Path(player["run"]))
        by_cond[(target, sampling)].append((seed, float(value)))
    scores = {cond: np.array([v for _, v in sorted(pairs)]) for cond, pairs in by_cond.items()}
    return scores, len(result["start"]["players"])


def _dots_ylim(measures: Sequence[dict[str, Any]]) -> tuple[float, float]:
    """The each-run panels' shared y range: every row's dots and the even line, padded 8%."""
    values = np.concatenate([[0.5], *(m["vs_others"] for m in measures)])
    pad = max(0.08 * (values.max() - values.min()), 0.005)
    return float(values.min() - pad), float(values.max() + pad)


def _finals_row(sub, measure: dict[str, Any], top: bool) -> plt.Axes:
    """One row of f4_finals.pdf, drawn into a subfigure: full matrix, block means, each run. Returns
    the each-run axes, so the rows can share its y axis."""
    m, groups, names, blocks = measure["m"], measure["groups"], measure["names"], measure["blocks"]
    cmap, vmin, vmax = _diverging(_vlim(m))
    labels = [_cond_name(n) for n in names]
    two_line = [lab.replace("-", "\n") for lab in labels]
    edges = np.flatnonzero([a != b for a, b in itertools.pairwise(groups)]) + 0.5  # between condition groups
    centres = [np.mean([i for i, g in enumerate(groups) if g == n]) for n in names]
    groups_arr = np.array(groups)
    full, block, runs = sub.subplots(1, 3, gridspec_kw={"width_ratios": [1, 1, 1.1]})
    sub.suptitle(measure["title"], x=0.01, ha="left", fontsize=8, color=INK)

    image = full.imshow(m, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    for e in edges:
        full.axhline(e, color="white", linewidth=1.2)
        full.axvline(e, color="white", linewidth=1.2)
    full.set_xticks(centres, two_line)
    full.set_yticks(centres, labels)
    _heatmap_axes(full)

    block.imshow(blocks, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    for i in range(len(names)):
        for j in range(len(names)):
            if not np.isnan(blocks[i, j]):
                dark = abs(blocks[i, j] - 0.5) > 0.6 * (vmax - 0.5)  # white text on the darkest cells
                block.text(j, i, f"{blocks[i, j]:.3f}", ha="center", va="center", fontsize=6,
                           color="white" if dark else INK)  # fmt: skip
    block.set_xticks(range(len(names)), two_line)
    block.set_yticks(range(len(names)), [])
    _heatmap_axes(block)
    _colorbar(sub, image, [full, block], vmin, vmax, "row's score")

    vs_others = measure["vs_others"]
    for x, name in enumerate(names):
        ys = vs_others[groups_arr == name]
        color = COLORS[name.split("-", 1)[1]]
        offsets = np.linspace(-0.12, 0.12, len(ys)) if len(ys) > 1 else np.zeros(1)
        runs.scatter(x + offsets, ys, s=10, color=color, linewidths=0, zorder=3)
        runs.plot([x - 0.25, x + 0.25], [ys.mean()] * 2, color=INK_2, linewidth=1.2, zorder=2)
    runs.axhline(0.5, color=MUTED, linewidth=1.0, linestyle=(0, (1, 1.5)), zorder=1)  # even; unlabelled,
    # since dots can sit anywhere along it
    runs.set_xticks(range(len(names)), two_line)
    runs.set_xlim(-0.5, len(names) - 0.5)
    runs.tick_params(axis="x", length=0)
    runs.set_ylabel("vs other conditions")
    if top:  # the panels are the same in every row, so only the top one names them
        full.set_title(f"{len(groups)} runs", loc="left", color=INK)
        block.set_title("block means", loc="left", color=INK)
        runs.set_title("each run (bar = mean)", loc="left", color=INK)
    return runs


def fig_crossplay_finals(exp: str, root: Path, out: Path) -> None:
    """F4 (across runs), from runs/<exp>/crossplay_finals.json. Writes f4_finals.pdf: one row per
    matrix in the file (finals_measures), first the opening bank's (every run's final checkpoint),
    then the starting position's (scripts/crossplay.py), each with three panels:

    1. the full matrix, runs grouped by condition (thin white lines between the groups);
    2. the mean of each condition-against-condition block (evaluate.block_means), value printed:
       these are the head-to-head numbers (1 and 2 share the row's colour scale);
    3. each run's mean score against every run of the other conditions, one dot per seed (colour =
       sampler, as in F1-F3), with the condition's mean as a bar: the seed spread behind panel 2.

    Each row has its own colour scale, because the start position's differences are several times
    the bank's, but panel 3 shares its y axis across the rows, so the sizes compare directly."""
    path = root / exp / rundir.CROSSPLAY_FINALS_FILE
    if not path.exists():
        raise Skip(f"no {path.name} for {exp} (make crossplay EXPS={exp})")
    measures = finals_measures(json.loads(path.read_text()))

    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(WIDTH, 1.95 * len(measures)), layout="constrained")
        subs = fig.subfigures(len(measures), 1, squeeze=False)[:, 0]
        runs_axes = [
            _finals_row(sub, measure, top=i == 0) for i, (sub, measure) in enumerate(zip(subs, measures))
        ]
        for ax in runs_axes[1:]:
            ax.sharey(runs_axes[0])
        runs_axes[0].set_ylim(*_dots_ylim(measures))  # shared, so it sets every row's
        _save(fig, out / "f4_finals.pdf")
        plt.close(fig)


def fig_endgame_6x6(logs: Logs, out: Path) -> None:
    """F5: 6×6 endgame accuracy vs games, F1's layout with the endgame set's chance line.
    Writes f5_endgame.pdf."""
    chance = chance_endgame()
    two_panel(
        logs,
        "endgame_accuracy",
        "endgame accuracy",
        out / "f5_endgame.pdf",
        reference=(chance, f"chance {chance:.1%}") if chance else None,
    )


# Checkpoint regret (F7, F8), from scripts/regret.py's runs/<exp>/*/seed*/regret.npz. The grid uses
# the reference palette's sequential blue (steps 100-700): one hue, light = little regret.
SEQUENTIAL = ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
GRID_MIN_POSITIONS = 5  # grid cells with fewer distinct positions are left blank: too few to average
GRID_STEPS = {4: (1, 2), 6: (2, 4)}  # (empties, disc differential) bin widths per board; the disc
# differential has the parity of the disc count, so 1-wide bins would leave every other column empty


def load_regret(exp: str, root: Path) -> dict[Condition, list[tuple[dict[str, Any], dict[str, Any]]]]:
    """(arrays, meta) of every run's regret.npz by condition, one per seed that has one."""
    results: dict[Condition, list] = defaultdict(list)
    for run in rundir.find_runs(root, exp):
        path = run / rundir.REGRET_FILE
        if path.exists():
            target, sampling, _ = rundir.run_condition(run)
            results[(target, sampling)].append(regret.load_regret_file(path))
    return dict(results)


def self_regret_rows(results: Sequence[tuple[dict[str, Any], dict[str, Any]]]) -> list[list[dict[str, Any]]]:
    """Per seed, the share of positions where each self-history checkpoint has regret > 0 against
    the final agent, as log-like rows {"games", "self_positive"}, so _plot_condition can draw them."""
    rows = []
    for arrays, _ in results:
        games = [int(name.rsplit("@g", 1)[1]) for name in arrays["self_names"]]
        share = (np.asarray(arrays["self_R"]) > 0).mean(axis=1)
        rows.append([{"games": g, "self_positive": float(x)} for g, x in zip(games, share, strict=True)])
    return rows


def pooled_grid(
    results: Sequence[tuple[dict[str, Any], dict[str, Any]]], board: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(mean max held-out regret per cell over every run, empties edges, disc-differential edges).
    Every run has the same positions, so the pooled mean is the mean of the runs' cell means; cells
    with fewer than GRID_MIN_POSITIONS positions are NaN."""
    first = results[0][0]
    e, d = np.asarray(first["empties"]), np.asarray(first["disc_diff"])
    if any(not np.array_equal(a["empties"], e) or not np.array_equal(a["disc_diff"], d) for a, _ in results):
        raise ValueError("the runs' regret files cover different positions")
    e_step, d_step = GRID_STEPS.get(board, GRID_STEPS[6])
    e_edges = np.arange(e.min() - 0.5, e.max() + e_step, e_step)
    lo = d.min() - (d.min() % d_step)  # align the bins to multiples of the step
    d_edges = np.arange(lo - 0.5, d.max() + d_step, d_step)
    best = np.mean([np.asarray(a["heldout_R"]).max(axis=0) for a, _ in results], axis=0)
    grid, _ = regret.regret_grid(e, d, best, e_edges, d_edges, min_count=GRID_MIN_POSITIONS)
    return grid, e_edges, d_edges


def fig_regret(exp: str, root: Path, out: Path) -> None:
    """F7 (spec §4.9): checkpoint regret of the final agents, from scripts/regret.py's files.
    Writes f7_regret.pdf, three panels:

    1-2. env | negamax: for each earlier checkpoint of the run (x), the share of positions where it
         has regret > 0 against the final agent (self-history; MADRID Fig. 4b analog). Naive vs
         pool as in F1, mean over seeds with a min-max band. Higher = the final agent does worse
         there than that checkpoint would have (forgetting, H2).
    3.   where: mean max held-out regret per (empties × disc differential) cell, pooled over every
         run (MADRID Fig. 6 analog; the conditions' grids look alike). Blank cells hold too few
         positions."""
    results = load_regret(exp, root)
    if not results:
        raise Skip(f"no regret.npz in {exp}'s runs (make regret EXPS={exp})")
    conds = [(t, s) for t in TARGETS for s in SAMPLINGS if (t, s) in results]
    board = rundir.load_run_config(rundir.find_runs(root, exp)[0]).board
    grid, e_edges, d_edges = pooled_grid([r for c in conds for r in results[c]], board)

    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("regret", SEQUENTIAL).with_extremes(bad="white")
    peak = float(np.nanmax(grid)) if np.isfinite(grid).any() else 0.0  # all blank: too few positions
    vmax = max(0.25, math.ceil(peak * 4 - 1e-9) / 4)
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(WIDTH, 1.7), layout="constrained")
        left, right = fig.subfigures(1, 2, width_ratios=[2.1, 1])
        lines = left.subplots(1, 2, sharey=True)
        for ax, target in zip(lines, TARGETS):
            for sampling in SAMPLINGS:
                rows = self_regret_rows(results.get((target, sampling), []))
                _plot_condition(ax, rows, "self_positive", COLORS[sampling], label=sampling)
            ax.set_title(f"{target} ({SHORT[target]})", loc="left", color=INK)
            _thousands(ax)
        lines[0].set_ylim(bottom=0)
        lines[0].set_ylabel("positions where it\nbeats the final agent")
        lines[0].yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.0%}"))
        left.supxlabel("earlier checkpoint (training games)", fontsize=8, color=INK_2)
        _legend(left, lines)  # its own row: the panels are too narrow to share their title row with it

        ax = right.subplots()
        image = ax.pcolormesh(d_edges, e_edges, grid, cmap=cmap, vmin=0, vmax=vmax)
        _heatmap_axes(ax)
        ax.set_title("where (held-out, all runs)", loc="left", color=INK)
        ax.set_xlabel("disc differential")
        ax.set_ylabel("empty squares")
        ax.xaxis.set_major_locator(MultipleLocator(5 if board <= 4 else 10))  # the default gave two ticks
        step = 0.25 if vmax <= 1 else 0.5  # round ticks; vmax is a multiple of 0.25
        ticks = np.arange(0, vmax + 1e-9, step)
        bar = right.colorbar(image, ax=ax, fraction=0.08, pad=0.03, aspect=15, ticks=ticks)
        bar.ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
        bar.outline.set_visible(False)
        bar.ax.tick_params(length=0, labelsize=6.5)
        bar.set_label("mean max regret", fontsize=7, color=INK_2)
        _save(fig, out / "f7_regret.pdf")
        plt.close(fig)


RECOVERY_KS = (1, 2, 3, 5, 10, 20, 50, 100)  # plus each set's full size


def reference_sets(arrays: dict[str, Any]) -> dict[str, np.ndarray]:
    """A regret file's matrices split three ways for F8: self-history, the held-out set's
    checkpoints, and its heuristic players (the held-out names without "@g")."""
    held = np.asarray(arrays["heldout_R"])
    is_ckpt = np.array(["@g" in name for name in arrays["heldout_names"]], dtype=bool)
    return {
        "self-history": np.asarray(arrays["self_R"]),
        "held-out checkpoints": held[is_ckpt],
        "heuristics": held[~is_ckpt],
    }


def recovery_curves(
    results: Sequence[tuple[dict[str, Any], dict[str, Any]]],
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """F8's data: for each of reference_sets, (k, expected share found[run, k]) of the positions
    with true regret > 0 that some reference among k random ones also has regret > 0 on
    (regret.recovery). k runs over RECOVERY_KS up to the set's size, and the size itself; for
    the heuristics only all 3 together."""
    per_run = [(reference_sets(arrays), np.asarray(arrays["true"]) > 0) for arrays, _ in results]
    curves = {}
    for name in per_run[0][0]:
        sizes = {len(sets[name]) for sets, _ in per_run}
        if len(sizes) != 1:
            raise ValueError(f"runs have different numbers of {name} references: {sorted(sizes)}")
        n = sizes.pop()
        ks = np.array([n] if name == "heuristics" else sorted({k for k in RECOVERY_KS if k < n} | {n}))
        curves[name] = (ks, np.array([regret.recovery(sets[name], lost, ks) for sets, lost in per_run]))
    return curves


def fig_true_vs_checkpoint_regret(exp: str, root: Path, out: Path) -> None:
    """F8 (4×4, spec §4.9): can checkpoints stand in for the optimal policy? Of the positions where
    the final agent throws away a result π* keeps (true regret > 0), the share that k references
    drawn at random also find (regret > 0), against k on a log axis: the self-history and held-out
    checkpoints as curves (mean over every run, min-max band), the 3 heuristics as one point.
    Exact expectations over the draws (regret.recovery). Writes f8_true_vs_checkpoint_regret.pdf."""
    results = [r for runs in load_regret(exp, root).values() for r in runs if "true" in r[0]]
    if not results:
        raise Skip(f"no regret.npz with true regret in {exp}'s runs (4×4 only; make regret EXPS={exp})")
    curves = recovery_curves(results)
    styles = {"held-out checkpoints": INK, "self-history": MUTED}
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(3.3, 1.8), layout="constrained")
        for name, color in styles.items():
            ks, shares = curves[name]
            label = f"{name} (all {ks[-1]})"
            ax.plot(ks, shares.mean(axis=0), color=color, marker="o", markersize=2.5, label=label)
            if len(shares) > 1:
                ax.fill_between(ks, shares.min(axis=0), shares.max(axis=0), color=color, alpha=0.18, lw=0)
        ks, shares = curves["heuristics"]
        ax.plot(ks, shares.mean(axis=0), linestyle="none", marker="o", markersize=4, markerfacecolor="white",
                markeredgecolor=INK_2, markeredgewidth=1.0, label="the 3 heuristics")  # fmt: skip
        ax.legend(loc="lower right", handlelength=1.6, borderaxespad=0.2)
        ax.set_xscale("log")
        ax.set_xticks([1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"])
        ax.minorticks_off()
        ax.set_ylim(0, 1.02)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.0%}"))
        ax.set_xlabel("references drawn at random")
        ax.set_ylabel("true-regret positions\nthey also find")
        ax.set_title(f"{len(results)} runs, all conditions", loc="left", color=INK)
        _save(fig, out / "f8_true_vs_checkpoint_regret.pdf")
        plt.close(fig)


# --- T1 -----------------------------------------------------------------------------------------------

T1_COLUMNS = [  # (summarize_run key, header, decimals)
    ("final", "Final", 3),
    ("peak", "Peak", 3),
    ("max_drawdown", "Max drawdown", 3),
    ("forgetting_events", "Forgetting events", 1),
    ("spearman", r"Spearman $\rho$", 2),
]
START_COLUMN = ("start", "From start", 3)  # added by table_summary when the cross-play file has it
T1_MAIN = ("final", "spearman", "start")  # the report's main-text table: t1_summary.tex
T1_STABILITY = ("peak", "max_drawdown", "forgetting_events")  # its appendix table: t1_stability.tex


def common_horizon(logs: Logs) -> int:
    """The last eval point every run in the experiment has reached."""
    return min(rows[-1]["games"] for runs in logs.values() for rows in runs)


def summaries(logs: Logs, key: str) -> dict[Condition, dict[str, np.ndarray]]:
    """summarize_run per seed, as arrays over seeds: {condition: {column: values}}. Every run is cut
    at common_horizon(logs) first, so runs that are still going are compared with the others at the
    same point in training ("final" = the last FINAL_POINTS eval points up to there)."""
    horizon = common_horizon(logs)
    out = {}
    for cond, runs in logs.items():
        per_seed = [summarize_run([r for r in rows if r["games"] <= horizon], key) for rows in runs]
        out[cond] = {c: np.array([s[c] for s in per_seed], dtype=float) for c, _, _ in T1_COLUMNS}
    return out


def _mean_sd(x: np.ndarray) -> tuple[float, float]:
    x = x[~np.isnan(x)]
    if not len(x):
        return math.nan, math.nan
    return float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else math.nan


def _gap(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """mean(a) − mean(b) and its standard error (Welch); SE is NaN with fewer than 2 seeds a side."""
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if not len(a) or not len(b):
        return math.nan, math.nan
    se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)) if min(len(a), len(b)) > 1 else math.nan
    return float(a.mean() - b.mean()), se


def t1_rows(
    stats: dict[Condition, dict[str, np.ndarray]],
    columns: Sequence[tuple[str, str, int]] = T1_COLUMNS,
) -> list[tuple[str, str, list[tuple[float, float]]]]:
    """[(kind, label, [(value, spread) per column])]. kind is "cond" (mean ± sd over seeds) or "gap"
    (difference of means ± SE). Gap rows: pool − naive under each target, negamax − env under each
    sampler (the target effect), then H4. H4 is the 2×2 interaction, the same number (up to sign)
    whichever factor's gaps it is written with, so it appears once."""
    rows = []
    for target in TARGETS:
        for sampling in SAMPLINGS:
            if (target, sampling) in stats:
                s = stats[(target, sampling)]
                rows.append(("cond", f"{target}-{sampling}", [_mean_sd(s[c]) for c, _, _ in columns]))
    gaps = {}
    for target in TARGETS:
        if (target, "naive") in stats and (target, "pool") in stats:
            pool, naive = stats[(target, "pool")], stats[(target, "naive")]
            gaps[target] = {c: (pool[c], naive[c]) for c, _, _ in columns}
            rows.append(("gap", f"pool - naive ({target})", [_gap(*gaps[target][c]) for c, _, _ in columns]))
    for sampling in SAMPLINGS:
        if ("negamax", sampling) in stats and ("env", sampling) in stats:
            neg, env = stats[("negamax", sampling)], stats[("env", sampling)]
            rows.append(("gap", f"negamax - env ({sampling})", [_gap(neg[c], env[c]) for c, _, _ in columns]))
    if len(gaps) == 2:  # H4: is the pool's effect bigger under env than under negamax?
        h4 = []
        for c, _, _ in columns:
            (ge, se_e), (gn, se_n) = _gap(*gaps["env"][c]), _gap(*gaps["negamax"][c])
            h4.append((ge - gn, math.hypot(se_e, se_n)))
        rows.append(("gap", "H4: env gap - negamax gap", h4))
    return rows


def _fmt(value: float, spread: float, decimals: int, signed: bool, tex: bool) -> str:
    if math.isnan(value):
        return "--" if tex else "-"
    v = f"{value:+.{decimals}f}" if signed else f"{value:.{decimals}f}"
    if math.isnan(spread):
        return f"${v}$" if tex else v
    pm = r" \pm " if tex else " ± "
    return f"${v}{pm}{spread:.{decimals}f}$" if tex else f"{v}{pm}{spread:.{decimals}f}"


def _tex_label(label: str) -> str:
    if label.startswith("pool - naive"):
        target = label[label.index("(") + 1 : -1]
        return rf"\poolS{{}}$-$\naiveS{{}}, {LATEX_NAMES[target]}"
    if label.startswith("negamax - env"):
        sampling = label[label.index("(") + 1 : -1]
        return rf"\negT{{}}$-$\envT{{}}, {LATEX_NAMES[sampling]}"
    if label.startswith("H4"):
        return r"H4: \envT{} gap $-$ \negT{} gap"
    target, sampling = label.split("-")
    return f"{LATEX_NAMES[target]}-{LATEX_NAMES[sampling]}"


def _t1_tex(
    rows: list[tuple[str, str, list[tuple[float, float]]]],
    columns: Sequence[tuple[str, str, int]],
    keys: Sequence[str],
    notes: str,
) -> str:
    """One LaTeX table of T1's rows, with the columns whose key is in `keys` (in `columns` order):
    a booktabs tabular in a threeparttable, the notes below it wrapping at its width."""
    picked = [i for i, (c, _, _) in enumerate(columns) if c in keys]
    tex = [
        r"\begin{threeparttable}",
        r"\begin{tabular}{l" + "c" * len(picked) + "}",
        r"\toprule",
        " & ".join(["", *(columns[i][1] for i in picked)]) + r" \\",
        r"\midrule",
    ]
    previous = "cond"
    for kind, label, cells in rows:
        if kind != previous:
            tex.append(r"\midrule")
            previous = kind
        values = [_fmt(*cells[i], columns[i][2], kind == "gap", tex=True) for i in picked]
        tex.append(" & ".join([_tex_label(label), *values]) + r" \\")
    tex += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{tablenotes}[flushleft]",
        r"\footnotesize",
        rf"\item[] {notes}",
        r"\end{tablenotes}",
        r"\end{threeparttable}",
    ]
    return "\n".join(tex) + "\n"


def table_summary(
    logs: Logs,
    out: Path,
    key: str = "score_positional",
    start: tuple[dict[Condition, np.ndarray], int] | None = None,
) -> None:
    """T1: evaluate.summarize_run numbers, mean ± std across seeds, plus the (pool − naive) gap per
    target type (H4). `out` is a directory that may not exist yet. All six columns don't fit the
    report's 5.5 in text width, even in footnotesize, so the LaTeX comes in two tables (no `table`
    wrapper; the report supplies the captions):

    t1_summary.tex    main text: Final, Spearman rho, From start (T1_MAIN)
    t1_stability.tex  appendix: Peak, Max drawdown, Forgetting events (T1_STABILITY)

    Each is a booktabs tabular inside a threeparttable, so its notes wrap at the table's own width
    (the report loads threeparttable).

    With `start` (crossplay_start_scores), a last column "From start": each run's start-position
    cross-play score against the other conditions, as in F4's bottom-right panel. It is left out,
    with a note, unless it covers as many seeds of each condition as the logs do (crossplay.py
    skips the across matrix while any run is unfinished, so a stale file has fewer).

    Also writes t1_summary.txt (every column, as plain text) and prints it."""
    stats = summaries(logs, key)
    columns = list(T1_COLUMNS)
    start_note = start_note_tex = ""
    if start is not None:
        scores, levels = start
        if {c: len(v) for c, v in scores.items()} == {c: len(runs) for c, runs in logs.items()}:
            for cond, values in scores.items():
                stats[cond]["start"] = values
            columns.append(START_COLUMN)
            start_note = (
                f"From start: start-position cross-play score vs the other conditions, each run's last "
                f"{levels} checkpoints (gap SEs are rough: the runs played each other). "
            )
            start_note_tex = start_note.replace("From start:", r"\emph{From start}:")
        else:
            print(
                "       [T1] From start left out: crossplay_finals.json doesn't cover these runs (make crossplay)"
            )
    rows = t1_rows(stats, columns)
    seeds = sorted({len(runs) for runs in logs.values()})
    horizon = common_horizon(logs)
    cut = horizon < max(rows[-1]["games"] for runs in logs.values() for rows in runs)
    cut_note = f"All runs cut at {horizon:,} games (the shortest run). " if cut else ""
    out.mkdir(parents=True, exist_ok=True)

    key_tex = key.replace("_", r"\_")
    seed_word = "seed" if seeds == [1] else "seeds"
    head = rf"Metric: \texttt{{{key_tex}}}; {'/'.join(map(str, seeds))} {seed_word} per condition. {cut_note}"
    tail = r"Condition rows: mean $\pm$ std over seeds. Gap rows: difference of means $\pm$ standard error."
    main_notes = (
        f"{head}Final: mean of the last {FINAL_POINTS} eval points. Spearman $\\rho$: self-play score vs the "
        f"metric over each run's eval points. {start_note_tex}{tail}"
    )
    stability_notes = (
        f"{head}Peak: the highest eval point. Max drawdown: the peak minus the lowest point at or after it. "
        f"Forgetting events: falls of more than 10 points below the running maximum. {tail}"
    )
    (out / "t1_summary.tex").write_text(_t1_tex(rows, columns, T1_MAIN, main_notes))
    (out / "t1_stability.tex").write_text(_t1_tex(rows, columns, T1_STABILITY, stability_notes))

    width = max(len(label) for _, label, _ in rows) + 2
    lines = [
        f"T1 ({key}; final = mean of the last {FINAL_POINTS} eval points; condition rows mean ± sd "
        f"over seeds, gap rows difference ± SE). {cut_note}{start_note}".rstrip(),
        f"{'':{width}}"
        + "".join(f"{h.replace('$', '').replace(chr(92) + 'rho', 'rho'):>20}" for _, h, _ in columns),
    ]
    for kind, label, cells in rows:
        lines.append(
            f"{label:{width}}"
            + "".join(
                f"{_fmt(v, s, d, kind == 'gap', tex=False):>20}" for (v, s), (_, _, d) in zip(cells, columns)
            )
        )
    (out / "t1_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join("       " + line for line in lines))


# --- E10: against perfect play (scripts/perfect_play.py -> tables/<exp>/perfect_play.json) -------------


def load_perfect_play(tables: Path) -> dict[str, Any]:
    path = tables / "perfect_play.json"
    if not path.exists():
        raise Skip(f"no {path} yet (make perfect-play)")
    return json.loads(path.read_text())


def _by_condition(data: dict[str, Any], rows_of: Callable[[dict[str, Any]], list[dict[str, Any]]]) -> Logs:
    """perfect_play.json's runs ("env-pool/seed0") grouped by condition, as log-like rows for curve()."""
    logs: Logs = defaultdict(list)
    for name, run in sorted(data["runs"].items()):
        target, sampling = name.split("/")[0].split("-")
        logs[(target, sampling)].append(rows_of(run))
    return dict(logs)


def fig_perfect_line(tables: Path, out: Path) -> None:
    """F11: each final's value estimate (max Q for the side to move) along Takizawa's optimal line,
    where every position is a draw, so the truth is 0 throughout. The ticks name the values, so the
    dotted line at 0 needs no label (one would sit on the curves, which cross it everywhere)."""
    data = load_perfect_play(tables)
    logs = _by_condition(
        data, lambda run: [{"games": r["move"], "max_q": r["max_q"]} for r in run["final"]["positions"]]
    )
    two_panel(
        logs,
        "max_q",
        "value estimate (max Q)",
        out / "f11_perfect_line.pdf",
        reference=(0.0, ""),
        ylim=(-1.0, 1.0),
        xlabel="move on Takizawa's perfect line",
        thousands=False,
        yticks=[(-1.0, "loss −1"), (-0.5, ""), (0.0, "draw 0"), (0.5, ""), (1.0, "win +1")],
    )


def fig_perfect_agreement(tables: Path, out: Path) -> None:
    """F12: how many of the line's 60 moves each checkpoint picks (a mirror image counts), over
    training, against a random legal move's expected count."""
    data = load_perfect_play(tables)
    logs = _by_condition(data, lambda run: run["curve"])
    two_panel(
        logs,
        "matches",
        "matches the line (of 60)",
        out / "f12_perfect_agreement.pdf",
        reference=(data["random_baseline"]["matches"], "random legal move"),
        ylim=(0, 60),
    )


# F13 (added Dec 14): the two series beside the original run take categorical slots 3 and 7 (aqua,
# violet; validated all-pairs: CVD ΔE 27.0, normal-vision ΔE 33.7). Slots 1-2 stay the samplers'.
# Aqua is under 3:1 on white, so both carry markers and a legend, and the table has every number.
FINETUNE_COLORS = {"visitor": "#00b894", "control": "#6a4ce2"}
FINETUNE_LABELS = {"visitor": "nightly, with visitors' games", "control": "nightly, control"}


def _training_panels(
    data: dict[str, Any],
    value: Callable[[dict[str, Any]], float],
    path: Path,
    ylabel: str,
    ylim: tuple[float, float],
    tick: float,
    band: Callable[[dict[str, Any]], tuple[float, float]] | None = None,
    references: Sequence[tuple[float, str, str]] = (),
) -> None:
    """F13's layout, one panel per agent: the original run's checkpoints (with a band if given), then
    each nightly copy from 1M on, starting from the final checkpoint. `references`: (y, label,
    linestyle) lines, labelled at their right end; an empty label draws an unlabelled line."""
    agents = list(dict.fromkeys(r["agent"] for r in data["checkpoints"]))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(agents), figsize=(WIDTH, 2.5), sharey=True)
        for ax, agent in zip(np.atleast_1d(axes), agents):
            rows = sorted(
                (r for r in data["checkpoints"] if r["agent"] == agent), key=lambda r: r["games_trained"]
            )
            x = np.array([r["games_trained"] for r in rows]) / 1e6
            y = np.array([value(r) for r in rows])
            if band is not None:
                lo, hi = (np.array([band(r)[i] for r in rows]) for i in (0, 1))
                ax.fill_between(x, lo, hi, color=GRID, lw=0)
            ax.plot(x, y, color=INK_2, label="original training" + (", 95% band" if band else ""))
            final = x[-1]
            for arm in ("visitor", "control"):
                ns = sorted(
                    (r for r in data["nightly"] if r["agent"] == agent and r["arm"] == arm),
                    key=lambda r: r["night"],
                )
                if not ns:
                    continue
                nx = np.array([final] + [r["games_trained"] / 1e6 for r in ns])
                ny = np.array([y[-1]] + [value(r) for r in ns])
                ax.plot(nx, ny, color=FINETUNE_COLORS[arm], lw=1.0, marker="o", ms=2.6, markevery=slice(1, None),
                        label=FINETUNE_LABELS[arm])  # fmt: skip
            for ref, label, ls in references:
                ax.axhline(ref, color=MUTED, lw=0.6, ls=ls)
                if label:
                    ax.text(0.99, ref, label, transform=ax.get_yaxis_transform(), ha="right", va="bottom",
                            color=INK_2, fontsize=6.5)  # fmt: skip
            ax.axvline(final, color=MUTED, lw=0.6, ls=":")
            ax.text(final, ylim[0] + 0.04 * (ylim[1] - ylim[0]), " nightly fine-tuning →", color=INK_2,
                    fontsize=6.5, va="bottom")  # fmt: skip
            ax.set_title(agent.replace(" (", "\n(", 1), color=INK)
            ax.set_xlabel("self-play games (millions)")
            ax.set_ylim(*ylim)
            ax.set_xlim(0, None)
            ax.yaxis.set_major_locator(MultipleLocator(tick))
        np.atleast_1d(axes)[0].set_ylabel(ylabel)
        handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        _save(fig, path)
        plt.close(fig)


def fig_lievaart_curve(tables: Path, out: Path) -> None:
    """F13: score against Lievaart's level 3 (4 plies) at every checkpoint of the site's two runs,
    200 games each with a Wilson 95% band, then each nightly copy's score in the same setting from
    1M games on. The dotted lines mark an even score and where the fine-tuning starts."""
    path = tables / "lievaart_curve.json"
    if not path.exists():
        raise Skip(f"no {path} yet (make lievaart-curve)")
    _training_panels(
        json.loads(path.read_text()),
        lambda r: r["bank"]["score"],
        out / "f13_lievaart_curve.pdf",
        "score vs Lievaart level 3",
        (0, 1),
        0.25,
        band=lambda r: tuple(r["bank"]["ci95"]),
        references=[(0.5, "", ":")],
    )


def fig_endgame_grading(tables: Path, out: Path) -> None:
    """F14: the share of moves that make a mistake (a worse exact result than the best move) on the
    endgame test set (1-20 empties, E10 addition of Dec 14), at every checkpoint of the site's two
    runs, then each nightly copy from 1M games on. The same positions for every player, so there's
    no sampling band; a random legal move and Lievaart's level 3 are the labelled reference lines."""
    path = tables / "endgame_grading.json"
    if not path.exists():
        raise Skip(f"no {path} yet (make endgame-grading)")
    data = json.loads(path.read_text())
    refs = data["references"]
    random_rate = refs["random"]["mistake_rate"]
    top = math.ceil(random_rate * 1.15 / 0.05) * 0.05
    _training_panels(
        data,
        lambda r: r["graded"]["mistake_rate"],
        out / "f14_endgame_grading.pdf",
        "mistake rate, last 20 moves",
        (0, top),
        0.05 if top <= 0.3 else 0.1,
        references=[
            (random_rate, "random legal move", "--"),
            (refs["lievaart"]["mistake_rate"], f"Lievaart level {refs['lievaart']['level']}", ":"),
        ],
    )


def _try(name: str, fn: Callable[..., None], *args: Any) -> None:
    try:
        fn(*args)
        print(f"[ok]   {name}")
    except NotImplementedError as e:
        print(f"[todo] {name}: {e}")
    except Skip as e:
        print(f"[skip] {name}: {e}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--exp", nargs="+", default=["e1-4x4", "e2-6x6"])
    p.add_argument("--runs-root", type=Path, default=ROOT / "runs")
    p.add_argument("--figures", type=Path, default=ROOT / "figures")
    p.add_argument("--tables", type=Path, default=ROOT / "tables")
    p.add_argument(
        "--web", type=Path, help="also save each figure as SVG here (the demo: web/public/figures)"
    )
    args = p.parse_args(argv)
    global WEB_FIGURES
    WEB_FIGURES = args.web
    args.figures.mkdir(parents=True, exist_ok=True)
    args.tables.mkdir(parents=True, exist_ok=True)

    for exp in args.exp:
        board, logs = load_experiment(exp, args.runs_root)
        if not logs:
            print(f"[skip] {exp}: no runs with logs under {args.runs_root / exp}")
            continue
        n_runs = sum(len(v) for v in logs.values())
        print(f"{exp}: {board}×{board}, {n_runs} runs across {len(logs)} conditions")
        fig_dir = args.figures / exp
        fig_dir.mkdir(parents=True, exist_ok=True)
        key, _ = external_metric(board)
        _try("F3 self-play vs external", fig_selfplay_vs_external, logs, fig_dir, board)
        _try("F4 cross-play within runs", fig_crossplay, exp, args.runs_root, fig_dir)
        _try("F4 cross-play across runs", fig_crossplay_finals, exp, args.runs_root, fig_dir)
        _try("F7 checkpoint regret", fig_regret, exp, args.runs_root, fig_dir)
        start = crossplay_start_scores(exp, args.runs_root)
        _try("T1 summary table", table_summary, logs, args.tables / exp, key, start)
        if board == 4:
            _try("F1 4×4 accuracy", fig_accuracy_4x4, logs, fig_dir)
            _try("F8 true vs checkpoint regret", fig_true_vs_checkpoint_regret, exp, args.runs_root, fig_dir)
        if board in (6, 8):
            _try("F2 scores", fig_scores_6x6, logs, fig_dir)
        if board == 6:
            _try("F5 endgame accuracy", fig_endgame_6x6, logs, fig_dir)
        if board == 8:
            _try("F11 value along the perfect line", fig_perfect_line, args.tables / exp, fig_dir)
            _try("F12 agreement with perfect play", fig_perfect_agreement, args.tables / exp, fig_dir)
            _try("F13 Lievaart level 3 across training", fig_lievaart_curve, args.tables / exp, fig_dir)
            _try("F14 endgame mistakes across training", fig_endgame_grading, args.tables / exp, fig_dir)


if __name__ == "__main__":
    main()
