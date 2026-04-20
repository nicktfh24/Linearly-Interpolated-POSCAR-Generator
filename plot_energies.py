#!/usr/bin/env python3
"""
plot_energies.py
================

Parse VASP OSZICAR files from a directory tree of config-coordinate
VASP runs (as produced by :mod:`poscar_interpolator`) and plot the
converged total free energy as a function of the step value ``x``.

Typical workflow
----------------
After :mod:`poscar_interpolator` has populated ``runs/<n>/POSCAR`` and
each subdirectory has been run in VASP to produce ``runs/<n>/OSZICAR``::

    python plot_energies.py runs \\
        --x-min -0.5 --dx 0.1 \\
        --label "U=4, VdW" \\
        --output energy_curve.png

To overlay multiple scans::

    python plot_energies.py \\
        --scan runs_U0:"U = 0" \\
        --scan runs_U4:"U = 4" \\
        --scan runs_U8:"U = 8" \\
        --x-min -0.5 --dx 0.1 \\
        --output compare.png

As a library
------------
    from plot_energies import gather_energies, plot_energy_curves
    x, E = gather_energies("runs/", step_values=np.arange(-0.5, 1.55, 0.1))
    plot_energy_curves([(x, E, "my scan")])
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np


# OSZICAR lines report the free energy at each ionic step, e.g.
#     1 F= -.47409523E+03 E0= -.47409525E+03  d E =-.473095E+03
# The final "F=" in the file is the converged free energy.
_F_RE = re.compile(
    r"F=\s*([+\-]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][+\-]?\d+)?)"
)


def parse_oszicar_energy(oszicar_path: Union[str, Path]) -> float:
    """Return the last ``F=`` free energy from an OSZICAR file.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If no ``F=`` line is found (i.e. the run did not complete an
        electronic step).
    """
    text = Path(oszicar_path).read_text()
    matches = _F_RE.findall(text)
    if not matches:
        raise ValueError(f"No 'F=' entry found in {oszicar_path!s}.")
    # VASP sometimes writes Fortran-style "D" exponents; normalize.
    return float(matches[-1].replace("D", "E").replace("d", "e"))


# ---------------------------------------------------------------------------
# Gathering energies from a run directory
# ---------------------------------------------------------------------------

def _subdir_name(x: float, scheme: str) -> str:
    if scheme == "index10":
        return str(int(round(x * 10)))
    if scheme == "float":
        return f"{x:+.3f}"
    raise ValueError(f"Unknown naming scheme {scheme!r}.")


def gather_energies(run_dir: Union[str, Path],
                    step_values: Iterable[float],
                    naming: str = "index10",
                    oszicar_name: str = "OSZICAR",
                    missing: str = "skip",
                    ) -> Tuple[np.ndarray, np.ndarray]:
    """Walk a tree of VASP subdirectories and collect energies.

    Expects the layout produced by :func:`poscar_interpolator.interpolate_poscars`::

        run_dir/<name(x_i)>/OSZICAR

    Parameters
    ----------
    run_dir
        Base directory containing one subdirectory per step.
    step_values
        Iterable of step values ``x`` used when the structures were generated.
    naming
        Must match the naming scheme used at generation time
        (``"index10"`` or ``"float"``).
    oszicar_name
        Filename within each subdirectory to parse (default ``"OSZICAR"``).
    missing
        How to handle missing or unparseable OSZICARs:

        * ``"skip"``  -- drop the step from the returned arrays.
        * ``"nan"``   -- keep the step with energy ``np.nan``.
        * ``"raise"`` -- raise the underlying exception.

    Returns
    -------
    x : ndarray
        Step values for which an energy was successfully read.
    energies : ndarray
        Corresponding free energies in eV.
    """
    run_dir = Path(run_dir)
    xs: List[float] = []
    Es: List[float] = []
    for x in step_values:
        sub = run_dir / _subdir_name(float(x), naming) / oszicar_name
        try:
            E = parse_oszicar_energy(sub)
        except (FileNotFoundError, ValueError) as exc:
            if missing == "skip":
                continue
            if missing == "nan":
                xs.append(float(x))
                Es.append(np.nan)
                continue
            raise RuntimeError(f"Failed to read energy from {sub}: {exc}") from exc
        xs.append(float(x))
        Es.append(E)
    return np.asarray(xs), np.asarray(Es)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

# A small cycled palette; used only when the user does not specify colors.
DEFAULT_COLORS = (
    "#D6292A",  # red
    "#292AD6",  # blue
    "#2AD629",  # green
    "#6a3d9a",  # purple
    "#ff7f0e",  # orange
    "#17becf",  # cyan
)


def plot_energy_curves(
    datasets: Sequence[Tuple[np.ndarray, np.ndarray, str]],
    ax: Optional[plt.Axes] = None,
    colors: Optional[Sequence[str]] = None,
    linestyles: Optional[Sequence[str]] = None,
    marker: str = "o",
    markersize: float = 4.0,
    hollow_markers: bool = True,
    mark_endpoints: bool = True,
    xlabel: str = "configuration coordinate $x$",
    ylabel: str = "Free energy (eV)",
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (9.0, 6.0),
) -> plt.Axes:
    """Plot one or more ``(x, E, label)`` datasets on a shared axis.

    Parameters
    ----------
    datasets
        Sequence of ``(x, energies, label)`` triples.
    ax
        Existing axis to draw on. If None, a new figure is created.
    colors, linestyles
        Per-dataset style sequences (cycled if shorter than ``datasets``).
    hollow_markers
        Draw markers with white face (open-circle style).
    mark_endpoints
        Draw dashed vertical guides at x = 0 and x = 1.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    colors = list(colors) if colors is not None else list(DEFAULT_COLORS)
    linestyles = list(linestyles) if linestyles is not None else ["-"]

    if mark_endpoints:
        for x_guide in (0.0, 1.0):
            ax.axvline(x=x_guide, color="grey", linestyle="--", linewidth=0.8)

    face_kwargs = dict(fillstyle="none", mfc="white") if hollow_markers else {}

    for i, (x, E, label) in enumerate(datasets):
        ax.plot(
            x, E,
            color=colors[i % len(colors)],
            linestyle=linestyles[i % len(linestyles)],
            marker=marker, markersize=markersize,
            label=label,
            **face_kwargs,
        )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.tick_params(direction="in", which="both", top=True, right=True)
    if any(label for _, _, label in datasets):
        ax.legend()
    return ax


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_scan(spec: str) -> Tuple[Path, str]:
    """Parse a '--scan DIR:LABEL' argument into ``(Path, label)``."""
    if ":" in spec:
        path_str, label = spec.split(":", 1)
    else:
        path_str, label = spec, Path(spec).name
    return Path(path_str), label


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="plot_energies",
        description=(
            "Gather energies from OSZICAR files across a "
            "config-coordinate scan and plot E(x)."
        ),
    )
    p.add_argument("run_dir", nargs="?", default=None,
                   help="single scan directory (alternative to --scan)")
    p.add_argument("--scan", action="append", default=[],
                   metavar="DIR[:LABEL]",
                   help=("scan directory with optional legend label, "
                         "e.g. runs_U4:'U = 4'. Repeat to overlay multiple scans."))
    p.add_argument("--label", default=None,
                   help="legend label when using the positional run_dir form")

    grid = p.add_argument_group("step grid (must match the grid used for generation)")
    grid.add_argument("--x-min", type=float, default=0.0)
    grid.add_argument("--x-max", type=float, default=1.0)
    grid.add_argument("--dx",    type=float, default=0.1)
    grid.add_argument("--steps", type=float, nargs="+", default=None,
                      help="explicit list of step values; overrides --x-min/--x-max/--dx")
    grid.add_argument("--naming", default="index10",
                      choices=["index10", "float"],
                      help="subdirectory naming scheme used at generation time")
    grid.add_argument("--missing", default="skip",
                      choices=["skip", "nan", "raise"],
                      help="behavior when an OSZICAR is missing or unparseable")

    fig = p.add_argument_group("figure")
    fig.add_argument("-o", "--output", default=None,
                     help="save figure to this path instead of showing it")
    fig.add_argument("--title", default=None)
    fig.add_argument("--no-endpoints", action="store_true",
                     help="omit the dashed guides at x = 0 and x = 1")
    fig.add_argument("--dpi", type=float, default=150.0)
    return p


def main(argv: Union[List[str], None] = None) -> None:
    args = _build_parser().parse_args(argv)

    if args.steps is not None:
        step_values = np.asarray(args.steps, dtype=float)
    else:
        step_values = np.arange(args.x_min, args.x_max + args.dx / 2, args.dx)

    scans: List[Tuple[Path, str]] = [_parse_scan(s) for s in args.scan]
    if args.run_dir is not None:
        label = args.label or Path(args.run_dir).name
        scans.insert(0, (Path(args.run_dir), label))

    if not scans:
        raise SystemExit(
            "No scan directory specified. "
            "Pass a positional RUN_DIR or one or more --scan DIR[:LABEL]."
        )

    datasets: List[Tuple[np.ndarray, np.ndarray, str]] = []
    for run_dir, label in scans:
        x, E = gather_energies(
            run_dir, step_values,
            naming=args.naming, missing=args.missing,
        )
        if x.size == 0:
            print(f"warning: no energies found under {run_dir}; skipping.")
            continue
        datasets.append((x, E, label))

    if not datasets:
        raise SystemExit("No energies could be read from any scan.")

    ax = plot_energy_curves(
        datasets,
        mark_endpoints=not args.no_endpoints,
        title=args.title,
    )
    plt.tight_layout()

    if args.output:
        plt.savefig(args.output, dpi=args.dpi)
        print(f"Saved figure to {args.output}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
