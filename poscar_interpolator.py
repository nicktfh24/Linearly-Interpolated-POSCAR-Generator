#!/usr/bin/env python3
"""
poscar_interpolator.py
======================

Linearly interpolate between two VASP POSCAR structures along a
configuration coordinate ``x``, writing one interpolated POSCAR per
step into its own subdirectory ready for a VASP run.

For two endpoints (typically a ground state and a metastable state that
share the same atom list and atom ordering), the script produces:

    coords(x)  = coords_init  + x * Delta_coords            (Direct, MIC)
    lattice(x) = lattice_init + x * (lattice_final - lattice_init)

Here ``Delta_coords`` is the minimum-image displacement in direct
(fractional) coordinates::

    Delta = (coords_final - coords_init + 0.5) mod 1.0 - 0.5

which ensures each atom takes the shortest periodic path between the
two endpoints. The step grid ``x`` may extend below 0 and above 1 to
probe the potential outside the endpoints (useful for mapping
double-well potentials or soft-mode instabilities).

Command-line
------------
    python poscar_interpolator.py INITIAL FINAL \\
        --x-min -0.5 --x-max 1.5 --dx 0.1 \\
        --output-dir runs/

As a library
------------
    from poscar_interpolator import interpolate_poscars
    interpolate_poscars("Slab-GS-POSCAR", "Slab-MS-POSCAR",
                        steps=np.arange(-0.5, 1.55, 0.1),
                        output_dir="runs")

Notes
-----
Only the POSCAR is generated. INCAR, KPOINTS, and POTCAR must be
supplied separately (e.g. copied into each subdirectory by the
user's job-submission workflow).

The minimum-image convention is only applied for Direct-mode
coordinates. If both endpoints are in Cartesian mode, pass
``mic=False`` or convert to Direct first.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable, Iterable, List, Tuple, Union

import numpy as np


# ---------------------------------------------------------------------------
# POSCAR I/O
# ---------------------------------------------------------------------------

def read_poscar(filename: Union[str, Path]
                ) -> Tuple[np.ndarray, str, np.ndarray]:
    """Read a VASP POSCAR/CONTCAR file.

    Returns
    -------
    coords : (N, 3) ndarray
        Atomic coordinates in the file's native mode (Direct or Cartesian).
        Any trailing selective-dynamics T/F flags are stripped.
    header_str : str
        Multiline string holding title, scale, atom labels, atom counts,
        an optional ``"Selective dynamics"`` line, and the coordinate-mode
        line. The lattice lines are intentionally excluded so the lattice
        can be interpolated independently.
    lattice : (3, 3) ndarray
        Lattice vectors exactly as written, prior to applying the scale.
    """
    with open(filename, "r") as f:
        lines = [ln.rstrip("\n") for ln in f]
    lines = [ln for ln in lines if ln.strip() != ""]

    if len(lines) < 8:
        raise ValueError(f"{filename!s}: POSCAR appears too short to parse.")

    title = lines[0].strip()
    scale = float(lines[1].strip())

    lattice = np.array(
        [list(map(float, lines[i].split())) for i in range(2, 5)],
        dtype=float,
    )

    # The line after the lattice is either atom labels (strings)
    # or atom counts (ints). Sniff which.
    after_lat = lines[5].split()

    def _all_ints(parts):
        try:
            [int(p) for p in parts]
            return True
        except ValueError:
            return False

    if _all_ints(after_lat):
        atom_labels = [f"X{i + 1}" for i in range(len(after_lat))]
        atom_counts = list(map(int, after_lat))
        idx = 6
    else:
        atom_labels = after_lat
        atom_counts = list(map(int, lines[6].split()))
        idx = 7

    natoms = int(sum(atom_counts))

    selective = False
    if lines[idx].strip().lower().startswith("s"):
        selective = True
        idx += 1

    mode_raw = lines[idx].strip().lower()
    coord_mode = "Direct" if mode_raw.startswith("d") else "Cartesian"
    idx += 1

    if idx + natoms > len(lines):
        raise ValueError(
            f"{filename!s}: only {len(lines) - idx} coordinate lines "
            f"found, expected {natoms}."
        )
    coords = np.array(
        [list(map(float, lines[idx + i].split()[:3])) for i in range(natoms)],
        dtype=float,
    )

    header_lines = [
        title,
        f"{scale:.16f}",
        "  " + "  ".join(atom_labels),
        "  " + "  ".join(str(c) for c in atom_counts),
    ]
    if selective:
        header_lines.append("Selective dynamics")
    header_lines.append(coord_mode)
    header_str = "\n".join(header_lines)

    return coords, header_str, lattice


def write_poscar(filename: Union[str, Path],
                 coords: np.ndarray,
                 header_str: str,
                 lattice: np.ndarray) -> None:
    """Write a POSCAR file from the three pieces returned by :func:`read_poscar`.

    The lattice block is inserted between the scale line and the atom-labels
    line. All numeric fields are written with 16 digits after the decimal
    for round-trip precision. The coordinate mode is taken from the last
    line of ``header_str``; the caller must supply ``coords`` already in
    that mode.
    """
    header_lines = header_str.strip().splitlines()
    if len(header_lines) < 4:
        raise ValueError("header_str must contain title, scale, labels, and counts.")

    title = header_lines[0]
    scale_line = header_lines[1]
    tail = header_lines[2:]  # labels, counts, [Selective], mode
    lattice = np.asarray(lattice, dtype=float)
    coords = np.asarray(coords, dtype=float)

    with open(filename, "w") as f:
        f.write(title.rstrip() + "\n")
        f.write(scale_line.rstrip() + "\n")
        for vec in lattice:
            f.write("  {0:20.16f} {1:20.16f} {2:20.16f}\n".format(*vec))
        for ln in tail:
            f.write(ln.rstrip() + "\n")
        for atom in coords:
            f.write("  {0:20.16f} {1:20.16f} {2:20.16f}\n".format(*atom))


# ---------------------------------------------------------------------------
# Interpolation
# ---------------------------------------------------------------------------

def minimum_image_displacement(coords_init: np.ndarray,
                               coords_final: np.ndarray) -> np.ndarray:
    """Per-atom displacement wrapped to (-1/2, 1/2] component-wise.

    For direct (fractional) coordinates,

        d = (c_final - c_init + 1/2) mod 1 - 1/2

    selects the shortest periodic image of ``coords_final`` relative
    to ``coords_init``. This prevents the interpolation from taking
    a long path when an atom crosses a cell boundary between the two
    endpoint structures.

    Only meaningful for Direct-mode coordinates.
    """
    return (coords_final - coords_init + 0.5) % 1.0 - 0.5


def generate_interpolation(coords_init: np.ndarray,
                           coords_final: np.ndarray,
                           lattice_init: np.ndarray,
                           lattice_final: np.ndarray,
                           steps: Iterable[float],
                           mic: bool = True,
                           ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Generate interpolated ``(coords, lattice)`` pairs along a step grid.

    Parameters
    ----------
    coords_init, coords_final
        ``(N, 3)`` endpoint coordinates. Must be in the same coordinate
        mode (both Direct or both Cartesian) and use the same atom
        ordering.
    lattice_init, lattice_final
        ``(3, 3)`` endpoint lattice matrices.
    steps
        Iterable of scalar step values ``x``. ``x = 0`` reproduces the
        initial structure, ``x = 1`` the final structure; ``x < 0`` and
        ``x > 1`` extrapolate.
    mic
        If True, apply the minimum-image convention to the coordinate
        difference. Set to False if you are working in Cartesian mode
        or if the endpoints are already aligned.

    Returns
    -------
    coords_x, lattice_x
        Two lists of length ``len(steps)``.
    """
    coords_init = np.asarray(coords_init, dtype=float)
    coords_final = np.asarray(coords_final, dtype=float)
    lattice_init = np.asarray(lattice_init, dtype=float)
    lattice_final = np.asarray(lattice_final, dtype=float)

    if coords_init.shape != coords_final.shape:
        raise ValueError(
            f"Coordinate shape mismatch: {coords_init.shape} vs {coords_final.shape}."
        )
    if lattice_init.shape != (3, 3) or lattice_final.shape != (3, 3):
        raise ValueError("Lattice matrices must be shape (3, 3).")

    if mic:
        dcoords = minimum_image_displacement(coords_init, coords_final)
    else:
        dcoords = coords_final - coords_init
    dlattice = lattice_final - lattice_init

    coords_x = [coords_init + x * dcoords for x in steps]
    lattice_x = [lattice_init + x * dlattice for x in steps]
    return coords_x, lattice_x


# ---------------------------------------------------------------------------
# High-level driver
# ---------------------------------------------------------------------------

def _naming_fn(kind: Union[str, Callable[[int, float], str]]
               ) -> Callable[[int, float], str]:
    """Resolve a naming scheme into a function ``(i, x) -> str``."""
    if callable(kind):
        return kind
    if kind == "index10":
        # x=0.1 -> "1", x=-0.5 -> "-5", assumes dx is a multiple of 0.1
        return lambda i, x: str(int(round(x * 10)))
    if kind == "index":
        return lambda i, x: str(i)
    if kind == "float":
        return lambda i, x: f"{x:+.3f}"
    raise ValueError(
        f"Unknown naming scheme {kind!r}; "
        "expected 'index10', 'index', 'float', or a callable."
    )


def interpolate_poscars(initial_path: Union[str, Path],
                        final_path: Union[str, Path],
                        steps: Iterable[float],
                        output_dir: Union[str, Path] = ".",
                        poscar_name: str = "POSCAR",
                        naming: Union[str, Callable[[int, float], str]] = "index10",
                        make_subdirs: bool = True,
                        overwrite: bool = False,
                        mic: bool = True,
                        dry_run: bool = False,
                        ) -> List[Path]:
    """Read two POSCARs, interpolate, and write one POSCAR per step.

    Parameters
    ----------
    initial_path, final_path
        Paths to the two endpoint POSCAR files.
    steps
        Iterable of scalar step values (config-coordinate values).
    output_dir
        Base directory under which subdirectories (or files) are created.
    poscar_name
        Name of the POSCAR file inside each subdirectory when
        ``make_subdirs=True``. Defaults to ``"POSCAR"`` so VASP can find
        it directly.
    naming
        How to name each subdirectory (or file suffix if
        ``make_subdirs=False``):

        * ``"index10"`` -- ``str(int(round(10 * x)))``; good for dx = 0.1 grids.
        * ``"index"``   -- sequential ``"0", "1", ...``.
        * ``"float"``   -- signed zero-padded float like ``"+0.300"``.
        * callable     -- ``naming(i, x) -> str``.
    make_subdirs
        If True, create ``output_dir/<name>/<poscar_name>``. If False,
        write flat files ``output_dir/<poscar_name>_<name>``.
    overwrite
        If False (default), existing POSCAR files raise ``FileExistsError``.
    mic
        Forwarded to :func:`generate_interpolation`. Keep True when the
        endpoints are in Direct mode.
    dry_run
        If True, print the planned paths but write nothing.

    Returns
    -------
    list of Path
        Paths of the POSCARs that were written (or would be written).
    """
    output_dir = Path(output_dir)
    steps = np.asarray(list(steps), dtype=float)

    coords_init, header_init, lattice_init = read_poscar(initial_path)
    coords_final, header_final, lattice_final = read_poscar(final_path)

    # Guardrail: both endpoints should use the same coord mode. We check
    # by comparing the last line of each header.
    mode_init = header_init.strip().splitlines()[-1].lower()
    mode_final = header_final.strip().splitlines()[-1].lower()
    if mode_init != mode_final:
        raise ValueError(
            f"Coordinate modes differ between endpoints: "
            f"{mode_init!r} vs {mode_final!r}. "
            "Convert both to Direct (or both to Cartesian) before interpolating."
        )
    if mic and not mode_init.startswith("d"):
        raise ValueError(
            "mic=True requires Direct-mode coordinates; "
            "got mode {!r}. Convert to Direct or pass mic=False.".format(mode_init)
        )

    coords_x, lattice_x = generate_interpolation(
        coords_init, coords_final,
        lattice_init, lattice_final,
        steps=steps, mic=mic,
    )

    name_of = _naming_fn(naming)
    written: List[Path] = []

    if not dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)

    for i, (x, coords, lattice) in enumerate(zip(steps, coords_x, lattice_x)):
        name = name_of(i, float(x))
        if make_subdirs:
            sub = output_dir / name
            target = sub / poscar_name
        else:
            target = output_dir / f"{poscar_name}_{name}"

        if target.exists() and not overwrite:
            raise FileExistsError(
                f"{target} already exists. Pass overwrite=True to replace."
            )

        if dry_run:
            print(f"[dry-run] would write x={x:+.3f} -> {target}")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            write_poscar(target, coords, header_init, lattice)
        written.append(target)

    return written


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="poscar_interpolator",
        description=(
            "Linearly interpolate between two VASP POSCARs along a "
            "configuration coordinate, writing one POSCAR per step."
        ),
    )
    p.add_argument("initial", help="path to initial POSCAR (x = 0)")
    p.add_argument("final",   help="path to final   POSCAR (x = 1)")

    grid = p.add_argument_group("step grid")
    grid.add_argument("--x-min", type=float, default=0.0,
                      help="first step value (default: 0.0)")
    grid.add_argument("--x-max", type=float, default=1.0,
                      help="last step value, inclusive (default: 1.0)")
    grid.add_argument("--dx", type=float, default=0.1,
                      help="step size (default: 0.1)")
    grid.add_argument("--steps", type=float, nargs="+", default=None,
                      help="explicit list of step values; overrides --x-min/--x-max/--dx")

    out = p.add_argument_group("output")
    out.add_argument("-o", "--output-dir", default=".",
                     help="base output directory (default: .)")
    out.add_argument("--poscar-name", default="POSCAR",
                     help="POSCAR filename inside each subdir (default: POSCAR)")
    out.add_argument("--naming", default="index10",
                     choices=["index10", "index", "float"],
                     help="subdirectory naming scheme (default: index10)")
    out.add_argument("--flat", action="store_true",
                     help="write flat files instead of per-step subdirectories")
    out.add_argument("--overwrite", action="store_true",
                     help="overwrite existing POSCARs")
    out.add_argument("--no-mic", action="store_true",
                     help="disable the minimum-image convention on coord displacement")
    out.add_argument("--dry-run", action="store_true",
                     help="print planned paths without writing")
    return p


def main(argv: Union[List[str], None] = None) -> None:
    args = _build_parser().parse_args(argv)

    if args.steps is not None:
        steps = np.asarray(args.steps, dtype=float)
    else:
        # +dx/2 for inclusive upper bound against floating-point drift
        steps = np.arange(args.x_min, args.x_max + args.dx / 2, args.dx)

    written = interpolate_poscars(
        initial_path=args.initial,
        final_path=args.final,
        steps=steps,
        output_dir=args.output_dir,
        poscar_name=args.poscar_name,
        naming=args.naming,
        make_subdirs=not args.flat,
        overwrite=args.overwrite,
        mic=not args.no_mic,
        dry_run=args.dry_run,
    )
    print(f"Wrote {len(written)} POSCAR file(s) across "
          f"x = {steps[0]:+.3f} .. {steps[-1]:+.3f}")


if __name__ == "__main__":
    main()
