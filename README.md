# poscar-interpolator

Linearly interpolate between two VASP `POSCAR` structures along a
configuration coordinate, write one interpolated `POSCAR` per step
into its own subdirectory, and (after running VASP) parse and plot
the resulting energy curve.

Useful for:

- Mapping a **double-well** or soft-mode potential between a ground
  state and a metastable state.
- Configuration-coordinate scans comparable to (but cheaper than)
  a nudged-elastic-band calculation, including *extrapolation*
  beyond the endpoints.
- Quickly comparing the energy landscape under different choices of
  `U`, van der Waals corrections, functionals, etc.

The workflow is:

```
    initial POSCAR ─┐
                    ├─▶  poscar_interpolator.py  ─▶  runs/<n>/POSCAR  ─▶  VASP
    final   POSCAR ─┘                                                        │
                                                                             ▼
                                          plot_energies.py  ◀─  runs/<n>/OSZICAR
```

## Contents

| File                     | Purpose                                                                 |
|--------------------------|-------------------------------------------------------------------------|
| `poscar_interpolator.py` | Read two POSCARs, interpolate coords + lattice, write per-step POSCARs. |
| `plot_energies.py`       | Parse `OSZICAR` files across a scan and plot `E(x)`.                    |

Both files can be imported as Python modules *or* invoked from the command line.

## Requirements

- Python ≥ 3.8
- `numpy`
- `matplotlib` (only for `plot_energies.py`)

## How the interpolation works

Given an initial structure with direct coordinates $\mathbf{c}^{(0)}$ and lattice
$\mathbf{A}^{(0)}$, and a final structure $(\mathbf{c}^{(1)}, \mathbf{A}^{(1)})$
with the same atom list and ordering, the script generates

$$
\mathbf{c}(x) = \mathbf{c}^{(0)} + x\,\Delta\mathbf{c},
\qquad
\mathbf{A}(x) = \mathbf{A}^{(0)} + x\,(\mathbf{A}^{(1)} - \mathbf{A}^{(0)}),
$$

for each $x$ on a user-specified grid. The coordinate displacement is
computed with the **minimum-image convention** applied component-wise:

$$
\Delta\mathbf{c} \;=\; \big(\mathbf{c}^{(1)} - \mathbf{c}^{(0)} + \tfrac{1}{2}\big) \bmod 1 \;-\; \tfrac{1}{2},
$$

so every atom takes its shortest periodic path between the two endpoints.
This matters whenever an atom in the final structure has been re-imaged
into a neighboring cell: without MIC, interpolation would drag it the
long way across the box and produce unphysical intermediate geometries.

> **Note on coordinate modes.** The MIC is only meaningful in Direct
> (fractional) coordinates. If your endpoints are in Cartesian mode,
> either convert them to Direct first, or pass `--no-mic` on the CLI /
> `mic=False` in the API. The script checks that both endpoints use the
> same coordinate mode and will refuse to run otherwise.

The step grid may extend below 0 and above 1. In the original use case,
`x = -0.5 … 1.5` in steps of `0.1` maps out the full double-well
potential including the regions outside the two minima.

## Quickstart

### Generate the POSCARs

```bash
python poscar_interpolator.py Slab-GS-POSCAR Slab-MS-POSCAR \
    --x-min -0.5 --x-max 1.5 --dx 0.1 \
    --output-dir runs/
```

This creates

```
runs/
├── -5/POSCAR     (x = -0.5)
├── -4/POSCAR
├── ...
├── 0/POSCAR      (x =  0.0, reproduces initial)
├── ...
├── 10/POSCAR     (x =  1.0, reproduces final)
├── ...
└── 15/POSCAR     (x =  1.5)
```

Only the `POSCAR` is generated. Before submitting VASP, drop a matching
`INCAR`, `KPOINTS`, and `POTCAR` into each subdirectory (your job
submission script is the natural place to do this).

### Parse and plot the energies

After the VASP runs complete, each `runs/<n>/` will contain an `OSZICAR`.
To plot the energy curve:

```bash
python plot_energies.py runs/ \
    --x-min -0.5 --x-max 1.5 --dx 0.1 \
    --label "U = 4, VdW" \
    --output energy_curve.png
```

To overlay several scans on a single axis:

```bash
python plot_energies.py \
    --scan runs_U0:"U = 0" \
    --scan runs_U4:"U = 4" \
    --scan runs_U8:"U = 8" \
    --x-min -0.5 --x-max 1.5 --dx 0.1 \
    --output compare.png
```

## Library usage

Both modules expose small, composable functions.

### Interpolation

```python
import numpy as np
from poscar_interpolator import (
    read_poscar,
    generate_interpolation,
    interpolate_poscars,
)

# High-level: one call does everything
interpolate_poscars(
    "Slab-GS-POSCAR", "Slab-MS-POSCAR",
    steps=np.arange(-0.5, 1.55, 0.1),
    output_dir="runs",
)

# Or stay in-memory and post-process yourself
c0, header, A0 = read_poscar("Slab-GS-POSCAR")
c1, _,      A1 = read_poscar("Slab-MS-POSCAR")
coords_x, lattice_x = generate_interpolation(c0, c1, A0, A1,
                                             steps=np.linspace(0, 1, 11))
```

### Energy parsing and plotting

```python
import numpy as np
from plot_energies import gather_energies, plot_energy_curves
import matplotlib.pyplot as plt

steps = np.arange(-0.5, 1.55, 0.1)
x0, E0 = gather_energies("runs_U0", steps)
x4, E4 = gather_energies("runs_U4", steps)

plot_energy_curves([
    (x0, E0, "U = 0"),
    (x4, E4, "U = 4"),
])
plt.tight_layout()
plt.savefig("compare.png", dpi=150)
```

## Naming schemes for step directories

The `--naming` option controls how each subdirectory is named:

| Scheme      | Example ($x=0.3$)   | Example ($x=-0.5$) | Notes                                         |
|-------------|---------------------|--------------------|-----------------------------------------------|
| `index10`   | `3`                 | `-5`               | Default; assumes `dx` is a multiple of `0.1`. |
| `index`     | `3` (sequential)    | `0`                | Simple 0-based index.                         |
| `float`     | `+0.300`            | `-0.500`           | Signed fixed-point.                           |

The **same scheme** must be used for generation and for `plot_energies.py`,
since the latter looks up subdirectories by name.

## Reference of key functions

### `poscar_interpolator.py`

| Function                       | Description                                                                                      |
|--------------------------------|--------------------------------------------------------------------------------------------------|
| `read_poscar(path)`            | → `(coords, header_str, lattice)`. Header excludes lattice lines so it can be reused as-is.       |
| `write_poscar(path, coords, header_str, lattice)` | Round-trip writer at 16-digit precision.                                      |
| `minimum_image_displacement(c0, c1)` | Component-wise wrap to $(-\tfrac{1}{2}, \tfrac{1}{2}]$.                                       |
| `generate_interpolation(c0, c1, A0, A1, steps, mic=True)` | Pure-Python, no file I/O.                                              |
| `interpolate_poscars(...)`     | High-level driver used by the CLI.                                                                |

### `plot_energies.py`

| Function                              | Description                                                     |
|---------------------------------------|-----------------------------------------------------------------|
| `parse_oszicar_energy(path)`          | Returns the last `F=` free energy from an OSZICAR.              |
| `gather_energies(run_dir, step_values, ...)` | Walks subdirectories and returns `(x, E)` arrays.        |
| `plot_energy_curves(datasets, ...)`   | Plot one or more `(x, E, label)` triples on a shared axis.      |

## Assumptions and caveats

- Both POSCARs **must have identical species lists, atom counts, and
  atom ordering** (atom *i* in the initial file is interpolated toward
  atom *i* in the final file). Reorder them first if this is not the case.
- `plot_energies.py` reads the last `F=` value in `OSZICAR`. If VASP
  aborted before the first electronic step, that OSZICAR will contain
  no `F=` and the step is skipped (or returned as `NaN` depending on
  `--missing`).
- The script does not copy `INCAR`, `KPOINTS`, or `POTCAR` into the
  run directories — that is left to the user's job submission workflow.

## License

Released under the MIT License; use freely for any academic or
industrial purpose.
