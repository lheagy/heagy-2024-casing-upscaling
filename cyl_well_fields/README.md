# E-fields just outside the well (cylindrical SimPEG runs)

Doug's working folder on the `doug-dev` branch. Started 2026-12-03.

Runs the axisymmetric SimPEG model from `forward-hollow-cased.ipynb` for the
project's reference well and records **E_r and E_z along a vertical line just
outside the casing** (default r = 0.06 m, i.e. 1 cm outside the wall), for
several casing permeabilities and frequencies, on a mesh you choose.

## Set-up (once)

The `casing-upscaling` conda environment (SimPEG 0.26.0, discretize 0.13.0,
geoana 0.9.0, Pardiso solver) is described in `../environment.yml`. It is also
registered as a Jupyter kernel: "Python (casing-upscaling, SimPEG 0.26)".

## Running

From the repository root:

```bash
conda activate casing-upscaling
python cyl_well_fields/run_cyl_well.py --label base
```

Everything is a command-line option; `--help` lists them. Examples:

```bash
# finer cells across the casing wall (t/72 instead of the default t/24)
python cyl_well_fields/run_cyl_well.py --label fine-wall --csx1 0.000138889

# other permeabilities / frequencies / observation radii
python cyl_well_fields/run_cyl_well.py --label mur200 --mur 1 200 --freqs 1 21.45 100 --r-obs 0.06 0.1 1

# compare runs on different meshes (first one is the reference)
python cyl_well_fields/plot_cyl_well.py --compare cyl_well_fields/results/base cyl_well_fields/results/fine-wall
```

Each run writes `results/<label>/fields.npz` (all fields, analytic control,
mesh widths), `run.json` (every setting, timings, control numbers, package
versions, git commit), and figures.

## The model

| | value | source |
|---|---|---|
| casing a, b, t | 0.04, 0.05, 0.01 m | project conventions (handoff §8) |
| casing sigma | 5e6 S/m | project conventions |
| casing mu_r | 1, 25, 100 | project conventions |
| background | 10 ohm-m | project conventions |
| casing length | 500 m, top at surface | Lindsey's notebook |
| air | 1e-4 S/m above z = 0 | Lindsey's notebook |
| source | 1 A, 10 m vertical wire on the axis, ends at z = -510.5 and -520.5 m | Lindsey's notebook, moved 0.5 m (see below) |
| formulation | `Simulation3DMagneticField`, e^{+iwt}, quasi-static | Lindsey's notebook |

E_r is taken from radial cell faces and E_z from vertical faces, interpolated
linearly to (r_obs, z). The script refuses to use the face at r = b or at
z = 0: those faces carry a resistivity averaged across a material boundary, so
they are not "just outside" anything.

## Known-answer control

Every run also solves the same mesh and source in a uniform 10 ohm-m whole
space, and compares with the analytic field of the finite wire (geoana
quasi-static point dipoles summed along the wire, Gauss-Legendre). That
reference was itself checked against the closed-form DC two-electrode formula
(agreement to 1e-4). Pass = worst relative error < 2 % everywhere on the line
except within 20 m of the source. The control result is printed next to the
results and stamped on every figure.

**What the control found while setting this up (verified numerically, 1 Hz):**

1. *SimPEG moves the wire ends to the nearest cell centre.* With Lindsey's
   source (ends at -510, -520 m, which are cell boundaries) the modelled wire
   sits half a cell lower than requested, and by a different amount on each
   mesh. The default source here is moved to -510.5 / -520.5 m, which are cell
   centres on 1, 1/3 and 1/9 m vertical meshes, so those meshes model the same
   source. The script prints requested vs modelled ends.
2. *Lindsey's notebook mesh does not pass.* Its 25 m outer radial cells give
   about 4 % median and 17 % worst error on the whole-space control. Refining
   the radial cells is what fixes it: 16 m from a wire end the error goes
   E_z 3.4 -> 1.4 -> 0.75 %, E_r 4.6 -> 1.9 -> 0.8 % for 2 -> 1 -> 0.5 m outer
   radial cells. Refining vertically (1 -> 1/3 m) barely helps.
3. *The radial domain must stay large.* Shrinking the outer cells without adding
   padding pulls the outer boundary in to ~1 km and the far field drifts by
   a few per cent.

The control has no casing, so it checks the source, the background
discretisation and the domain; it does not check how well the casing wall is
resolved. That is what the mesh study is for.

## Mesh study (2026-12-03, `results/mesh-study/`)

Same well, mu_r = 1, 25, 100, f = 0.1, 1, 10, 100 Hz, r = 0.06 m, one change
at a time from the reference `wall8` (wall cells t/8 = 1.25 mm, csz = 1 m,
outer radial cells 0.5 m). Measure: |E - E_ref| divided by the largest
|E_ref| within +-25 m, excluding +-20 m around the source. (Plain relative
error is meaningless here: E_r changes sign near z = -450 m.)
Figure: `results/mesh-study/mesh-comparison.png`.

| change | worst difference, all cases | comment |
|---|---|---|
| wall cells t/8 -> t/24 | <= 0.05 % for mu_r = 1 at all f; mu_r = 25: 0.11 % at 10 Hz, 1.1 % at 100 Hz; mu_r = 100: 0.4 % at 10 Hz, **4.4 % at 100 Hz** | wall must resolve the skin depth (2.25 mm at 100 Hz, mu_r = 100) |
| wall cells t/24 -> t/72 (100 Hz only) | 0.5 % (mu_r = 100), 0.1 % (mu_r = 25) | ~10x drop per 3x refinement: converging at 2nd order |
| vertical cells 1 m -> 1/3 m | 1.2 % | |
| outer radial cells 0.5 -> 0.25 m | 0.5 % | |
| Lindsey's notebook mesh | 5-7 % everywhere | also fails the control |

**Default mesh (passes the control; mesh-converged to about 1 % over
0.1-100 Hz and mu_r <= 100, judged by the study above):**
`csx1 = t/24 = 0.417 mm` (24 cells across the wall), `csx2 = 0.5 m` out to
`domain_x = 100 m`, then 35 padding cells (radial extent ~21 km); `csz = 1 m`
from the surface to 100 m below the source; 256 k cells, about 1.5 minutes
for 4 models x 4 frequencies on this Mac. For mu_r > 100 or f > 100 Hz, check
the wall again (e.g. `--csx1 0.000138889`, t/72).

Status of these statements: the control errors and mesh differences are
**verified numerically** on this model only. That the default mesh is accurate
to ~1 % is an inference from the one-at-a-time refinements, not a proof; joint
refinement was not run.
