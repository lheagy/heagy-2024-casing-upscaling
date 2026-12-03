"""
Electric fields just outside a steel-cased well, SimPEG cylindrical mesh.

Runs the axisymmetric (CylindricalMesh, TM mode) frequency-domain model that
Lindsey uses in forward-hollow-cased.ipynb, for the project's reference well,
and records E_r and E_z along a vertical line at radius r_obs just outside the
casing, for several mu_r and frequencies. Mesh and model parameters are
command-line options so the same well can be run on different meshes.

Reference well (project conventions, notes_and_drafts/2026-08-12 handoff §8):
    a = 0.04 m, b = 0.05 m, t = 0.01 m, sigma_casing = 5e6 S/m,
    mu_r in {1, 25, 100}, background 10 ohm-m (sigma = 0.1 S/m).
Taken from Lindsey's forward-hollow-cased.ipynb (not fixed by the handoff):
    casing length 500 m (top at the surface z = 0), air 1e-4 S/m above z = 0,
    source = 10 m vertical line current (1 A) on the well axis just below the
    casing bottom; H-field formulation. The source centre is -515.5 m here
    (Lindsey: -515 m) so that its ends, -510.5 and -520.5 m, are cell centres
    on 1, 1/3 and 1/9 m vertical meshes: SimPEG moves wire ends to the nearest
    cell centre, so with ends on cell boundaries different meshes would model
    sources half a cell apart.

Default mesh: chosen because it passes the known-answer control below
(worst error 1.6 %, median 0.2-0.4 % at 1 Hz). Lindsey's notebook mesh
(csx2 = 25 m, domain_x = 600 m, csz = 0.5 m) does not pass: about 17 % worst,
4 % median, dominated by the 25 m radial cells near the source. See README.

Known-answer control (always run, printed next to the results):
    the same mesh and source in a uniform 10 ohm-m whole space (no casing, no
    air), compared with the analytic field of a finite wire obtained by
    integrating geoana's quasi-static ElectricDipoleWholeSpace along the wire
    (Gauss-Legendre). If the control fails, the casing results on that mesh
    are not trustworthy.

Conventions: e^{+i w t}, quasi-static (SimPEG FDEM and geoana quasistatic=True
both use this). z is positive up; depths are negative z.

Usage (from the repo root, in the casing-upscaling environment):
    python cyl_well_fields/run_cyl_well.py --label base
    python cyl_well_fields/run_cyl_well.py --label fine-r --csx1 0.000625
    python cyl_well_fields/run_cyl_well.py --help
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
from scipy.constants import mu_0
from scipy.interpolate import RegularGridInterpolator

import discretize
from simpeg.electromagnetics import frequency_domain as fdem
from pymatsolver import Pardiso
from geoana.em.fdem import ElectricDipoleWholeSpace

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
from utils import pad_for_casing_and_data  # Lindsey's radial mesh helper, unchanged


# --------------------------------------------------------------------------
# options
# --------------------------------------------------------------------------
def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--label", default="base", help="name of this run (results folder)")
    # well and earth
    p.add_argument("--a", type=float, default=0.04, help="casing inner radius (m)")
    p.add_argument("--b", type=float, default=0.05, help="casing outer radius (m)")
    p.add_argument("--casing-length", type=float, default=500.0, help="casing length (m)")
    p.add_argument("--sigma-casing", type=float, default=5e6, help="casing conductivity (S/m)")
    p.add_argument("--mur", type=float, nargs="+", default=[1, 25, 100], help="casing mu_r values")
    p.add_argument("--sigma-back", type=float, default=0.1, help="background conductivity (S/m)")
    p.add_argument("--sigma-air", type=float, default=1e-4, help="air conductivity (S/m)")
    # source and frequencies
    p.add_argument("--src-z", type=float, default=-515.5,
                   help="source centre depth (m); default puts the wire ends at cell centres for csz = 1, 1/3, 1/9 m")
    p.add_argument("--src-dz", type=float, default=10.0, help="source length (m)")
    p.add_argument("--freqs", type=float, nargs="+", default=[0.1, 1.0, 10.0, 100.0], help="frequencies (Hz)")
    # where to report the fields
    p.add_argument("--r-obs", type=float, nargs="+", default=[0.06], help="radii at which to report E (m)")
    p.add_argument("--z-min", type=float, default=-600.0)
    p.add_argument("--z-max", type=float, default=-1.0,
                   help="shallowest output depth (m); must be at least one cell below the surface")
    p.add_argument("--dz-out", type=float, default=0.5, help="output depth spacing (m)")
    # mesh
    p.add_argument("--csx1", type=float, default=None,
                   help="radial cell size near the well (m); default t/24 (t/8 is not enough at 100 Hz for mu_r >= 25)")
    p.add_argument("--csx2", type=float, default=0.5, help="radial cell size of the outer uniform region (m)")
    p.add_argument("--pfx", type=float, default=1.3, help="radial padding factor")
    p.add_argument("--npadx", type=int, default=35, help="radial padding cells")
    p.add_argument("--domain-x", type=float, default=100.0, help="radial extent of the uniform region (m)")
    p.add_argument("--csz", type=float, default=1.0, help="vertical core cell size (m)")
    p.add_argument("--pfz", type=float, default=1.3, help="vertical padding factor")
    p.add_argument("--npadz", type=int, default=28, help="vertical padding cells (each end)")
    p.add_argument("--core-extra", type=float, default=100.0, help="core extends this far below casing/source (m)")
    # control
    p.add_argument("--control-tol", type=float, default=0.02, help="control pass threshold (relative)")
    p.add_argument("--no-plots", action="store_true")
    return p.parse_args(argv)


# --------------------------------------------------------------------------
# mesh and models
# --------------------------------------------------------------------------
def build_mesh(args):
    t = args.b - args.a
    csx1 = args.csx1 if args.csx1 is not None else t / 24
    hx = pad_for_casing_and_data(
        casing_outer_radius=args.b, csx1=csx1, csx2=args.csx2,
        pfx1=args.pfx, pfx2=args.pfx, domain_x=args.domain_x, npadx=args.npadx,
    )
    z_bottom = max(args.casing_length, -(args.src_z - args.src_dz / 2)) + args.core_extra
    ncore_z = int(np.ceil(z_bottom / args.csz))
    hz = discretize.utils.unpack_widths(
        [(args.csz, args.npadz, -args.pfz), (args.csz, ncore_z), (args.csz, args.npadz, args.pfz)]
    )
    origin = np.r_[0, 0, -np.sum(hz[: args.npadz + ncore_z])]  # node at z = 0 (surface)
    mesh = discretize.CylindricalMesh([hx, np.r_[2 * np.pi], hz], origin=origin)
    return mesh, csx1


def build_model(mesh, args, mur_casing, casing=True, whole_space=False):
    cc = mesh.cell_centers
    sigma = np.full(mesh.n_cells, args.sigma_back if whole_space else args.sigma_air)
    sigma[cc[:, 2] < 0] = args.sigma_back
    mur = np.ones(mesh.n_cells)
    if casing:
        inds = (cc[:, 0] > args.a) & (cc[:, 0] < args.b) & (cc[:, 2] < 0) & (cc[:, 2] > -args.casing_length)
        sigma[inds] = args.sigma_casing
        mur[inds] = mur_casing
    return sigma, mur


def geometry_report(mesh, args):
    """What the mesh actually represents, so a coarse mesh can't silently misplace the wall."""
    # discretize's CylindricalMesh.nodes_x omits r = 0; build the radial cell edges explicitly
    edges = np.r_[0.0, np.cumsum(mesh.h[0])]
    cx = mesh.cell_centers_x
    in_wall = (cx > args.a) & (cx < args.b)
    r_in = edges[:-1][in_wall].min()
    r_out = edges[1:][in_wall].max()
    nz = mesh.nodes_z
    return {
        "wall_cells": int(in_wall.sum()),
        "wall_inner_r_on_mesh": float(r_in),
        "wall_outer_r_on_mesh": float(r_out),
        "faces_at_a_and_b": bool(np.isclose(edges, args.a).any() and np.isclose(edges, args.b).any()),
        "node_at_casing_bottom": bool(np.isclose(nz, -args.casing_length).any()),
        "nodes_at_source_ends": bool(
            np.isclose(nz, args.src_z + args.src_dz / 2).any() and np.isclose(nz, args.src_z - args.src_dz / 2).any()
        ),
    }


# --------------------------------------------------------------------------
# simulation and field extraction
# --------------------------------------------------------------------------
def source_ends(mesh, args):
    """Electrode (wire end) positions as SimPEG will actually use them.

    SimPEG's line_through_faces moves each wire end to the nearest cell centre,
    so a requested end on a cell boundary lands half a cell away. We snap
    explicitly, report it, and use the snapped ends in the analytic control,
    so the control tests the solver and not the source placement.
    Returns (z_top, z_bottom) of the wire actually modelled.
    """
    req = np.array([[0, 0, args.src_z + args.src_dz / 2], [0, 0, args.src_z - args.src_dz / 2]])
    idx = mesh.closest_points_index(req, "CC")
    snapped = mesh.cell_centers[idx]
    return float(snapped[0, 2]), float(snapped[1, 2])


def make_survey(mesh, args):
    # LineCurrent runs from location[0] to location[1]: here from the top end
    # down to the bottom end, i.e. 1 A flowing in -z (as in Lindsey's notebook).
    z_top, z_bot = source_ends(mesh, args)
    loc = np.array([[0, 0, z_top], [0, 0, z_bot]])
    srcs = [fdem.sources.LineCurrent([], location=loc, frequency=f) for f in args.freqs]
    return fdem.Survey(srcs)


def solve(mesh, args, sigma, mur):
    sim = fdem.simulation.Simulation3DMagneticField(
        mesh=mesh, survey=make_survey(mesh, args), sigma=sigma, mu=mur * mu_0, solver=Pardiso
    )
    f = sim.fields()
    return [np.asarray(f[src, "e"]).ravel() for src in sim.survey.source_list]


def sample_E(mesh, e, r_obs, z_out, args):
    """Interpolate E_r (from r-faces) and E_z (from z-faces) to (r_obs, z_out).

    Refuses to use any face on or inside the casing wall: E_r is discontinuous
    across r = b and SimPEG's value on the face at r = b uses an averaged
    resistivity, so it is not the field just outside.
    """
    nFx = mesh.n_faces_x
    r_fx = np.cumsum(mesh.h[0])                  # r-faces: outer edge of each cell (no face at r = 0)
    assert len(r_fx) * len(mesh.cell_centers_z) == nFx
    z_fx = mesh.cell_centers_z
    r_fz = mesh.cell_centers_x                   # z-faces sit at cell-centre radii
    z_fz = mesh.nodes_z
    Er = e[:nFx].reshape(len(z_fx), len(r_fx))   # faces ordered r fastest, then z
    Ez = e[nFx:].reshape(len(z_fz), len(r_fz))

    # Same reasoning at the air-earth interface: the z-face at z = 0 carries an
    # air/earth-averaged resistivity, so only samples strictly below 0 are used.
    out = {}
    for name, field, rr, zz in (("Er", Er, r_fx, z_fx), ("Ez", Ez, r_fz, z_fz)):
        below = zz < -1e-9
        field, zz = field[below], zz[below]
        if z_out.max() > zz.max():
            raise ValueError(
                f"z = {z_out.max()} m is above the shallowest {name} sample in the ground "
                f"({zz.max():.4g} m); use --z-max <= {zz.max():.4g}."
            )
        lo = np.searchsorted(rr, r_obs) - 1
        if lo < 0 or rr[lo] <= args.b * (1 + 1e-9):
            raise ValueError(
                f"r_obs = {r_obs} m is too close to the casing for {name} on this mesh: "
                f"nearest inner sample is at r = {rr[max(lo, 0)]:.5f} m (must be > b = {args.b}). "
                f"Use a larger r_obs or a finer --csx1."
            )
        vals = np.zeros(len(z_out), complex)
        for part in (np.real, np.imag):
            itp = RegularGridInterpolator((zz, rr), part(field))
            pts = np.column_stack([z_out, np.full_like(z_out, r_obs)])
            vals += (1j if part is np.imag else 1) * itp(pts)
        out[name] = vals
    return out


# --------------------------------------------------------------------------
# control: analytic finite wire in a whole space
# --------------------------------------------------------------------------
def analytic_wire(args, r_obs, z_out, z_top, z_bot, n_gl=400):
    """Finite 1 A wire from z_top to z_bot (current in -z) in a whole space,
    as a Gauss-Legendre sum of quasi-static point dipoles (geoana)."""
    xg, wg = np.polynomial.legendre.leggauss(n_gl)
    zc = 0.5 * (z_top + z_bot) + 0.5 * (z_top - z_bot) * xg
    ds = 0.5 * (z_top - z_bot) * wg
    xyz = np.column_stack([np.full_like(z_out, r_obs), np.zeros_like(z_out), z_out])
    Er = np.zeros((len(args.freqs), len(z_out)), complex)
    Ez = np.zeros_like(Er)
    for zi, dsi in zip(zc, ds):
        dip = ElectricDipoleWholeSpace(
            frequency=np.asarray(args.freqs), location=np.r_[0, 0, zi], orientation=np.r_[0, 0, -1.0],
            current=1.0, length=dsi, sigma=args.sigma_back, quasistatic=True,
        )
        E = np.asarray(dip.electric_field(xyz)).reshape(len(args.freqs), len(z_out), 3)
        Er += E[..., 0]
        Ez += E[..., 2]
    return Er, Ez


def control_errors(num, ana, z_out, args):
    """Relative error, |num - ana| / |ana|, away from the source (where the
    field is singular on the wire scale and no mesh resolves it pointwise)."""
    keep = np.abs(z_out - args.src_z) > 2 * args.src_dz
    rel = np.abs(num[keep] - ana[keep]) / np.abs(ana[keep])
    return float(np.max(rel)), float(np.median(rel))


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main(argv=None):
    args = get_args(argv)
    outdir = os.path.join(HERE, "results", args.label)
    os.makedirs(outdir, exist_ok=True)

    mesh, csx1 = build_mesh(args)
    geo = geometry_report(mesh, args)
    z_out = np.arange(args.z_max, args.z_min - 1e-9, -args.dz_out)
    r_obs = np.asarray(args.r_obs, float)
    nf, nr, nz = len(args.freqs), len(r_obs), len(z_out)

    print(f"run '{args.label}': {mesh.n_cells} cells (nr={mesh.shape_cells[0]}, nz={mesh.shape_cells[2]}), "
          f"csx1={csx1*1e3:.4g} mm, csz={args.csz} m")
    print(f"  wall on mesh: r = {geo['wall_inner_r_on_mesh']:.5f}-{geo['wall_outer_r_on_mesh']:.5f} m "
          f"({geo['wall_cells']} cells); faces at a,b: {geo['faces_at_a_and_b']}; "
          f"node at casing bottom: {geo['node_at_casing_bottom']}")
    if not (geo["faces_at_a_and_b"] and geo["node_at_casing_bottom"]):
        print("  WARNING: the mesh does not put faces exactly on the casing geometry; "
              "the model is a staircase approximation of the well.")
    z_top, z_bot = source_ends(mesh, args)
    geo["source_top_z_modelled"], geo["source_bottom_z_modelled"] = z_top, z_bot
    print(f"  source: requested {args.src_z + args.src_dz/2:g} to {args.src_z - args.src_dz/2:g} m; "
          f"modelled (ends at cell centres) {z_top:.4f} to {z_bot:.4f} m")

    timings = {}

    # ---- control ----
    t0 = time.time()
    sig, mur = build_model(mesh, args, 1, casing=False, whole_space=True)
    e_ctrl = solve(mesh, args, sig, mur)
    Er_an = np.zeros((nr, nf, nz), complex); Ez_an = np.zeros_like(Er_an)
    Er_ct = np.zeros_like(Er_an); Ez_ct = np.zeros_like(Er_an)
    ctrl = []
    for ir, r in enumerate(r_obs):
        a_r, a_z = analytic_wire(args, r, z_out, z_top, z_bot)
        Er_an[ir], Ez_an[ir] = a_r, a_z
        for jf, f in enumerate(args.freqs):
            s = sample_E(mesh, e_ctrl[jf], r, z_out, args)
            Er_ct[ir, jf], Ez_ct[ir, jf] = s["Er"], s["Ez"]
            er_max, er_med = control_errors(s["Er"], a_r[jf], z_out, args)
            ez_max, ez_med = control_errors(s["Ez"], a_z[jf], z_out, args)
            ok = max(er_max, ez_max) < args.control_tol
            ctrl.append(dict(r=float(r), f=float(f), Er_max=er_max, Er_median=er_med,
                             Ez_max=ez_max, Ez_median=ez_med, passed=bool(ok)))
    timings["control"] = time.time() - t0

    # ---- casing runs (plus a no-casing half-space for reference) ----
    cases = [("no casing", None)] + [(f"mu_r={m:g}", m) for m in args.mur]
    Er = np.zeros((len(cases), nr, nf, nz), complex); Ez = np.zeros_like(Er)
    for ic, (name, m) in enumerate(cases):
        t0 = time.time()
        sig, mur = build_model(mesh, args, m if m is not None else 1, casing=m is not None)
        e_list = solve(mesh, args, sig, mur)
        for ir, r in enumerate(r_obs):
            for jf in range(nf):
                s = sample_E(mesh, e_list[jf], r, z_out, args)
                Er[ic, ir, jf], Ez[ic, ir, jf] = s["Er"], s["Ez"]
        timings[name] = time.time() - t0
        print(f"  solved {name:>10s}  ({timings[name]:.1f} s)")

    # ---- report: control next to results ----
    print(f"\nCONTROL (whole space, no casing; analytic finite wire; tolerance {args.control_tol:.0%}, "
          f"excluding |z - src_z| < {2*args.src_dz:g} m):")
    print(f"  {'r (m)':>7} {'f (Hz)':>8} {'Er max':>9} {'Er med':>9} {'Ez max':>9} {'Ez med':>9}  verdict")
    for c in ctrl:
        print(f"  {c['r']:7.4f} {c['f']:8.3g} {c['Er_max']:9.2e} {c['Er_median']:9.2e} "
              f"{c['Ez_max']:9.2e} {c['Ez_median']:9.2e}  {'PASS' if c['passed'] else 'FAIL'}")
    all_pass = all(c["passed"] for c in ctrl)

    print(f"\nRESULTS at r = {', '.join(f'{r:g}' for r in r_obs)} m "
          f"(peak |E| between z = {args.z_max:g} and {args.z_min:g} m, away from the source):")
    keep = np.abs(z_out - args.src_z) > 2 * args.src_dz
    for ir, r in enumerate(r_obs):
        for jf, f in enumerate(args.freqs):
            row = "  ".join(
                f"{name}: |Er|={np.abs(Er[ic, ir, jf][keep]).max():.3e} |Ez|={np.abs(Ez[ic, ir, jf][keep]).max():.3e}"
                for ic, (name, _) in enumerate(cases)
            )
            print(f"  r={r:g} f={f:g} Hz  {row}")
    print(f"\nControl verdict for this mesh: {'PASS' if all_pass else 'FAIL - casing results on this mesh are not trustworthy'}")

    # ---- save ----
    try:
        commit = subprocess.check_output(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        commit = "unknown"
    import simpeg
    meta = dict(
        args=vars(args), csx1=csx1, n_cells=int(mesh.n_cells), shape_cells=list(map(int, mesh.shape_cells)),
        geometry=geo, timings=timings, control=ctrl, control_pass=all_pass, git_commit=commit,
        simpeg=simpeg.__version__, discretize=discretize.__version__,
        cases=[c[0] for c in cases], time_convention="e^{+iwt}, quasi-static", source_current_A=1.0,
    )
    np.savez_compressed(
        os.path.join(outdir, "fields.npz"),
        z=z_out, r_obs=r_obs, freqs=np.asarray(args.freqs), cases=np.array([c[0] for c in cases]),
        Er=Er, Ez=Ez, Er_control=Er_ct, Ez_control=Ez_ct, Er_analytic=Er_an, Ez_analytic=Ez_an,
        hx=mesh.h[0], hz=mesh.h[2], origin=mesh.origin, meta=json.dumps(meta),
    )
    with open(os.path.join(outdir, "run.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"saved {os.path.relpath(outdir, REPO)}/fields.npz and run.json")

    if not args.no_plots:
        from plot_cyl_well import plot_run
        plot_run(os.path.join(outdir, "fields.npz"), outdir)
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
