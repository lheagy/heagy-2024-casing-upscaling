"""
Plots for run_cyl_well.py results.

    python cyl_well_fields/plot_cyl_well.py results/base                 # one run
    python cyl_well_fields/plot_cyl_well.py --compare results/a results/b ...   # meshes

Single run: for each frequency, |E_r|, phase(E_r), |E_z|, phase(E_z) against
depth at the first observation radius, one line per casing case, plus a
control figure (numerical vs analytic whole-space wire).

Comparison: the first run listed is the reference; for each other run the
difference |E - E_ref| divided by the local size of the reference field
(largest |E_ref| within +-25 m), against depth, per case and frequency.
A plain |E - E_ref| / |E_ref| is meaningless where a component passes through
zero (E_r changes sign near z = -450 m), which is why it is not used.
Runs are labelled by their folder name and must share r_obs, z and frequencies.
"""
import argparse
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
COLORS = {"no casing": "0.55"}
CYCLE = ["C0", "C1", "C3", "C2", "C4", "C5"]


def _load(path):
    if os.path.isdir(path):
        path = os.path.join(path, "fields.npz")
    d = np.load(path, allow_pickle=False)
    out = {k: d[k] for k in d.files}
    out["meta"] = json.loads(str(d["meta"]))
    out["path"] = path
    return out


def _color(name, i):
    return COLORS.get(name, CYCLE[i % len(CYCLE)])


def plot_run(path, outdir=None, ir=0):
    d = _load(path)
    outdir = outdir or os.path.dirname(d["path"])
    z, freqs, cases = d["z"], d["freqs"], [str(c) for c in d["cases"]]
    r = d["r_obs"][ir]
    m = d["meta"]
    a = m["args"]
    files = []
    for jf, f in enumerate(freqs):
        fig, ax = plt.subplots(1, 4, figsize=(16, 7), sharey=True)
        for ic, name in enumerate(cases):
            c = _color(name, ic - 1)
            lw = 1.2 if name == "no casing" else 1.8
            ls = "--" if name == "no casing" else "-"
            for k, comp in enumerate(("Er", "Ez")):
                E = d[comp][ic, ir, jf]
                ax[2 * k].semilogx(np.abs(E), z, ls, color=c, lw=lw, label=name)
                # unwrap along depth so a phase near +-180 deg doesn't draw spurious jumps
                ph = np.degrees(np.unwrap(np.angle(E)))
                ph -= 360 * np.round(np.median(ph) / 360)
                ax[2 * k + 1].plot(ph, z, ls, color=c, lw=lw, label=name)
        titles = [r"$|E_r|$ (V/m)", r"phase $E_r$ (deg, unwrapped)", r"$|E_z|$ (V/m)", r"phase $E_z$ (deg, unwrapped)"]
        for k, x in enumerate(ax):
            x.set_title(titles[k])
            x.grid(True, which="both", alpha=0.3)
            x.axhline(-a["casing_length"], color="k", lw=0.6, ls=":")
            x.axhspan(a["src_z"] - a["src_dz"] / 2, a["src_z"] + a["src_dz"] / 2, color="gold", alpha=0.3)
        for k in (1, 3):
            ax[k].xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(90))
        ax[0].set_ylabel("z (m)")
        ax[0].legend(loc="lower left", fontsize=9)
        fig.suptitle(
            f"E just outside the well: r = {r:g} m, f = {f:g} Hz   "
            f"(a={a['a']}, b={a['b']} m, L={a['casing_length']:g} m, sigma_c={a['sigma_casing']:.0e} S/m, "
            f"background {1/a['sigma_back']:g} ohm-m; 1 A, {a['src_dz']:g} m source at z={a['src_z']:g} m)\n"
            f"run '{a['label']}': {m['n_cells']} cells, csx1={m['csx1']*1e3:.4g} mm, csz={a['csz']} m; "
            f"control {'PASS' if m['control_pass'] else 'FAIL'}.  Dotted: casing bottom; yellow: source.",
            fontsize=10,
        )
        fig.tight_layout()
        fn = os.path.join(outdir, f"E_outside_r{r:g}_f{f:g}Hz.png")
        fig.savefig(fn, dpi=130)
        plt.close(fig)
        files.append(fn)

    # control figure
    fig, ax = plt.subplots(1, 2, figsize=(10, 7), sharey=True)
    for jf, f in enumerate(freqs):
        c = plt.cm.viridis(jf / max(len(freqs) - 1, 1))
        for k, comp in enumerate(("Er", "Ez")):
            ax[k].semilogx(np.abs(d[comp + "_analytic"][ir, jf]), z, "-", color=c, lw=3, alpha=0.4,
                           label=f"{f:g} Hz analytic")
            ax[k].semilogx(np.abs(d[comp + "_control"][ir, jf]), z, "k:", lw=1,
                           label="SimPEG" if jf == 0 else None)
    for k, comp in enumerate(("E_r", "E_z")):
        ax[k].set_title(f"Control: |${comp}$| in a 10 ohm-m whole space, r = {r:g} m")
        ax[k].grid(True, which="both", alpha=0.3)
    ax[0].set_ylabel("z (m)")
    ax[0].legend(fontsize=8)
    worst = max(max(c["Er_max"], c["Ez_max"]) for c in m["control"] if np.isclose(c["r"], r))
    fig.suptitle(f"run '{a['label']}': worst control error away from source = {worst:.2e} "
                 f"({'PASS' if m['control_pass'] else 'FAIL'}, tolerance {a['control_tol']:.0%})", fontsize=10)
    fig.tight_layout()
    fn = os.path.join(outdir, f"control_r{r:g}.png")
    fig.savefig(fn, dpi=130)
    plt.close(fig)
    files.append(fn)
    print("figures:", *[os.path.relpath(f) for f in files], sep="\n  ")
    return files


def _label(d):
    return os.path.basename(os.path.dirname(d["path"]))


def _local_scale(E, z, half_window=25.0):
    dz = abs(z[1] - z[0])
    k = int(round(half_window / dz))
    a = np.abs(E)
    return np.array([a[max(0, i - k): i + k + 1].max() for i in range(len(a))])


def compare_runs(paths, outfile, ir=0):
    runs = [_load(p) for p in paths]
    ref = runs[0]
    for d in runs[1:]:
        for k in ("z", "r_obs", "freqs"):
            if not np.allclose(d[k], ref[k]):
                raise ValueError(f"{d['path']} and {ref['path']} differ in {k}")
    z, freqs, cases = ref["z"], ref["freqs"], [str(c) for c in ref["cases"]]
    a = ref["meta"]["args"]
    keep = np.abs(z - a["src_z"]) > 2 * a["src_dz"]
    fig, ax = plt.subplots(len(freqs), 2 * len(cases), figsize=(3.2 * 2 * len(cases), 3.2 * len(freqs)),
                           sharey=True, squeeze=False)
    summary = []
    for jf, f in enumerate(freqs):
        for ic, name in enumerate(cases):
            for k, comp in enumerate(("Er", "Ez")):
                x = ax[jf, 2 * ic + k]
                Eref = ref[comp][ic, ir, jf]
                for n, d in enumerate(runs[1:]):
                    rel = np.abs(d[comp][ic, ir, jf] - Eref) / _local_scale(Eref, z)
                    x.semilogx(np.where(keep, rel, np.nan), z, color=CYCLE[n % len(CYCLE)], lw=1.2,
                               label=_label(d) if (jf == 0 and ic == 0 and k == 0) else None)
                    summary.append((_label(d), name, comp, f,
                                    float(np.max(rel[keep])), float(np.median(rel[keep]))))
                x.set_xlim(1e-6, 1)
                x.grid(True, which="both", alpha=0.3)
                x.axhline(-a["casing_length"], color="k", lw=0.6, ls=":")
                if jf == 0:
                    x.set_title(f"{name}\n{comp}", fontsize=9)
        ax[jf, 0].set_ylabel(f"{f:g} Hz\nz (m)")
    fig.legend(loc="upper right", fontsize=9, title=f"vs '{_label(ref)}'")
    for x in ax.flat:
        x.axhspan(a["src_z"] - 2 * a["src_dz"], a["src_z"] + 2 * a["src_dz"], color="0.9")
    fig.suptitle(f"Mesh difference |E - E_ref| / (local max |E_ref| within 25 m) at r = {ref['r_obs'][ir]:g} m; "
                 f"reference '{_label(ref)}' ({ref['meta']['n_cells']} cells). Dotted: casing bottom.", fontsize=11)
    fig.tight_layout(rect=(0, 0, 0.93, 0.97))
    fig.savefig(outfile, dpi=110)
    plt.close(fig)
    print(f"figure: {os.path.relpath(outfile)}")
    print(f"\nmax / median of |E - E_ref| / local max|E_ref| vs '{_label(ref)}' "
          f"(excluding |z - src_z| < {2*a['src_dz']:g} m):")
    print(f"  {'run':>14} {'case':>10} {'comp':>4} {'f (Hz)':>7} {'max':>9} {'median':>9}")
    for s in summary:
        print(f"  {s[0]:>14} {s[1]:>10} {s[2]:>4} {s[3]:7.3g} {s[4]:9.2e} {s[5]:9.2e}")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+")
    p.add_argument("--compare", action="store_true")
    p.add_argument("--out", default=os.path.join(HERE, "results", "mesh-comparison.png"))
    args = p.parse_args()
    if args.compare:
        compare_runs(args.paths, args.out)
    else:
        for path in args.paths:
            plot_run(path)
