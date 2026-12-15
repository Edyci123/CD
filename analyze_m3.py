"""M3 analysis: tables, figures and statistics from the evaluated runs (CPU, a few minutes).

    python analyze_m3.py --runs <dir with the run folders>     # writes reports/m3/results.json + fig_*.png

Confidence intervals resample whole slides (patches of one slide are correlated, and PCam
contains duplicates), and model comparisons are paired: both models are scored on the same
resampled slides.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from pcam.data import centre_indices, load_meta
from pcam.metrics import binary_metrics
from pcam.shifts import FAMILIES, LEVELS, apply_shift, shift_params

OUT = Path("reports/m3")
N_BOOT = 1000
LEAKED_SLIDE = "camelyon16_test_049"  # same physical slide as training slide tumor_036 (M2 audit)
TARGET_SENS = 0.90
FAMILY_NAME = {"hed": "HED (stain amount)", "hsv": "HSV (hue/sat/bright.)", "stainvec": "Stain colour (unseen)"}

RQ1 = {"geo": ["m2_baseline", "rq1_geo_s1"], "geo+color": ["rq1_color_s0", "rq1_color_s1"]}
HOSP = {"geo": "hosp_rumc_geo", "geo+color": "hosp_rumc_color"}
RQ2 = {("ImageNet", 0.10): "rq2_pre_10", ("ImageNet", 0.25): "rq2_pre_25", ("ImageNet", 1.0): "m2_baseline",
       ("scratch", 0.10): "rq2_scr_10", ("scratch", 0.25): "rq2_scr_25", ("scratch", 1.0): "rq2_scr_100"}


class Run:
    def __init__(self, d: Path):
        self.name = d.name
        self.cfg = json.loads((d / "config.json").read_text())
        self.hist = json.loads((d / "history.json").read_text())
        z = np.load(d / "eval_preds.npz")
        self.p = {k.replace("__", "/"): z[k].astype(np.float64) for k in z.files if not k.startswith(("y__", "valid_idx"))}
        self.y = {k[3:].replace("__", "/"): z[k].astype(int) for k in z.files if k.startswith("y__")}

    def labels(self, key):
        head = key.split("/")[0]
        return self.y[head] if head in ("test", "valid") else self.y[key]

    def auc(self, key):
        return roc_auc_score(self.labels(key), self.p[key])


LIMIT = 0  # set by --limit: evaluate.py was run on the first N patches only (debugging)


def _lim(idx):
    return idx[idx < LIMIT] if LIMIT else idx


def slide_groups(split_keys):
    """Integer slide id per patch, in prediction order, for 'test' or 'external/<centre>'."""
    if split_keys == "test":
        w = load_meta("test").wsi.values[_lim(np.arange(32768))]
    else:
        centre = split_keys.split("/")[1]
        w = np.concatenate([load_meta(s).wsi.values[_lim(centre_indices(s, centre))] for s in ("train", "valid")])
    return np.unique(w, return_inverse=True)[1]


def boot_weights(groups, n_boot=N_BOOT, seed=0):
    """Patch weights for slide-level bootstrap: the number of times each patch's slide is drawn."""
    rng = np.random.default_rng(seed)
    n_g = groups.max() + 1
    for _ in range(n_boot):
        cnt = np.bincount(rng.integers(0, n_g, n_g), minlength=n_g)
        yield cnt[groups]


def auc_ci(y, p, groups):
    vals = [roc_auc_score(y, p, sample_weight=w) for w in boot_weights(groups) if (w * y).sum() and (w * (1 - y)).sum()]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_delta(y, pa, pb, groups):
    """AUC(b) - AUC(a), slide-bootstrap 95% CI and two-sided p-value."""
    d = []
    for w in boot_weights(groups):
        d.append(roc_auc_score(y, pb, sample_weight=w) - roc_auc_score(y, pa, sample_weight=w))
    d = np.array(d)
    est = roc_auc_score(y, pb) - roc_auc_score(y, pa)
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return {"delta": float(est), "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], "p": float(min(1.0, max(p, 1 / N_BOOT)))}


def operating_point(run, tta=True):
    """Threshold set on validation for TARGET_SENS sensitivity, applied once to test."""
    suf = "_tta" if tta else ""
    yv, pv = run.labels("valid/clean"), run.p[f"valid/clean{suf}"]
    fpr, tpr, thr = roc_curve(yv, pv)
    t = float(thr[np.argmax(tpr >= TARGET_SENS)])
    yt, pt = run.labels("test/clean"), run.p[f"test/clean{suf}"]
    keep = load_meta("test").wsi.values[_lim(np.arange(32768))] != LEAKED_SLIDE
    return {"threshold": t, "at_0.5": binary_metrics(yt, pt, 0.5), "at_val_thr": binary_metrics(yt, pt, t),
            "at_val_thr_no_test049": binary_metrics(yt[keep], pt[keep], t),
            "auc_no_test049": float(roc_auc_score(yt[keep], pt[keep]))}


def shift_curve(run, fam):
    return [run.auc("test/clean")] + [run.auc(f"test/{fam}_{l}") for l in LEVELS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--limit", type=int, default=0, help="debug: match evaluate.py --limit")
    ap.add_argument("--examples", help="test_x.h5 path: only draw the shift-example figure")
    ap.add_argument("--report-figure", nargs=2, metavar=("RESULTS_JSON", "TEST_X_H5"),
                    help="only draw the combined report figure from results.json")
    a = ap.parse_args()
    global LIMIT
    LIMIT = a.limit
    if a.report_figure:
        OUT.mkdir(parents=True, exist_ok=True)
        return report_figure(*a.report_figure)
    if a.examples:
        OUT.mkdir(parents=True, exist_ok=True)
        return shift_examples(a.examples)
    OUT.mkdir(parents=True, exist_ok=True)
    runs = {d.name: Run(d) for d in sorted(Path(a.runs).iterdir()) if (d / "eval_preds.npz").exists()}
    print("runs:", ", ".join(runs))
    g_test = slide_groups("test")
    R = {"runs": {}}

    # ---- every run: clean AUC (+CI), TTA, operating point, robustness summary
    for n, r in runs.items():
        y = r.labels("test/clean")
        rec = {"aug": r.cfg["aug"], "pretrained": not r.cfg["scratch"], "label_frac": r.cfg["label_frac"],
               "train_centre": r.cfg.get("train_centre"), "seed": r.cfg["seed"], "n_train": r.cfg["n_train"],
               "best_epoch": max(r.hist, key=lambda h: h["val_auc"])["epoch"], "best_val_auc": max(h["val_auc"] for h in r.hist),
               "test_auc": r.auc("test/clean"), "test_auc_ci": auc_ci(y, r.p["test/clean"], g_test),
               "test_auc_tta": r.auc("test/clean_tta"), "op": operating_point(r),
               "shift_auc": {f: shift_curve(r, f) for f in FAMILIES}}
        rec["shift_mean_drop"] = {f: float(rec["shift_auc"][f][0] - np.mean(rec["shift_auc"][f][1:])) for f in FAMILIES}
        ext = [k for k in r.p if k.startswith("external/")]
        for k in ext:
            rec["external"] = {"centre": k.split("/")[1], "auc": r.auc(k),
                               "auc_ci": auc_ci(r.labels(k), r.p[k], slide_groups(k)), "val_auc_own_centre": r.auc("valid/clean")}
        R["runs"][n] = rec
        print(f"{n:16s} test {rec['test_auc']:.4f} tta {rec['test_auc_tta']:.4f} "
              + " ".join(f"{f}:{rec['shift_auc'][f][-1]:.3f}" for f in FAMILIES)
              + (f" ext {rec['external']['auc']:.4f}" if ext else ""), flush=True)

    # ---- paired comparisons
    cmp = {}
    def pair(tag, a_name, b_name, key, groups):
        if a_name in runs and b_name in runs:
            ra, rb = runs[a_name], runs[b_name]
            cmp[tag] = {"a": a_name, "b": b_name, "key": key, **paired_delta(ra.labels(key), ra.p[key], rb.p[key], groups)}
    for s, (ga, gb) in enumerate(zip(RQ1["geo"], RQ1["geo+color"])):
        pair(f"rq1_s{s}_clean", ga, gb, "test/clean", g_test)
        for f in FAMILIES:
            pair(f"rq1_s{s}_{f}_4", ga, gb, f"test/{f}_4", g_test)
    if all(v in runs for v in HOSP.values()):
        k = [k for k in runs[HOSP["geo"]].p if k.startswith("external/")][0]
        pair("hosp_external", HOSP["geo"], HOSP["geo+color"], k, slide_groups(k))
        pair("hosp_test", HOSP["geo"], HOSP["geo+color"], "test/clean", g_test)
    for frac in (0.10, 0.25, 1.0):
        pair(f"rq2_{frac}", RQ2[("scratch", frac)], RQ2[("ImageNet", frac)], "test/clean", g_test)
    if "m2_baseline" in runs:
        r = runs["m2_baseline"]
        cmp["tta_baseline"] = {"a": "no TTA", "b": "D4 TTA",
                               **paired_delta(r.labels("test/clean"), r.p["test/clean"], r.p["test/clean_tta"], g_test)}
    R["comparisons"] = cmp
    for k, v in cmp.items():
        print(f"{k:22s} delta {v['delta']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}] p={v['p']:.3f}")
    (OUT / "results.json").write_text(json.dumps(R, indent=2))
    figures(runs, R)


def figures(runs, R):
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    col = {"geo": "#4C72B0", "geo+color": "#DD8452"}
    lab = {"geo": "geometric only", "geo+color": "geometric + HED/HSV colour"}

    # Fig. RQ1: AUC vs shift level, one panel per family
    have = {k: [n for n in v if n in runs] for k, v in RQ1.items()}
    if all(have.values()):
        fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3), sharey=True)
        x = [0, *LEVELS]
        for i, f in enumerate(FAMILIES):
            for k, names in have.items():
                c = np.array([shift_curve(runs[n], f) for n in names])
                ax[i].plot(x, c.mean(0), "o-", ms=3, color=col[k], label=lab[k])
                if len(names) > 1:
                    ax[i].fill_between(x, c.min(0), c.max(0), color=col[k], alpha=0.2, lw=0)
            ax[i].axvline(2, ls=":", c="gray", lw=0.8)
            ax[i].set(title=FAMILY_NAME[f], xlabel="shift level", xticks=x)
        ax[0].set_ylabel("test AUC")
        ax[0].legend(frameon=False, loc="lower left")
        fig.tight_layout(); fig.savefig(OUT / "fig_rq1_shift.png", dpi=200); plt.close(fig)

    # Fig. RQ2: AUC vs label budget
    if all(v in runs for v in RQ2.values()):
        fig, ax = plt.subplots(figsize=(3.4, 2.3))
        for init, c in (("ImageNet", "#4C72B0"), ("scratch", "#55A868")):
            fr = [0.10, 0.25, 1.0]
            ys = [R["runs"][RQ2[(init, f)]]["test_auc"] for f in fr]
            lo = [R["runs"][RQ2[(init, f)]]["test_auc_ci"][0] for f in fr]
            hi = [R["runs"][RQ2[(init, f)]]["test_auc_ci"][1] for f in fr]
            ax.errorbar([f * 100 for f in fr], ys, yerr=[np.subtract(ys, lo), np.subtract(hi, ys)], fmt="o-",
                        ms=3, capsize=2, color=c, label=f"{init} init")
        ax.set(xscale="log", xticks=[10, 25, 100], xticklabels=["10%", "25%", "100%"],
               xlabel="training labels used", ylabel="test AUC")
        ax.legend(frameon=False, loc="lower right")
        fig.tight_layout(); fig.savefig(OUT / "fig_rq2_budget.png", dpi=200); plt.close(fig)


def shift_examples(test_x_path, idx=(5,)):
    """Rows: families; columns: clean + levels 1-4 (the exact parameters used in the evaluation)."""
    import h5py
    import torch
    with h5py.File(test_x_path, "r") as f:
        x = torch.from_numpy(f["x"][: max(idx) + 1]).permute(0, 3, 1, 2).float() / 255
    n = 32768
    fig, ax = plt.subplots(len(FAMILIES) * len(idx), 5, figsize=(3.4, 0.68 * len(FAMILIES) * len(idx) + 0.2))
    for fi, fam in enumerate(FAMILIES):
        for li, lvl in enumerate((0, *LEVELS)):
            for ii, i in enumerate(idx):
                xi = x[i : i + 1]
                if lvl:
                    xi = apply_shift(xi, fam, shift_params(fam, lvl, n), slice(i, i + 1))
                a = ax[fi * len(idx) + ii, li]
                a.imshow(xi[0].permute(1, 2, 0).numpy()); a.set_xticks([]); a.set_yticks([])
                if fi * len(idx) + ii == 0:
                    a.set_title("clean" if lvl == 0 else f"level {lvl}", fontsize=7)
                if li == 0 and ii == 0:
                    a.set_ylabel({"hed": "HED", "hsv": "HSV", "stainvec": "stain col."}[fam], fontsize=7)
    fig.subplots_adjust(wspace=0.04, hspace=0.04, left=0.06, right=0.99, top=0.91, bottom=0.01)
    fig.savefig(OUT / "fig_shift_examples.png", dpi=200); plt.close(fig)


def report_figure(results_json, test_x_path, idx=5):
    """Report figure: one test patch under every shift (left) and RQ1 AUC curves (right), drawn from
    results.json, so it needs no predictions."""
    import h5py
    import torch
    R = json.loads(Path(results_json).read_text())["runs"]
    with h5py.File(test_x_path, "r") as f:
        x = torch.from_numpy(f["x"][idx : idx + 1]).permute(0, 3, 1, 2).float() / 255
    plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(7.16, 1.75))
    gs = fig.add_gridspec(3, 8, width_ratios=[0.56, 0.56, 0.56, 0.56, 0.56, 0.8, 3.2, 3.2], wspace=0.06, hspace=0.06,
                          left=0.03, right=0.995, top=0.88, bottom=0.2)
    short = {"hed": "HED", "hsv": "HSV", "stainvec": "stain col."}
    for fi, fam in enumerate(FAMILIES):
        for li, lvl in enumerate((0, *LEVELS)):
            xi = x if lvl == 0 else apply_shift(x, fam, shift_params(fam, lvl, 32768), slice(idx, idx + 1))
            a = fig.add_subplot(gs[fi, li])
            a.imshow(xi[0].permute(1, 2, 0).numpy()); a.set_xticks([]); a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(True); sp.set_linewidth(0.4)
            if fi == 0:
                a.set_title(str(lvl), fontsize=6, pad=2)
            if li == 0:
                a.set_ylabel(short[fam], fontsize=6)
    fig.text(0.125, 0.95, "(a) shift level", ha="center", fontsize=7)
    col = {"geo": "#4C72B0", "geo+color": "#DD8452"}
    lab = {"geo": "geometric only", "geo+color": "+ HED/HSV colour"}
    xs = [0, *LEVELS]
    inner = gs[:, 6:].subgridspec(1, 3, wspace=0.12)
    for i, f in enumerate(FAMILIES):
        a = fig.add_subplot(inner[0, i])
        for k, names in RQ1.items():
            c = np.array([R[n]["shift_auc"][f] for n in names if n in R])
            a.plot(xs, c.mean(0), "o-", ms=2.5, lw=1.2, color=col[k], label=lab[k])
            a.fill_between(xs, c.min(0), c.max(0), color=col[k], alpha=0.2, lw=0)
        a.axvline(2, ls=":", c="gray", lw=0.7)
        a.set(title=f"({'bcd'[i]}) {FAMILY_NAME[f]}", xlabel="shift level", xticks=xs, ylim=(0.58, 0.97))
        a.title.set_fontsize(7)
        if i:
            a.set_yticklabels([])
        else:
            a.set_ylabel("test AUC")
            a.legend(frameon=False, loc="lower left", fontsize=6)
    fig.savefig(OUT / "fig_m3_shift.png", dpi=300); plt.close(fig)


if __name__ == "__main__":
    main()
