"""
apply_model.py

Applies a gas plume detector made by wc-plumestats-detect to new ping files
and writes one row per ping: plume or not.

The model file is read first to work out what that model needs: its height
definition, the processing stages and features it uses, and the measures of
its quality control. Only those are computed; everything else is skipped.

Usage:
    python apply_model.py MODEL.pkl INPUT_FOLDER OUTPUT.csv
    python apply_model.py MODEL.pkl INPUT_FOLDER OUTPUT.csv --workers 4
    python apply_model.py MODEL.pkl INPUT_FOLDER OUTPUT.csv --ignore depth valid
    python apply_model.py MODEL.pkl INPUT_FOLDER OUTPUT.csv --every 10

Input: every .mat file in INPUT_FOLDER and its subfolders, either sonar2mat
files or compact files made by kmwcd2mat.py (see pings.py). Labels are not
needed.

Quality rules that --ignore can skip (all are applied by default):
    depth   seafloor shallower than the model was trained for
    valid   too little real data in the window above the seafloor
    bottom  too few seafloor detections
    floor   window mostly at the lowest recorded value
    stage3  background removal not possible
Skipping a rule lets the model judge pings unlike the ones it was trained
on, to test how it does on them.

Columns of the output file (one row per judged ping):
    file   name of the .mat file
    ping   sonar ping counter (pingNumber)
    lat    latitude [decimal degrees]
    lon    longitude [decimal degrees]
    plume  1 = gas plume, 0 = no gas plume

Pings that fail the model's quality control (for example seafloor shallower
than the model was trained for) are not judged and are left out; their
number is printed at the end.

Open only model files you trust: a .pkl file can run code when loaded.

Ramon Kalski, 2026. MIT License (see LICENSE).
"""

import argparse
import multiprocessing
import os
import pickle
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree

import features
import models
import pings

VERSION = "0.1.0-alpha"
N = features.N_FEATURES
BLOCK = 40  # pings per block of work


# ---------------------------------------------------------------------------
# What the model needs
# ---------------------------------------------------------------------------

def load_model(path):
    """Reads a model file saved by step 10 of wc-plumestats-detect."""
    with open(path, "rb") as f:
        P = pickle.load(f)
    for key in ("config", "cols", "model", "threshold", "qc", "options"):
        if key not in P:
            raise ValueError(f"{path} is not a wc-plumestats-detect model file (no '{key}')")
    return P


def model_needs(P):
    """Works out which stages, features and quality measures the model uses.

    Returns want (three True/False lists of 108, one per stage) and whether
    stage 2 and stage 3 images are needed.
    """
    want = [np.zeros(N, bool) for _ in range(3)]
    for c in used_columns(P):
        want[c // N][c % N] = True
    qc = P["qc"]
    need3 = want[2].any() or bool(qc["require_stage3"])
    need2 = need3 or want[1].any() or qc["min_valid_frac_win"] > 0  # stage 3 is made from stage 2
    return want, need2, need3


def used_columns(P):
    """Returns the feature columns (0 to 323) that reach the model.

    The model starts from P["cols"], may keep the best few per family (keep),
    may add neighbor averages of some of them (top), and may then select
    inputs (sel). Columns dropped along the way are not computed.
    """
    base = np.asarray(P["cols"])
    if P["keep"] is not None:
        base = base[np.asarray(P["keep"], bool)]
    n_base = base.size
    sel = np.asarray(P["sel"])
    used = set(base[sel[sel < n_base]])
    if P["top"] is not None:
        top = np.asarray(P["top"])
        used |= set(base[top[sel[sel >= n_base] - n_base]])
    return np.array(sorted(used), int)


def describe(P, want, need2, need3):
    """Prints what the model is and what will be computed."""
    C = P["config"]
    names = dict(rf="random forest", tree="decision tree", rusboost="RUSBoost", iforest="isolation forest",
                 knn="nearest neighbors", logistic="logistic regression")
    print(f"model: {names.get(C['model'], C['model'])}, {C['mode']} heights, threshold {P['threshold']:.4g}")
    used = [f"stage {s + 1} ({int(want[s].sum())} of {N} features)" for s in range(3) if want[s].any()]
    extra = []
    if need2 and not (want[1].any() or want[2].any()):
        extra.append("stage 2 heights for quality control")
    if need3 and not want[2].any():
        extra.append("stage 3 scaling check for quality control")
    print("computes: " + ", ".join(used + extra))
    other = "alongbeam" if C["mode"] == "beneath" else "beneath"
    skipped = [f"{other} heights"] + [f"stage {s + 1}" for s in range(3) if not want[s].any()]
    print("skips: " + ", ".join(skipped))
    if C["radius"] > 0:
        print(f"uses the average of nearby pings within {C['radius']} m")


# ---------------------------------------------------------------------------
# One file
# ---------------------------------------------------------------------------

def process_pings(args):
    """Computes what the model needs for some pings of one file.

    Returns a dict with the ping table (file, ping, lat, lon and the quality
    measures) and the features [ping, 324], or an error message.
    """
    path, which, mode, want, need2, need3, opt = args
    warnings.filterwarnings("ignore", category=RuntimeWarning)  # empty rows are expected
    try:
        d = pings.read_file(path)
    except Exception as e:
        return dict(file=path.name, error=str(e))
    which = [c for c in which if c < d["n_pings"]]
    n_p = len(which)

    h_grid = np.linspace(0, opt["height_m"], opt["n_heights"])
    F = np.zeros((n_p, 3 * N), np.float32)
    q = {k: np.full(n_p, np.nan) for k in ("depth", "bottom_frac", "floor_frac_win_raw", "valid_frac_win")}
    q["stage3_ok"] = np.ones(n_p, bool)

    for i, c in enumerate(which):
        amp, X, Y, dry = pings.get_ping(d, c)
        if opt["nodata"] is not None:
            amp[amp <= opt["nodata"]] = np.nan
        bottom, q["bottom_frac"][i] = pings.bottom_row(dry)
        depth = np.abs(bottom[np.isfinite(bottom)])
        if depth.size:
            q["depth"][i] = np.median(depth)
        h_vert = np.abs(bottom)[None, :] - np.abs(Y)
        in_win = (h_vert >= 0) & (h_vert <= opt["height_m"]) & np.isfinite(amp)
        if in_win.any():
            q["floor_frac_win_raw"][i] = np.mean(amp[in_win] <= opt["floor"])

        if want[0].any():
            F[i, :N] = features.compute_features(amp, want[0])
        if need2:
            Ih = pings.remap_ping(amp, X, Y, bottom, h_grid, mode, opt["max_gap"], opt["margin"], opt["min_valid"])
            q["valid_frac_win"][i] = np.mean(np.isfinite(Ih))
            if want[1].any():
                F[i, N:2 * N] = features.compute_features(Ih, want[1])
            if need3:
                Iz, ok = pings.detrend_and_scale(Ih, opt["detrend"], opt["mad_min"])
                q["stage3_ok"][i] = ok
                if want[2].any():
                    F[i, 2 * N:] = features.compute_features(Iz, want[2])

    n_all = d["n_pings"]
    lat = d["Lat"][which] if "Lat" in d and d["Lat"].size == n_all else np.full(n_p, np.nan)
    lon = d["Lon"][which] if "Lon" in d and d["Lon"].size == n_all else np.full(n_p, np.nan)
    info = pd.DataFrame(dict(file=path.name, ping=d["pingNumber"][which], lat=lat, lon=lon, **q))
    return dict(file=path.name, error="", info=info, F=F)


def worker_start():
    """Uses one thread per worker, since the workers already run side by side."""
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)


# ---------------------------------------------------------------------------
# Quality control and scoring
# ---------------------------------------------------------------------------

RULES = {"depth": "seafloor shallower than the model was trained for",
         "valid": "too little real data in the window above the seafloor",
         "bottom": "too few seafloor detections",
         "floor": "window mostly at the lowest recorded value",
         "stage3": "background removal not possible"}


def quality_rules(info, qc, need2, need3):
    """Returns, for each quality rule of the model, True for the pings that fail it."""
    fail = {"depth": (info.depth < qc["min_depth_m"]).values if qc["min_depth_m"] > 0 else np.zeros(len(info), bool),
            "bottom": ((info.bottom_frac < qc["min_bottom_frac"]) | info.bottom_frac.isna()).values,
            "floor": (info.floor_frac_win_raw > qc["max_floor_frac_win"]).values}
    if need2 and qc["min_valid_frac_win"] > 0:
        fail["valid"] = ((info.valid_frac_win < qc["min_valid_frac_win"]) | info.valid_frac_win.isna()).values
    if need3 and qc["require_stage3"]:
        fail["stage3"] = ~info.stage3_ok.values
    return fail


def neighbor_matrix(lat, lon, radius):
    """Returns a sparse matrix: (i, j) = 1 if ping j is within radius [m] of ping i."""
    lat0, lon0 = np.nanmean(lat), np.nanmean(lon)
    x = (lon - lon0) * 111320 * np.cos(np.radians(lat0))
    y = (lat - lat0) * 111320
    pairs = cKDTree(np.column_stack([x, y])).query_pairs(radius, output_type="ndarray")
    n = len(x)
    rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
    cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
    return sparse.csr_matrix((np.ones(rows.size, np.float32), (rows, cols)), shape=(n, n))


def neighbor_mean(W, X):
    """Returns the mean of each column over a ping's neighbors (its own value
    if it has none)."""
    cnt = np.asarray(W.sum(1)).ravel()
    M = (W @ X) / np.maximum(cnt, 1)[:, None]
    M[cnt == 0] = X[cnt == 0]
    return M


def score(P, F, lat, lon):
    """Repeats the model's trained steps on the features F and returns the scores."""
    Xe = F[:, P["cols"]].astype(float)
    if P["keep"] is not None:
        Xe = Xe[:, P["keep"]]
    if P["top"] is not None:
        W = neighbor_matrix(lat, lon, P["config"]["radius"])
        Xe = np.hstack([Xe, neighbor_mean(W, Xe[:, P["top"]])])
    Xe = Xe[:, P["sel"]]
    if P["mu"] is not None:
        Xe = (Xe - P["mu"]) / P["sd"]
    if P["comp"] is not None:
        Xe = (Xe - P["pca_mean"]) @ P["comp"].T
    return models.score_model(P["config"]["model"], P["model"], Xe)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def apply_model(model_file, folder, out_file, workers=0, ignore=(), every=1):
    """Applies the model to every file in the folder and saves the table.

    ignore lists quality rules to skip (depth, valid, bottom, floor, stage3);
    every = N judges every Nth ping of each file.
    """
    t0 = time.time()
    P = load_model(model_file)
    want, need2, need3 = model_needs(P)
    describe(P, want, need2, need3)

    files = pings.list_files(folder)
    if not files:
        raise FileNotFoundError(f"no .mat files in {folder}")
    workers = workers or max(1, (os.cpu_count() or 2) - 1)

    # split the work into blocks of pings, so long files use every core
    jobs = []
    for f in files:
        try:
            n = pings.read_variables(f, ["pingNumber"])["pingNumber"].size
        except Exception as e:
            print(f"  skipped {f.name}: {e}")
            continue
        chosen = list(range(0, n, every))
        for k in range(0, len(chosen), BLOCK):
            jobs.append((f, chosen[k:k + BLOCK], P["config"]["mode"], want, need2, need3, P["options"]))
    n_pings = sum(len(j[1]) for j in jobs)
    print(f"{len(files)} files, {n_pings} pings to judge" + (f" (every {every}th)" if every > 1 else "")
          + f", {workers} workers")

    results = []
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(min(workers, len(jobs)), mp_context=ctx, initializer=worker_start) as ex:
        for k, r in enumerate(ex.map(process_pings, jobs, chunksize=1), 1):
            if r["error"]:
                print(f"  skipped {r['file']}: {r['error']}")
            else:
                results.append(r)
            if k % max(1, len(jobs) // 20) == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)} blocks ({(time.time() - t0) / 60:.1f} min)")
    if not results:
        raise RuntimeError("no file could be read")

    info = pd.concat([r["info"] for r in results], ignore_index=True)
    F = np.nan_to_num(np.vstack([r["F"] for r in results]), nan=0.0, posinf=0.0, neginf=0.0)
    fail = quality_rules(info, P["qc"], need2, need3)
    ok = np.ones(len(info), bool)
    print("quality control (a ping can fail more than one rule):")
    for rule, bad in fail.items():
        skipped = rule in ignore
        print(f"  {RULES[rule]}: {int(bad.sum())} pings" + ("  (rule ignored)" if skipped else ""))
        if not skipped:
            ok &= ~bad
    if not ok.any():
        raise RuntimeError("no ping passed the model's quality control")
    s = score(P, F[ok], info.lat.values[ok], info.lon.values[ok])
    judged = info[ok]
    out = pd.DataFrame(dict(file=judged.file.values, ping=judged.ping.values.astype(np.int64),
                            lat=judged.lat.values, lon=judged.lon.values, plume=(s >= P["threshold"]).astype(int)))
    out.to_csv(out_file, index=False)
    n_plume = int(out.plume.sum())
    print(f"{len(info)} pings: {n_plume} plume, {len(out) - n_plume} no plume, "
          f"{int((~ok).sum())} left out (failed quality control)")
    print(f"saved {out_file} ({(time.time() - t0) / 60:.1f} min)")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Apply a wc-plumestats-detect model to ping .mat files.")
    ap.add_argument("model", help="model file (final_model.pkl)")
    ap.add_argument("folder", help="folder with the ping .mat files")
    ap.add_argument("output", help="output .csv file")
    ap.add_argument("--workers", type=int, default=0, help="parallel workers (default: all cores but one)")
    ap.add_argument("--ignore", nargs="+", default=[], choices=sorted(RULES),
                    help="quality rules to skip, for example --ignore depth valid")
    ap.add_argument("--every", type=int, default=1, help="judge every Nth ping of each file (default 1 = all)")
    a = ap.parse_args()
    apply_model(a.model, a.folder, a.output, a.workers, a.ignore, a.every)
