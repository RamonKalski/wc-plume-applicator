"""
pings.py

Reads ping .mat files and turns one ping into the images the features are
computed from. Used by apply_model.py. Two layouts are read:

    full     sonar2mat files and wc-plumestats-detect training files
             (MATLAB v7 or v7.3)
    compact  files made by kmwcd2mat.py or convert_kmwcd_folder.m; each
             ping is rebuilt the way load_wc.m does it

Variables read from a full file (units in brackets):
    amplitude   [sample, beam, ping]  echo strength
    X, Y        [sample, beam, ping]  across-track and vertical position [m]
    DRy         [ping, beam] or [1, beam, ping]  vertical position of the
                seafloor detection of each beam [m]
    pingNumber  [ping]  sonar ping counter
    Lat, Lon    [ping]  position [decimal degrees], optional

Variables read from a compact file:
    amp, theta, startSample, numSamples, DR, sampleInterval, pingNumber,
    Lat, Lon (see kmwcd2mat.py)

One ping, as returned by get_ping (units in brackets):
    amp     [sample, beam]  echo strength, 0.5 dB steps, NaN where no sample
    X, Y    [sample, beam]  across-track and vertical position [m]
    dry     [beam]  vertical position of the seafloor detection [m], NaN if none

Images made from one ping:
    stage 1  the raw ping [sample, beam]
    stage 2  echo strength at heights above the seafloor [height, beam]
    stage 3  stage 2 with the typical value at each height removed and
             divided by the spread

Ramon Kalski, 2026. MIT License (see LICENSE).
"""

from pathlib import Path

import h5py
import numpy as np
import scipy.io
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import QhullError

FULL = ["amplitude", "X", "Y", "DRy", "pingNumber"]
COMPACT = ["amp", "theta", "startSample", "numSamples", "DR", "sampleInterval", "pingNumber"]
OPTIONAL = ["Lat", "Lon"]


# ---------------------------------------------------------------------------
# Reading the files
# ---------------------------------------------------------------------------

def list_files(folder):
    """Lists the .mat files in a folder and its subfolders."""
    files = sorted(Path(folder).rglob("*.mat"))
    return [f for f in files if not f.name.startswith("._") and not f.stem.endswith("_partial")]


def read_variables(path, names):
    """Reads the named variables that are in the file, in MATLAB's layout."""
    out = {}
    if h5py.is_hdf5(path):
        with h5py.File(path, "r") as f:
            for n in names:
                if n in f:
                    a = f[n][()]
                    out[n] = np.transpose(a) if a.ndim > 1 else a  # v7.3 stores axes reversed
    else:
        m = scipy.io.loadmat(path, variable_names=names)
        for n in names:
            if n in m:
                out[n] = m[n]
    return out


def read_file(path):
    """Reads one file of either layout. Returns a dict with its layout,
    number of pings, ping numbers and positions."""
    path = Path(path)
    d = read_variables(path, sorted(set(FULL + COMPACT + OPTIONAL)))
    if all(n in d for n in COMPACT):
        d["layout"] = "compact"
        d["n_pings"] = d["amp"].shape[2] if d["amp"].ndim == 3 else 1
        if d["amp"].ndim == 2:
            d["amp"] = d["amp"][:, :, None]
    elif all(n in d for n in FULL):
        d["layout"] = "full"
        for n in ("amplitude", "X", "Y"):
            a = np.asarray(d[n])
            d[n] = a[:, :, None] if a.ndim == 2 else a  # a file with one ping
        d["n_pings"] = d["amplitude"].shape[2]
        if not d["X"].shape == d["Y"].shape == d["amplitude"].shape:
            raise ValueError("array sizes do not match")
    else:
        missing = [n for n in FULL if n not in d]
        raise KeyError(f"missing {', '.join(missing)}")
    for n in ("pingNumber", "Lat", "Lon", "sampleInterval"):
        if n in d:
            d[n] = np.asarray(d[n], float).ravel()
    if d["pingNumber"].size != d["n_pings"]:
        raise ValueError("pingNumber does not match the number of pings")
    return d


def get_ping(d, c):
    """Returns ping c (from 0) of a file read by read_file: amp, X, Y, dry."""
    if d["layout"] == "full":
        return d["amplitude"][:, :, c].astype(float), np.asarray(d["X"][:, :, c], float), \
            np.asarray(d["Y"][:, :, c], float), seafloor_row(d["DRy"], c, d["amplitude"].shape[1])

    # compact: rebuild the ping as load_wc.m does
    n_samp, n_beam = d["amp"].shape[:2]
    theta0 = np.asarray(d["theta"][c], float)
    start0 = np.asarray(d["startSample"][c], float)
    count0 = np.asarray(d["numSamples"][c], int)
    dr = d["sampleInterval"][c]
    amp = np.full((n_samp, n_beam), np.nan)
    rng = np.full((n_samp, n_beam), np.nan)
    theta = np.full((n_samp, n_beam), np.nan)
    ns = int(count0.max(initial=0))  # longest beam in this ping
    k = np.arange(1, ns + 1)[:, None]
    have = np.isfinite(theta0)  # beams in this ping
    rng[:ns, have] = (start0[have][None, :] + k) * dr
    theta[:ns, have] = theta0[have][None, :]
    for j in np.flatnonzero(have):
        amp[:count0[j], j] = d["amp"][:count0[j], j, c]
    X = rng * np.sin(theta)
    Y = rng * np.cos(theta)
    DR = np.asarray(d["DR"][c], float)
    ok = DR > 0
    dry = np.full(n_beam, np.nan)
    dry[ok] = -(start0[ok] + DR[ok]) * dr * np.cos(theta0[ok])  # same sign as the old sonar2mat files
    return amp, X, Y, dry


def seafloor_row(DRy, c, n_beams):
    """Returns the seafloor detection of each beam of ping c from a full file."""
    DRy = np.asarray(DRy, float)
    row = np.full(n_beams, np.nan)
    if DRy.ndim == 3 and DRy.shape[2] > c:
        row = DRy[0, :, c].copy()
    elif DRy.ndim == 2:
        if 1 in DRy.shape:  # one depth per ping
            v = DRy.ravel()
            if v.size > c:
                row[:] = v[c]
        elif DRy.shape[0] > c:
            row = DRy[c, :].copy()
    return row


def bottom_row(row):
    """Returns the seafloor depth of each beam with gaps filled, and the
    share of beams with a real detection."""
    row = np.asarray(row, float).copy()
    frac = float(np.mean(np.isfinite(row) & (np.abs(row) > 0)))
    bad = ~np.isfinite(row)
    if bad.all():
        return row, frac
    if bad.any():  # linear fill, ends keep the nearest value
        i = np.arange(row.size)
        row[bad] = np.interp(i[bad], i[~bad], row[~bad])
    return row, frac


# ---------------------------------------------------------------------------
# Stage 2: height above the seafloor
# ---------------------------------------------------------------------------

def remap_ping(amp, X, Y, bottom, h_grid, mode, max_gap, margin, min_valid):
    """Resamples one ping onto heights above the seafloor.

    alongbeam: height along each beam back from its seafloor detection.
    beneath:   height above the seafloor directly beneath each sample.
    """
    if mode == "alongbeam":
        return alongbeam(amp, X, Y, bottom, h_grid, max_gap)
    if mode == "beneath":
        return beneath(amp, X, Y, bottom, h_grid, margin, min_valid)
    raise ValueError(f"unknown height definition {mode}")


def alongbeam(amp, X, Y, bottom, h_grid, max_gap):
    """Resamples each beam on its own along the beam."""
    out = np.full((h_grid.size, amp.shape[1]), np.nan)
    for b in range(amp.shape[1]):
        sea = abs(bottom[b])
        if not np.isfinite(sea) or sea <= 0:
            continue
        y = np.abs(Y[:, b])
        if not np.isfinite(y).any():
            continue
        r = np.hypot(X[:, b], Y[:, b])
        r_bed = r[np.nanargmin(np.abs(y - sea))]
        if not np.isfinite(r_bed) or r_bed <= 0:
            continue
        out[:, b] = interp_column(r_bed - r, amp[:, b], h_grid, max_gap)
    return out


def interp_column(h, a, h_grid, max_gap):
    """Puts one beam on the height grid; heights with no sample within
    max_gap [m] stay empty."""
    col = np.full(h_grid.size, np.nan)
    ok = np.isfinite(h) & np.isfinite(a) & (h >= 0) & (h <= h_grid[-1])
    if ok.sum() < 2:
        return col
    hu, iu = np.unique(h[ok], return_index=True)
    au = a[ok][iu]
    if hu.size < 2:
        return col
    col = np.interp(h_grid, hu, au, left=np.nan, right=np.nan)
    if np.isfinite(max_gap):
        j = np.clip(np.searchsorted(hu, h_grid), 1, hu.size - 1)
        nearest = np.minimum(np.abs(h_grid - hu[j - 1]), np.abs(hu[j] - h_grid))
        col[nearest > max_gap] = np.nan
    return col


def beneath(amp, X, Y, bottom, h_grid, margin, min_valid):
    """Resamples the ping onto a column of water above each beam's seafloor
    detection, filled from every beam that passes through it."""
    n_h, n_b = h_grid.size, amp.shape[1]
    out = np.full((n_h, n_b), np.nan)

    # seafloor line, left to right
    bed_y = np.abs(np.asarray(bottom, float))
    bed_x = np.full(n_b, np.nan)
    for b in range(n_b):
        y = np.abs(Y[:, b])
        if not np.isfinite(bed_y[b]) or bed_y[b] <= 0 or not np.isfinite(y).any():
            continue
        bed_x[b] = X[np.nanargmin(np.abs(y - bed_y[b])), b]
    good = np.isfinite(bed_x) & np.isfinite(bed_y) & (bed_y > 0)
    if good.sum() < 5:
        return out
    bx, iu = np.unique(bed_x[good], return_index=True)
    by = bed_y[good][iu]
    if bx.size < 5:
        return out

    # height of every sample above the seafloor beneath it
    x = X.ravel()
    y = np.abs(Y.ravel())
    a = amp.ravel()
    ok = np.isfinite(x) & np.isfinite(y)
    h = np.full(x.size, np.nan)
    h[ok] = np.interp(np.clip(x[ok], bx[0], bx[-1]), bx, by) - y[ok]
    win = ok & np.isfinite(h) & (h >= -margin) & (h <= h_grid[-1] + margin)
    if win.sum() < 10:
        return out
    xs, hs, av = x[win], h[win], a[win]

    # linear interpolation between samples of all beams; the share of real
    # data goes along so no-data holes stay empty
    real = np.isfinite(av)
    vals = np.column_stack([real.astype(float), np.where(real, av, 0.0)])
    pts, inv = np.unique(np.column_stack([xs, hs]), axis=0, return_inverse=True)
    inv = inv.ravel()
    vals = np.column_stack([np.bincount(inv, vals[:, j]) for j in range(2)]) / np.bincount(inv)[:, None]
    try:
        f = LinearNDInterpolator(pts, vals, fill_value=np.nan)
    except QhullError:
        return out
    cols = np.flatnonzero(good)
    qx = np.repeat(bed_x[cols][None, :], n_h, axis=0)
    qh = np.repeat(h_grid[:, None], cols.size, axis=1)
    res = f(qx.ravel(), qh.ravel())
    share = res[:, 0]
    value = res[:, 1] / np.maximum(share, np.finfo(float).eps)
    value[~(share >= min_valid)] = np.nan
    out[:, cols] = value.reshape(n_h, cols.size)
    return out


# ---------------------------------------------------------------------------
# Stage 3: background removed
# ---------------------------------------------------------------------------

def movmedian(m, w):
    """Moving median of w values, NaN ignored, as MATLAB's movmedian."""
    n = m.size
    lo = w // 2 if w % 2 == 0 else (w - 1) // 2
    hi = w - lo - 1
    out = np.full(n, np.nan)
    for i in range(n):
        seg = m[max(0, i - lo): min(n, i + hi + 1)]
        seg = seg[np.isfinite(seg)]
        if seg.size:
            out[i] = np.median(seg)
    return out


def detrend_and_scale(I, window, mad_min):
    """Removes the smoothed median of each height and divides by the spread.

    Returns the image and False if the spread is below mad_min (not scaled).
    """
    m = movmedian(np.nanmedian(I, axis=1), window)
    J = I - m[:, None]
    v = J[np.isfinite(J)]
    if v.size == 0:
        return np.full_like(I, np.nan), False
    med = np.median(v)
    mad = np.median(np.abs(v - med))
    if mad < mad_min:
        return np.full_like(I, np.nan), False
    return (J - med) / mad, True
