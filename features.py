"""
features.py

Computes the 108 statistics of one ping image, or only the ones a model
needs. Used by apply_model.py. The values are the same as in
wc-plumestats-detect.

Feature families (name prefix, positions in the list of 108):
    gl_   0-29    global: the spread of all values
    rng_  30-64   range or height profiles: statistics of each row, then
                  their mean, spread, trend and correlation down the rows
    bm_   65-99   cross-swath profiles: the same across the beams
    sp_   100-107 spatial: where the strongest returns sit

Each profile family uses 8 row or column statistics (Mean, Median, Std,
MAD, Max, Range, Skew, Energy), each summarized 4 ways (meanOf, stdOf,
slopeOf, corrOf), plus 3 spread ratios (devMean, devMedian, devStd).

Ramon Kalski, 2026. MIT License (see LICENSE).
"""

import numpy as np

STATS = ["Mean", "Median", "Std", "MAD", "Max", "Range", "Skew", "Energy"]
PARTS = ["meanOf{}", "stdOf{}", "slopeOf{}_vs_{}", "corrOf{}_vs_{}"]


def profile_names(prefix, kind, axis):
    names = [prefix + p.format(kind + s, axis) for s in STATS for p in PARTS]
    return names + [f"{prefix}devMean_vs_{axis}", f"{prefix}devMedian_vs_{axis}", f"{prefix}devStd_vs_{axis}"]


FEATURE_NAMES = (
    ["gl_mean", "gl_median", "gl_mode", "gl_std", "gl_var", "gl_min", "gl_max", "gl_range",
     "gl_MAD_from_mean", "gl_MAD_from_median", "gl_skewness", "gl_excess_kurtosis",
     "gl_p05", "gl_p10", "gl_p25", "gl_p75", "gl_p90", "gl_p95", "gl_p99", "gl_IQR",
     "gl_energy", "gl_RMS", "gl_fracAbsGT1", "gl_fracAbsGT2", "gl_fracAbsGT3", "gl_fracAbsGT5",
     "gl_fracAbsGT7", "gl_fracAbsGT10", "gl_coverage", "gl_entropy"]
    + profile_names("rng_", "Row", "range")
    + profile_names("bm_", "Col", "beam")
    + ["sp_heightOfMax", "sp_vertCentroid", "sp_top10mean", "sp_top10ratio", "sp_vertIQR",
       "sp_fracBeamsAboveGlobal", "sp_energySlopeVsHeight", "sp_energyCorrVsHeight"]
)
N_FEATURES = 108
assert len(FEATURE_NAMES) == N_FEATURES


# ---------------------------------------------------------------------------
# All features, or only some
# ---------------------------------------------------------------------------

def compute_features(M, want=None):
    """Computes the features of one image [rows, beams]; empty cells are NaN.

    want is a True/False list of the 108 features to compute (None = all).
    Features not wanted are 0, and non-finite results become 0.
    """
    want = np.ones(N_FEATURES, bool) if want is None else np.asarray(want, bool)
    f = np.zeros(N_FEATURES)
    if not want.any():
        return f
    M = np.asarray(M, float)
    v = M[np.isfinite(M)]
    if v.size == 0:
        return f

    mean, median = v.mean(), np.median(v)
    std = v.std(ddof=1) if v.size > 1 else 0.0
    if want[0:30].any():
        f[0:30] = global_features(M, v, mean, median, std, want[0:30])
    if want[30:65].any():
        f[30:65] = profiles(M, 1, mean, median, std, want[30:65])
    if want[65:100].any():
        f[65:100] = profiles(M, 0, mean, median, std, want[65:100])
    if want[100:108].any():
        f[100:108] = spatial(M, v, mean, want[100:108])

    f[~np.isfinite(f)] = 0.0
    f[~want] = 0.0
    return f


def global_features(M, v, mean, median, std, want):
    """Computes the 30 global features (the histogram and percentiles only
    when needed)."""
    g = np.zeros(30)
    vmin, vmax = v.min(), v.max()
    g[[0, 1, 3, 4, 5, 6, 7]] = [mean, median, std, std ** 2, vmin, vmax, vmax - vmin]
    g[8] = np.mean(np.abs(v - mean))
    g[9] = np.median(np.abs(v - median))
    if want[10]:
        g[10] = skewness(v)
    if want[11]:
        g[11] = kurtosis(v) - 3
    if want[12:20].any():
        p05, p10, p25, p75, p90, p95, p99 = prctile(v, [5, 10, 25, 75, 90, 95, 99])
        g[12:20] = [p05, p10, p25, p75, p90, p95, p99, p75 - p25]
    energy = np.mean(v ** 2)
    g[20:22] = [energy, np.sqrt(energy)]
    g[22:28] = [np.mean(np.abs(v) > t) for t in (1, 2, 3, 5, 7, 10)]
    g[28] = v.size / M.size
    if want[2] or want[29]:
        counts, edges = np.histogram(v, bins=bin_edges(v, n_bins(v)))
        k = int(np.argmax(counts))
        g[2] = (edges[k] + edges[k + 1]) / 2
        ph = counts[counts > 0] / counts.sum()
        g[29] = -np.sum(ph * np.log2(ph))
    return g


def profiles(M, axis, mean, median, std, want):
    """Computes the 35 profile features down the rows (axis=1) or across
    the beams (axis=0), each row or column statistic only when needed."""
    out = np.zeros(35)
    need = [want[4 * s:4 * s + 4].any() for s in range(8)]
    need[0] |= want[32]  # devMean uses the spread of the mean profile
    need[1] |= want[33]  # devMedian, the median profile
    need[2] |= want[34]  # devStd, the std profile
    n = np.sum(np.isfinite(M), axis=axis)

    p = {}
    if need[0]:
        p[0] = np.nanmean(M, axis=axis)
    if need[1] or need[3]:
        p[1] = np.nanmedian(M, axis=axis)
    if need[2]:
        p[2] = np.where(n > 1, np.nanstd(M, axis=axis, ddof=1), np.where(n == 1, 0.0, np.nan))
    if need[3]:
        dev = np.abs(M - np.expand_dims(p[1], axis))
        p[3] = np.where(n > 0, np.nanmedian(dev, axis=axis), 0.0)
    if need[4] or need[5]:
        p[4] = np.nanmax(M, axis=axis)
    if need[5]:
        p[5] = p[4] - np.nanmin(M, axis=axis)
    if need[6]:
        p[6] = skew_along(M, axis, n)
    if need[7]:
        p[7] = np.nanmean(M ** 2, axis=axis)

    parts = {}
    for s in range(8):
        if need[s]:
            parts[s] = summary(p[s])
            out[4 * s:4 * s + 4] = parts[s]
    if want[32]:
        out[32] = safe_div(parts[0][1], abs(mean))
    if want[33]:
        out[33] = safe_div(parts[1][1], abs(median))
    if want[34]:
        out[34] = safe_div(parts[2][1], std)
    return out


def spatial(M, v, mean, want):
    """Computes the 8 spatial features."""
    s = np.zeros(8)
    n_r = M.shape[0]
    if want[0]:
        flat = np.where(np.isfinite(M), M, -np.inf).T.ravel()  # column by column, as MATLAB
        s[0] = (int(np.argmax(flat)) % n_r + 1) / n_r
    if want[1]:
        pos = np.where(np.isfinite(M), np.maximum(M, 0), 0)
        total = pos.sum()
        rr = np.arange(1, n_r + 1)[:, None]
        s[1] = 0.5 if total < 1e-12 else np.sum(rr * pos) / (n_r * total)
    if want[2] or want[3]:
        n_top = max(1, int(round(0.10 * v.size)))
        top10 = np.mean(np.sort(v)[::-1][:n_top])
        s[2:4] = [top10, top10 / (abs(mean) + 1e-6)]
    if want[4]:
        row_mean = np.nanmean(M, axis=1)
        hi_rows = np.flatnonzero(row_mean > prctile(row_mean, 75)) + 1
        s[4] = 0.0 if hi_rows.size < 2 else (prctile(hi_rows, 75) - prctile(hi_rows, 25)) / n_r
    if want[5]:
        col_mean = np.nanmean(M, axis=0)
        s[5] = np.mean(col_mean > np.mean(col_mean[np.isfinite(col_mean)]))
    if want[6] or want[7]:
        _, _, s[6], s[7] = summary(np.nanmean(M ** 2, axis=1))
    return s


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def prctile(v, q, axis=None):
    """Returns percentiles with MATLAB's prctile rule, NaN ignored."""
    return np.nanpercentile(v, q, axis=axis, method="hazen")


def summary(profile):
    """Returns the mean, standard deviation, slope and correlation of a
    profile against its position (1, 2, ...)."""
    idx = np.arange(1, profile.size + 1, dtype=float)
    ok = np.isfinite(profile)
    p, idx = profile[ok], idx[ok]
    if p.size < 3:
        return 0.0, 0.0, 0.0, 0.0
    m, s = p.mean(), p.std(ddof=1)
    n = p.size
    denom = n * np.sum(idx ** 2) - np.sum(idx) ** 2
    slope = 0.0 if abs(denom) < np.finfo(float).eps else (n * np.sum(idx * p) - np.sum(idx) * np.sum(p)) / denom
    r = 0.0
    if s >= np.finfo(float).eps:
        r = np.corrcoef(idx, p)[0, 1]
        r = r if np.isfinite(r) else 0.0
    return m, s, slope, r


def skew_along(M, axis, n):
    """Returns the bias-corrected skewness of every row or column (0 with
    fewer than 3 values)."""
    mu = np.nanmean(M, axis=axis, keepdims=True)
    d = M - mu
    m2 = np.nanmean(d ** 2, axis=axis)
    m3 = np.nanmean(d ** 3, axis=axis)
    nn = n.astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        g = m3 / m2 ** 1.5 * np.sqrt(nn * (nn - 1)) / (nn - 2)
    return np.where(n < 3, 0.0, g)


def skewness(v):
    """Returns the bias-corrected skewness."""
    if v.size < 3:
        return np.nan
    d = v - v.mean()
    m2, m3 = np.mean(d ** 2), np.mean(d ** 3)
    n = v.size
    return m3 / m2 ** 1.5 * np.sqrt(n * (n - 1)) / (n - 2)


def kurtosis(v):
    """Returns the bias-corrected kurtosis (3 for a normal distribution)."""
    n = v.size
    if n < 4:
        return np.nan
    d = v - v.mean()
    m2, m4 = np.mean(d ** 2), np.mean(d ** 4)
    k = m4 / m2 ** 2
    return 3 + (n - 1) / ((n - 2) * (n - 3)) * ((n + 1) * k - 3 * (n - 1))


def safe_div(a, b):
    return 0.0 if abs(b) < 1e-10 else a / b


def n_bins(v):
    """Returns the histogram bin count by the Freedman-Diaconis rule, 5 to 200."""
    n = v.size
    if n < 4:
        return max(5, n)
    iqr = prctile(v, 75) - prctile(v, 25)
    if iqr < np.finfo(float).eps:
        return 50
    width = 2 * iqr / n ** (1 / 3)
    return int(max(5, min(200, np.ceil((v.max() - v.min()) / width))))


def bin_edges(v, nb):
    """Returns histogram edges as MATLAB's histcounts(v, nb) places them."""
    xmin, xmax = float(v.min()), float(v.max())
    scale, span = max(abs(xmin), abs(xmax)), xmax - xmin
    if span <= max(np.sqrt(np.spacing(scale)), np.finfo(float).tiny):  # nearly constant values
        r = max(1, np.ceil(nb * np.spacing(scale)))
        return np.linspace(np.floor(2 * (xmin - r / 4)) / 2, np.ceil(2 * (xmax + r / 4)) / 2, nb + 1)
    raw = max(span / nb, np.spacing(scale))
    p = 10.0 ** np.floor(np.log10(raw))
    width = p * np.floor(raw / p)
    left = min(width * np.floor(xmin / width), xmin)
    if nb > 1:
        lo, hi = (xmax - left) / nb, (xmax - left) / (nb - 1)
        p = 10.0 ** np.floor(np.log10(hi - lo))
        width = p * np.ceil(lo / p)
    right = max(left + nb * width, xmax)
    return np.r_[left, left + np.arange(1, nb) * width, right]
