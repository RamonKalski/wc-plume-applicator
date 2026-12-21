"""
kmwcd2mat.py

Converts every Kongsberg .kmwcd (water column) file in a folder into a
compact .mat file, with position and attitude added from a Sentry
nav_injector .csv file. Python version of convert_kmwcd_folder.m: the
files are the same, so load_wc.m can open them, and no MATLAB or Octave
is needed. Files already in the output folder are skipped, so a stopped
run can be started again.

Usage:
    python kmwcd2mat.py RAW_FOLDER NAV.csv OUT_FOLDER
    python kmwcd2mat.py RAW_FOLDER NAV.csv OUT_FOLDER --nav-max-gap 2

Variables in each .mat file (units in brackets):
    amp            [sample, beam, ping]  raw echo strength, int8 in 0.5 dB
                   steps; samples past numSamples are padding (-128)
    theta          [ping, beam]  beam angle from vertical [rad]
    startSample    [ping, beam]  sample number of the first recorded sample
    numSamples     [ping, beam]  recorded samples in each beam
    DR             [ping, beam]  row of the seafloor pixel (0 = no detection)
    time           [ping]  ping time [MATLAB datenum, UTC]
    pingNumber     [ping]  sonar ping counter
    sampleInterval [ping]  meters per sample [m]
    Lat, Lon       [ping]  Sentry position [decimal degrees], NaN if no nav
    heading        [ping]  Sentry heading [deg]
    roll, pitch    [ping]  Sentry roll and pitch [deg]
    heave          [ping]  heave from nav [m]
    altitude       [ping]  Sentry height above the seafloor [m]
    depth          [ping]  Sentry depth [m]
    sourceFile     name of the .kmwcd file

Pings more than nav-max-gap seconds from any nav fix get NaN position and
attitude.

Ramon Kalski, 2026. MIT License (see LICENSE).
"""

import argparse
import os
import struct
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy.io

DATENUM_1970 = 719529  # MATLAB datenum of 1970-01-01


# ---------------------------------------------------------------------------
# Reading the .kmwcd file
# ---------------------------------------------------------------------------

def read_bytes(file_name):
    """Reads a whole file as bytes."""
    with open(file_name, "rb") as f:
        return f.read()


def list_datagrams(b):
    """Finds where each datagram starts and its type (like '#MWC')."""
    pos, typ = [], []
    p, n = 0, len(b)
    while p + 20 <= n:
        size = struct.unpack_from("<I", b, p)[0]
        if size < 20 or p + size > n:
            break  # end of file or damaged datagram
        pos.append(p)
        typ.append(b[p + 4:p + 8].decode("latin-1"))
        p += size
    return pos, typ


def read_mwc(b, p):
    """Reads one #MWC water column datagram starting at byte p."""
    s = {}
    s["timeSec"], s["timeNanosec"] = struct.unpack_from("<II", b, p + 12)

    q = p + 24  # common part
    s["pingCnt"] = struct.unpack_from("<H", b, q + 2)[0]

    t = q + struct.unpack_from("<H", b, q)[0]  # tx info, then skip the tx sectors
    bytes_tx, num_sectors, bytes_sector = struct.unpack_from("<HHH", b, t)
    r = t + bytes_tx + num_sectors * bytes_sector

    bytes_rx, n_beam = struct.unpack_from("<HH", b, r)  # rx info
    bytes_beam, phase_flag = b[r + 4], b[r + 5]
    s["fs"], s["c"] = struct.unpack_from("<ff", b, r + 8)
    phase_bytes = (0, 1, 2)[phase_flag]

    s["angle"] = np.zeros(n_beam)
    s["startSamp"] = np.zeros(n_beam, np.int64)
    s["detSamp"] = np.zeros(n_beam, np.int64)
    s["numSamp"] = np.zeros(n_beam, np.int64)
    amp_start = np.zeros(n_beam, np.int64)
    k = r + bytes_rx
    for j in range(n_beam):
        a, st, dt, _, ns = struct.unpack_from("<fHHHH", b, k)
        s["angle"][j], s["startSamp"][j], s["detSamp"][j], s["numSamp"][j] = a, st, dt, ns
        amp_start[j] = k + bytes_beam
        k = amp_start[j] + ns * (1 + phase_bytes)

    s["amp"] = np.full((int(s["numSamp"].max(initial=0)), n_beam), -128, np.int8)
    for j in range(n_beam):
        nj = s["numSamp"][j]
        s["amp"][:nj, j] = np.frombuffer(b, np.int8, count=nj, offset=amp_start[j])
    return s


# ---------------------------------------------------------------------------
# Nav file
# ---------------------------------------------------------------------------

def read_sentry_nav(file_name):
    """Reads a Sentry nav_injector .csv file. Each line is:
    date, time, lat, lon, heading, roll, pitch, heave, altitude, depth
    """
    rows = []
    with open(file_name, "r") as f:
        for line in f:
            c = line.strip().split(",")
            if len(c) < 10:
                continue
            try:
                t = datetime.strptime(c[0] + " " + c[1], "%m/%d/%Y %H:%M:%S.%f")
            except ValueError:
                try:
                    t = datetime.strptime(c[0] + " " + c[1], "%m/%d/%Y %H:%M:%S")
                except ValueError:
                    continue
            secs = t.replace(tzinfo=timezone.utc).timestamp()
            rows.append([DATENUM_1970 + secs / 86400] + [float(v) for v in c[2:10]])
    a = np.array(rows)
    t, k = np.unique(a[:, 0], return_index=True)  # sorted, no repeated times
    names = ["lat", "lon", "heading", "roll", "pitch", "heave", "altitude", "depth"]
    nav = {"time": t}
    for i, n in enumerate(names):
        nav[n] = a[k, i + 1]
    return nav


def interp(t_nav, v_nav, t):
    """Linear interpolation, NaN outside the nav times (as MATLAB interp1)."""
    return np.interp(t, t_nav, v_nav, left=np.nan, right=np.nan)


# ---------------------------------------------------------------------------
# One file
# ---------------------------------------------------------------------------

def convert_one_file(in_path, nav, nav_max_gap):
    """Reads one .kmwcd file and returns the variables to save."""
    b = read_bytes(in_path)
    pos, typ = list_datagrams(b)
    pos = [p for p, ty in zip(pos, typ) if ty == "#MWC"]
    if not pos:
        raise ValueError("no water column pings in file")
    P = [read_mwc(b, p) for p in pos]
    del b

    n_ping = len(P)
    n_beam = max(s["angle"].size for s in P)
    n_samp = max(s["amp"].shape[0] for s in P)

    S = {}
    S["amp"] = np.full((n_samp, n_beam, n_ping), -128, np.int8)  # -128 is only padding here
    S["theta"] = np.full((n_ping, n_beam), np.nan, np.float32)
    S["startSample"] = np.zeros((n_ping, n_beam), np.uint16)
    S["numSamples"] = np.zeros((n_ping, n_beam), np.uint16)
    S["DR"] = np.zeros((n_ping, n_beam), np.uint16)
    t = np.full(n_ping, np.nan)
    ping_number = np.full(n_ping, np.nan)
    sample_interval = np.full(n_ping, np.nan)

    for i, s in enumerate(P):
        nb, ns = s["angle"].size, s["amp"].shape[0]
        S["amp"][:ns, :nb, i] = s["amp"]
        S["theta"][i, :nb] = s["angle"] * np.pi / 180
        S["startSample"][i, :nb] = s["startSamp"]
        S["numSamples"][i, :nb] = s["numSamp"]
        d = s["detSamp"] - s["startSamp"]
        ok = (s["detSamp"] > 0) & (d >= 1) & (d <= n_samp)
        S["DR"][i, :nb][ok] = d[ok]
        t[i] = DATENUM_1970 + (s["timeSec"] + s["timeNanosec"] * 1e-9) / 86400
        ping_number[i] = s["pingCnt"]
        sample_interval[i] = float(s["c"]) / (2 * float(s["fs"]))

    # position and attitude from the nav file, at each ping time
    out = {n: interp(nav["time"], nav[n], t) for n in ("lat", "lon", "roll", "pitch", "heave", "altitude", "depth")}
    hs = interp(nav["time"], np.sin(np.radians(nav["heading"])), t)  # heading goes from 359 to 0,
    hc = interp(nav["time"], np.cos(np.radians(nav["heading"])), t)  # so interpolate it as a direction
    out["heading"] = np.mod(np.degrees(np.arctan2(hs, hc)), 360)

    # no nav for pings far from any fix
    j = np.clip(np.searchsorted(nav["time"], t), 1, nav["time"].size - 1)
    gap = np.minimum(np.abs(t - nav["time"][j - 1]), np.abs(nav["time"][j] - t)) * 86400
    outside = (t < nav["time"][0]) | (t > nav["time"][-1])
    no_nav = outside | (gap > nav_max_gap)
    for n in out:
        out[n][no_nav] = np.nan

    col = lambda v: np.asarray(v, float).reshape(-1, 1)
    S.update(time=col(t), pingNumber=col(ping_number), sampleInterval=col(sample_interval),
             Lat=col(out["lat"]), Lon=col(out["lon"]), heading=col(out["heading"]), roll=col(out["roll"]),
             pitch=col(out["pitch"]), heave=col(out["heave"]), altitude=col(out["altitude"]),
             depth=col(out["depth"]))
    return S


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def convert_folder(raw_folder, nav_file, out_folder, nav_max_gap=1.0):
    """Converts every .kmwcd file in raw_folder; files already done are skipped."""
    print("reading nav ... ", end="", flush=True)
    nav = read_sentry_nav(nav_file)
    fmt = lambda d: datetime.fromtimestamp((d - DATENUM_1970) * 86400, timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    print(f"{nav['time'].size} fixes, {fmt(nav['time'][0])} to {fmt(nav['time'][-1])} UTC")

    out_folder = Path(out_folder)
    out_folder.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(raw_folder).glob("*.kmwcd"))
    print(f"{len(files)} .kmwcd files found")

    failed = []
    t0 = time.time()
    for f, path in enumerate(files, 1):
        out_path = out_folder / (path.stem + ".mat")
        tmp_path = out_folder / (path.stem + "_partial.mat")
        if out_path.exists():
            continue  # already done
        print(f"{f}/{len(files)} {path.name} ... ", end="", flush=True)
        try:
            S = convert_one_file(path, nav, nav_max_gap)
            S["sourceFile"] = path.name
            if S["amp"].nbytes >= 2 ** 31:
                raise ValueError("amp is larger than 2 GB, too large for this .mat format")
            # save under a temporary name first, so a stopped run never
            # leaves a half written file that looks finished
            scipy.io.savemat(tmp_path, S, do_compression=True)
            os.replace(tmp_path, out_path)
            print(f"{S['time'].size} pings, {int(np.isnan(S['Lat']).sum())} without nav")
        except Exception as e:
            print(f"failed: {e}")
            failed.append(path.name)
            if tmp_path.exists():
                tmp_path.unlink()

    print(f"done in {(time.time() - t0) / 3600:.1f} hours")
    if failed:
        print("these files failed:")
        for n in failed:
            print(f"  {n}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Convert Sentry .kmwcd files to compact .mat files.")
    ap.add_argument("raw_folder", help="folder with the .kmwcd files")
    ap.add_argument("nav_file", help="Sentry nav_injector .csv file for this dive")
    ap.add_argument("out_folder", help="folder for the .mat files")
    ap.add_argument("--nav-max-gap", type=float, default=1.0, help="largest gap in nav allowed around a ping [s]")
    a = ap.parse_args()
    convert_folder(a.raw_folder, a.nav_file, a.out_folder, a.nav_max_gap)
