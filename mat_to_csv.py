"""Convert the battery batch .mat files (MATLAB v7.3 / HDF5) to CSV.

Output per batch (in csv/<batch name>/):
  cells.csv            one row per cell: cell, policy, cycle_life, barcode, channel_id
  summary.csv          one row per cell per cycle: IR, QCharge, QDischarge, Tavg, Tmin, Tmax, chargetime
  cycles/cellNNN.csv.gz  raw time series: cycle, t, V, I, Qc, Qd, T
  interp/cellNNN.csv.gz  1000-point interpolated discharge curves: cycle, Vdlin, Qdlin, Tdlin, discharge_dQdV

Usage: py -3.11 mat_to_csv.py <file.mat> <out_dir>
"""
import gzip
import os
import sys

import h5py
import numpy as np

RAW = ["t", "V", "I", "Qc", "Qd", "T"]
INTERP = ["Qdlin", "Tdlin", "discharge_dQdV"]


def is_empty(ds):
    return ds.attrs.get("MATLAB_empty", 0) or ds.size == 0


def arr(f, ref):
    ds = f[ref]
    if is_empty(ds):
        return np.empty(0)
    return np.asarray(ds[()], dtype=float).ravel()


def text(f, ref):
    ds = f[ref]
    if is_empty(ds):
        return ""
    if ds.attrs.get("MATLAB_class", b"") == b"char":
        return "".join(chr(c) for c in ds[()].ravel(order="F"))
    return ""  # MATLAB string objects are opaque in HDF5; not decodable


def scalar(f, ref):
    a = arr(f, ref)
    return a[0] if a.size else np.nan


def fmt(x):
    return "" if np.isnan(x) else f"{x:.10g}"


def main(mat_path, out_dir):
    os.makedirs(os.path.join(out_dir, "cycles"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "interp"), exist_ok=True)
    f = h5py.File(mat_path, "r")
    b = f["batch"]
    n = b["cycles"].shape[0]
    print(f"{mat_path}: {n} cells", flush=True)

    with open(os.path.join(out_dir, "cells.csv"), "w", newline="") as fc, \
         open(os.path.join(out_dir, "summary.csv"), "w", newline="") as fs:
        fc.write("cell,policy,cycle_life,barcode,channel_id\n")
        sum_fields = None
        for i in range(n):
            policy = text(f, b["policy_readable"][i, 0]).replace('"', "'")
            barcode = text(f, b["barcode"][i, 0]) if "barcode" in b else ""
            chan = text(f, b["channel_id"][i, 0]) if "channel_id" in b else ""
            fc.write(f'{i},"{policy}",{fmt(scalar(f, b["cycle_life"][i, 0]))},{barcode},{chan}\n')

            # per-cycle summary
            s = f[b["summary"][i, 0]]
            if sum_fields is None:
                sum_fields = ["cycle"] + sorted(k for k in s if k != "cycle")
                fs.write("cell," + ",".join(sum_fields) + "\n")
            cols = [np.asarray(s[k][()], dtype=float).ravel() if k in s else None for k in sum_fields]
            m = max(c.size for c in cols if c is not None)
            for r in range(m):
                fs.write(f"{i}," + ",".join(
                    fmt(c[r]) if c is not None and r < c.size else "" for c in cols) + "\n")

            # per-cycle time series
            c = f[b["cycles"][i, 0]]
            ncyc = c["V"].shape[0]
            # label rows with the summary's cycle number so files join on (cell, cycle)
            cyc_no = np.asarray(s["cycle"][()], dtype=float).ravel() if "cycle" in s else np.arange(ncyc)
            cyc_label = lambda j: int(cyc_no[j]) if j < cyc_no.size else j
            vdlin = arr(f, b["Vdlin"][i, 0]) if "Vdlin" in b else np.empty(0)
            with gzip.open(os.path.join(out_dir, "cycles", f"cell{i:03d}.csv.gz"), "wt", compresslevel=4, newline="") as fr, \
                 gzip.open(os.path.join(out_dir, "interp", f"cell{i:03d}.csv.gz"), "wt", compresslevel=4, newline="") as fi:
                fr.write("cycle," + ",".join(RAW) + "\n")
                fi.write("cycle,Vdlin," + ",".join(INTERP) + "\n")
                for j in range(ncyc):
                    raw = [arr(f, c[k][j, 0]) for k in RAW]
                    L = min(a.size for a in raw)
                    if L:
                        block = np.column_stack([np.full(L, cyc_label(j))] + [a[:L] for a in raw])
                        np.savetxt(fr, block, delimiter=",", fmt=["%d"] + ["%.7g"] * len(RAW))
                    itp = [arr(f, c[k][j, 0]) for k in INTERP]
                    L = min(a.size for a in itp)
                    if L:
                        v = vdlin[:L] if vdlin.size >= L else np.full(L, np.nan)
                        block = np.column_stack([np.full(L, cyc_label(j)), v] + [a[:L] for a in itp])
                        np.savetxt(fi, block, delimiter=",", fmt=["%d"] + ["%.7g"] * (1 + len(INTERP)))
            print(f"  cell {i + 1}/{n}: {ncyc} cycles", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
