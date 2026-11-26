"""Extract per-batch and per-cell metadata from the .mat files into csv/metadata.json.

Also fills the barcode / channel_id columns of each batch's cells.csv
(they were blank because MATLAB stores them as opaque "string" objects).

Usage: py -3.11 metadata_to_json.py
"""
import csv
import json
import os

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "csv")
BATCHES = [
    ("batch1_2017-05-12", "2017-05-12_batchdata_updated_struct_errorcorrect.mat"),
    ("batch2_2017-06-30", "2017-06-30_batchdata_updated_struct_errorcorrect.mat"),
    ("batch3_2018-04-12", "2018-04-12_batchdata_updated_struct_errorcorrect (1).mat"),
]

# Known data issues for this dataset (Severson et al., Nature Energy 2019).
# Verified from the data itself (same barcode in two batches; smoothed capacity never <= 0.885 Ah).
NOTES = {
    "batch1_2017-05-12": {
        "continues_in_batch2": {"0": 7, "1": 8, "2": 9, "3": 15, "4": 16},
        "never_reached_end_of_life": [0, 1, 2, 3, 4, 8, 10, 12, 13, 22],
        "note": "Cells 0-4 have the same barcodes as batch2 cells 7,8,9,15,16 (the test was paused and "
                "continued), so their batch1 cycle_life is only where the batch1 record stops. "
                "Cells 8,10,12,13,22 never reached 0.88 Ah either; their cycle_life is also just the last cycle.",
    },
    "batch2_2017-06-30": {
        "continuation_of_batch1": {"7": 0, "8": 1, "9": 2, "15": 3, "16": 4},
        "note": "Cells 7,8,9,15,16 continue batch1 cells 0-4 (same barcodes); their policy text is truncated "
                "(e.g. '80%)-3.6C') and their cycle numbers restart at 1. Many cells were cycled past 0.88 Ah.",
    },
    "batch3_2018-04-12": {
        "missing_cycle_life": [23, 32],
        "note": "Cells 23 and 32 have no cycle_life and never reached 0.88 Ah.",
    },
}

COLUMNS = {
    "cells.csv": "one row per cell: cell, policy, cycle_life, barcode, channel_id",
    "summary.csv": "one row per cell per cycle: cell, cycle, IR (ohm), QCharge/QDischarge (Ah), "
                   "Tavg/Tmax/Tmin (degC), chargetime (min)",
    "cycles/cellNNN.csv": "raw time series: cycle, t (min), V (V), I (C-rate, + charge), Qc/Qd (Ah), T (degC)",
    "interp/cellNNN.csv": "1000-point discharge curves on a fixed voltage grid: cycle, Vdlin (V), "
                          "Qdlin (Ah), Tdlin (degC), discharge_dQdV",
}


def is_empty(ds):
    return bool(ds.attrs.get("MATLAB_empty", 0)) or ds.size == 0


def char(ds):
    if is_empty(ds):
        return None
    return "".join(chr(c) for c in ds[()].ravel(order="F"))


def mstring(f, ds):
    """Decode a MATLAB `string` object stored via #subsystem#/MCOS."""
    if is_empty(ds):
        return None
    if ds.attrs.get("MATLAB_class", b"") == b"char":
        return char(ds)
    obj_id = int(ds[()].ravel()[4])
    v = np.asarray(f[f["#subsystem#"]["MCOS"][0, obj_id + 1]][()]).ravel().astype(np.uint64)
    nd = int(v[1])
    n = int(v[2 + nd])
    return v[3 + nd:].tobytes().decode("utf-16-le")[:n]


def num(ds):
    if is_empty(ds):
        return None
    x = float(np.asarray(ds[()]).ravel()[0])
    return None if np.isnan(x) else (int(x) if x.is_integer() else x)


def main():
    meta = {
        "dataset": "Data-driven prediction of battery cycle life before capacity degradation "
                   "(Severson et al., Nature Energy 2019)",
        "cell_chemistry": "A123 APR18650M1A, LFP/graphite, 1.1 Ah nominal, 3.3 V",
        "end_of_life": "cycle_life = cycles until discharge capacity falls to 80% of nominal (0.88 Ah)",
        "discharge_condition": "4C constant current to 2.0 V, 30 degC chamber",
        "files": COLUMNS,
        "batches": [],
    }
    for name, mat in BATCHES:
        f = h5py.File(os.path.join(HERE, mat), "r")
        b = f["batch"]
        n = b["cycles"].shape[0]
        summary = {}
        with open(os.path.join(OUT, name, "summary.csv")) as fh:
            for r in csv.DictReader(fh):
                summary.setdefault(int(r["cell"]), []).append(r)
        cells = []
        for i in range(n):
            rows = summary.get(i, [])
            qd = [float(r["QDischarge"]) for r in rows if r["QDischarge"] and float(r["QDischarge"]) > 0]
            cells.append({
                "cell": i,
                "cell_id": f"{name.split('_')[0]}_c{i:02d}",
                "barcode": mstring(f, f[b["barcode"][i, 0]]),
                "channel_id": mstring(f, f[b["channel_id"][i, 0]]),
                "policy": char(f[b["policy"][i, 0]]),
                "policy_readable": char(f[b["policy_readable"][i, 0]]),
                "cycle_life": num(f[b["cycle_life"][i, 0]]),
                "n_cycles_recorded": len(rows),
                "last_cycle": int(float(rows[-1]["cycle"])) if rows else None,
                "initial_capacity_Ah": round(max(qd[:10]), 4) if qd else None,
                "final_capacity_Ah": round(qd[-1], 4) if qd else None,
            })
        meta["batches"].append({
            "batch": name,
            "batch_date": char(f["batch_date"]),
            "source_file": mat,
            "n_cells": n,
            "n_policies": len({c["policy_readable"] for c in cells}),
            "known_issues": NOTES[name],
            "cells": cells,
        })

        # fill barcode / channel_id in cells.csv
        path = os.path.join(OUT, name, "cells.csv")
        with open(path) as fh:
            rows = list(csv.DictReader(fh))
        for r, c in zip(rows, cells):
            r["barcode"], r["channel_id"] = c["barcode"] or "", c["channel_id"] or ""
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]), quoting=csv.QUOTE_MINIMAL)
            w.writeheader()
            w.writerows(rows)
        print(f"{name}: {n} cells")

    with open(os.path.join(OUT, "metadata.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    print("wrote", os.path.join(OUT, "metadata.json"))


if __name__ == "__main__":
    main()
