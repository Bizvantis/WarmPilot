"""Convert the Azure Functions 2019 trace into compact per-application event lists.

The application is the unit of warm-up decisions (as in the trace documentation).
An "event" is a minute in which an application received at least one invocation.

Usage: python -I preprocess.py <raw_csv_dir> <out.npz>
"""
import csv
import glob
import os
import sys

import numpy as np
import pandas as pd

raw, out = sys.argv[1], sys.argv[2]
TRIG = ["http", "timer", "event", "queue", "storage", "orchestration", "others"]
MIN_COLS = [str(i) for i in range(1, 1441)]

app_id = {}
ev_app, ev_min, ev_cnt = [], [], []
trig_rows = []
fn_seen = set()

for day in range(1, 15):
    f = os.path.join(raw, f"invocations_per_function_md.anon.d{day:02d}.csv")
    dtypes = {c: np.int32 for c in MIN_COLS}
    for chunk in pd.read_csv(f, dtype=dtypes, chunksize=8000):
        key = (chunk["HashOwner"] + "|" + chunk["HashApp"]).to_numpy()
        ids = np.array([app_id.setdefault(k, len(app_id)) for k in key], dtype=np.int32)
        fn_seen.update(chunk["HashFunction"])
        m = chunk[MIN_COLS].to_numpy()
        r, c = np.nonzero(m)
        ev_app.append(ids[r])
        ev_min.append((c + (day - 1) * 1440).astype(np.int32))
        ev_cnt.append(m[r, c].astype(np.int64))
        t = chunk["Trigger"].map({k: i for i, k in enumerate(TRIG)}).fillna(6).to_numpy(int)
        trig_rows.append(np.column_stack([ids, t, m.sum(1)]))
    print("day", day, "apps so far", len(app_id), flush=True)

n = len(app_id)
a = np.concatenate(ev_app); mi = np.concatenate(ev_min); ct = np.concatenate(ev_cnt)
code = a.astype(np.int64) * 20160 + mi
order = np.argsort(code, kind="stable")
code, ct = code[order], ct[order]
u, start = np.unique(code, return_index=True)
cnt = np.add.reduceat(ct, start)
app = (u // 20160).astype(np.int32); minute = (u % 20160).astype(np.int32)
ptr = np.searchsorted(app, np.arange(n + 1))

# trigger mix per application (number of functions x days with that trigger)
tr = np.concatenate(trig_rows)
trig = np.zeros((n, 7), np.int32)
np.add.at(trig, (tr[:, 0], tr[:, 1]), 1)

# application memory (MB): sample-weighted mean over the days available
num = np.zeros(n); den = np.zeros(n)
for f in sorted(glob.glob(os.path.join(raw, "app_memory_percentiles*.csv"))):
    d = pd.read_csv(f)
    k = (d["HashOwner"] + "|" + d["HashApp"]).map(app_id)
    ok = k.notna()
    k = k[ok].astype(int).to_numpy()
    np.add.at(num, k, (d["AverageAllocatedMb"] * d["SampleCount"])[ok].to_numpy())
    np.add.at(den, k, d["SampleCount"][ok].to_numpy())
mem = np.where(den > 0, num / np.maximum(den, 1), np.nan)

np.savez_compressed(out, ptr=ptr, minute=minute, count=cnt, trig=trig, mem=mem,
                    n_functions=len(fn_seen))
print("apps", n, "functions", len(fn_seen), "events", len(minute), "invocations", cnt.sum(),
      "apps with memory", np.isfinite(mem).sum())
