"""LSTM baseline: predict low/high quantiles of the next inter-arrival gap and keep
the application resident inside that window (pre-warm at the low quantile, evict
after the high quantile). Trained on gaps ending in days 4-7, tested on days 9-14.
"""
import os, sys, time, json
sys.path.insert(0, 'code')
from common import *
import torch
torch.manual_seed(0); torch.set_num_threads(8)
rng = np.random.default_rng(0)

L = 16
QS = torch.tensor([.005, .01, .025, .05, .10, .25, .50, .75, .90, .95, .975, .99, .995])
PAIRS = [(5, 7), (4, 8), (3, 9), (2, 10), (1, 11), (0, 12)]     # 25-75 ... 0.5-99.5
m = d['minute'].astype(np.int64)
app = np.repeat(np.arange(N), np.diff(ptr))
gap = np.zeros(len(m), np.int64); gap[1:] = m[1:] - m[:-1]
first = np.zeros(len(m), bool); first[ptr[:-1][np.diff(ptr) > 0]] = True
gap[first] = 0                                                  # 0 = padding / no previous gap
lg = np.log1p(gap).astype('f4')
pos = np.arange(len(m)) - ptr[app]


def batch(idx):
    """Inputs for predicting gap[idx]: the L gaps before it, plus time of day."""
    k = idx[:, None] - np.arange(L, 0, -1)[None]
    ok = k > ptr[app[idx]][:, None]                              # strictly after the first event
    x = np.where(ok, lg[np.maximum(k, 0)], 0)
    t = m[idx - 1]
    c = np.stack([np.sin(2*np.pi*(t % 1440)/1440), np.cos(2*np.pi*(t % 1440)/1440),
                  np.sin(2*np.pi*(t % 60)/60), np.cos(2*np.pi*(t % 60)/60)], 1).astype('f4')
    return torch.from_numpy(x[:, :, None].astype('f4')), torch.from_numpy(c)


class Net(torch.nn.Module):
    def __init__(s, h=48):
        super().__init__()
        s.r = torch.nn.LSTM(1, h, batch_first=True)
        s.o = torch.nn.Sequential(torch.nn.Linear(h + 4, 64), torch.nn.ReLU(), torch.nn.Linear(64, len(QS)))

    def forward(s, x, c):
        _, (h, _) = s.r(x)
        return s.o(torch.cat([h[0], c], 1))


def loss(p, y):
    e = y[:, None] - p
    return torch.maximum(QS * e, (QS - 1) * e).mean()


# Gaps of one minute dominate; sample so that long gaps are well represented, then reweight.
tr = np.flatnonzero((m >= 4320) & (m < 10080) & ~first)
w = np.where(gap[tr] > 1, 1.0, 0.1)
tr = tr[rng.random(len(tr)) < w * 0.35]
iw = np.where(gap[tr] > 1, 1.0, 10.0).astype('f4')
va = np.flatnonzero((m >= 10080) & (m < 11520) & ~first); va = rng.choice(va, 200_000, False)
print('train gaps', len(tr), flush=True)
net = Net(); opt = torch.optim.Adam(net.parameters(), 2e-3); t0 = time.time(); best = 9
EP = 3; B = 4096; steps = EP * (len(tr) // B)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=steps + 1)
for ep in range(EP):
    per = rng.permutation(len(tr))
    for i in range(0, len(tr) - B, B):
        j = per[i:i + B]; x, c = batch(tr[j]); y = torch.from_numpy(lg[tr[j]]); ww = torch.from_numpy(iw[j])
        e = y[:, None] - net(x, c)
        l = (torch.maximum(QS * e, (QS - 1) * e).mean(1) * ww).sum() / ww.sum()
        opt.zero_grad(); l.backward(); opt.step(); sch.step()
    with torch.no_grad():
        x, c = batch(va); print('epoch', ep, 'val pinball', float(loss(net(x, c), torch.from_numpy(lg[va]))), round(time.time() - t0), flush=True)
train_s = time.time() - t0
if os.environ.get('LSTM_SAVE'):                                 # weights only, for the 2021 trace
    torch.save(net.state_dict(), os.environ['LSTM_SAVE']); sys.exit()

# Every idle period that overlaps the test window, including the final open-ended one.
S0, S1 = 11520, 20160
nxt = np.full(len(m), S1 + 10**6, np.int64); same = app[1:] == app[:-1]; nxt[:-1][same] = m[1:][same]
src = np.flatnonzero((nxt > S0) & (np.diff(ptr)[app] > 0))
cold = np.zeros((N, len(PAIRS))); waste = np.zeros_like(cold); bg = np.zeros_like(cold)
t0 = time.time()
with torch.no_grad():
    for i in range(0, len(src), 400_000):
        s = src[i:i + 400_000]
        # history for the gap that follows event s = gaps up to and including gap[s]
        k = s[:, None] - np.arange(L - 1, -1, -1)[None]
        ok = k > ptr[app[s]][:, None]
        x = torch.from_numpy(np.where(ok, lg[np.maximum(k, 0)], 0).astype('f4')[:, :, None]); t = m[s]
        c = torch.from_numpy(np.stack([np.sin(2*np.pi*(t % 1440)/1440), np.cos(2*np.pi*(t % 1440)/1440),
                                       np.sin(2*np.pi*(t % 60)/60), np.cos(2*np.pi*(t % 60)/60)], 1).astype('f4'))
        q = np.expm1(np.sort(net(x, c).numpy(), 1).astype('f8'))
        g = nxt[s] - t
        for p, (a, b) in enumerate(PAIRS):
            lo = np.maximum(np.floor(q[:, a]), 1); hi = np.maximum(np.ceil(q[:, b]), lo)     # resident offsets lo..hi
            ev = nxt[s] < S1
            cold[:, p] += np.bincount(app[s], ev & ((g < lo) | (g > hi)), N)
            # wasted minutes: resident offsets before the next event, clipped to the test window
            A = np.maximum(lo, S0 - t); Z = np.minimum(np.minimum(hi, g - 1), S1 - 1 - t)
            waste[:, p] += np.bincount(app[s], np.maximum(0, Z - A + 1), N)
            bg[:, p] += np.bincount(app[s], (lo > 1) & (lo <= g) & (t + lo >= S0) & (t + lo < S1), N)
inf = time.time() - t0
f = np.zeros(N); fm = m[first]; fa = app[first]; f[fa[(fm >= S0) & (fm < S1)]] = 1      # first-ever invocations
cold += f[:, None]
ev = events(S0, S1)
np.savez('results/lstm.npz', cold=cold, waste=waste, bg=bg)
for p, (a, b) in enumerate(PAIRS):
    print(float(QS[a]), float(QS[b]), {k: round(float(v), 3) for k, v in summ(cold[:, p], waste[:, p], ev).items()}, 'bg', bg[:, p].sum() / 1e6)
json.dump(dict(train_s=train_s, infer_us=1e6 * inf / len(src), n=len(src), train_gaps=len(tr)), open('results/lstm.json', 'w'))
