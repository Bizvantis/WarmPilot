"""Figures of the paper (full page width 7.16 in), drawn from results/.
Usage: python code/figures.py [workload example tradeoff apps ablation robust second]"""
import sys, json, os
sys.path.insert(0, 'code')
import numpy as np, matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt

OUT = 'figures/'
os.makedirs(OUT, exist_ok=True)
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e6e5e1'
COL = {'WP-full': '#2a78d6', 'CostWin': '#eb6834', 'Hybrid': '#1baf7a', 'SPES': '#eda100', 'LSTM': '#e87ba4', 'FaasCache': '#008300', 'Fixed': '#4a3aa7'}
LAB = {'WP-full': 'WarmPilot', 'CostWin': 'CostWin', 'Hybrid': 'Hybrid', 'SPES': 'SPES-style', 'LSTM': 'LSTM-Q', 'FaasCache': 'FaasCache', 'Fixed': 'Fixed'}
MK = {'WP-full': 'o', 'CostWin': 's', 'Hybrid': '^', 'SPES': 'D', 'LSTM': 'v', 'FaasCache': 'P', 'Fixed': 'X'}
NAVY, PALE, RED = '#12407a', '#a9c9f2', '#e34948'
mpl.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'], 'mathtext.fontset': 'stix', 'font.size': 7, 'axes.labelsize': 7, 'axes.titlesize': 7,
    'xtick.labelsize': 6, 'ytick.labelsize': 6, 'legend.fontsize': 6, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.grid': True,
    'grid.color': GRID, 'grid.linewidth': .5, 'axes.axisbelow': True, 'axes.spines.top': False, 'axes.spines.right': False, 'lines.linewidth': 1., 'savefig.dpi': 300, 'savefig.bbox': 'tight',
    'pdf.fonttype': 42, 'legend.frameon': False})
J = lambda f: json.load(open(f'results/{f}.json'))
W = 7.16
want = sys.argv[1:] or ['workload', 'example', 'tradeoff', 'apps', 'ablation', 'robust', 'second']


def sv(fig, k):
    fig.savefig(f'{OUT}fig_{k}.pdf'); fig.savefig(f'{OUT}fig_{k}.png'); plt.close(fig); print('saved', k)


if 'workload' in want:
    from common import d, ptr, N
    m = d['minute']; app = np.repeat(np.arange(N), np.diff(ptr)); g = np.diff(m)[app[1:] == app[:-1]]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(W, 1.75), width_ratios=[1.15, .85, 1.25])
    h = np.bincount(g[g <= 90], minlength=91)
    a.bar(range(2, 91), h[2:]/1e6, width=.75, color=COL['WP-full']); a.set_yscale('log'); a.grid(axis='x', visible=False)
    for k in (5, 15, 30, 60): a.annotate(str(k), (k, h[k]/1e6), ha='center', va='bottom', fontsize=6, color=INK, xytext=(0, 1), textcoords='offset points')
    a.set_xlabel('gap between active minutes (min)'); a.set_ylabel('number of gaps (millions)'); a.set_title('(a) gaps')
    s = np.sort(np.diff(ptr))[::-1]; b.plot(100*np.arange(1, N+1)/N, 100*np.cumsum(s)/s.sum(), color=COL['WP-full'])
    q = 100*np.cumsum(s)[int(N*.2)-1]/s.sum(); b.plot(20, q, 'o', color=COL['WP-full'], ms=4); b.annotate(f'top 20%: {q:.0f}%', (20, q), xytext=(28, q-14), fontsize=6, color=INK)
    b.set_xlim(0, 100); b.set_ylim(0, 102); b.set_xlabel('applications, most active first (%)'); b.set_ylabel('share of active minutes (%)'); b.set_title('(b) concentration')
    key = app.astype(np.int64)*336 + m.astype(np.int64)//60; u = np.unique(key); ph = np.bincount(u % 336, minlength=336)
    t = np.arange(336)/24 + 1
    for x0, x1, col, lab in ((1, 4, '#f3f2ee', 'history'), (4, 8, '#dbe9fb', 'training'), (8, 9, '#fbe3d8', 'val.'), (9, 15, '#ddf3ea', 'test')):
        c.axvspan(x0, x1, color=col, lw=0); c.text((x0+x1)/2, 13.6, lab, ha='center', va='center', fontsize=6, color=INK)
    c.plot(t, ph/1e3, color=COL['Fixed'], lw=.8); c.set_xlim(1, 15); c.set_ylim(0, 14.5); c.set_xticks(np.arange(1, 15)+.5, range(1, 15)); c.tick_params(axis='x', length=0); c.grid(axis='x', visible=False)
    c.set_xlabel('day of the trace'); c.set_ylabel('active applications (thousands)'); c.set_title('(c) applications active in each hour')
    print('per hour min/max', ph.min(), ph.max(), 'test', ph[192:].min(), ph[192:].max(), 'gap counts', {k: int(h[k]) for k in (5, 10, 15, 30, 60)})
    fig.tight_layout(pad=.3, w_pad=1.); sv(fig, 'workload')

if 'example' in want:
    import example as X
    S = 11520+1440; act, H, th, r = X.timeline(588); t = np.arange(S, S+720); h = (t-S)/60; e = act[t]
    fig, (a, b) = plt.subplots(2, 1, figsize=(W, 2.5), sharex=True, height_ratios=[1.4, 1])
    a.semilogy(h, H[t], color=COL['WP-full'], lw=.8, label='predicted hazard'); a.axhline(th, color=RED, lw=.9, ls='--', label='threshold')
    a.set_ylabel('hazard'); a.set_ylim(2e-5, 40); a.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1]); a.legend(loc='upper left', ncol=2, borderaxespad=0)
    for i, (n, w, c) in enumerate([('invocations', None, INK), ('WarmPilot', r['WarmPilot'], COL['WP-full']), ('CostWin', r['CostWin'], COL['CostWin']), ('Fixed, 10 min', r['Fixed'], COL['Fixed'])]):
        y = 3-i
        if w is None: b.vlines(h[e], y-.36, y+.36, color=c, lw=.7); continue
        idle = w[t] & ~e; k = np.diff(np.concatenate([[0], idle.astype(int), [0]])); s0 = np.flatnonzero(k == 1); s1 = np.flatnonzero(k == -1)
        b.broken_barh([(h[0]+i0/60-1/120, max(i1-i0, 1.6)/60) for i0, i1 in zip(s0, s1)], (y-.33, .66), color=c, lw=0)
        miss = e & ~w[t]; b.plot(h[miss], np.full(miss.sum(), y), 'x', color=RED, ms=3.6, mew=.9)
    b.set_yticks([3, 2, 1, 0], ['invocations', 'WarmPilot', 'CostWin', 'Fixed, 10 min']); b.set_ylim(-.6, 3.6); b.grid(axis='y', visible=False); b.set_xlim(0, 12); b.set_xticks(range(0, 13)); b.set_xlabel('time (hours)')
    fig.tight_layout(pad=.3, h_pad=.5); sv(fig, 'example')

if 'tradeoff' in want:
    C = J('final')['curves']; fig, ax = plt.subplots(1, 3, figsize=(W, 2.15))
    for a, (f, yl, ti) in zip(ax, (('csr', 'cold-start rate (%)', '(a) all active minutes'), ('p75', '75th-percentile rate (%)', '(b) 75th percentile over applications'), ('mean', 'mean rate (%)', '(c) mean over applications'))):
        for k in ['Fixed', 'FaasCache', 'LSTM', 'SPES', 'Hybrid', 'CostWin', 'WP-full']:
            w = k == 'WP-full'; a.plot([x['waste']/1e3 for x in C[k]], [x[f] for x in C[k]], color=COL[k], marker=MK[k], ms=4 if w else 3.2, lw=1.6 if w else .9, label=LAB[k], mec='white', mew=.3, zorder=5 if w else 3)
        a.set_xlim(0, 250); a.set_xlabel('wasted memory (thousand GB-hours)'); a.set_ylabel(yl); a.set_title(ti)
    ax[0].set_yscale('log'); ax[0].set_ylim(.04, 60); ax[0].set_yticks([.1, 1, 10]); ax[0].yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f'{v:g}')); ax[1].set_ylim(0, 103); ax[2].set_ylim(0, 75)
    hd, lb = ax[0].get_legend_handles_labels(); fig.legend(hd[::-1], lb[::-1], loc='lower center', ncol=7, bbox_to_anchor=(.5, -.035), columnspacing=1.6, handlelength=2.2)
    fig.tight_layout(pad=.3, w_pad=1., rect=(0, .055, 1, 1)); sv(fig, 'tradeoff')

if 'apps' in want:
    P = np.load('results/perapp.npz'); o = J('final'); EV = P['EV']; ok = EV > 0; fig, (a, b, c) = plt.subplots(1, 3, figsize=(W, 2.05))
    for k, i, ls in [('Fixed', 4, '-'), ('SPES', 3, '--'), ('Hybrid', 3, '-.'), ('CostWin', 6, (0, (5, 1))), ('WP-full', 6, '-')]:
        r = np.sort(100*P[k][ok, i, 0]/EV[ok]); a.plot(r, 100*np.arange(1, len(r)+1)/len(r), color=COL[k], lw=1.6 if k == 'WP-full' else 1., label=LAB[k], ls=ls)
    a.set_xlabel('cold-start rate of the application (%)'); a.set_ylabel('applications at or below (%)'); a.legend(loc='lower right'); a.set_xlim(0, 100); a.set_ylim(0, 102); a.set_title('(a) individual applications')
    b.plot([1e-5, 1], [1e-5, 1], color='#999', lw=.8, ls='--')
    for k, col, l, mk in [('cal_emp', COL['CostWin'], 'per-app histogram', 's'), ('cal', COL['WP-full'], 'pooled model', 'o')]:
        r = [x for x in o[k] if x['pred'] > 1e-6]; b.plot([x['pred'] for x in r], [x['obs'] for x in r], color=col, marker=mk, ms=3.2, lw=.9, label=l, mec='white', mew=.3)
    z = o['cal_emp'][0]; b.plot(1.25e-5, z['obs'], 's', color=COL['CostWin'], ms=4)
    b.annotate('histogram predicts 0:\n%.0f%% of minutes,\ntrue rate %.2f%%' % (100*z['n']/o['rows'], 100*z['obs']), (1.4e-5, z['obs']), xytext=(1.7e-5, 2.4e-2), fontsize=6, color=INK, arrowprops=dict(arrowstyle='->', color=INK2, lw=.6))
    b.set_xscale('log'); b.set_yscale('log'); b.set_xlim(1e-5, 1.2); b.set_ylim(1e-5, 1.2); b.set_xlabel('predicted hazard'); b.set_ylabel('observed invocation rate'); b.legend(loc='lower right'); b.set_title('(b) calibration')
    q = J('robust1')['threshold']; f = q['factors']
    for K, col, mk in (('20', '#8fb8ea', 's'), ('80', COL['WP-full'], 'o'), ('320', NAVY, '^')): v = np.array(q[K]); c.plot(f, 100*(v/v[f.index(1)]-1), color=col, marker=mk, ms=3.6, lw=1., label=f'$K={K}$', mec='white', mew=.3)
    c.axvline(1, color='#999', lw=.8, ls=':'); c.set_xscale('log'); c.set_xticks(f, [f'{x:g}' for x in f]); c.minorticks_off(); c.set_xlabel('price used for the threshold / true price'); c.set_ylabel('extra cost (%)'); c.set_ylim(-2, 48); c.legend(loc='upper right'); c.set_title('(c) wrong price')
    fig.tight_layout(pad=.3, w_pad=1.); sv(fig, 'apps')

if 'ablation' in want:
    A = J('final')['ablation']; q = J('robust3'); base = A['WP-full'][1]; fig, ax = plt.subplots(1, 2, figsize=(W, 1.75))
    T1 = [('full model', base, 1), ('no trigger types', A['WP-notrig'][1], 0), ('no memory weighting', A['WP-nomem'][1], 0), ('light model (100 trees)', A['WP-light'][1], 0), ('no gap-history features', A['WP-nohist'][1], 0), ('no periodicity, calendar', A['WP-noperiod'][1], 0), ('per-app histogram hazard', A['WP-emp'][1], 3), ('CostWin', A['CostWin'][1], 2)]
    T2 = [('all applications', q['full']['at'][1], 1), ('half (unseen half scored)', q['fold']['at'][1], 0), ('random 10%', q['apps10']['at'][1], 0), ('random 1%', q['apps1']['at'][1], 0), None, ('neural network, all apps', q['mlp']['at'][1], 4), ('logistic regression, all apps', q['logit']['at'][1], 4)]
    c = [PALE, COL['WP-full'], COL['CostWin'], '#f5c1a8', '#a5dfc7']
    for a, T, ti in zip(ax, (T1, T2), ('(a) components of WarmPilot', '(b) training applications and model class')):
        y = 0; yt = []; lb = []
        for x in T:
            if x is None: y += .5; continue
            a.barh(y, x[1]/1e3, color=c[x[2]], height=.7); a.text(x[1]/1e3+4, y, f'{x[1]/1e3:.0f}'+('' if x[1] == base else f'  ({100*(x[1]/base-1):+.0f}%)'), va='center', fontsize=6, color=INK); yt.append(y); lb.append(x[0]); y += 1
        a.set_yticks(yt, lb); a.invert_yaxis(); a.grid(axis='y', visible=False); a.set_xlim(0, 365 if T is T1 else 275); a.set_xlabel('cold starts at 50,000 GB-hours (thousands)'); a.set_title(ti); a.tick_params(axis='y', length=0, labelsize=6.5)
    fig.tight_layout(pad=.3, w_pad=1.6); sv(fig, 'ablation')

if 'robust' in want:
    q = J('daily'); D = list(q); fig, (a, b, c) = plt.subplots(1, 3, figsize=(W, 2.15), width_ratios=[1, 1, 1.25]); x = range(9, 15)
    for k in ['Fixed', 'SPES', 'Hybrid', 'CostWin']: a.plot(x, [100*q[z][k]['red_full'] for z in D], color=COL[k], marker=MK[k], ms=3.6, label='vs. '+LAB[k], mec='white', mew=.3)
    a.set_ylim(40, 103); a.set_ylabel('fewer cold starts (%)'); a.set_xlabel('test day'); a.legend(ncol=2, loc='lower center', columnspacing=1); a.set_title('(a) equal memory, by day')
    for v, col, mk, ls, l, lw in (([q[z]['cw_at8k'] for z in D], COL['CostWin'], 's', '-', 'CostWin', 1), ([q[z]['wp']['full']['at8k'] for z in D], COL['WP-full'], 'o', '-', 'WarmPilot, frozen', 1.6), ([q[z]['wp']['daily']['at8k'] for z in D], NAVY, 'v', '--', 'WarmPilot, refitted daily', 1)):
        b.plot(x, np.array(v)/1e3, color=col, marker=mk, ms=3.6, lw=lw, ls=ls, label=l, mec='white', mew=.3)
    b.set_ylim(0); b.set_ylabel('cold starts (thousands)'); b.set_xlabel('test day'); b.legend(loc='center left', bbox_to_anchor=(.02, .56)); b.set_title('(b) 8,000 GB-hours per day')
    q = J('robust1')['loadcost']; L = q['L']
    for k in ['Fixed', 'SPES', 'Hybrid', 'CostWin', 'WP-full']: c.plot(L, np.array(q[k])/1e6, color=COL[k], marker=MK[k], ms=3.2, lw=1.4 if k == 'WP-full' else .9, label=LAB[k], mec='white', mew=.3)
    c.plot(L, np.array(q['WP-hyst'])/1e6, color=NAVY, marker='o', ms=3.2, lw=1.4, ls='--', label='WarmPilot + hysteresis', mec='white', mew=.3)
    c.set_xlim(0, 8.2); c.set_ylim(20, 112); c.set_xlabel('charge per background load $L$ (min)'); c.set_ylabel('total cost (million min)'); c.legend(ncol=2, loc='upper left', columnspacing=1, handlelength=2, borderaxespad=0); c.set_title('(c) charged background loads, $K=80$')
    fig.tight_layout(pad=.3, w_pad=1.); sv(fig, 'robust')


if 'second' in want:
    q = J('trace2021'); C = q['curves']; fig, (a, b, c) = plt.subplots(1, 3, figsize=(W, 2.2)); w2 = [('WP-transfer', COL['WP-full'], '-', 'WarmPilot, transferred'), ('WP-refit', NAVY, '--', 'WarmPilot, refitted')]
    for ax, f in ((a, 'cold'), (b, 'p75')):
        for k in ['Fixed', 'FaasCache', 'LSTM', 'SPES', 'Hybrid', 'CostWin']: ax.plot([x['waste']/1e3 for x in C[k]], [x[f] for x in C[k]], color=COL[k], marker=MK[k], ms=3.2, lw=.9, label=LAB[k], mec='white', mew=.3)
        for k, col, ls, l in w2: ax.plot([x['waste']/1e3 for x in C[k]], [x[f] for x in C[k]], color=col, marker='o', ms=3.8, lw=1.5, ls=ls, label=l, mec='white', mew=.3, zorder=5)
        ax.set_xlim(0, 4); ax.set_xlabel('idle residency (thousand application-hours)')
    a.set_yscale('log'); a.set_ylim(150, 30000); a.set_ylabel('cold starts'); a.set_title('(a) all active minutes'); b.set_ylim(0, 103); b.set_ylabel('75th-percentile rate (%)'); b.set_title('(b) 75th percentile over applications')
    L = list(q['loads']); x = [float(l) for l in L]
    for k in ['Fixed', 'SPES', 'Hybrid', 'CostWin']: c.plot(x, [q['loads'][l][k]/1e3 for l in L], color=COL[k], marker=MK[k], ms=3.2, lw=.9, mec='white', mew=.3)
    for k, col, ls, l in w2: c.plot(x, [q['loads'][z][k+'-hyst']/1e3 for z in L], color=col, marker='o', ms=3.8, lw=1.5, ls=ls, mec='white', mew=.3, zorder=5)
    c.set_ylim(80, 290); c.set_xlim(0, 6.2); c.set_xlabel('charge per background load $L$ (min)'); c.set_ylabel('total cost (thousand min)'); c.set_title('(c) charged background loads, $K=80$')
    hd, lb = a.get_legend_handles_labels(); fig.legend(hd[::-1], lb[::-1], loc='lower center', ncol=8, bbox_to_anchor=(.5, -.035), columnspacing=1.1, handlelength=2)
    fig.tight_layout(pad=.3, w_pad=1., rect=(0, .055, 1, 1)); sv(fig, 'second')
