"""
Created by Claude Code, model Opus 5.5 (claude-opus-5-5), 2026-11-15.

Numbers of the "fine posterior remark" Notion page (MAXIJ1543-564/photoionization): posterior of the fine zone-1
chain (posterior_pion_MAXIJ1543.py steps 14-17), sampled with uniform priors on Omega and the v_rms of the 3 zones
and log-uniform (jeffreys) priors on the N_H and the continuum norms, as the MAIN result of the coarse chain
(posterior_remarks_MAXIJ1543.py). Medians and 90% intervals (5-95% quantiles), the zone-3 mode weight and its
prior dependence, the zone-1 profile, the zone-2 tail and the results of the XSPEC test of the tail
(zone23_test.py, run separately: its npz is read here), the imposed limits and the best fit.
Run from posterior/ with the astro venv (no XSPEC needed).
Zones: 1 = pion_abs_3, 2 = pion_abs_4, 3 = pion_abs (contour_maker.MAXIJ1543_ZONES).
"""

import os

import numpy as np

from contour_maker import load_chain
from chain_diagnostics import mode_weight_check

FINE_DIR = '/run/media/parrazyte/crucial_SSD/Observ/BHLMXB/XRISM/MAXIJ1543-564/photo/pion_runs/reduced_tables'
CHAIN = os.path.join(FINE_DIR, 'posterior', 'MAXIJ1543_3pion_fine_long.fits')
ZONE23_TEST = os.path.join(FINE_DIR, 'posterior', 'zone23_test', 'zone23_test.npz')
#steps per walker discarded: the zone-3 mode-weight check (posterior_pion_MAXIJ1543.py step 17)
DISCARD = 200000
C = 299792.458
PARS = [(6, 'log xi1'), (7, 'N_H1'), (8, 'v_rms1'), (9, 'v_out1'), (22, 'Omega'),
        (10, 'log xi2'), (11, 'N_H2'), (12, 'v_rms2'), (13, 'v_out2'),
        (2, 'log xi3'), (3, 'N_H3'), (4, 'v_rms3'), (5, 'v_out3'),
        (1, 'N_H ISM'), (15, 'PL norm'), (16, 'Tin'), (17, 'disk norm')]
#zone-3 modes split at v_rms3 = 100 km/s; zone-2 tail: log xi2 above the 99.5% point of the coarse chain
V3_SPLIT = 100.
XI2_TAIL = 5.291
#coarse-chain MAIN values (posterior_remarks_MAXIJ1543.py) for the comparison column
COARSE_MAIN = {'log xi1': '4.83 +0.16/-0.25', 'N_H1': '7.3 +2.4/-2.1', 'v_rms1': '134 +32/-38', 'v_out1': '-156 +26/-25',
               'Omega': '0.75 +0.23/-0.49', 'log xi2': '5.01 +-0.18', 'N_H2': '4.2 +2.3/-1.5',
               'v_rms2': '690 +260/-180', 'v_out2': '670 +360/-290', 'log xi3': '3.76 +0.20/-0.30',
               'N_H3': '0.72 +0.51/-0.42', 'v_rms3': '16 +16/-11', 'v_out3': '282 +50/-55'}


def get(chain):
    #parameter name -> samples, z as v_out = cz in km/s and the covering factor as Omega = norm / 4pi max
    cols = [str(k) for k in chain['keys']]
    out = {}
    for key, name in PARS:
        x = chain['samples'][:, cols.index(str(key))].copy()
        if name.startswith('v_out'):
            x *= C
        if name == 'Omega':
            x /= chain['table']['22']['hard_max']
        out[name] = x
    out['step'] = chain['step']
    out['stat'] = chain['statistic']
    return out


def q90(x):
    lo, med, hi = np.percentile(x, [5, 50, 95])
    return '%.4g +%.3g/-%.3g' % (med, hi - med, med - lo)


def dip_ratio(x, lo, hi, split_lo, split_hi, bins=60):
    #lowest histogram bin between split_lo and split_hi over the lower of the two side peaks (1 = no valley)
    counts, edges = np.histogram(x, bins=bins, range=(lo, hi))
    centres = 0.5 * (edges[1:] + edges[:-1])
    mid = (centres > split_lo) & (centres < split_hi)
    i_dip = np.flatnonzero(mid)[np.argmin(counts[mid])]
    peaks = [counts[:i_dip].max(), counts[i_dip + 1:].max()]
    return centres[i_dip], counts[i_dip] / min(peaks)


chain = load_chain(CHAIN, discard=DISCARD, max_samples=400000)
p = get(chain)
table = chain['table']
side = chain['sidecar']
high = p['v_rms3'] > V3_SPLIT
tail = p['log xi2'] > XI2_TAIL
print('chain: %s, %d walkers x %d steps, discard %d, %d samples (thin %d)'
      % (CHAIN, chain['n_walkers'], chain['n_steps'], DISCARD, len(p['Omega']), chain['thin']))
print('best fit (refit at the start of the chain, no prior): C-stat %.2f (coarse tables: 16905.71)'
      % side['best_fit']['statistic'])

print('\n%-10s %-28s %-24s %-24s %-24s %s' % ('param', 'fine, all samples', 'zone-3 low mode', 'zone-3 high mode',
                                               'coarse MAIN', 'best fit'))
for key, name in PARS:
    best = table[str(key)]['value'] * (C if name.startswith('v_out') else 1) / \
        (table['22']['hard_max'] if name == 'Omega' else 1)
    print('%-10s %-28s %-24s %-24s %-24s %.4g' % (name, q90(p[name]), q90(p[name][~high]), q90(p[name][high]),
                                                  COARSE_MAIN.get(name, '-'), best))

print('\n== zone-3 modes (v_rms3 split at %g km/s)' % V3_SPLIT)
check = mode_weight_check(CHAIN, 4, V3_SPLIT, DISCARD, band=(50., 150.), within_mode=False)
v3 = p['v_rms3']
w = 1. / v3
print('weight of the high mode in these samples: uniform v_rms3 prior %.3f; log-uniform v_rms3 prior (reweighted by '
      '1/v_rms3) %.4f, Kish ESS fraction %.2f' % (high.mean(), w[high].sum() / w.sum(),
                                                  w.sum() ** 2 / (w ** 2).sum() / len(w)))
print('median C-stat + prior term: low mode %.2f, high mode %.2f; minimum: low %.2f, high %.2f'
      % (np.median(p['stat'][~high]), np.median(p['stat'][high]), p['stat'][~high].min(), p['stat'][high].min()))
print('fraction of samples with 40 < v_rms3 < 200 km/s (between the modes): %.3f' % ((v3 > 40) & (v3 < 200)).mean())
print('low mode: v_rms3 < %.1f km/s (90%%), < %.1f (95%%); P(v_rms3 < 5 km/s | low) %.3f'
      % (np.percentile(v3[~high], 90), np.percentile(v3[~high], 95), (v3[~high] < 5).mean()))

print('\n== zone 1')
for lab, sel in (('all', np.ones_like(high)), ('zone-3 low', ~high), ('zone-3 high', high)):
    pos, ratio = dip_ratio(p['log xi1'][sel], 4.4, 5.2, 4.65, 4.95)
    print('log xi1 profile, %-11s: lowest point between 4.65 and 4.95 at %.3f, depth / lower peak %.2f' % (lab, pos, ratio))
print('N_H1+N_H2 %s | corr(N_H1, N_H2) %.2f' % (q90(p['N_H1'] + p['N_H2']), np.corrcoef(p['N_H1'], p['N_H2'])[0, 1]))
print('Omega lower limits: 90%% %.3f, 95%% %.3f | P(Omega>0.5) %.2f | P(Omega<0.1) %.3f'
      % (np.percentile(p['Omega'], 10), np.percentile(p['Omega'], 5), (p['Omega'] > 0.5).mean(),
         (p['Omega'] < 0.1).mean()))
for name, key in (('log xi1', 6), ('N_H1', 7), ('v_rms1', 8)):
    lo, hi = table[str(key)]['hard_min'], table[str(key)]['hard_max']
    print('%s within 1%% of the fine-table edges [%.4g, %.4g]: %.4f'
          % (name, lo, hi, ((p[name] < lo + 0.01 * (hi - lo)) | (p[name] > hi - 0.01 * (hi - lo))).mean()))

print('\n== zone-2 tail (log xi2 > %.3f, the 99.5%% point of the coarse chain)' % XI2_TAIL)
print('P(tail) %.4f; P(tail | zone-3 low) %.4f, P(tail | zone-3 high) %.4f; share of the tail in the high mode %.3f'
      % (tail.mean(), tail[~high].mean(), tail[high].mean(), high[tail].mean()))
print('P(log xi2 > 5.9) %.4f (table edge 6.0) | corr(log xi2, log N_H2) in the high mode %.2f'
      % ((p['log xi2'] > 5.9).mean(), np.corrcoef(p['log xi2'][high], np.log10(p['N_H2'][high]))[0, 1]))
for lab, sel in (('high, not tail', high & ~tail), ('tail', tail)):
    print('%-15s log xi2 %s, N_H2 %s, v_out2 %s, log xi1 %s, v_rms3 %s, disk norm %s, PL norm %s'
          % (lab, q90(p['log xi2'][sel]), q90(p['N_H2'][sel]), q90(p['v_out2'][sel]), q90(p['log xi1'][sel]),
             q90(p['v_rms3'][sel]), q90(p['disk norm'][sel]), q90(p['PL norm'][sel])))

#XSPEC test of the tail (zone23_test.py): absorbed equivalent widths of each zone alone, unfolded
test = np.load(ZONE23_TEST)
n, groups = int(test['N']), list(test['groups'])
print('\n== XSPEC test (%s): %d draws per group %s; absorbed EW (eV), median [16%%, 84%%]' % (ZONE23_TEST, n, groups))
for win in ('FeXXV_Hea', 'FeXXVI_Lya'):
    for zone in ('zone1', 'zone2', 'zone3', 'all_abs'):
        vals = test['%s_%s' % (zone, win)]
        print('  %-10s %-8s %s' % (win, zone, '  '.join('%s %.1f [%.1f, %.1f]' % (g, *np.percentile(vals[k*n:(k+1)*n], [50, 16, 84]))
                                                     for k, g in enumerate(groups))))
x = test['x']
sel = (x >= 6.55) & (x <= 6.58)
print('  zone-2 transmission 6.55-6.58 keV (line-free): %s'
      % '  '.join('%s %.3f' % (g, np.median(test['T_zone2'][k*n:(k+1)*n][:, sel].mean(axis=1))) for k, g in enumerate(groups)))

print('\nhard limits (sidecar):')
for key, name in PARS[:13]:
    row = table[str(key)]
    lo, hi = row['hard_min'], row['hard_max']
    if name.startswith('v_out'):
        lo, hi = lo * C, hi * C
    if name == 'Omega':
        lo, hi = lo / table['22']['hard_max'], hi / table['22']['hard_max']
    print('   %-8s [%.4g, %.4g] prior %s' % (name, lo, hi, row.get('prior')))
