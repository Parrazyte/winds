"""
Created by Claude Code, model Opus 5.5 (claude-opus-5-5), 2026-11-04.

Is the zone-1 bimodality of the MAXI J1543-564 pion model an artefact of the coarse table grid?
Compares the posterior of zone 1 (pion_abs_3: log xi, N_H, v_rms, v_out, and the covering fraction
Omega) in two chains of the same model:
    coarse  photo/pion/posterior/MAXIJ1543_3pion_all_free_long.fits: coarse pion tables (log xi
            steps of 0.2, N_H and v_rms steps of 0.2 dex), jeffreys priors reweighted to uniform
            priors on Omega and the 3 v_rms (contour_maker.MAXIJ1543_UNIFORM_PRIOR_PARAMS)
    fine    photo/pion_runs/reduced_tables/posterior/MAXIJ1543_3pion_fine_long.fits: zone 1 on the
            fine local table (log xi steps of 0.05, N_H 0.05 dex, v_rms 0.02 dex), sampled with
            these uniform priors directly (posterior_pion_MAXIJ1543.py steps 14-16)
In the coarse chain, the valleys between the two zone-1 modes sit on the coarse grid nodes
(log xi 4.8, v_rms 119.4 km/s): Lucchini et al. 2026 "regime two", where linear interpolation
between nodes creates the valley.
Zone 3 (pion_abs: log xi, N_H, v_rms, v_out) is on the coarse grid in both chains, and in the fine
chain it has a second mode (v_rms3 ~350 km/s, log xi3 ~3.4) that the coarse chain never visited: its
figures show where its modes sit on the coarse grid.

Running the file prints the mode report of each zone of ZONES in each chain (peaks and valley of the
1D profiles, mode fractions per quarter of the chain, the fine chain split by the zone-3 mode) and
makes the corner plots of FIGURES (zone, tag) with contour_maker.corner_chains, in png and pdf, in
OUT_DIR, as MAXIJ1543_<zone>_<tag>_<backend>:
    coarse_vs_fine_gridcoarse   the two chains, coarse grid nodes (dotted) and the fine chain's hard limits
    coarse_vs_fine_gridfine     the same with the fine grid nodes (zone 1 only: zones 2 and 3 have the
                                same nodes in both chains)
    coarse_vs_fine_zone3modes   the fine chain split by the mode of zone 3 (v_rms3 below/above
                                ZONE3_SPLIT): zone 1 moves with that mode
    fine_quarters               the fine chain in 4 consecutive parts, a stationarity check
The chains are loaded once (about 3.5 GB peak each, one after the other); the figures are small.
"""

import json
import os
import sys

import numpy as np

POSTERIOR_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, POSTERIOR_DIR)

import contour_maker as cm

COARSE_FILE = cm.MAXIJ1543_CHAIN
FINE_DIR = '/run/media/parrazyte/crucial_SSD/Observ/BHLMXB/XRISM/MAXIJ1543-564/photo/pion_runs/reduced_tables'
#while continue_chain appends to the fine chain, read the copy made before the append instead
#(<file>.bak_cont<k>, k = the running continuation): the file being written can end in a partial step
FINE_FILE = os.path.join(FINE_DIR, 'posterior', 'MAXIJ1543_3pion_fine_long.fits')
#steps per walker discarded: the final coarse chain is converged with 10000 (sidecar diagnostics); the
#fine chain is not converged yet (2026-11-04), 10000 is enough for the start-up of its walkers
COARSE_DISCARD = 10000
FINE_DISCARD = 10000
#samples per chain kept for the plots (thinned, or importance-resampled for the coarse chain)
MAX_SAMPLES = 400000

#grid nodes of each chain's tables: the fine chain has zone 1 (pion_abs_3) on the fine table and the
#other zones on the reduced copies of the coarse table (same nodes)
COARSE_TABLES = cm.MAXIJ1543_TABLES
FINE_TABLES = {'pion_abs_3': os.path.join(FINE_DIR, 'zone1_fine_J1543_spex3.08.1_abs_1.5-12keV.fits'),
               'pion_abs': os.path.join(FINE_DIR, 'pionabsMAXIJ1543_1.5-12keV.fits'),
               'pion_abs_4': os.path.join(FINE_DIR, 'pionabsMAXIJ1543_1.5-12keV.fits')}

#zone 3 (pion_abs) v_rms separating its two modes in the fine chain (about 17 and 350 km/s)
ZONE3_SPLIT = 100.

#per zone, for the mode report: keys of (log xi, N_H, v_rms), the log xi and v_rms values splitting
#the two modes (zone 1: the valleys of the coarse chain, on the coarse grid nodes; zone 3: between the
#medians of its two modes in the fine chain), and the (lo, hi, bin width) of the 1D profiles in
#log xi, log v_rms, log N_H. 'log': keys plotted in log10 (default: the parameters with a log-uniform
#prior in the plot); zone 3 has v_rms in log as well, its two modes are 1.3 dex apart
ZONES = {'zone1': dict(keys=(6, 7, 8), xi_split=4.8, v_split=119.4,
                       profiles=((4.4, 5.3, 0.01), (1.6, 2.5, 0.005), (0.3, 1.4, 0.01))),
         #zone 2 (pion_abs_4): no valley known, the splits are the coarse-chain medians (drift check)
         'zone2': dict(keys=(10, 11, 12), xi_split=5.05, v_split=670.,
                       profiles=((4.6, 5.6, 0.01), (2.4, 3.3, 0.005), (0.2, 1.1, 0.01))),
         'zone3': dict(keys=(2, 3, 4), xi_split=3.6, v_split=ZONE3_SPLIT,
                       profiles=((2.8, 4.0, 0.01), (0.4, 3.0, 0.01), (-0.9, 0.5, 0.01)), log=(3, 4))}

OUT_DIR = os.path.join(FINE_DIR, 'posterior', 'corner', 'zone1_coarse_vs_fine')
FIGURES = ([('zone1', tag) for tag in ('coarse_vs_fine_gridcoarse', 'coarse_vs_fine_gridfine',
                                       'coarse_vs_fine_zone3modes', 'fine_quarters')]
           + [(zone, tag) for zone in ('zone2', 'zone3')
              for tag in ('coarse_vs_fine_gridcoarse', 'coarse_vs_fine_zone3modes', 'fine_quarters')])
BACKEND = 'both'
COLORS = {'coarse': cm.DEFAULT_COLORS[0], 'fine': cm.DEFAULT_COLORS[1], 'fine_high': cm.DEFAULT_COLORS[2]}


def load(chain_file, discard, uniform_names):
    '''
    load_chain with a uniform prior on uniform_names (reweighted if the chain had jeffreys priors on
    them, as is if it was sampled with uniform priors).
    '''

    sidecar = cm.find_sidecar(chain_file)
    with open(sidecar) as f:
        table = {str(row['key']): row for row in json.load(f)['parameters']}
    by_name = {row['component'] + '.' + row['name']: row['key'] for row in table.values()}
    chain = cm.load_chain(chain_file, discard=discard, max_samples=MAX_SAMPLES,
                          uniform_prior_keys=[by_name[elem] for elem in uniform_names])
    chain['file'] = chain_file
    return chain


def column(chain, key):
    return chain['samples'][:, [str(elem) for elem in chain['keys']].index(str(key))]


def profile_modes(x, lo, hi, width, smooth=3):
    '''
    Histogram of x (bins of width, smoothed over smooth bins): its two highest local maxima and the
    lowest point between them, as text. dip/lower peak close to 1 = no real valley.
    '''

    edges = np.arange(lo, hi + width / 2, width)
    h, _ = np.histogram(x, edges)
    h = np.convolve(h / h.sum() / width, np.ones(smooth) / smooth, mode='same')
    c = 0.5 * (edges[1:] + edges[:-1])
    peaks = [i for i in range(1, len(h) - 1) if h[i] >= h[i - 1] and h[i] > h[i + 1] and h[i] > 0.05 * h.max()]
    if len(peaks) < 2:
        return 'one peak at %.3f' % c[int(h.argmax())]
    p1, p2 = sorted(sorted(peaks, key=lambda i: -h[i])[:2])
    dip = p1 + int(h[p1:p2 + 1].argmin())
    return 'peaks %.3f (h %.2f), %.3f (h %.2f), valley %.3f, valley/lower peak %.2f' % (
        c[p1], h[p1], c[p2], h[p2], c[dip], h[dip] / min(h[p1], h[p2]))


def mode_report(name, chain, zone, select=None):
    '''
    Printed summary of the modes of a zone of ZONES in a loaded chain (or in the samples where select
    is True).
    '''

    par = ZONES[zone]
    num = zone[-1]
    sel = np.ones(len(chain['samples']), bool) if select is None else select
    k_xi, k_nh, k_v = par['keys']
    xi, nh, v = column(chain, k_xi)[sel], np.log10(column(chain, k_nh)[sel]), np.log10(column(chain, k_v)[sel])
    p_xi, p_v, p_nh = par['profiles']
    print('==== %s, %s: %d samples' % (zone, name, sel.sum()))
    print('  log xi%s     %s' % (num, profile_modes(xi, *p_xi)))
    print('  log v_rms%s  %s' % (num, profile_modes(v, *p_v)))
    print('  log N_H%s    %s' % (num, profile_modes(nh, *p_nh)))
    step = chain['step'][sel]
    quarters = np.minimum(4 * step // (chain['step'].max() + 1), 3)
    print('  fraction log xi%s < %.2f per quarter of the chain: %s'
          % (num, par['xi_split'], ' '.join('%.3f' % (xi[quarters == q] < par['xi_split']).mean() for q in range(4))))
    print('  fraction v_rms%s < %.1f km/s per quarter:        %s'
          % (num, par['v_split'],
             ' '.join('%.3f' % (v[quarters == q] < np.log10(par['v_split'])).mean() for q in range(4))))
    q = np.percentile(xi, [2.5, 16, 50, 84, 97.5])
    qv = 10 ** np.percentile(v, [2.5, 16, 50, 84, 97.5])
    qn = 10 ** np.percentile(nh, [2.5, 16, 50, 84, 97.5])
    print('  log xi%s 2.5/16/50/84/97.5%%: %s' % (num, ' '.join('%.3f' % e for e in q)))
    print('  v_rms%s  2.5/16/50/84/97.5%%: %s km/s' % (num, ' '.join('%.1f' % e for e in qv)))
    print('  N_H%s    2.5/16/50/84/97.5%%: %s 1e22 cm-2' % (num, ' '.join('%.2f' % e for e in qn)))


def main(figures=FIGURES, backend=BACKEND):
    uniform = cm.MAXIJ1543_UNIFORM_PRIOR_PARAMS
    coarse = load(COARSE_FILE, COARSE_DISCARD, uniform)
    fine = load(FINE_FILE, FINE_DISCARD, uniform)

    z3_high = column(fine, 4) > ZONE3_SPLIT
    for zone in sorted({elem[0] for elem in figures}):
        mode_report('COARSE tables (uniform reweighted)', coarse, zone)
        mode_report('FINE zone-1 table', fine, zone)
        mode_report('FINE, zone 3 low-v_rms mode (v_rms3 < %g km/s, %.2f of the samples)'
                    % (ZONE3_SPLIT, 1 - z3_high.mean()), fine, zone, ~z3_high)
        mode_report('FINE, zone 3 high-v_rms mode (%.2f of the samples)' % z3_high.mean(), fine, zone, z3_high)

    #labels and scales of the paper figures (contour_maker.corner_maxij1543), the uniform-prior
    #parameters on linear axes
    table = coarse['table']
    by_name = {row['component'] + '.' + row['name']: row['key'] for row in table.values()}
    labels, titles, scale = cm.maxij1543_labels_scales(table, linear_keys=[by_name[elem] for elem in uniform])
    param_sets = cm.maxij1543_param_sets(table)
    common = dict(labels=labels, titles=titles, scale=scale, backend=backend, panel_size=2.2, limits_from=1)

    def save(zone, tag):
        return os.path.join(OUT_DIR, 'MAXIJ1543_%s_%s' % (zone, tag))

    n_fine = fine['step'].max() + 1
    runs = {
        'coarse_vs_fine_gridcoarse': dict(chains=[coarse, fine], names=['coarse tables', 'fine zone-1 table'],
                                          colors=[COLORS['coarse'], COLORS['fine']],
                                          table_grids=[COARSE_TABLES, FINE_TABLES], grid_from=0),
        'coarse_vs_fine_gridfine': dict(chains=[coarse, fine], names=['coarse tables', 'fine zone-1 table'],
                                        colors=[COLORS['coarse'], COLORS['fine']],
                                        table_grids=[COARSE_TABLES, FINE_TABLES], grid_from=1),
        'coarse_vs_fine_zone3modes': dict(chains=[coarse, fine, fine],
                                          names=['coarse tables',
                                                 r'fine, $v_{\rm rms,3} < %g$ km/s (%.0f%%)'
                                                 % (ZONE3_SPLIT, 100 * (1 - z3_high.mean())),
                                                 r'fine, $v_{\rm rms,3} > %g$ km/s (%.0f%%)'
                                                 % (ZONE3_SPLIT, 100 * z3_high.mean())],
                                          masks=[None, ~z3_high, z3_high],
                                          bestfit_names=['coarse tables', 'fine zone-1 table', None],
                                          colors=[COLORS['coarse'], COLORS['fine'], COLORS['fine_high']],
                                          table_grids=[COARSE_TABLES, None, None], grid_from=0),
        'fine_quarters': dict(chains=[fine] * 4,
                              names=['fine, steps %d-%d' % (FINE_DISCARD + q * n_fine // 4,
                                                            FINE_DISCARD + (q + 1) * n_fine // 4 - 1)
                                     for q in range(4)],
                              masks=[(fine['step'] >= q * n_fine // 4) & (fine['step'] < (q + 1) * n_fine // 4)
                                     for q in range(4)],
                              colors=[cm.DEFAULT_COLORS[k] for k in (0, 1, 2, 3)],
                              bestfit_names=['fine zone-1 table'] + [None] * 3,
                              table_grids=[FINE_TABLES] + [None] * 3, grid_from=0, limits_from=0,
                              summary_from=0)}

    import matplotlib.pyplot as plt
    for zone, tag in figures:
        run = dict(common, params=param_sets[zone], **runs[tag])
        if 'log' in ZONES[zone]:
            run['log'] = ZONES[zone]['log']
        print('figure %s %s' % (zone, tag), flush=True)
        figs, _ = cm.corner_chains(save=save(zone, tag), **run)
        for fig, _ in figs.values():
            plt.close(fig)
    print('figures in %s' % OUT_DIR)


if __name__ == '__main__':
    main()
