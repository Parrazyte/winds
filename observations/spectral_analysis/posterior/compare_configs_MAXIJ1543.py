"""
Created by Claude Code, model Opus 5.5 (claude-opus-5-5), 2026-11-15.

Composite corner plots of the MAXI J1543-564 pion model: the same parameters for several configurations
(table grid x prior) overlaid in each figure, to separate the effect of the priors from that of the table grid:
    fine_unif     fine zone-1 table (photo/pion_runs/reduced_tables, posterior_pion_MAXIJ1543.py steps 14-17),
                  sampled with uniform priors on Omega and the three v_rms; the latest result
    coarse_unif   coarse pion tables (photo/pion, final long chain), its log-uniform priors on Omega and the
                  three v_rms replaced by uniform ones by importance resampling (contour_maker.load_chain,
                  MAXIJ1543_UNIFORM_PRIOR_PARAMS): same priors as fine_unif, so fine_unif vs coarse_unif is
                  the effect of the table grid
    coarse_logu   the same coarse chain with the priors it was sampled with (jeffreys = log-uniform on these
                  parameters): coarse_logu vs coarse_unif is the effect of the priors
Caveat of the reweighting: it can only move weight between samples the coarse chain has. The coarse chain never
visited the zone-3 high-v_rms mode of the fine chain (v_rms3 ~350 km/s), so no reweighting of it can show that mode.

Axes: the parameters with a log-uniform prior in coarse_logu (column densities, normalizations, Omega and the
three v_rms) are on log axes in every figure (decimal tick values), so that the three datasets share their axes:
the log-uniform tails of coarse_logu span decades, and the two zone-3 modes are 1.3 dex apart in v_rms. Titles and
dashed quantiles of the diagonal are those of the first dataset (fine_unif); the hard limits drawn are those of
LIMITS_FROM (the fine chain: its zone-1 range is the fine table's, inside which every coarse sample lies).
The sampling of the tables is shown by their grid nodes, dotted in the color of their dataset (GRID_ORDER): the
coarse nodes first, then only the nodes the fine zone-1 table adds between them.

Running the file loads each chain once (coarse_unif reads the whole coarse chain for the reweighting: about
3.5 GB peak; the others read only the kept steps) and makes FIGURES in OUT_DIR as
MAXIJ1543_compare_<datasets>[_grid]_<select>_<backend>.png/.pdf, then one histogram per parameter of HISTOGRAMS in
OUT_DIR/histograms as MAXIJ1543_compare_<datasets>[_grid]_hist_<key>_<component>_<parameter>.png/.pdf.
"""

import json
import os
import sys

POSTERIOR_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, POSTERIOR_DIR)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import contour_maker as cm

FINE_DIR = '/run/media/parrazyte/crucial_SSD/Observ/BHLMXB/XRISM/MAXIJ1543-564/photo/pion_runs/reduced_tables'
FINE_FILE = os.path.join(FINE_DIR, 'posterior', 'MAXIJ1543_3pion_fine_long.fits')
COARSE_FILE = cm.MAXIJ1543_CHAIN

#samples per dataset in the figures (regular thinning, or importance resampling for coarse_unif)
MAX_SAMPLES = 400000

#name: (legend name, chain file, steps per walker discarded, uniform priors on MAXIJ1543_UNIFORM_PRIOR_PARAMS,
#color). Discards: the zone-3 mode-weight check of the fine chain (posterior_pion_MAXIJ1543.py step 17) and the
#OK verdict of the coarse chain (its sidecar diagnostics)
DATASETS = {
    'fine_unif': ('fine zone-1 table, uniform priors', FINE_FILE, 200000, True, cm.DEFAULT_COLORS[1]),
    'coarse_unif': ('coarse tables, uniform priors (reweighted)', COARSE_FILE, 10000, True, cm.DEFAULT_COLORS[0]),
    'coarse_logu': ('coarse tables, log-uniform priors', COARSE_FILE, 10000, False, cm.DEFAULT_COLORS[2])}

#pion tables of each chain, for the grid nodes: the fine chain has zone 1 (pion_abs_3) on the fine table and zones
#2 and 3 on the reduced copies of the coarse table (same nodes as the coarse table)
FINE_TABLES = {'pion_abs_3': os.path.join(FINE_DIR, 'zone1_fine_J1543_spex3.08.1_abs_1.5-12keV.fits'),
               'pion_abs': os.path.join(FINE_DIR, 'pionabsMAXIJ1543_1.5-12keV.fits'),
               'pion_abs_4': os.path.join(FINE_DIR, 'pionabsMAXIJ1543_1.5-12keV.fits')}
TABLES = {'fine_unif': FINE_TABLES, 'coarse_unif': cm.MAXIJ1543_TABLES, 'coarse_logu': cm.MAXIJ1543_TABLES}

#grid nodes (the sampling of the tables) drawn dotted in the color of their dataset, in this order: each dataset
#only adds the nodes not drawn already (contour_maker.corner_chains grid_layers). The coarse nodes first, so the
#fine table only adds its zone-1 nodes between them (its zones 2 and 3 have the coarse nodes: nothing added).
#None: no grid nodes
GRID_ORDER = ('coarse_logu', 'coarse_unif', 'fine_unif')

#datasets of the figures, in drawing and legend order; the first one gives the titles and quantiles.
#coarse_unif (reweighted) is left out: it cannot show the zone-3 high-v_rms mode, so the plan (2026-11-15) is a new
#coarse-table chain sampled with uniform priors from the start, to be added to DATASETS when it exists
SELECTED = ('fine_unif', 'coarse_logu')
LIMITS_FROM = 'fine_unif'

#(select of contour_maker.maxij1543_param_sets, backend)
FIGURES = ([('all', 'own')] + [(zone, 'both') for zone in ('zone1', 'zone2', 'zone3')]
           + [('continuum', 'own')])

#individual composite histograms (contour_maker.composite_histograms): one figure per parameter of this set of
#contour_maker.maxij1543_param_sets, in OUT_DIR/histograms; None: none
HISTOGRAMS = 'all'

OUT_DIR = os.path.join(FINE_DIR, 'posterior', 'corner', 'compare_configs')


def sidecar_parameters(chain_file):
    '''The parameter table (list of rows) of a chain's sidecar.'''

    with open(cm.find_sidecar(chain_file)) as f:
        return json.load(f)['parameters']


def load(name):
    '''The chain of dataset name, with 'file' set (contour_maker.corner_chains needs it).'''

    _, chain_file, discard, uniform, _ = DATASETS[name]
    uniform_keys = None
    if uniform:
        by_name = {row['component'] + '.' + row['name']: row['key'] for row in sidecar_parameters(chain_file)}
        uniform_keys = [by_name[elem] for elem in cm.MAXIJ1543_UNIFORM_PRIOR_PARAMS]
    chain = cm.load_chain(chain_file, discard=discard, max_samples=MAX_SAMPLES, uniform_prior_keys=uniform_keys)
    chain['file'] = chain_file
    return chain


def main(selected=SELECTED, figures=FIGURES, limits_from=LIMITS_FROM, grid_order=GRID_ORDER, histograms=HISTOGRAMS,
         out_dir=OUT_DIR):
    #a chain file used by two datasets is still read once per dataset: coarse_logu and coarse_unif differ
    #(thinning vs importance resampling)
    chains = [load(name) for name in selected]
    names = [DATASETS[name][0] for name in selected]
    colors = [DATASETS[name][4] for name in selected]

    #shared axes: log10 where coarse_logu has a log-uniform prior (its sidecar: jeffreys parameters)
    log_keys = [row['key'] for row in sidecar_parameters(COARSE_FILE)
                if row.get('free') and (row.get('prior') or [None])[0] == 'jeffreys']
    table = chains[0]['table']
    labels, titles, scale = cm.maxij1543_labels_scales(table)
    param_sets = cm.maxij1543_param_sets(table)

    #best-fit markers: one per chain file, named after its configuration's tables
    bestfit_names = ['fine zone-1 table' if DATASETS[name][1] == FINE_FILE else 'coarse tables' for name in selected]

    grid_layers = None if grid_order is None else [list(selected).index(name) for name in grid_order
                                                   if name in selected]

    tag = '_'.join(selected) + ('' if grid_order is None else '_grid')
    os.makedirs(out_dir, exist_ok=True)
    for select, backend in figures:
        print('figure %s (%s)' % (select, backend), flush=True)
        figs, _ = cm.corner_chains(chains, names, params=param_sets[select], colors=colors, labels=labels,
                                   titles=titles, scale=scale, log=log_keys,
                                   limits_from=list(selected).index(limits_from) if limits_from in selected else None,
                                   bestfit_names=bestfit_names, backend=backend,
                                   table_grids=[TABLES[name] for name in selected], grid_layers=grid_layers,
                                   panel_size=1.6 if len(param_sets[select]) > 8 else 2.2,
                                   save=os.path.join(out_dir, 'MAXIJ1543_compare_%s_%s' % (tag, select)))
        for fig, _ in figs.values():
            plt.close(fig)
    if histograms is not None:
        print('histograms of %s' % histograms, flush=True)
        cm.composite_histograms(chains, names, params=param_sets[histograms], colors=colors, labels=labels,
                                titles=titles, scale=scale, log=log_keys,
                                limits_from=list(selected).index(limits_from) if limits_from in selected else None,
                                bestfit_names=bestfit_names, table_grids=[TABLES[name] for name in selected],
                                grid_layers=grid_layers,
                                save=os.path.join(out_dir, 'histograms', 'MAXIJ1543_compare_%s_hist' % tag))
    print('figures in %s' % out_dir)


if __name__ == '__main__':
    main()
