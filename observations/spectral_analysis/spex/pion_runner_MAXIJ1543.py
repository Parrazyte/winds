"""
Created by Claude Code, model Opus 5.5 (claude-opus-5-5), 2026-10-28.

Reproduction of R. Tomaru's MAXI J1543-564 pion tables (photo/pion/pionabsMAXIJ1543.fits and
pionemitMAXIJ1543.fits, May 2026) with pion_tools, before using the same tools for the off-node
check and the local fine zone-1 grid (later sections). The existing tables are only read.

Setup inferred from the tables, the SED and Ryota's emails (no setup is recorded in the tables):
    input       SED_cont_MAXIJ1543_scaled_8Msun.txt (0.01-997.7 keV, ph/s/keV despite its header,
                8.85e37 erg/s): the abs table is 0 in the last 10 bins, where the SED is not defined
    grid        rlogxi 1-6 (26, linear), Nh/1.0e22 0.01-1000 (26, log), v_rms 3-3000 km/s (16, log),
                65536 log bins over 1e-3-1e3 keV (the egrid of Ryota's make_pion_mtable.py)
    abs         output / input with omeg 1e-8 (Ryota, 2026-07-22), fcov 1
    emit        emission only, fcov 0, omeg 1, in photons per bin per erg/s of input luminosity over
                the whole energy grid: with 0.01-100 keV (the band of the 1.73e-10 norm) the first
                tests were 0.28% above the table, the ratio L(grid) / L(0.01-100 keV) = 1.0027
    density     HDEN_REPRO below: hden 1 (1e14 cm^-3). Ryota wrote "n_p = 1e-14 cm^-3" (2026-07-22),
                which is also the SPEX default hden = 1e-14 (1 cm^-3); the two only differ on
                density-sensitive lines (Fe XXII ~1.05 keV): 'density_check'
    SPEX        3.08.03 (Ryota used 3.08.01 for MAXI J1744; 3.08.03 fixed the file-model
                interpolation)
    abundances  SPEX default (Lodders et al. 2009) with all 30 pion elements at 1: with the pion
                default (P, Cl, Ti, V, Cr, Mn, Co... at 0) the first test (2026-10-28, run
                repro_J1543_hden1e00) missed the Cr, Mn, Co, Ti, V, P, Cl lines of the tables

WHAT selects the run:
    'single_point'   the zone-1 node (log xi 4.8, N_H 10, v_rms 119.43): compute and compare
    'multi_point'    POINTS (14 nodes across the grid): compute and compare
    'compare'        only the comparisons, for the points of POINTS already computed
    'density_check'  the Fe XXII node of POINTS at hden 1e-14 and 1 (two run directories)
    'off_node'       zone-1 off-node check: exact pion at OFF_XI x OFF_V (N_H = NH_ZONE1) and the table
                     nodes around them, then compare_off_node
    'off_node_compare'  only compare_off_node
    'off_node_zone3' zone-3 off-node check: exact pion transmission on a 5 x 5 (log xi, v_rms) block in
                     each of the two zone-3 modes (ZONE3_OFF, SPEX 3.08.1), then compare_off_node_zone3
                     (about 20-30 min; the number of SPEX processes follows the available memory)
    'off_node_zone3_compare'  only compare_off_node_zone3
    'zone1_fine_table'  write the XSPEC mtable of the zone1_fine run (in its run directory)
    'reduced_tables'  copies of the three tables with full resolution only in 1.5-12 keV (6.5x smaller)
    'zone1_fine'     the local fine zone-1 grid FINE_GRID (transmission only), coarse sub-grid first
                     (fine_points_order), restarted automatically after a crash. Needs SPEX 3.08.1:
                     start the console (or PyCharm) with SPEX90, PYTHONPATH and LD_LIBRARY_PATH
                     pointing to SPEX-3.08.1 (its spexdist.sh). Can be stopped at any time and run
                     again: finished points are kept (about 29 h for the 21525 points on 5 workers)
Each run is in its own subdirectory of RUNS_DIR; the comparison plots and statistics go in its
compare/ subdirectory.

Results (2026-10-28):
    single_point, multi_point (14 nodes): abs agrees to ~1e-5 for log xi >= 4 except just below the
        H/He-like edges (Fe XXV 8.80 keV, Fe XXVI 9.27 keV: up to a few 10% in single bins, likely the
        3.08.03 edge-smoothing fix); at log xi 2-3.4 single lines differ by a few to ~30%. emit agrees
        to ~1% (medians) at high xi, lines within a few %; at low xi single lines differ by factors
        0.3-5 (SPEX version, presumably). Time per point 23-80 s at log xi >= 3.4, 160-370 s below,
        3.05 GB per worker.
"""

import os
import sys
import json

import numpy as np

SPEX_DIR = '/home/parrazyte/Documents/Work/Scripts/Python/winds/observations/spectral_analysis/spex'
sys.path.insert(0, SPEX_DIR)

from astropy.io import fits

from pion_tools import (grid_param, make_setup, compute_pion_grid, read_setup, point_file, point_done,
                        grid_values, grid_shape, check_grid_against_table, read_table_energies, table_spectrum,
                        compare_spectra, plot_comparison, multilinear_weights, table_interp, grid_interp,
                        read_response, fold_spectrum, spex_version, grid_to_xspec_table,
                        reduce_table_energies)

SOURCE_DIR = '/run/media/parrazyte/crucial_SSD/Observ/BHLMXB/XRISM/MAXIJ1543-564'
SED_FILE = os.path.join(SOURCE_DIR, 'common_fit', 'SED_cont_MAXIJ1543_scaled_8Msun.txt')
#Ryota's tables, read only
REF_TABLES = {'abs': os.path.join(SOURCE_DIR, 'photo', 'pion', 'pionabsMAXIJ1543.fits'),
              'emit': os.path.join(SOURCE_DIR, 'photo', 'pion', 'pionemitMAXIJ1543.fits')}
RUNS_DIR = os.path.join(SOURCE_DIR, 'photo', 'pion_runs')

#the first command-line argument, if any, replaces it
WHAT = 'zone1_fine'
#processes for the multi-point runs: 3.05 GB per SPEX session (measured), 29 GB of RAM (about 21 GB
#free with the usual desktop), 12 physical cores. Threads per process: 4 was not faster than 1 for
#one pion point (2026-10-28)
N_WORKERS = 6
OMP_THREADS = 1

#grid of Ryota's tables (checked against both tables below)
GRID = [grid_param('rlogxi', 'xi', 'xil', np.linspace(1., 6., 26), method=0, initial=4.0, delta=0.1),
        grid_param('Nh/1.0e22', 'nh', 'nh', np.logspace(-2., 3., 26), method=1, initial=10.0, delta=0.1,
                   spex_factor=0.01),
        grid_param('v_rms [km/s]', 'v', 'v', 3. * np.logspace(0., 3., 16), method=1, initial=200.0,
                   delta=10.0)]
#pion hden of the reproduction run, in units of 1e14 cm^-3 (see the docstring)
HDEN_REPRO = 1.0
#pion abundances of all elements H-Zn (relative to Lodders et al. 2009)
ELEMENT_ABUNDANCES = {z: 1.0 for z in range(1, 31)}


def repro_setup(hden, grid=GRID, outputs=('abs', 'emit')):
    return make_setup(grid, SED_FILE, hden=hden, omeg_abs=1e-8, fcov_abs=1.0, omeg_emit=1.0, dist_kpc=8.0,
                      egrid=(1e-3, 1e3, 65536, True), outputs=outputs,
                      element_abundances=ELEMENT_ABUNDANCES, emit_band_keV=(1e-3, 1e3))


def run_dir_for(hden):
    #e.g. repro_J1543_allZ_Lgrid_hden1e00 (Lgrid: emission normalised by the whole-grid luminosity), with
    #a _spex<version> suffix for SPEX versions other than 3.08.3 (the SPEX of $SPEX90: to use another
    #version, start Python with SPEX90, PYTHONPATH and LD_LIBRARY_PATH pointing to its installation)
    name = 'repro_J1543_allZ_Lgrid_hden' + ('%.0e' % hden).replace('+', '')
    if spex_version() != '3.08.3':
        name += '_spex' + spex_version()
    return os.path.join(RUNS_DIR, name)


#test nodes (indices in rlogxi, Nh, v_rms), spread over the grid
POINTS = {'zone1': (19, 15, 8),            #log xi 4.8, N_H 10, v 119: the zone-1 node
          'corner_low': (0, 0, 0),         #1.0, 0.01, 3
          'corner_high': (25, 25, 15),     #6.0, 1000, 3000
          'highxi_thin': (25, 0, 0),       #6.0, 0.01, 3
          'lowxi_thick': (0, 25, 15),      #1.0, 1000, 3000
          'lowxi': (5, 10, 3),             #2.0, 1, 12
          'FeXXII': (8, 15, 8),            #2.6, 10, 119: Fe XXII metastable lines ~1.05 keV
          'midxi_thick': (12, 20, 5),      #3.4, 100, 30
          'midxi_thin': (15, 5, 12),       #4.0, 0.1, 754
          'zone_like_1': (17, 18, 10),     #4.4, 39.8, 300
          'highxi_thick': (20, 22, 2),     #5.0, 251, 7.5
          'zone_like_2': (22, 12, 6),      #5.4, 1.58, 47.5
          'highxi_mid': (24, 8, 14),       #5.8, 0.40, 1892
          'lowmid_thick': (10, 25, 0)}     #3.0, 1000, 3

#comparison bands (keV) and the band where each kind is plotted in log y
BANDS = {'0.3-30 keV': (0.3, 30.), 'Fe XXII 1.0-1.1 keV': (1.0, 1.1), 'Fe K 6.4-7.2 keV': (6.4, 7.2),
         '10-100 keV': (10., 100.)}
PLOT_BANDS = {'0.3-30 keV': (0.3, 30.), 'Fe XXII 1.0-1.1 keV': (1.0, 1.1), 'Fe K 6.4-7.2 keV': (6.4, 7.2)}


def compare_points(run_dir, names):
    """Compare the computed spectra of the POINTS names with the reference tables: statistics
    printed and saved in compare/stats.json, one plot per point and kind in compare/."""
    setup = read_setup(run_dir)
    out_dir = os.path.join(run_dir, 'compare')
    os.makedirs(out_dir, exist_ok=True)
    lo, hi = np.load(os.path.join(run_dir, 'energies.npy'))
    for kind in setup['outputs']:
        lo_ref, hi_ref = read_table_energies(REF_TABLES[kind])
        if not (np.allclose(lo, lo_ref, rtol=1e-6) and np.allclose(hi, hi_ref, rtol=1e-6)):
            raise RuntimeError('energy grid differs from the one of %s' % REF_TABLES[kind])
    path_stats = os.path.join(out_dir, 'stats.json')
    all_stats = json.load(open(path_stats)) if os.path.exists(path_stats) else {}
    for name in names:
        idx = POINTS[name]
        if not point_done(run_dir, setup, idx):
            print('%s %s not computed, skipped' % (name, idx))
            continue
        values = grid_values(setup, idx)
        for kind in setup['outputs']:
            new = np.load(point_file(run_dir, setup, kind, idx)).astype(float)
            ref = table_spectrum(REF_TABLES[kind], values)
            stats = compare_spectra(lo, hi, new, ref, BANDS)
            all_stats['%s %s' % (name, kind)] = {'idx': idx, 'values': values, 'bands': stats}
            print('%-13s %-4s logxi %.1f Nh %.3g v %.4g' % (name, kind, *values))
            for band, st in stats.items():
                if st['n'] == 0:
                    print('    %-20s no bin above the floor' % band)
                    continue
                print('    %-20s n %6d (masked %5d)  median %.6f  p01 %.6f  p99 %.6f  max|r-1| %.3g at %.4f keV'
                      % (band, st['n'], st['n_masked'], st['median'], st['p01'], st['p99'], st['max_dev'],
                         st['e_max_dev']))
            plot_comparison(lo, hi, new, ref, PLOT_BANDS,
                            '%s %s: log xi %.1f, N_H %.3g e22, v_rms %.4g km/s' % (name, kind, *values),
                            os.path.join(out_dir, '%s_%s.png' % (kind, name)), log_y=(kind == 'emit'))
    with open(path_stats, 'w') as f:
        json.dump(all_stats, f, indent=1)


# ======================================================
# Off-node check of zone 1
# ======================================================
#zone 1 (pion_abs_3) of the final long chain, uniform priors on Omega and the v_rms
#(posterior_remarks_MAXIJ1543.py, 2026-10-29): median N_H 7.26e22 and Omega/4pi 0.75; two modes at
#(log xi, v_rms) = (4.70, 113 km/s) and (4.90, 145 km/s), split at log xi 4.793 (table node 4.8)
NH_ZONE1 = 7.26
OMEGA_ZONE1 = 0.75
#exact pion points across the cells on both sides of the log xi 4.8 and v_rms 119.4 km/s nodes
OFF_XI = [4.7, 4.75, 4.8, 4.85, 4.9]
OFF_V = [95., 110., GRID[2]['values'][8], 130., 150.]
OFF_GRID = [grid_param('rlogxi', 'xi', 'xil', OFF_XI, method=0, initial=4.8, delta=0.1),
            grid_param('Nh/1.0e22', 'nh', 'nh', [NH_ZONE1], method=1, initial=NH_ZONE1, delta=0.1,
                       spex_factor=0.01),
            grid_param('v_rms [km/s]', 'v', 'v', OFF_V, method=1, initial=119.4, delta=10.0)]
OFF_RUN_DIR = os.path.join(RUNS_DIR, 'offnode_zone1_NH7.26')
#Resolve data and response of the fits (photo/pion copies, the ones the xcm files load)
FIT_DIR = os.path.join(SOURCE_DIR, 'photo', 'pion')
RSL_STEM = 'xa902003010rsl_p0px1000_cl_RTS_pixel_branch_filter_grade_0and1_rmf_evtbase_2_12_0_05_60000_comb'
RSL_RMF = os.path.join(FIT_DIR, RSL_STEM + '.rmf')
RSL_ARF = os.path.join(FIT_DIR, RSL_STEM + '_POINT.arf')
RSL_PHA = os.path.join(FIT_DIR, 'xa902003010rsl_p0px1000_cl_RTS_pixel_branch_filter_grade_0to1_sp.ds')
#channel bands of the folded comparison: Fe K and the fit band (ignore 1-4000, 20000-60000)
FOLD_BANDS = {'Fe K 6.0-7.2 keV': (6.0, 7.2), 'fit band 2-10 keV': (2.0, 10.0)}


def off_node_table_nodes():
    """Indices (in GRID) of the table nodes around every off-node point."""
    nodes = []
    for xi in OFF_XI:
        for v in OFF_V:
            nodes += [idx for idx, _ in multilinear_weights([p['values'] for p in GRID],
                                                            [p['method'] for p in GRID], [xi, NH_ZONE1, v])]
    return list(dict.fromkeys(nodes))


def compare_off_node():
    """Exact pion (OFF_RUN_DIR) against the table interpolation at the same parameters, unfolded and
    folded through the Resolve response, for zone 1 alone on the input SED: abs only, and abs +
    Omega x emission (OMEGA_ZONE1). Two interpolations: of our own nodes (run_dir_for(HDEN_REPRO), same
    SPEX version: pure interpolation error) and of Ryota's tables (what the fits use).

    Folded comparison: the folded exact model is scaled to the data counts in the Fe K band, and
    each channel difference is divided by the Poisson sigma of the exact model counts. The sum of
    their squares is the chi^2 (about the C-stat) the data would add if the true spectrum were the
    exact one and the model the interpolated one at the same parameters, without refitting (a refit
    can absorb part of it by moving the parameters).

    Prints one line per point, saves compare/off_node_stats.json, a map of the Fe K chi^2 over
    (log xi, v_rms) and, per point, the folded Fe K counts and residuals."""
    from matplotlib.figure import Figure
    setup = read_setup(OFF_RUN_DIR)
    repro_dir = run_dir_for(HDEN_REPRO)
    out_dir = os.path.join(OFF_RUN_DIR, 'compare')
    os.makedirs(out_dir, exist_ok=True)
    lo, hi = np.load(os.path.join(OFF_RUN_DIR, 'energies.npy'))
    if not np.array_equal(np.load(os.path.join(repro_dir, 'energies.npy')), np.array([lo, hi])):
        raise RuntimeError('energy grids of %s and %s differ' % (OFF_RUN_DIR, repro_dir))
    #input continuum in photons per bin per erg/s of input luminosity: the unit of the emission
    with open(os.path.join(OFF_RUN_DIR, 'input_info.json')) as f:
        l_irr = json.load(f)['L_irr_erg_s']
    cont = np.load(os.path.join(OFF_RUN_DIR, 'input.npy')) * (hi - lo) / l_irr

    resp = read_response(RSL_RMF, RSL_ARF, (1.8, 10.5))
    ch_e = 0.5 * (resp['ch_lo'] + resp['ch_hi'])
    with fits.open(RSL_PHA) as h:
        data_counts = np.array(h['SPECTRUM'].data['COUNTS'], dtype=float)
    band_ch = {b: (ch_e >= e0) & (ch_e < e1) for b, (e0, e1) in FOLD_BANDS.items()}
    fek = band_ch['Fe K 6.0-7.2 keV']

    stats = {}
    shape = grid_shape(setup)
    chi2_map = {(lab, il): np.zeros((len(OFF_XI), len(OFF_V))) for lab in ('abs', 'abs+emit')
                for il in ('own nodes', 'Ryota table')}
    print('%-5s %-7s | %-9s | %-26s | %-26s | %s' % ('logxi', 'v_rms', 'model', 'own nodes: chi2 FeK/2-10',
                                                      'Ryota table: chi2 FeK/2-10', 'max|z| FeK own/Ryota'))
    for idx in np.ndindex(*shape):
        values = grid_values(setup, idx)
        exact = {k: np.load(point_file(OFF_RUN_DIR, setup, k, idx)).astype(float) for k in ('abs', 'emit')}
        interp = {'own nodes': {k: grid_interp(repro_dir, k, values)[0] for k in ('abs', 'emit')},
                  'Ryota table': {k: table_interp(REF_TABLES[k], values) for k in ('abs', 'emit')}}
        key = 'logxi %.2f v %.1f' % (values[0], values[2])
        stats[key] = {'values': values}
        for lab, omega in (('abs', 0.), ('abs+emit', OMEGA_ZONE1)):
            f_exact = fold_spectrum(resp, lo, hi, cont * exact['abs'] + omega * exact['emit'])
            scale = data_counts[fek].sum() / f_exact[fek].sum()
            m_exact = f_exact * scale
            sig = np.sqrt(np.maximum(m_exact, 1e-30))
            res = {}
            for il, sp in interp.items():
                m_int = fold_spectrum(resp, lo, hi, cont * sp['abs'] + omega * sp['emit']) * scale
                z = (m_int - m_exact) / sig
                unf = compare_spectra(lo, hi, sp['abs'], exact['abs'], {'Fe K': (6.0, 7.2)})['Fe K']
                res[il] = {'z': z, 'unfolded_abs_max_dev_FeK': unf['max_dev']}
                for b, m in band_ch.items():
                    res[il]['chi2 ' + b] = float(np.sum(z[m] ** 2))
                    res[il]['max|z| ' + b] = float(np.abs(z[m]).max())
                    res[il]['e_max|z| ' + b] = float(ch_e[m][np.argmax(np.abs(z[m]))])
                chi2_map[(lab, il)][idx[0], idx[2]] = res[il]['chi2 Fe K 6.0-7.2 keV']
            stats[key][lab] = {il: {k: v for k, v in r.items() if k != 'z'} for il, r in res.items()}
            print('%-5.2f %-7.1f | %-9s | %10.1f / %-13.1f | %10.1f / %-13.1f | %.2f / %.2f'
                  % (values[0], values[2], lab, res['own nodes']['chi2 Fe K 6.0-7.2 keV'],
                     res['own nodes']['chi2 fit band 2-10 keV'], res['Ryota table']['chi2 Fe K 6.0-7.2 keV'],
                     res['Ryota table']['chi2 fit band 2-10 keV'], res['own nodes']['max|z| Fe K 6.0-7.2 keV'],
                     res['Ryota table']['max|z| Fe K 6.0-7.2 keV']))
            if lab == 'abs+emit':
                fig = Figure(figsize=(12, 6))
                ax, axr = fig.subplots(2, 1, sharex=True, gridspec_kw={'height_ratios': [2, 1]})
                ax.step(ch_e[fek], m_exact[fek], where='mid', color='black', lw=0.7, label='exact pion')
                for il, col in (('own nodes', 'red'), ('Ryota table', 'tab:blue')):
                    m_int = m_exact + res[il]['z'] * sig
                    ax.step(ch_e[fek], m_int[fek], where='mid', color=col, lw=0.7, ls='--',
                            label='interpolated, ' + il)
                    axr.step(ch_e[fek], res[il]['z'][fek], where='mid', color=col, lw=0.7)
                axr.axhline(0, color='grey', lw=0.6)
                ax.set_ylabel('counts per 0.5 eV channel')
                axr.set_ylabel('(interp - exact) / sigma')
                axr.set_xlabel('E (keV)')
                ax.legend()
                ax.set_title('zone 1 abs + %.2f emission, log xi %.2f, N_H %.2f e22, v_rms %.1f km/s, folded'
                             % (omega, *values))
                fig.tight_layout()
                fig.savefig(os.path.join(out_dir, 'folded_FeK_logxi%.2f_v%.1f.png' % (values[0], values[2])),
                            dpi=130)

    with open(os.path.join(out_dir, 'off_node_stats.json'), 'w') as f:
        json.dump(stats, f, indent=1)
    fig = Figure(figsize=(11, 9))
    axes = fig.subplots(2, 2)
    for ax, ((lab, il), chi2) in zip(axes.ravel(), chi2_map.items()):
        im = ax.imshow(chi2.T, origin='lower', cmap='viridis')
        for i in range(len(OFF_XI)):
            for j in range(len(OFF_V)):
                ax.text(i, j, '%.1f' % chi2[i, j], ha='center', va='center', color='white', fontsize=8)
        ax.set_xticks(range(len(OFF_XI)), ['%.2f' % x for x in OFF_XI])
        ax.set_yticks(range(len(OFF_V)), ['%.1f' % v for v in OFF_V])
        ax.set_xlabel('log xi (table node at 4.80)')
        ax.set_ylabel('v_rms km/s (table node at 119.4)')
        ax.set_title('%s, interpolation of %s' % (lab, il))
        fig.colorbar(im, ax=ax, label='chi2, Fe K 6.0-7.2 keV')
    fig.suptitle('Zone 1 off-node check: interpolated vs exact pion, folded, N_H %.2f e22' % NH_ZONE1)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'off_node_chi2_map.png'), dpi=130)


# ======================================================
# Off-node check of zone 3
# ======================================================
#zone 3 (pion_abs) in the fine zone-1 chain (reduced_tables/posterior/MAXIJ1543_3pion_fine_long.fits, 208126
#steps, discard 10000, uniform v_rms priors, 2026-11-04) has two modes, split at v_rms 100 km/s:
#    low  (0.66 of the samples): log xi 3.77 [3.60, 3.91], v_rms 16.5 [8.4, 26] km/s, N_H 0.77e22
#    high (0.34): log xi 3.40 [3.25, 3.56], v_rms 361 [268, 470] km/s, N_H 0.70e22, inside the 300-475 km/s cell
#Exact pion on 5 log xi x 5 v_rms points at the median N_H of each mode (between the N_H nodes 0.63 and 1),
#across the table cells of its 68% ranges: the nodes and the middles of the cells (log middle in v_rms).
#Transmission only, SPEX 3.08.1, which reproduces Ryota's abs table at its nodes to 1.4e-6: the exact
#spectra are compared with the interpolation of his table, what the fits use
_V_NODES = GRID[2]['values']                            #3, 4.75, 7.54, 11.9, 18.9, 30, ..., 300, 475.5
ZONE3_OFF = {'low': dict(nh=0.77, xi=[3.6, 3.65, 3.7, 3.75, 3.8],
                         v=[np.sqrt(_V_NODES[2] * _V_NODES[3]), _V_NODES[3], np.sqrt(_V_NODES[3] * _V_NODES[4]),
                            _V_NODES[4], np.sqrt(_V_NODES[4] * _V_NODES[5])]),
             'high': dict(nh=0.70, xi=[3.3, 3.35, 3.4, 3.45, 3.5],
                          v=[_V_NODES[10], 340., np.sqrt(_V_NODES[10] * _V_NODES[11]), 420., _V_NODES[11]])}
#disjoint channel bands covering the fit band: zone 3's lines are mostly in 2-4 keV (Si XIV, S XV-XVI,
#Ar XVII-XVIII) and in Fe K (Fe XXV)
ZONE3_BANDS = {'2.0-4.0 keV': (2.0, 4.0), '4.0-6.0 keV': (4.0, 6.0), 'Fe K 6.0-7.2 keV': (6.0, 7.2),
               '7.2-10 keV': (7.2, 10.0)}
#SPEX processes: 3.05 GB each (measured); started only if the available memory keeps this margin
ZONE3_MEM_MARGIN_GB = 5.


def zone3_off_grid(block):
    par = ZONE3_OFF[block]
    return [grid_param('rlogxi', 'xi', 'xil', par['xi'], method=0, initial=par['xi'][2], delta=0.1),
            grid_param('Nh/1.0e22', 'nh', 'nh', [par['nh']], method=1, initial=par['nh'], delta=0.1,
                       spex_factor=0.01),
            grid_param('v_rms [km/s]', 'v', 'v', par['v'], method=1, initial=par['v'][2], delta=10.0)]


def zone3_off_run_dir(block):
    return os.path.join(RUNS_DIR, 'offnode_zone3_%s_NH%.2f_spex%s' % (block, ZONE3_OFF[block]['nh'], spex_version()))


def require_spex(version):
    """Stops unless $SPEX90 is SPEX <version> and no other SPEX is in PYTHONPATH or LD_LIBRARY_PATH."""
    spex_root = os.path.realpath(os.environ['SPEX90'])
    other = [p for var in ('PYTHONPATH', 'LD_LIBRARY_PATH') for p in os.environ.get(var, '').split(':')
             if '/SPEX-' in p and not os.path.realpath(p).startswith(spex_root + os.sep)]
    if spex_version() != version or other:
        raise RuntimeError('SPEX90 is %s, other SPEX paths %s: start the console with the SPEX %s '
                           'environment only' % (os.environ.get('SPEX90'), other, version))


def workers_for_memory(n_max, gb_per_worker=3.05, margin_gb=ZONE3_MEM_MARGIN_GB):
    """Number of SPEX processes that fits in the available memory (MemAvailable) minus margin_gb."""
    with open('/proc/meminfo') as f:
        avail_gb = [int(line.split()[1]) for line in f if line.startswith('MemAvailable')][0] / 1024. ** 2
    n = int(min(n_max, (avail_gb - margin_gb) // gb_per_worker))
    if n < 1:
        raise RuntimeError('%.1f GB available: not enough for one SPEX process with a %.0f GB margin'
                           % (avail_gb, margin_gb))
    print('%.1f GB available: %d SPEX processes' % (avail_gb, n), flush=True)
    return n


def compare_off_node_zone3(block):
    """Exact pion transmission of zone 3 (zone3_off_run_dir(block)) against the interpolation of Ryota's
    abs table at the same parameters, applied to the input SED and folded through the Resolve response.

    The folded exact model is scaled to the data counts separately in each band of ZONE3_BANDS (a local
    normalisation standing for the observed continuum, which the SED alone does not reproduce: no ISM
    absorption, no other zones), and each channel difference is divided by the Poisson sigma of the
    scaled exact counts. The sum of the squares in a band is the chi^2 (about the C-stat) the data
    would add there if the true spectrum were the exact one and the model the interpolated one at the
    same parameters, without refitting. The total is the sum over the disjoint bands (2-10 keV).

    Prints one line per point, saves compare/off_node_stats.json, a map of the 2-10 keV and 2-4 keV
    chi^2 over (log xi, v_rms) and, per point, the folded counts and residuals in 2-4 keV and Fe K."""
    from matplotlib.figure import Figure
    run_dir = zone3_off_run_dir(block)
    par = ZONE3_OFF[block]
    setup = read_setup(run_dir)
    out_dir = os.path.join(run_dir, 'compare')
    os.makedirs(out_dir, exist_ok=True)
    lo, hi = np.load(os.path.join(run_dir, 'energies.npy'))
    lo_ref, hi_ref = read_table_energies(REF_TABLES['abs'])
    if not (np.allclose(lo, lo_ref, rtol=1e-6) and np.allclose(hi, hi_ref, rtol=1e-6)):
        raise RuntimeError('energy grid differs from the one of %s' % REF_TABLES['abs'])
    with open(os.path.join(run_dir, 'input_info.json')) as f:
        l_irr = json.load(f)['L_irr_erg_s']
    cont = np.load(os.path.join(run_dir, 'input.npy')) * (hi - lo) / l_irr

    resp = read_response(RSL_RMF, RSL_ARF, (1.8, 10.5))
    ch_e = 0.5 * (resp['ch_lo'] + resp['ch_hi'])
    with fits.open(RSL_PHA) as h:
        data_counts = np.array(h['SPECTRUM'].data['COUNTS'], dtype=float)
    band_ch = {b: (ch_e >= e0) & (ch_e < e1) for b, (e0, e1) in ZONE3_BANDS.items()}

    stats = {}
    chi2_map = {lab: np.zeros((len(par['xi']), len(par['v']))) for lab in ('2-10 keV', '2.0-4.0 keV')}
    print('== zone 3 %s mode, N_H %.2f e22: chi2 of the interpolated table vs exact pion, folded, no refit'
          % (block, par['nh']))
    print('%-5s %-6s | %s | %-8s | %s' % ('logxi', 'v_rms', ' '.join('%-16s' % b for b in ZONE3_BANDS), '2-10 keV',
                                          'max|z| (keV) | unfolded max|interp/exact-1| 2-10 keV'))
    for idx in np.ndindex(*grid_shape(setup)):
        values = grid_values(setup, idx)
        exact = np.load(point_file(run_dir, setup, 'abs', idx)).astype(float)
        interp = table_interp(REF_TABLES['abs'], values)
        f_exact = fold_spectrum(resp, lo, hi, cont * exact)
        f_int = fold_spectrum(resp, lo, hi, cont * interp)
        z = np.zeros_like(f_exact)
        m_exact = np.zeros_like(f_exact)
        res = {}
        for b, m in band_ch.items():
            scale = data_counts[m].sum() / f_exact[m].sum()
            m_exact[m] = f_exact[m] * scale
            z[m] = (f_int[m] - f_exact[m]) * scale / np.sqrt(np.maximum(m_exact[m], 1e-30))
            res['chi2 ' + b] = float(np.sum(z[m] ** 2))
        in_fit = np.any(list(band_ch.values()), axis=0)
        res['chi2 2-10 keV'] = float(np.sum(z[in_fit] ** 2))
        res['max|z|'] = float(np.abs(z[in_fit]).max())
        res['e_max|z|'] = float(ch_e[in_fit][np.argmax(np.abs(z[in_fit]))])
        unf = compare_spectra(lo, hi, interp, exact, {'2-10 keV': (2.0, 10.0)})['2-10 keV']
        res['unfolded max|ratio-1| 2-10 keV'] = unf['max_dev']
        res['unfolded e_max 2-10 keV'] = unf['e_max_dev']
        stats['logxi %.2f v %.1f' % (values[0], values[2])] = {'values': values, **res}
        chi2_map['2-10 keV'][idx[0], idx[2]] = res['chi2 2-10 keV']
        chi2_map['2.0-4.0 keV'][idx[0], idx[2]] = res['chi2 2.0-4.0 keV']
        print('%-5.2f %-6.1f | %s | %-8.2f | %5.2f (%.3f) | %.3g at %.3f keV'
              % (values[0], values[2], ' '.join('%-16.2f' % res['chi2 ' + b] for b in ZONE3_BANDS),
                 res['chi2 2-10 keV'], res['max|z|'], res['e_max|z|'], unf['max_dev'], unf['e_max_dev']))

        fig = Figure(figsize=(14, 6))
        axes = fig.subplots(2, 2, sharex='col', gridspec_kw={'height_ratios': [2, 1]})
        for col, b in enumerate(('2.0-4.0 keV', 'Fe K 6.0-7.2 keV')):
            m = band_ch[b]
            ax, axr = axes[0, col], axes[1, col]
            ax.step(ch_e[m], m_exact[m], where='mid', color='black', lw=0.6, label='exact pion')
            ax.step(ch_e[m], m_exact[m] + z[m] * np.sqrt(np.maximum(m_exact[m], 1e-30)), where='mid',
                    color='tab:blue', lw=0.6, ls='--', label='interpolated table')
            axr.step(ch_e[m], z[m], where='mid', color='tab:blue', lw=0.6)
            axr.axhline(0, color='grey', lw=0.6)
            ax.set_title('%s: chi2 %.2f' % (b, res['chi2 ' + b]))
            axr.set_xlabel('E (keV)')
        axes[0, 0].set_ylabel('counts per 0.5 eV channel')
        axes[1, 0].set_ylabel('(interp - exact) / sigma')
        axes[0, 0].legend()
        fig.suptitle('zone 3 %s mode: log xi %.2f, N_H %.2f e22, v_rms %.1f km/s, folded, scaled to the data per band'
                     % (block, *values))
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, 'folded_logxi%.2f_v%.1f.png' % (values[0], values[2])), dpi=110)

    with open(os.path.join(out_dir, 'off_node_stats.json'), 'w') as f:
        json.dump(stats, f, indent=1)
    fig = Figure(figsize=(12, 5))
    for ax, (lab, chi2) in zip(fig.subplots(1, 2), chi2_map.items()):
        im = ax.imshow(chi2.T, origin='lower', cmap='viridis')
        for i in range(len(par['xi'])):
            for j in range(len(par['v'])):
                ax.text(i, j, '%.1f' % chi2[i, j], ha='center', va='center', color='white', fontsize=8)
        ax.set_xticks(range(len(par['xi'])), ['%.2f' % x for x in par['xi']])
        ax.set_yticks(range(len(par['v'])), ['%.1f' % v for v in par['v']])
        ax.set_xlabel('log xi (table nodes every 0.2)')
        ax.set_ylabel('v_rms km/s (table nodes every 0.2 dex)')
        ax.set_title('chi2 %s' % lab)
        fig.colorbar(im, ax=ax)
    fig.suptitle('Zone 3 off-node check, %s mode: interpolated table vs exact pion, folded, N_H %.2f e22'
                 % (block, par['nh']))
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'off_node_chi2_map.png'), dpi=130)


# ======================================================
# Local fine grid of zone 1
# ======================================================
#edges on nodes of Ryota's grid, beyond the zone-1 posterior of the final chain (0.05-99.95% quantiles,
#uniform and log-uniform priors, 2026-10-31: log xi 4.37-5.14, N_H 3.6-13.7, v_rms 63-203 km/s; extreme
#samples 4.24-5.29, 2.95-17.4, 40-249). Steps 0.05 in log xi, 0.05 dex in N_H, 0.02 dex in v_rms: Ryota's
#nodes inside the box are nodes of this grid too (with SPEX 3.08.1 they reproduce his rows)
FINE_GRID = [grid_param('rlogxi', 'xi', 'xil', np.linspace(4.2, 5.4, 25), method=0, initial=4.8, delta=0.05),
             grid_param('Nh/1.0e22', 'nh', 'nh', 10. ** np.linspace(0.4, 1.4, 21), method=1, initial=7.0,
                        delta=0.1, spex_factor=0.01),
             grid_param('v_rms [km/s]', 'v', 'v', 3. * 10. ** np.linspace(1.2, 2.0, 41), method=1, initial=130.,
                        delta=5.0)]
#transmission only: SPEX 3.08.1 reproduces Ryota's abs table but not his emission table
FINE_OUTPUTS = ('abs',)
#processes of the fine-grid run (about 3 GB each, with PyCharm and the desktop open)
N_WORKERS_FINE = 7
FINE_RUN_DIR = os.path.join(RUNS_DIR, 'zone1_fine_J1543_spex' + spex_version())


def fine_points_order():
    """All FINE_GRID points, the sub-grid of every other node on each axis first (steps 0.1, 0.1 dex,
    0.04 dex: 13 x 11 x 21 = 3003 points, a complete coarser table if the run stops early), then the rest."""
    points = list(np.ndindex(*[len(p['values']) for p in FINE_GRID]))
    coarse = [p for p in points if all(i % 2 == 0 for i in p)]
    return coarse + [p for p in points if any(i % 2 for i in p)]


if __name__ == '__main__':
    setup = repro_setup(HDEN_REPRO)
    run_dir = run_dir_for(HDEN_REPRO)
    for path in REF_TABLES.values():
        check_grid_against_table(setup, path)

    if WHAT == 'single_point':
        compute_pion_grid(setup, run_dir, points=[POINTS['zone1']], n_workers=1, omp_threads=OMP_THREADS)
        compare_points(run_dir, ['zone1'])

    elif WHAT == 'multi_point':
        compute_pion_grid(setup, run_dir, points=list(POINTS.values()), n_workers=N_WORKERS,
                          omp_threads=OMP_THREADS)
        compare_points(run_dir, list(POINTS))

    elif WHAT == 'compare':
        compare_points(run_dir, list(POINTS))

    elif WHAT == 'density_check':
        for hden in (1e-14, 1.):
            compute_pion_grid(repro_setup(hden), run_dir_for(hden), points=[POINTS['FeXXII']], n_workers=1,
                              omp_threads=OMP_THREADS)
            print('===== hden = %g (1e14 cm^-3)' % hden)
            compare_points(run_dir_for(hden), ['FeXXII'])

    elif WHAT in ('off_node', 'off_node_compare'):
        if WHAT == 'off_node':
            #table nodes around the points (for the interpolation of our own spectra), then the exact points
            compute_pion_grid(setup, run_dir, points=off_node_table_nodes(), n_workers=N_WORKERS,
                              omp_threads=OMP_THREADS)
            compute_pion_grid(repro_setup(HDEN_REPRO, OFF_GRID), OFF_RUN_DIR, n_workers=N_WORKERS,
                              omp_threads=OMP_THREADS)
        compare_off_node()

    elif WHAT in ('off_node_zone3', 'off_node_zone3_compare'):
        if WHAT == 'off_node_zone3':
            require_spex('3.08.1')
            for block in ZONE3_OFF:
                compute_pion_grid(repro_setup(HDEN_REPRO, zone3_off_grid(block), ('abs',)), zone3_off_run_dir(block),
                                  n_workers=workers_for_memory(N_WORKERS_FINE), omp_threads=OMP_THREADS, nice=10)
        for block in ZONE3_OFF:
            compare_off_node_zone3(block)

    elif WHAT == 'zone1_fine':
        import time
        require_spex('3.08.1')
        #a crash of a worker (SPEX error, killed process) stops the pool: start it again, up to 5 times
        for attempt in range(1, 6):
            try:
                compute_pion_grid(repro_setup(HDEN_REPRO, FINE_GRID, FINE_OUTPUTS), FINE_RUN_DIR,
                                  points=fine_points_order(), n_workers=N_WORKERS_FINE, omp_threads=OMP_THREADS,
                                  nice=10)
                break
            except Exception as err:
                print('attempt %d stopped by %r, restarting in 60 s' % (attempt, err), flush=True)
                time.sleep(60)

    elif WHAT == 'zone1_fine_table':
        #XSPEC mtable of the finished fine grid (written 2026-11-02 in 35 s, 5.6 GB; the assembly peaks at
        #22 GB of RAM). Checked: the 210 nodes shared with Ryota's grid reproduce his rows to < 8e-7, and
        #PyXspec gives the same spectra as table_interp (median 1e-9, max 4.5e-5 in transmission)
        grid_to_xspec_table(FINE_RUN_DIR, 'abs')

    elif WHAT == 'reduced_tables':
        #copies of Ryota's abs and emit tables and of the fine zone-1 table with full energy resolution
        #only in 1.5-12 keV (32 coarse bins below and above): 6.5x smaller, for the fits and chains on the
        #2-10 keV Resolve band. Checked 2026-11-02: in-band values identical; folded through the Resolve
        #response (0-30 keV) the 2-10 keV channels change by < 6e-4 (Ryota abs, opaque rows), 0 (emit),
        #7e-12 (fine); PyXspec models over 2-10 keV identical. Outside 1.5-12 keV they are coarse: use
        #the full tables for anything evaluated there (broadband fluxes, other instruments)
        out_dir = os.path.join(RUNS_DIR, 'reduced_tables')
        os.makedirs(out_dir, exist_ok=True)
        for src in (REF_TABLES['abs'], REF_TABLES['emit'],
                    os.path.join(FINE_RUN_DIR, os.path.basename(FINE_RUN_DIR) + '_abs.fits')):
            reduce_table_energies(src, os.path.join(out_dir, os.path.basename(src).replace('.fits', '_1.5-12keV.fits')))

    else:
        raise ValueError('unknown WHAT %s' % WHAT)
