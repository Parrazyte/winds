"""
Created by Claude Code, model Opus 5.5 (claude-opus-5-5), 2026-10-27.

MCMC chain of the empirical XRISM/Resolve model of MAXI J1543-564 (obsid 902003010):
TBabs(powerlaw + diskbb + absorption lines, most of them in vashift and in tied doublets), C-stat, with
the NXB model nxb1 on the second response. Running the whole file restores the xcm, checks its
structure, sets the prior ranges and checks the starting fit, then does the ONE run or check chosen by
WHAT below. Blocks that only read a finished chain (reassess, summary, corner) skip XSPEC entirely.

The frozen / free / tied choices are those of the xcm and are not changed here: D = 24 free parameters,
all in the source model. Every nxb1 parameter is frozen (the chain is conditional on the NXB model),
as are all line energies and the powerlaw index (3.5).

Priors (agreed with Maxime 2026-10-27; 'jeffreys' = uniform in ln(theta), 'cons' = uniform in theta).
The hard limits are the prior ranges, set in step 3:
    jeffreys  TBabs nH [0.1, 10], powerlaw norm [0.02, 2], diskbb norm [10, 1000]: scale parameters,
              all data-dominated (the range only bounds the walkers)
    cons      diskbb Tin [0.3, 3] keV
    cons      velocities: +-3000 km/s, except the 8.29 keV pair (54) +-1000 km/s: wider, its single
              free line (p60) could move onto the Fe XXVI Lyb energies (1550-1780 km/s away) and take
              the place of the weak Lyb doublet. The +3000 km/s edge of the broad Fe XXVI component
              (61) is kept as physical (nothing near 1500 km/s in the pion v_rms of zone 2)
    cons      widths [0, 0.025] keV, broad Fe XXVI component (63) [0, 0.05] keV. Uniform and not
              log-uniform: below the Resolve line spread (sigma ~2 eV) the width is unconstrained, and a
              log prior would put its mass there, depending on an arbitrary lower cut
    cons      absorption norms [-1e-3, 0]: absorption only, -1e-3 is far deeper than any line (the
              deepest, S XVI, is -5e-5 +- 1e-5). A line consistent with zero piles up at 0, which gives
              a one-sided limit. Not log-uniform: the range contains 0
Priors are keyed by global index: 'powerlaw.norm' or 'gaussian.norm' would also match components of
nxb1, and chain_runner refuses ambiguous names.

Known features of the posterior (fit covariance with all 24 parameters free, 2026-10-27): the broad Fe
XXVI component (61, 63, 64) is correlated at |r| 0.8-0.97 with the narrow Lya norms (7, 10) and their
width (6): the data fix the total Fe XXVI Lya absorption better than its split between the narrow and
broad components. Its norm is only 1.4 sigma from 0 in that approximation (3 sigma away with the other
parameters frozen). Expect a longer tau in that group, and look at the 'fe_broad' corner plot.

The xcm sets DISABLE_ANALYTIC_GRAD yes (finite-difference gradients). It only matters for the fits
(start check, run_chain's refit and the fit covariance that starts the gw walkers), not for the
likelihood the samplers evaluate. It is set again in step 1 so the file does not depend on it.

n_parallel > 1 crashes XSPEC inside IPython (e.g. the PyCharm Python console): run this file with a
plain python interpreter (chain_runner refuses otherwise).
"""

import itertools
import os
import subprocess
import sys

from matplotlib import colormaps
from matplotlib.colors import to_hex

POSTERIOR_DIR = '/home/parrazyte/Documents/Work/Scripts/Python/winds/observations/spectral_analysis/posterior'
sys.path.insert(0, POSTERIOR_DIR)

SP_DIR = '/run/media/parrazyte/crucial_SSD/Observ/BHLMXB/XRISM/MAXIJ1543-564/902003010_repro/analysis_tr/sp'
XCM = 'prefit_setup_MC.xcm'
OUT_DIR = os.path.join(SP_DIR, 'posterior')
PILOT = os.path.join(OUT_DIR, 'MAXIJ1543_empi_pilot.fits')
CHAIN_FILE = os.path.join(OUT_DIR, 'MAXIJ1543_empi_all_free.fits')
NEST_FILE = os.path.join(OUT_DIR, 'MAXIJ1543_empi_nest.fits')
CORNER_DIR = os.path.join(OUT_DIR, 'corner')

#WHAT TO RUN, one value. The XSPEC runs (setup, gw_*, nest) all do steps 1-4 first; the read-only ones
#(reassess, summary, corner, ew_check) skip them.
#    'setup'        steps 1-4 only, prints only: restores XCM, checks that the free parameters are FREE_KEYS,
#                   sets the prior ranges (LIMITS), refits and prints each free parameter with its distance to
#                   its limits in sigma (a posterior cut by its prior range shows up here)
#    'gw_pilot'     step 5: short test chain (100 steps per walker) into PILOT (.fits/.json): time per step,
#                   walker start ("gaussian fit" or the fallback), sticky walkers. Its tau is only a lower bound
#    'gw_prod'      step 6: production chain into CHAIN_FILE (30000 steps per walker + 2000 burn, seed 4027),
#                   started from the pilot sidecar. Refuses to overwrite an existing chain. Done 2026-10-28
#    'gw_continue'  step 7: appends CONTINUE_STEPS steps per walker to CHAIN_FILE (copy .bak_cont<k> made
#                   first), with CONTINUE_SEED: give every append a new seed. Only if the verdict is WARN
#                   after 'reassess'. 40000 steps take about 12 h (0.0224 s per walker-step, 48 walkers).
#                   Five appends done, chain converged (step 7 notes): not needed any more
#    'nest'         step 8: nested sampling into NEST_FILE, an independent check for modes gw would miss
#                   (e.g. the broad/narrow Fe XXVI split). Optional, never run on this model
#    'reassess'     step 9: diagnostics of CHAIN_FILE after dropping the first DISCARD steps per walker
#                   (R-hat, ESS, tau, burn, walker tau ratios), printed; an OK verdict is written to the sidecar.
#                   Rerun after any 'gw_continue'
#    'summary'      step 10: prints a posterior table of CHAIN_FILE: median, 68% interval, 90% one-sided bounds
#                   of the norms and widths, distance of the 0.5/99.5% quantiles to the prior limits
#    'corner'       step 11: corner plots of CORNER_FILE (CORNER_FIGURES: each zone, pairs of zones, unshifted
#                   lines, continuum, fe_broad, all, all_paper) into CORNER_DIR, in the zone colors; line norms
#                   as equivalent widths if CORNER_EW. One subprocess per figure
#    'ew_check'     step 12: the equivalent widths of the corner plots against XSPEC eqwidth, at the best fit
#                   and on EW_CHECK_SAMPLES samples of CORNER_FILE, printed (own process, own XSPEC session)
#    'table'        step 13: parameter table of the paper (tab:param_empi) into TABLE_DIR: chain quantiles and
#                   equivalent widths (own process), then in this XSPEC session at the best fit: C-stat/dof,
#                   2-10 keV flux on chain draws, Delta C-stat per line complex. Writes the JSONs, the .tex and
#                   a report of every number (table_empi_MAXIJ1543.py). About 15-30 min
#    'table_tex'    step 14: the .tex and report only, from the JSONs of 'table' (no XSPEC): to change the
#                   layout or TABLE_CONFIG without recomputing
#    'table_extra'  step 15: quantities beyond the table, 1 and 3 sigma (Maxime 2026-11-10): EW of every transition,
#                   EW ratios, narrow widths, broad-component velocity, with Monte-Carlo errors of the 3 sigma
#                   quantiles. Own process (EWs), into TABLE_DIR (JSON + report). About 2 min
WHAT = 'corner'

#gw: 48 walkers = 2D. Each half-ensemble is 24 proposals, split over min(n_parallel, 24) workers in
#rounds (XSPEC Chain.cxx): 12 workers = 2 even rounds. The machine has 12 physical cores.
WALKERS = 48
N_PARALLEL = 12
#post-run burn-in, in steps per walker, used by the read-only blocks: set it from 'reassess'
DISCARD = 5000

#source model keys (global indices, as in show param)
CONTINUUM_KEYS = (1, 3, 74, 75)
VELOCITY_KEYS = (4, 34, 54, 61)
WIDTH_KEYS = (6, 13, 36, 63)
NORM_KEYS = (7, 10, 14, 18, 26, 33, 37, 50, 60, 64, 70, 73)
FREE_KEYS = sorted(CONTINUUM_KEYS + VELOCITY_KEYS + WIDTH_KEYS + NORM_KEYS)
#components tagged 'absorber' in the sidecar (corner-plot groups): all the lines
LINE_COMPONENTS = ('vashift', 'gaussian')

#prior ranges = hard limits (soft limits set equal)
LIMITS = {1: (0.1, 10.), 3: (0.02, 2.), 74: (0.3, 3.), 75: (10., 1000.),
          4: (-3000., 3000.), 34: (-3000., 3000.), 61: (-3000., 3000.), 54: (-1000., 1000.),
          6: (0., 0.025), 13: (0., 0.025), 36: (0., 0.025), 63: (0., 0.05)}
LIMITS.update({key: (-1e-3, 0.) for key in NORM_KEYS})

PRIORS = {key: 'cons' for key in FREE_KEYS}
PRIORS.update({1: 'jeffreys', 3: 'jeffreys', 75: 'jeffreys'})

#rest energy (keV) used to show each width as a velocity: the widths are tied in keV, so the lines
#sharing one (e.g. 13: Fe XXV Hea, Heb, the 8.29 keV pair, 6.66 and 6.616 keV) differ in km/s
C_KMS = 299792.458
WIDTH_REF_KEV = {6: 6.9732, 13: 6.7004, 36: 2.6227, 63: 6.9732}

#axis labels (rest energies in keV; '2x' = the other line of the doublet is tied at twice this norm)
LABELS = {1: 'nH (1e22 cm-2)', 3: 'powerlaw norm', 74: 'Tin (keV)', 75: 'diskbb norm',
          4: 'v Fe XXV/XXVI (km/s)', 34: 'v S XVI (km/s)', 54: 'v 8.29 pair (km/s)',
          61: 'v broad Fe XXVI (km/s)',
          6: 'sigma Fe XXVI (km/s)', 13: 'sigma Fe XXV (km/s)', 36: 'sigma S XVI (km/s)',
          63: 'sigma broad Fe XXVI (km/s)',
          7: 'N 6.952 Fe XXVI Lya2', 10: 'N 6.973 Fe XXVI Lya1', 14: 'N 6.700 Fe XXV Hea w',
          18: 'N 6.682 Fe XXV Hea x', 26: 'N 6.668 Fe XXV Hea y', 33: 'N 7.881 Fe XXV Heb w',
          37: 'N 2.620 S XVI (2x)', 50: 'N 8.246 Fe XXVI Lyb (2x)', 60: 'N 8.2955 Fe XXV Heg w',
          64: 'N broad 6.952 (2x)', 70: 'N 6.660', 73: 'N 6.616'}

#velocity groups: each free vashift velocity with the lines it shifts (including the vashifts of the xcm
#linked to it: 11, 15, 19, 23, 27, 47 = p4). A group holds the free widths of its lines even when they
#are tied to a width of another group (the 8.29 keV pair has the Fe XXV width 13)
VELOCITY_GROUPS = {4: [4, 6, 13, 7, 10, 14, 18, 26, 33, 50],   #Fe XXVI Lya and Lyb, Fe XXV w, y, x and Heb
                   34: [34, 36, 37],                           #S XVI Lya
                   54: [54, 13, 60],                           #8.29 keV pair
                   61: [61, 63, 64]}                           #broad Fe XXVI Lya
#zones of the figures, named and colored as the photoionization zones (ZONE_COLORS): zone 1 the Fe XXV/XXVI
#lines with the 8.29 keV pair (its own velocity 54, compatible with zone 1's, is discussed in the text),
#zone 2 the broad Fe XXVI Lya, zone 3 S XVI
#Order in the figures: velocity, widths, then the line norms (or EWs) by increasing rest energy. Zone 1: v_1,
#sigma Fe XXV (13) before sigma Fe XXVI (6), then Fe XXV He-alpha y, x, w (6.668, 6.682, 6.700 keV), Fe XXVI Ly-alpha
#P1/2, P3/2 (6.952, 6.973), Fe XXV He-beta w (7.881), Fe XXVI Ly-beta (8.246), and last the Fe XXV He-gamma w line
#(8.2955) just after its own velocity (54)
ZONES = {'zone1': [4, 13, 6, 26, 18, 14, 7, 10, 33, 50, 54, 60],
         'zone2': VELOCITY_GROUPS[61],
         'zone3': VELOCITY_GROUPS[34]}
if sorted(ZONES['zone1']) != sorted(set(VELOCITY_GROUPS[4] + VELOCITY_GROUPS[54])):
    raise RuntimeError('zone 1 must hold the parameters of the velocity groups 4 and 54')
#lines outside any vashift (fixed energies), with their width (tied to 13), by increasing energy (6.616, 6.660 keV)
UNSHIFTED_KEYS = [13, 73, 70]

CORNER_SETS = dict(ZONES)
for zone_a, zone_b in itertools.combinations(ZONES, 2):
    CORNER_SETS[zone_a + '+' + zone_b] = list(dict.fromkeys(ZONES[zone_a] + ZONES[zone_b]))
CORNER_SETS.update({'unshifted': UNSHIFTED_KEYS, 'continuum': list(CONTINUUM_KEYS),
                    #narrow / broad Fe XXVI Lya degeneracy
                    'fe_broad': [4, 6, 7, 10, 61, 63, 64]})
CORNER_SETS['all'] = list(dict.fromkeys(sum(ZONES.values(), []) + UNSHIFTED_KEYS + list(CONTINUUM_KEYS)))
if sorted(CORNER_SETS['all']) != FREE_KEYS:
    raise RuntimeError('the zones and other corner sets do not cover the free parameters exactly')

#figures of the corner block, as for the pion chain (contour_maker.MAXIJ1543_FIGURE_SET): matplotlib-only
#backend for every set and corner package for each zone, each also in a 'paper' version (no diagnostics text,
#'_paper' in the file name)
CORNER_FIGURES = [(backend, name, paper) for paper in (False, True)
                  for backend, names in (('own', CORNER_SETS), ('corner', ZONES)) for name in names]

#figure labels and titles, in the style of the pion figures (contour_maker.maxij1543_labels_scales).
#Velocities with the XSPEC vashift sign, widths in km/s (WIDTH_REF_KEV), line norms in 1e-5 ph/cm2/s
#(negative = absorption). The doublets whose second line is tied at twice the norm of the first (S XVI Lya
#p40 = 2 p37, Fe XXVI Lyb p53 = 2 p50, broad Fe XXVI Lya p67 = 2 p64) are shown as the sum of their two
#lines, '(sum)': 3 x the norm (DOUBLET_SUM_FACTOR), or the sum of the two equivalent widths (CORNER_EW).
#The 8.2955 keV line (p60) is Fe XXV He-gamma w (its y line, 8.2916 keV, is frozen at 0)
DOUBLET_SUM_FACTOR = {37: 3., 50: 3., 64: 3.}
PLOT_TITLES = {1: r'$N_{\rm H}^{\rm ISM}$', 3: 'PL norm', 74: r'$T_{\rm in}$', 75: 'disk norm',
               6: r'$\sigma_{\rm Fe\,XXVI}$', 13: r'$\sigma_{\rm Fe\,XXV}$', 36: r'$\sigma_{\rm S\,XVI}$',
               63: r'$\sigma_{\rm broad}$',
               7: r'$N_{\rm XXVI\,Ly\alpha_2}$', 10: r'$N_{\rm XXVI\,Ly\alpha_1}$',
               14: r'$N_{\rm XXV\,He\alpha\,w}$', 18: r'$N_{\rm XXV\,He\alpha\,x}$', 26: r'$N_{\rm XXV\,He\alpha\,y}$',
               33: r'$N_{\rm XXV\,He\beta\,w}$', 50: r'$N_{\rm XXVI\,Ly\beta}$ (sum)',
               37: r'$N_{\rm S\,XVI\,Ly\alpha}$ (sum)', 60: r'$N_{\rm XXV\,He\gamma\,w}$',
               64: r'$N_{\rm broad\,XXVI\,Ly\alpha}$ (sum)', 70: r'$N_{6.660}$', 73: r'$N_{6.616}$'}
#velocities: v_1 for zone 1, v_broad (zone 2), v_S XVI (zone 3), and the Fe XXV He-gamma line's own
#velocity in zone 1
PLOT_TITLES.update({4: r'$v_1$', 61: r'$v_{\rm broad}$', 34: r'$v_{\rm S\,XVI}$', 54: r'$v_{\rm XXV\,He\gamma}$'})
#units, in the axis labels and after the values of the diagonal titles (PL and disk norms: none written)
PLOT_UNITS = {1: r'$10^{22}$ cm$^{-2}$', 74: 'keV'}
PLOT_UNITS.update({key: 'km/s' for key in VELOCITY_KEYS + WIDTH_KEYS})
PLOT_UNITS.update({key: r'$10^{-5}$ ph cm$^{-2}$ s$^{-1}$' for key in NORM_KEYS})
PLOT_LABELS = {key: title + (' (%s)' % PLOT_UNITS[key] if key in PLOT_UNITS else '')
               for key, title in PLOT_TITLES.items()}
PLOT_SCALE = {key: C_KMS / energy for key, energy in WIDTH_REF_KEV.items()}
PLOT_SCALE.update({key: 1e5 * DOUBLET_SUM_FACTOR.get(key, 1.) for key in NORM_KEYS})
#axis ranges in plotted units, for the S XVI velocity and width: both have a far tail (walker excursions,
#see step 7) up to the prior edges (v -2803 to +2997 km/s, sigma up to 2860 km/s), while 99% of the samples
#are within -135 to +663 km/s and below 1050 km/s. Over the full extent, the 30 bins of the plot are about
#190 km/s wide for v_S XVI, wider than its 1 sigma (~150 km/s), and the one-bin smoothing spreads its 2D
#contours across 0 although its 68% interval is 66-365 km/s. Outside these ranges: 0.47% (v) and 0.52%
#(sigma) of the samples; the titles still come from all of them
PLOT_RANGES = {34: (-700., 1100.), 36: (0., 1500.)}
#widths: their prior edge at 0 is a physical bound, so their axes stop there (no hatched negative widths)
CLIP_LIMIT_KEYS = list(WIDTH_KEYS)

#one color per zone in the corner plots (CORNER_ZONE_COLORS): every parameter of a zone in the color of
#the zone, the lines at fixed energy and the continuum in their own colors; a 2D panel of two parameters
#of different colors is grey (contour_maker.MIXED_COLOR). Zone colors: the plasma shades of the
#photoionization zones (comp_ratio_plot_MC.plot_comp_ratio_MC_MAXIJ1543), also used by the ratio plots
#of this chain (comp_ratio_plot_MC.MAXIJ1543_EMPI_CURVES). The Fe XXV width 13, shared by zone 1 and the
#fixed-energy lines, takes the zone 1 color
CORNER_ZONE_COLORS = True
ZONE_COLORS = {zone: to_hex(colormaps['plasma'](elem)) for zone, elem in (('zone1', 0.05), ('zone2', 0.55),
                                                                          ('zone3', 0.82))}
UNSHIFTED_COLOR, CONTINUUM_COLOR = '#2e8b57', '0.15'
PARAM_COLORS = {}
for zone, keys in ZONES.items():
    for key in keys:
        PARAM_COLORS.setdefault(key, ZONE_COLORS[zone])
for key in UNSHIFTED_KEYS:
    PARAM_COLORS.setdefault(key, UNSHIFTED_COLOR)
for key in CONTINUUM_KEYS:
    PARAM_COLORS.setdefault(key, CONTINUUM_COLOR)
COLOR_NAMES = {r'zone 1: Fe XXV/XXVI ($v_1$), Fe XXV He$\gamma$ w ($v_{\rm XXV\,He\gamma}$)': ZONE_COLORS['zone1'],
               r'zone 2: broad Fe XXVI ($v_{\rm broad}$)': ZONE_COLORS['zone2'],
               r'zone 3: S XVI ($v_{\rm S\,XVI}$)': ZONE_COLORS['zone3'],
               'fixed energy (6.660, 6.616 keV)': UNSHIFTED_COLOR,
               'continuum': CONTINUUM_COLOR}

#CORNER_EW: plot each free line norm as the equivalent width of its gaussian, in eV (negative =
#absorption, as XSPEC eqwidth): norm / (powerlaw + diskbb photon flux density at the observed line
#centre), per sample (contour_maker.gaussian_equivalent_widths; TBabs cancels). For the doublets of
#DOUBLET_SUM_FACTOR, the EW of the sum of the two lines (sum_linked: the line tied at twice the norm adds its
#own EW, with the continuum at its own energy). Needs PyXspec in the plotting processes. File names get '_ew'.
CORNER_EW = True
#norm key -> key of the velocity shifting its line (None: unshifted line)
EW_LINES = {key: velocity for velocity, keys in VELOCITY_GROUPS.items() for key in keys if key in NORM_KEYS}
EW_LINES.update({key: None for key in UNSHIFTED_KEYS if key in NORM_KEYS})
EW_TITLES = {key: PLOT_TITLES[key].replace('$N_', r'${\rm EW}_') for key in NORM_KEYS}
EW_LABELS = {key: EW_TITLES[key] + ' (eV)' for key in NORM_KEYS}
EW_UNITS = {key: 'eV' for key in NORM_KEYS}

READ_ONLY = ('reassess', 'summary', 'corner', 'ew_check', 'table_tex', 'table_extra')

if WHAT not in READ_ONLY:
    import faulthandler; faulthandler.enable()
    from xspec import AllModels, Fit, Xset
    from chain_runner import build_param_table, run_chain

    # 1. load the model from the xcm directory (relative data and response paths), and stay in it
    os.chdir(SP_DIR)
    Xset.restore(XCM)
    Xset.addModelString('DISABLE_ANALYTIC_GRAD', 'yes')
    if 'cstat' not in Fit.statMethod.lower() or Fit.bayes != 'off':
        raise RuntimeError('expected cstat with bayes off after the restore, got %s, bayes %s'
                           % (Fit.statMethod, Fit.bayes))

    # 2. structure: the priors below are keyed by index, so the free parameters must be these ones
    table_xcm = build_param_table(LINE_COMPONENTS)
    free_now = sorted(row['key'] for row in table_xcm if row['free'])
    if free_now != FREE_KEYS:
        raise RuntimeError('free parameters of the xcm %s differ from the expected %s' % (free_now, FREE_KEYS))
    print('structure: D = %d free, all in the source model; nxb1: %d parameters, none free; %d links'
          % (len(free_now), sum(1 for row in table_xcm if row['model'] == 'nxb1'),
             sum(1 for row in table_xcm if row['link'])))

    # 3. prior ranges = hard limits
    for key, (lo, hi) in sorted(LIMITS.items()):
        par = AllModels(1)(key)
        val, delta = par.values[:2]
        if not lo <= val <= hi:
            raise ValueError('par %d = %g is outside its prior range [%g, %g]' % (key, val, lo, hi))
        par.values = [val, delta, lo, lo, hi, hi]

    #reference for the end-of-run check: frozen flags, links and limits of every parameter (nxb1
    #included), and the values of the frozen ones
    reference = {str(row['key']): row for row in build_param_table(LINE_COMPONENTS)}

    # 4. starting fit: is the xcm at the minimum, is the covariance complete, is any parameter
    #within 3 sigma of its prior range (a truncated posterior)?
    stat_xcm = Fit.statistic
    Fit.query = 'yes'
    Fit.perform()
    Fit.perform()
    print('start: C = %.3f (xcm values) -> %.3f after two fits, %d dof' % (stat_xcm, Fit.statistic, Fit.dof))
    if stat_xcm - Fit.statistic > 0.1:
        print('    the xcm was not at the minimum: run_chain starts from this refit')
    n_free = len(FREE_KEYS)
    if len(Fit.covariance) != n_free * (n_free + 1) // 2:
        print('WARNING: fit covariance has %d elements, %d expected: the "gaussian fit" walker start will'
              ' fall back to uniform deltas' % (len(Fit.covariance), n_free * (n_free + 1) // 2))
    print('widths in keV here (km/s only in the plots); lo/hi dist = distance to the limits in sigma')
    print('%-4s %-26s %12s %12s %10s %8s %8s %8s' % ('par', 'label', 'xcm', 'fit', 'sigma', 'shift/s',
                                                    'lo dist', 'hi dist'))
    for key in FREE_KEYS:
        par = AllModels(1)(key)
        val, lo, hi, sig = par.values[0], par.values[2], par.values[5], par.sigma
        if not sig > 0:
            print('%-4d %-26s %12.5g  no error (zero gradient?)' % (key, LABELS[key], val))
            continue
        flag = '  <- within 3 sigma of a limit' if min(val - lo, hi - val) < 3 * sig else ''
        print('%-4d %-26s %12.5g %12.5g %10.3g %8.2f %8.1f %8.1f%s'
              % (key, LABELS[key], reference[str(key)]['value'], val, sig,
                 (val - reference[str(key)]['value']) / sig, (val - lo) / sig, (hi - val) / sig, flag))


def check_preserved():
    '''
    After a run: frozen flags, links and hard limits of every parameter (nxb1 included), and the values
    of the frozen parameters, must be those set up in steps 1-3
    '''
    now = {str(row['key']): row for row in build_param_table(LINE_COMPONENTS)}
    fields = ('frozen', 'link', 'hard_min', 'hard_max')
    bad = [key for key, ref in reference.items()
           if key not in now or any(now[key][elem] != ref[elem] for elem in fields)
           or (ref['frozen'] and now[key]['value'] != ref['value'])]
    print('preserved frozen/linked/limits (%d parameters): %s' % (len(reference), 'PASS' if not bad else
                                                                  'FAIL for ' + ', '.join(bad)))


# 5. gw pilot: time per step, proposal actually used ("gaussian fit" or the fallback), sticky walkers.
#Its tau is a lower bound (10-100x too low on the pion model): it only sets a minimum length.
if WHAT == 'gw_pilot':
    os.makedirs(OUT_DIR, exist_ok=True)
    pilot = run_chain(PILOT, xcm=None, test=True, seed=4026, overwrite=True, priors=PRIORS,
                      absorber_components=LINE_COMPONENTS, walkers=WALKERS, n_parallel=N_PARALLEL)
    print(pilot['settings']['proposal'], pilot['diagnostics']['verdict'],
          pilot['diagnostics']['recommended_steps_per_walker'])
    check_preserved()

# 6. production chain: 10000 steps per walker after 2000 of burn, sized for tau up to about 200. If the
#verdict is WARN, drop more burn-in with 'reassess' first, then append with 'gw_continue'.
#run_chain refuses to overwrite an existing chain of this name.
if WHAT == 'gw_prod':
    os.makedirs(OUT_DIR, exist_ok=True)
    prod = run_chain(CHAIN_FILE, xcm=None, seed=4027, priors=PRIORS, absorber_components=LINE_COMPONENTS,
                     pilot=PILOT[:-5] + '.json', walkers=WALKERS, steps_per_walker=30000,
                     burn_per_walker=2000, n_parallel=N_PARALLEL)
    check_preserved()

# 7. append to the production chain (walkers restart from their last rows, no new burn). New seed for
#every append (5001, 5002, ...); a copy <file>.bak_cont<k> is made first.
#   production (seed 4027): 30000 steps per walker, burn 2000. WARN: R-hat 1.02-1.04, tau 580-930
#   continuation 1 (seed 5001, 40000 asked): stopped by hand after 38118 steps; the incomplete last step
#       was cut (NAXIS2 + truncation, untrimmed copy .fits.interrupted_cont1), recorded as 'interrupted'
#       in the sidecar -> 68118 steps per walker. Discard 4000: everything passes except R-hat 1.009-1.019
#   continuation 2 (seed 5002, 70000 asked): killed by a system shutdown after 14707 steps; trimmed the
#       same way (untrimmed copy .fits.interrupted_cont2), recorded 'interrupted' -> 82825 steps per walker.
#       Discard 4000: R-hat 1.007-1.016, 7 parameters still >= 1.01 (worst 7, 63, 64, 10, 61, 36)
#   continuation 3 (seed 5003, 70000 asked): stopped by hand after 39198 steps; trimmed the same way
#       (untrimmed copy .fits.interrupted_cont3), recorded 'interrupted' -> 122023 steps per walker.
#       Discard 4000: R-hat 1.0044-1.0105, 3 parameters still >= 1.01 (36 1.0105, 63 1.0103, 7 1.0101)
#   continuation 4 (seed 5004, 40000 asked): stopped by hand after 15109 steps; trimmed the same way
#       (untrimmed copy .fits.interrupted_cont4), recorded 'interrupted' -> 137132 steps per walker.
#       CONVERGED, verdict OK with DISCARD = 5000 (promoted to the sidecar diagnostics 2026-10-31): R-hat
#       1.0038-1.0094 (worst 36, 7, 63), bulk ESS >= 4890, tail ESS >= 4461, tau <= 1238 (107 tau after
#       discard), walker tau ratio <= 9.78. Discard 4000 failed only the burn check (p7: 5 tau = 6137 > 6000).
#   continuation 5 (seed 5005): 40000 steps, complete (0.0224 s per walker-step) -> 177132 steps per walker.
#       Discard 5000 (2026-10-31): R-hat 1.0032-1.0078, bulk ESS >= 6318, tail ESS >= 5984, tau <= 1313 (131
#       tau), medians within 0.014 sd of the 137k-step chain. Verdict WARN on one check only: walker tau ratio
#       of p34 (S XVI velocity) 10.14 >= 10. Not a stuck walker: walker 29 (normal acceptance) made long
#       excursions in a far tail of v_S XVI (0.7% of the samples: broad sigma ~1700 km/s, v up to the +3000
#       km/s prior edge), mostly in the first half (ratio 12.2, second half 5.4). Without walker 29 no
#       2.5-97.5% quantile of any parameter moves by more than 0.04 sd; only the 99.9% tail of v_S XVI does.
#       If run again, continue_chain puts a whole-file WARN back in the sidecar: rerun WHAT='reassess'.
#   continuation 6 (seed 5006): not needed.
CONTINUE_SEED = 5006
CONTINUE_STEPS = 40000
if WHAT == 'gw_continue':
    from chain_runner import continue_chain
    continue_chain(CHAIN_FILE, steps_per_walker=CONTINUE_STEPS, priors=PRIORS, seed=CONTINUE_SEED,
                   n_parallel=N_PARALLEL, absorber_components=LINE_COMPONENTS)
    check_preserved()

# 8. nested sampling, as a check for modes gw would miss (e.g. the broad/narrow Fe XXVI split). Every
#prior is bounded. Its logZ depends on the prior ranges, so it is not an evidence for model comparison
#unless the ranges are physical. NEST_PARALLEL = worker processes; untested on this model (None = 1).
NEST_PARALLEL = None
if WHAT == 'nest':
    os.makedirs(OUT_DIR, exist_ok=True)
    nest_run = run_chain(NEST_FILE, xcm=None, sampler='nest', seed=4029, priors=PRIORS,
                         absorber_components=LINE_COMPONENTS, n_parallel=NEST_PARALLEL)
    print(nest_run['nest'])
    check_preserved()

# ---- read-only blocks: a finished gw chain, no XSPEC

# 9. verdict after dropping the first DISCARD steps per walker (post-hoc burn-in). An OK verdict is
#written to the sidecar as its diagnostics; the other blocks must then use the same DISCARD.
if WHAT == 'reassess':
    from chain_diagnostics import reassess_chain
    diag = reassess_chain(CHAIN_FILE, discard=DISCARD)
    print('verdict %s (discard %d), tau %.0f steps, recommended steps per walker %s'
          % (diag['verdict'], DISCARD, diag['tau_used_all'], diag['recommended_steps_per_walker']))
    for elem in diag['failing'] + ['note: ' + elem for elem in diag['notes']]:
        print('    ' + elem)

# 10. posterior summary per parameter: median and 68% interval, the 90% one-sided bound away from 0 for
#the norms (deepest 10%) and widths (widest 10%), and the distance from the 0.5% and 99.5% quantiles to
#the lower and upper limits, in posterior standard deviations (in log for the jeffreys parameters): a
#distance near 0 = the posterior reaches the limit, i.e. is cut by the prior range. (A fraction of
#samples in 2% of the range, the first version, was meaningless on the wide [-1e-3, 0] norm ranges.)
if WHAT == 'summary':
    import numpy as np
    from contour_maker import load_chain
    chain = load_chain(CHAIN_FILE, discard=DISCARD)
    print('%d samples (%d walkers, discard %d, thin %d); widths in keV'
          % (len(chain['samples']), chain['n_walkers'], DISCARD, chain['thin']))
    print('%-4s %-26s %12s %25s %12s %7s %7s' % ('par', 'label', 'median', '68% interval', '90% 1-sided',
                                                'lo dist', 'hi dist'))
    for i, key in enumerate(chain['keys']):
        x = chain['samples'][:, i]
        row = chain['table'][str(key)]
        q16, q50, q84 = np.percentile(x, [16, 50, 84])
        one_sided = np.percentile(x, 10) if key in NORM_KEYS else np.percentile(x, 90) if key in WIDTH_KEYS \
            else np.nan
        lo, hi = row['hard_min'], row['hard_max']
        if row['prior'][0] == 'jeffreys':
            x, lo, hi = np.log10(x), np.log10(lo), np.log10(hi)
        q_lo, q_hi = np.percentile(x, [0.5, 99.5])
        print('%-4s %-26s %12.5g [%11.5g, %11.5g] %12.5g %7.2f %7.2f'
              % (key, LABELS.get(key, key), q50, q16, q84, one_sided, (q_lo - lo) / x.std(),
                 (hi - q_hi) / x.std()))

# 11. corner plots (CORNER_FIGURES) into CORNER_DIR, as <chain file name>_<set>[_split<k>][_paper]
#_<backend>.png/.pdf: zones of linked velocity, pairs of zones, the unshifted lines, the continuum, all.
#jeffreys parameters in log10, colors per velocity zone (CORNER_ZONE_COLORS; the corner-package figures are
#single zones, so single colors). CORNER_SPLIT = k overlays k consecutive parts of the chain (stationarity
#check, one color per part; no paper figure then). 'all' (24 parameters) uses only the matplotlib backend: the corner package
#needs several GB for a figure that size. One process per figure, as for the pion chain: the memory of
#a large chain does not all come back between figures.
#CORNER_FILE: the chain to plot. While a continuation runs, the chain file is being written: use its
#backup <file>.bak_cont<k> (the chain before that continuation, with the same sidecar)
CORNER_FILE = CHAIN_FILE
CORNER_SPLIT = None
if WHAT == 'corner':
    stem = os.path.join(CORNER_DIR, os.path.basename(CORNER_FILE).replace('.fits', ''))
    for backend, name, paper in CORNER_FIGURES:
        if paper and CORNER_SPLIT:
            continue
        keys = CORNER_SETS[name]
        use_ew = CORNER_EW and any(key in NORM_KEYS for key in keys)
        tag = name + ('_split%d' % CORNER_SPLIT if CORNER_SPLIT else '') + ('_paper' if paper else '') \
            + ('_ew' if use_ew else '')
        labels, titles, scale, units = dict(PLOT_LABELS), dict(PLOT_TITLES), dict(PLOT_SCALE), dict(PLOT_UNITS)
        if use_ew:
            labels.update(EW_LABELS)
            titles.update(EW_TITLES)
            units.update(EW_UNITS)
            scale = {key: val for key, val in scale.items() if key not in NORM_KEYS}
        kw = dict(params=keys, labels=labels, titles=titles, scale=scale, units=units, discard=DISCARD,
                  split=CORNER_SPLIT, paper=paper, backend=backend, panel_size=1.6 if len(keys) > 8 else 2.2,
                  ranges={key: val for key, val in PLOT_RANGES.items() if key in keys},
                  clip_limits=CLIP_LIMIT_KEYS, save=stem + '_' + tag)
        if CORNER_ZONE_COLORS:
            kw.update(param_colors=PARAM_COLORS, color_names=COLOR_NAMES)
        print('corner: %s, %s' % (tag, backend), flush=True)
        derived = 'derived=gaussian_equivalent_widths(%r, sum_linked=True), ' % EW_LINES if use_ew else ''
        subprocess.run([sys.executable, '-c', 'from contour_maker import corner_chain, gaussian_equivalent_widths\n'
                        'corner_chain(%r, %s**%r)' % (CORNER_FILE, derived, kw)], cwd=POSTERIOR_DIR, check=True)

# 12. the equivalent widths of the corner plots (CORNER_EW) against XSPEC eqwidth, at the best fit and on
#EW_CHECK_SAMPLES chain samples of CORNER_FILE (contour_maker.compare_equivalent_widths: XSPEC default,
#narrow continuum range, narrow with the other lines set to 0). Runs in its own process (it needs an empty
#XSPEC session, then loads the data of the best-fit xcm).
EW_CHECK_SAMPLES = 20
if WHAT == 'ew_check':
    subprocess.run([sys.executable, '-c', 'from contour_maker import compare_equivalent_widths\n'
                    'compare_equivalent_widths(%r, %r, n_samples=%d, discard=%d)'
                    % (CORNER_FILE, EW_LINES, EW_CHECK_SAMPLES, DISCARD)], cwd=POSTERIOR_DIR, check=True)

# 13-14. parameter table of the paper (table_empi_MAXIJ1543.py; Resolve-NuSTAR block copied unchanged from Maxime's
#table). Values: posterior medians with 16/84% quantiles of CHAIN_FILE after DISCARD; one-sided 68% limits when
#the 68% interval reaches a prior edge (within TABLE_CONFIG['touch_frac'] of its width). The complexes are the
#rows of the line block, in this order; consecutive complexes sharing a velocity (v) or width (sigma) key share
#one multirow cell. Each 'lines' entry: (transition ID, norm key: free, or tied to a free norm). The lines with a
#norm frozen at 0 in the xcm (Fe XXV z 6.6363, 7.872, 8.2916, 6.25 and 7.07 keV) are not in the table.
#Delta C-stat: per complex (all its free norms at 0), and per TABLE_EXTRA_DC group (report only).
#separate=True: the lines of the complex are separate transitions (not a doublet): EW and Delta C-stat per line.
#width_home=True: a width shared by several groups of rows (13: Fe XXV, satellites) is quoted without mark and its
#prior given in the group of this complex; elsewhere it is marked (footnote S). The stored results (JSONs) are
#looked up by norm keys, so the order of the rows can change without recomputing
TABLE_DIR = os.path.join(OUT_DIR, 'table')
TABLE_FLUX_DRAWS = 1000
TABLE_COMPLEXES = [
    dict(name=(r'S\,\textsc{xvi}', r'Ly$\alpha$'), v=34, sigma=36, lines=[('1/2', 37), ('3/2', 40)]),
    dict(name=('satellite', ''), v=None, sigma=13, lines=[('', 73)]),
    dict(name=('satellite', ''), v=None, sigma=13, lines=[('', 70)]),
    dict(name=(r'\Fexxv{}', r'He$\alpha$'), v=4, sigma=13, lines=[('y', 26), ('x', 18), ('w', 14)],
         separate=True, width_home=True),
    dict(name=(r'\Fexxv{}', r'He$\beta$'), v=4, sigma=13, lines=[('w', 33)]),
    dict(name=(r'\Fexxvi{}', r'Ly$\alpha$'), v=4, sigma=6, lines=[('1/2', 7), ('3/2', 10)]),
    dict(name=(r'\Fexxvi{}', r'Ly$\beta$'), v=4, sigma=6, lines=[('1/2', 50), ('3/2', 53)]),
    dict(name=(r'\Fexxv{}', r'He$\gamma$'), v=54, sigma=13, lines=[('w', 60)]),
    dict(name=(r'\Fexxvi{}', r'Ly$\alpha$ (broad)'), v=61, sigma=63, lines=[('1/2', 64), ('3/2', 67)])]
if sorted(key for comp in TABLE_COMPLEXES for _, key in comp['lines'] if key in NORM_KEYS) != sorted(NORM_KEYS):
    raise RuntimeError('TABLE_COMPLEXES must hold every free line norm once')
TABLE_EXTRA_DC = {'Fe XXVI Lya 1/2 only': [7], 'Fe XXVI Lya 3/2 only': [10]}
TABLE_CONFIG = dict(
    touch_frac=0.05,
    #False: norms and EWs negative for absorption (XSPEC convention, as the corner plots); True: positive
    absorption_positive=False,
    #errors needing at least this many decimals are written X.Xe-Y (kT_in: 3e-3)
    sci_decimals=3,
    #default uniform priors of the lines block, given in its title rows (raw XSPEC units: norm ph/cm2/s, v km/s, sigma
    #keV); only the other priors are written in the rows. Every line norm must have the default
    default_line_priors=dict(norm=(-1e-3, 0.), v=(-3000., 3000.), sigma=(0., 0.025)),
    caption=r'\todo{TBD.} Parameters of the empirical MAXI J1543-564 models, derived from fitting the NuSTAR and'
            r' Resolve spectra simultaneously and the Resolve spectrum individually.\\',
    #N_LINES: replaced by the number of gaussians (table rows)
    lines_title=r'Resolve-only spectral lines (N_LINES \texttt{gaussians})',
    #sig_digits: significant digits of the smaller error of the continuum values (the lines: Particle Data Group rule)
    continuum=dict(title=r'Resolve-only continuum in line-fitting \texttt{(TBabs(diskbb+powerlaw))}', gamma=3.5,
                   pl_unit='', disk_unit='', sig_digits=1),
    #Maxime's footnote (2026-11-15)
    footnote=r'''\todo{UPDATE}
$\star$ computed from the full model.\\
Resolve-only: absorbed 2--10\,keV flux of the source model, median and 16--84\% quantiles computed from the posterior.\\
$\dagger$ frozen or at the limit of the parameter space.\\
$\ddagger$ does not include the correction of \todo{update} +22 \kmps{} due to the relative motion of Earth in the
Solar System on the date of the observation.\\
$^\diamond$ Significance computed from Monte-Carlo simulations to consider the look elsewhere effect. See the main text for details.
$^\S$ linked to that of the \Fexxv{} He$\alpha$ complex.\\
 the EW,$\Delta$C-stat and significance are computed for the sum of both H-like transitions whenever their normalisation is tied (to a 2-1 ratio). 
''')
TABLE_CHAIN_JSON = os.path.join(TABLE_DIR, 'MAXIJ1543_empi_table_chain.json')
TABLE_FIT_JSON = os.path.join(TABLE_DIR, 'MAXIJ1543_empi_table_fit.json')
if WHAT == 'table':
    import json
    from table_empi_MAXIJ1543 import fit_part
    os.makedirs(TABLE_DIR, exist_ok=True)
    print('table: chain part (own process: equivalent widths need an empty XSPEC session)', flush=True)
    subprocess.run([sys.executable, '-c', 'from table_empi_MAXIJ1543 import chain_part\n'
                    'chain_part(%r, %d, %r, %r, n_flux_draws=%d)'
                    % (CHAIN_FILE, DISCARD, TABLE_COMPLEXES, TABLE_CHAIN_JSON, TABLE_FLUX_DRAWS)],
                   cwd=POSTERIOR_DIR, check=True)
    print('table: fit part (this session, at the best fit of step 4)', flush=True)
    fit_part(TABLE_CHAIN_JSON, TABLE_COMPLEXES, TABLE_EXTRA_DC, VELOCITY_GROUPS, TABLE_FIT_JSON)
    check_preserved()
if WHAT in ('table', 'table_tex'):
    import json
    from table_empi_MAXIJ1543 import build_table
    with open(TABLE_CHAIN_JSON) as f:
        table_chain = json.load(f)
    with open(TABLE_FIT_JSON) as f:
        table_fit = json.load(f)
    with open(CHAIN_FILE[:-5] + '.json') as f:
        TABLE_CONFIG['table'] = {str(row['key']): row for row in json.load(f)['parameters']}
    TABLE_CONFIG['complexes'] = TABLE_COMPLEXES
    latex, report = build_table(table_chain, table_fit, TABLE_CONFIG)
    for path, text in ((os.path.join(TABLE_DIR, 'MAXIJ1543_empi_table.tex'), latex),
                       (os.path.join(TABLE_DIR, 'MAXIJ1543_empi_table_report.txt'), '\n'.join(report) + '\n')):
        with open(path, 'w') as f:
            f.write(text)
        print('written %s' % path)
    print('\n'.join(report))
    print(latex)

# 15. extra quantities (table_empi_MAXIJ1543.extra_part): 1, 2, 3 sigma = Gaussian-equivalent two-sided quantiles
#(15.87/84.13, 2.28/97.72, 0.135/99.865%) of the 1D marginals, medians as centres. EW entries: 'p<key>' = the line of
#free norm <key>, 'p<tied key>' = the line tied to it (doublet partner, 2 x its norm), 'p<key>+tied' = both;
#EXTRA_SUMS adds sums of entries (the narrow Fe XXVI Ly-alpha doublet has two free norms, 7 and 10)
EXTRA_SUMS = {'p7+p10': ('p7', 'p10')}
#narrow Fe XXVI: Ly-alpha 1/2 / 3/2 (6.952 / 6.973 keV), Ly-beta (sum of 1/2, 3/2) / Ly-alpha (sum)
EXTRA_RATIOS = {'XXVI Lya1/2 / Lya3/2 (narrow)': (('p7',), ('p10',)),
                'XXVI Lyb(sum) / Lya(sum) (narrow)': (('p50+tied',), ('p7', 'p10'))}
#narrow Fe XXV (13) and Fe XXVI (6) widths; velocities of the broad, redshifted Fe XXVI Ly-alpha component (61),
#of the main (zone 1) Fe XXV/XXVI absorber (4: Hea, Heb, Lya, Lyb), of the Fe XXV He-gamma line (54) and of
#S XVI Ly-alpha (34, with its width 36)
EXTRA_WIDTHS = {13: WIDTH_REF_KEV[13], 6: WIDTH_REF_KEV[6], 36: WIDTH_REF_KEV[36]}
EXTRA_VELOCITIES = [61, 4, 54, 34]
EXTRA_LABELS = {'p26': 'Fe XXV Hea y (6.6676)', 'p18': 'Fe XXV Hea x (6.6823)', 'p14': 'Fe XXV Hea w (6.7004)',
                'p33': 'Fe XXV Heb w (7.881)', 'p60': 'Fe XXV Heg w (8.2955)',
                'p7': 'Fe XXVI Lya 1/2 (6.952)', 'p10': 'Fe XXVI Lya 3/2 (6.9732)', 'p7+p10': 'Fe XXVI Lya sum',
                'p50': 'Fe XXVI Lyb 1/2 (8.2464)', 'p53': 'Fe XXVI Lyb 3/2 (8.2527, tied)', 'p50+tied': 'Fe XXVI Lyb sum',
                'p64': 'broad Fe XXVI Lya 1/2 (6.952)', 'p67': 'broad Fe XXVI Lya 3/2 (tied)',
                'p64+tied': 'broad Fe XXVI Lya sum',
                'p37': 'S XVI Lya 1/2 (2.6197)', 'p40': 'S XVI Lya 3/2 (2.6227, tied)', 'p37+tied': 'S XVI Lya sum',
                'p73': 'fixed 6.6157', 'p70': 'fixed 6.660',
                'p13 (eV)': 'sigma Fe XXV narrow (p13)', 'p13 (km/s)': 'sigma Fe XXV narrow (p13)',
                'p6 (eV)': 'sigma Fe XXVI narrow (p6)', 'p6 (km/s)': 'sigma Fe XXVI narrow (p6)',
                'p61': 'v broad Fe XXVI (p61)', 'p4': 'v main Fe XXV/XXVI, zone 1 (p4)',
                'p54': 'v Fe XXV Heg (p54)', 'p34': 'v S XVI Lya (p34)',
                'p36 (eV)': 'sigma S XVI (p36)', 'p36 (km/s)': 'sigma S XVI (p36)'}
EXTRA_JSON = os.path.join(TABLE_DIR, 'MAXIJ1543_empi_extra.json')
if WHAT == 'table_extra':
    import json
    from table_empi_MAXIJ1543 import extra_report
    os.makedirs(TABLE_DIR, exist_ok=True)
    subprocess.run([sys.executable, '-c', 'from table_empi_MAXIJ1543 import extra_part\n'
                    'extra_part(%r, %d, %r, %r, %r, %r, %r, %r)'
                    % (CHAIN_FILE, DISCARD, EXTRA_JSON, EW_LINES, EXTRA_SUMS, EXTRA_RATIOS, EXTRA_WIDTHS,
                       EXTRA_VELOCITIES)], cwd=POSTERIOR_DIR, check=True)
    with open(EXTRA_JSON) as f:
        report = extra_report(json.load(f), EXTRA_LABELS)
    with open(EXTRA_JSON.replace('.json', '_report.txt'), 'w') as f:
        f.write('\n'.join(report) + '\n')
    print('\n'.join(report))
