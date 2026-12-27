"""
Created by Claude Code, model Opus 5.5 (claude-opus-5-5), 2026-12-02.

Simulations for the XRISM Key Program proposal on Super-Eddington BH X-ray binaries (Sect. II,
"Simulations"): fake Resolve spectra of 4 geometric configurations at 3-4 Eddington ratios, refitted to
measure how well the parameters and their variations between the 5 observations are recovered.
The figure is made from the saved results by kp_se_figure.py (no XSPEC needed there).

Configurations (ROWS):
    'emission'  fully obscured, no jet: the 4 photoionized zones in pure emission (Omega/4pi = 1)
    'jet'       fully obscured with jet: since v4 the whole SS 433 model alone (v1-v3: + the emission zones) (Shidatsu,
                gti65_bvapec.xcm: 2 bvapec + 2 gaussian) instead of the disk. Only the jet Doppler
                shifts change between epochs, following the precession+nutation ephemeris of
                Sakai et al. 2026 (Fig. 1, curves read from the PDF vector paths), weekly from MJD 60410
    'pcygni'    partly obscured: each zone in emission at v+vturb/2 and in absorption (on the
                continuum only) at v-vturb/2, with N_H(abs) = 0.1 N_H(em) ('pcygni') or, per zone, the
                fraction giving an absorption EW of 10% of the emission EW ('pcygni_ew10', from WHAT 'pcyg_ew')
    'absorbed'  direct absorbed line of sight: the zones fully absorb the continuum (no partial
                covering) at their central velocity, plus weak emission (Omega/4pi = 0.1) at v+vturb/2

Flux scaling: the continuum (diskbb kT_in 1.8 keV, V4641 Sgr, Parra et al. 2026, behind the ISM
N_H 2e22) has an absorbed 2-10 keV flux of 7.9e-11/7.9e-10/7.9e-9/7.9e-8 erg/s/cm2 at L/L_Edd 0.001/0.01/0.1/1.
In 'jet' the whole SS 433 model is scaled to that flux instead. In 'absorbed' (v2) the whole epoch-0 model
(ISM + wind absorbers + weak emission) has that observed flux; the intrinsic continuum is then kept for the
perturbed epochs (v1: the continuum before the wind absorbers had that flux). The emission tables are normalized as norm = (Omega/4pi) * F_irr/4pi (convention
of Ryota's tables, 1.73e-10 at full covering for MAXI J1543), with F_irr = L/L_Edd * L_Edd/(4 pi d^2)
for 8 Msun at 8 kpc.

Tables: emission = V4641 Sgr pion table reduced to full resolution in 1.5-12 keV (WHAT 'reduce_table',
checked by 'check_table'), absorption = reduced MAXI J1543 pion table. Responses: XRISM AO2 Hp files
of line_simu_tools; a filter is applied by multiplying the AO2 arf by the AO1 filter/open arf ratio.

Epochs: epoch 0 is the base model (left panels, and the table); epochs 1-5 add random variations (v uniform
within +-DV_MAX km/s, log xi and log N_H uniform within +-DLOG_MAX dex, same draws for every row and
luminosity). Since v2 each spectrum of the full model is fitted twice from the true values with C-stat:
'main' (UFO frozen at the truth) and 'ufo' (other zones frozen, UFO + continuum normalisation free). The UFO
emission norm is always fixed at its true value (Omega/4pi = 1, or 0.1 in 'absorbed'), and since v4 so are the
emission norms of all zones (N_H and norm of an optically thin zone are degenerate). Then
1 sigma errors (Delta C = 1) come from the XSPEC error command (static zone / jet redshifts, UFO). Every
result is one json file (RUN_DIR/fits_main, RUN_DIR/fits_ufo), so an interrupted run restarts where it stopped.

WHAT (set below or give it as the first command-line argument; further arguments restrict the rows and/or
Eddington ratios):
    'reduce_table'  write the reduced emission table (done 2026-12-02)
    'check_table'   folded AO2 spectra from the full and reduced emission tables at a few points
    'ephemeris'     read and cache the SS 433 jet Doppler curves of Sakai et al. 2026, print the epochs
    'pcyg_ew'       equivalent widths of the emission and absorption parts of each P-Cygni zone, and
                    the N_H(abs)/N_H(em) ratios giving absorption EWs of 10% and 30% of the emission
    'ufo_overlap'   energy overlap of the UFO features with those of the other zones (model level; optional
                    argument: UFO velocity in km/s)
    'import_v1'     copy the v1 fits of the obscured rows (0.01-1 L_Edd) as the main-zone fits of RUN_TAG
    'run'           work queue over all spectra still to do (fake, left-panel data, main and UFO fits); run
                    in parallel by SIM_DIR/<RUN_TAG>/run.sh, stopped by SIM_DIR/<RUN_TAG>/stop_runs.sh
"""

import os
import sys
import json
import time
import shutil
import subprocess

import numpy as np
from astropy.io import fits

OBS_DIR = '/home/parrazyte/Documents/Work/Scripts/Python/winds/observations'
sys.path[:0] = [os.path.join(OBS_DIR, 'spectral_analysis'), os.path.join(OBS_DIR, 'spectral_analysis', 'line_simu'),
                os.path.join(OBS_DIR, 'spectral_analysis', 'spex'),
                '/home/parrazyte/Documents/Work/Scripts/Python/winds/general']

from xspec import AllData, AllModels, Fit, FakeitSettings, Model, Plot, Xset
from xspec_config_multisp import disable_anal_grad
from line_simu_tools import rmf_abv, arf_abv

WHAT = 'run'

# ----------------------------------------------------------------- paths
SIM_DIR = '/run/media/parrazyte/crucial_SSD/Observ/highres/simu_XRISM_KP_SE'
#tag of the run: 'prelim' = open filter, full efficiency, K=1 (pipeline tests); 'v1' = K=40, rate-based
#filter/efficiency from WebPIMMS, UFO at -0.1c with N_H 1e22, absorbed row normalised before absorption, one fit
#with everything free; 'v2' (2026-12-03) = UFO at -20000 km/s with N_H 2.5e22, absorbed row normalised on its
#observed flux, every spectrum fitted twice (FITS_MAIN: UFO frozen at the truth; FITS_UFO: other zones frozen);
#'v3' (2026-12-03) = v2 with the UFO base log xi 4.5 instead of 5 (at 5-5.5 the UFO Fe is almost fully ionized:
#weak lines, log xi-N_H degenerate in emission); 'v4' (2026-12-03) = v3 spectra (same seeds, copied: plot/, fits_ufo/,
#jet-row main fits, absorbed_norm_L*.json, pcygni_ew.json) with every emission norm fixed at its true value in the
#main fits (free, N_H and norm of optically thin zones are degenerate)
RUN_TAG = 'v4'
RUN_DIR = os.path.join(SIM_DIR, RUN_TAG)
FITS_MAIN = os.path.join(RUN_DIR, 'fits_main')
FITS_UFO = os.path.join(RUN_DIR, 'fits_ufo')
#N_H(abs)/N_H(em) calibration of 'pcygni_ew10' (WHAT 'pcyg_ew'): depends on the zone parameters, so one per run
PCYG_EW_FILE = os.path.join(RUN_DIR, 'pcygni_ew.json')
#v1 main-zone fits reused since v2 for the obscured rows at 0.01-1 L_Edd (their spectra had the v1 UFO)
V1_DIR = os.path.join(SIM_DIR, 'v1')

EM_TABLE_FULL = '/run/media/parrazyte/crucial_SSD/Observ/BHLMXB/XRISM/V4641Sgr/v4641sgr/old/pion_emit_atable_DBB_3keV_large.fits'
EM_TABLE = os.path.join(SIM_DIR, 'tables', 'pion_emit_atable_DBB_3keV_large_1.5-12keV.fits')
ABS_TABLE = ('/run/media/parrazyte/crucial_SSD/Observ/BHLMXB/XRISM/MAXIJ1543-564/photo/pion_runs/reduced_tables/'
             'pionabsMAXIJ1543_1.5-12keV.fits')
SAKAI_PDF = ('/home/parrazyte/Soft/Zotero/Data/Zotero/storage/ZPBVNGI7/Sakai et al. - 2026 - Spectral and photometric '
             'variability of SS 433 observed with XRISM and simultaneous optical and near.pdf')
EPHEM_FILE = os.path.join(SIM_DIR, 'ss433_jet_doppler_sakai26.txt')

RMF = rmf_abv['XRISM_Hp_AO2']
ARF_OPEN = arf_abv['XRISM_pointsource_GVclosed_AO2']
#AO1 arfs used for the filter transmission (filter arf / open arf)
AO1_ARF = {'open': '/run/media/parrazyte/crucial_SSD/Observ/highres/XRISM_responses/rsl_pointsource_GVclosed.arf',
           'ND': '/run/media/parrazyte/crucial_SSD/Observ/highres/XRISM_responses/rsl_pointsource_fwND_GVclosed.arf',
           'Be': '/run/media/parrazyte/crucial_SSD/Observ/highres/XRISM_responses/rsl_pointsource_fwBe_GVclosed.arf'}

# ----------------------------------------------------------------- setup
C_KMS = 299792.458
LAMBDAS = [0.001, 0.01, 0.1, 1.]
#absorbed 2-10 keV flux of the continuum (erg/s/cm2), 330 mCrab at 0.1 L_Edd
FLUX_2_10 = {0.001: 7.9e-11, 0.01: 7.9e-10, 0.1: 7.9e-9, 1.: 7.9e-8}
#index of each Eddington ratio in the noise seeds (0.001 added 2026-12-03 after the v1 run of the 3 others:
#their seeds must not change)
LAM_SEED_IDX = {0.01: 0, 0.1: 1, 1.: 2, 0.001: 3}
M_BH, D_KPC = 8., 8.
NH_ISM = 2.
DISK_TIN = 1.8

EXPOSURE = 50e3
#Instrument setup, chosen per spectrum from its total Resolve count rate R (all grades, whole array, AO2
#responses, which agree with WebPIMMS within 4% for the continuum): open filter if R < TELEM_LIMIT, else
#the ND filter (transmission 0.245, flat). The kept events are Hp+Mp: the Hp+Mp fraction is interpolated
#in log R on the WebPIMMS branching ratios (2026-12-02, webpimms_xrism_resolve_raw.txt in the proposal
#directory: open/ND, disk and jet cases fall on one curve of R), and if R still exceeds TELEM_LIMIT
#only TELEM_LIMIT/R of the events are telemetered. Effective exposure = EXPOSURE * f(Hp+Mp) * min(1, limit/R).
#Off-axis pointing is not used: in the POG table at ~300 c/s (ND), ND+off-axis keeps fewer Hp+Mp and
#clean events than ND on-axis.
TELEM_LIMIT = 200.
ND_TRANS = 0.245
#(total rate c/s, Hp+Mp fraction): WebPIMMS, disk and jet, open and ND
BRANCH_RATE = np.array([2.85, 3.02, 11.64, 12.33, 28.52, 30.22, 116.4, 123.3, 285.2, 302.2, 1164., 1233.])
BRANCH_HPMP = np.array([0.98197, 0.98091, 0.92951, 0.92555, 0.84046, 0.83225, 0.54356, 0.52802, 0.31233,
                        0.29919, 0.08314, 0.07729])

ROWS = ['emission', 'jet', 'pcygni', 'pcygni_ew10', 'absorbed']
#configuration of each row ('pcygni_ew10' = P-Cygni with the absorber N_H giving absorption EWs of
#~10% of the emission EWs, 'pcygni' = N_H(abs) = N_H(em)/10)
ROW_KIND = {'emission': 'emission', 'jet': 'jet', 'pcygni': 'pcygni', 'pcygni_ew10': 'pcygni',
            'absorbed': 'absorbed'}
ZONES = ['red', 'static', 'blue', 'ufo']
#central velocities (km/s, >0 = redshift), log xi, turbulent velocities (km/s)
#UFO at -20000 km/s since v2: at -0.1c its Fe XXVI Ly alpha blends with the Ni XXVII He alpha of the other zones
#(WHAT 'ufo_overlap')
ZONE_V = {'red': 500., 'static': 0., 'blue': -500., 'ufo': -20000.}
#UFO log xi 5 in v1/v2, 4.5 since v3
ZONE_LOGXI = {'red': 3.5, 'static': 4., 'blue': 4.5, 'ufo': 4.5}
ZONE_VTURB = {'red': 200., 'static': 300., 'blue': 400., 'ufo': 1000.}
#column densities (1e22 cm^-2): emission zones (rows 'emission', 'jet', 'pcygni') and the 'absorbed' row
NH_EM = {'red': 5., 'static': 40., 'blue': 5., 'ufo': 2.5}
NH_ABSROW = {'red': 50., 'static': 100., 'blue': 50., 'ufo': 2.5}
#N_H(abs)/N_H(em) of the P-Cygni rows ('pcygni_ew10' is set from WHAT 'pcyg_ew')
PCYG_ABS_FRAC = {'pcygni': 0.1, 'pcygni_ew10': 0.1}
ABSROW_OMEGA = 0.1
#obscuration factor: illuminating flux / flux of a source at the apparent luminosity (1 = the gas sees
#the continuum we see). 40 for the obscured rows (Maxime 2026-12-02): reproduces the emission/continuum
#norm ratio of the V4641 Sgr pion fit (44x the K=1 value), with Omega/4pi = 1
OBSC_K = {'emission': 40., 'jet': 40., 'pcygni': 40., 'pcygni_ew10': 40., 'absorbed': 1.}

#SS 433 model (Shidatsu, .../XRISM/SS433/PV/gti65_bvapec.xcm, abund angr): first bvapec = receding jet
SS433 = {'kT': 7.58406, 'Ni': 7.46012, 'vel': 1539.22, 'z_r': 0.133539, 'norm_r': 0.0442634,
         'z_b': -0.0545326, 'norm_b': 0.137554,
         'g1': (6.90063, 0.231488, 0.000677664), 'g2': (6.4, 0.01, 0.000127304)}

LOGXI_LIMS = (1., 6.)
NH_LIMS = (0.1, 1000.)

N_EPOCHS = 5
DV_MAX, DLOG_MAX = 1000., 0.5
DRAW_SEED = 2027
JET_DT_DAYS = 7.
FIT_BAND = (2., 12.)
#zones whose v, log xi, N_H get errors from the XSPEC error command (Delta C = 1, the right panels); the
#other parameters keep the 1 sigma covariance error of the fit (error searches on weak, unconstrained zones
#took up to ~1 h per spectrum)
ERROR_ZONES = ['static']
PLOT_BAND = (5.5, 9.)
#left-panel rebinning (XSPEC setplot rebin: min significance, max channels)
PLOT_REBIN = (5, 40)


# ----------------------------------------------------------------- physics helpers
def z_of_v(v):
    """Relativistic Doppler redshift of a line-of-sight velocity (km/s, >0 receding)."""
    b = v / C_KMS
    #plain float: PyXspec does not accept numpy scalars inside parameter value lists
    return float(np.sqrt((1 + b) / (1 - b)) - 1)


def v_of_z(z):
    """Inverse of z_of_v."""
    r = (1 + np.asarray(z, dtype=float)) ** 2
    return C_KMS * (r - 1) / (r + 1)


def f_irr(lam):
    """Irradiating flux (erg/s/cm2) of a source at lam L_Edd, M_BH, D_KPC."""
    d_cm = D_KPC * 3.0857e21
    return lam * 1.26e38 * M_BH / (4 * np.pi * d_cm ** 2)


def em_norm(lam, omega=1.):
    """Emission table norm for a covering factor omega = Omega/4pi."""
    return omega * f_irr(lam) / (4 * np.pi)


# ----------------------------------------------------------------- SS 433 ephemeris
def sakai_ephemeris():
    """(t, z_b, z_r) curves of Sakai et al. 2026 Fig. 1a, t in days since MJD 60410, read from the PDF
    vector paths (pdftocairo -svg) and cached in EPHEM_FILE. The axis calibration comes from the tick
    marks of the panel (x: 0 and 50 d at 146.687 and 230.807, y: -0.1/0/0.1 at 216.143/244.657/273.178,
    in the coordinates of the panel group)."""
    if os.path.exists(EPHEM_FILE):
        t, zb, zr = np.loadtxt(EPHEM_FILE, unpack=True)
        return t, zb, zr
    import re
    import tempfile
    with tempfile.TemporaryDirectory(dir=SIM_DIR) as tmp:
        svg = os.path.join(tmp, 'p3.svg')
        subprocess.run(['pdftocairo', '-svg', '-f', '3', '-l', '3', SAKAI_PDF, svg], check=True)
        content = open(svg).read()
    curves = {}
    for attrs in re.findall(r'<path([^>]*)>', content):
        stroke = re.search(r'stroke="([^"]*)"', attrs)
        d = re.search(r' d="([^"]*)"', attrs)
        if stroke is None or d is None or d.group(1).count('L') < 500:
            continue
        xy = np.array(re.findall(r'[ML] ([-\d.]+) ([-\d.]+)', d.group(1)), dtype=float)
        #matplotlib C0 (blue) = approaching jet, C3 (red) = receding jet
        key = 'b' if stroke.group(1).startswith('rgb(12.') else 'r'
        curves[key] = xy
    x_to_t = lambda x: 50. * (x - 146.686862) / (230.806941 - 146.686862)
    y_to_z = lambda y: 0.1 * (y - 244.65736) / (273.177503 - 244.65736)
    t = x_to_t(curves['b'][:, 0])
    zb = y_to_z(curves['b'][:, 1])
    zr = np.interp(t, x_to_t(curves['r'][:, 0]), y_to_z(curves['r'][:, 1]))
    np.savetxt(EPHEM_FILE, np.c_[t, zb, zr], header='Sakai et al. 2026 Fig. 1a (vector paths): t = MJD-60410 [d], '
                                                    'z_b (approaching), z_r (receding)')
    return t, zb, zr


def jet_epochs():
    """z_b, z_r of the epochs 0-5 (epoch 0 = epoch 1 = MJD 60410, then weekly)."""
    t, zb, zr = sakai_ephemeris()
    t_ep = np.array([0.] + [JET_DT_DAYS * i for i in range(N_EPOCHS)])
    return t_ep, np.interp(t_ep, t, zb), np.interp(t_ep, t, zr)


# ----------------------------------------------------------------- true parameters
def epoch_draws():
    """Random variations of each zone for epochs 1-5 (same for all rows and luminosities)."""
    rng = np.random.default_rng(DRAW_SEED)
    draws = {0: {zone: {'dv': 0., 'dlogxi': 0., 'dlognh': 0.} for zone in ZONES}}
    for ep in range(1, N_EPOCHS + 1):
        draws[ep] = {zone: {'dv': rng.uniform(-DV_MAX, DV_MAX), 'dlogxi': rng.uniform(-DLOG_MAX, DLOG_MAX),
                            'dlognh': rng.uniform(-DLOG_MAX, DLOG_MAX)} for zone in ZONES}
    return draws


def true_params(row, epoch):
    """True zone parameters (v km/s, logxi, nh 1e22, vturb); for 'jet' (since v4) only the jet redshifts and kT."""
    nh_base = NH_ABSROW if row == 'absorbed' else NH_EM
    draws = epoch_draws()[epoch if row != 'jet' else 0]
    #v0: nominal velocity of the zone (the figure plots v - v0)
    pars = {zone: {'v': ZONE_V[zone] + draws[zone]['dv'], 'logxi': ZONE_LOGXI[zone] + draws[zone]['dlogxi'],
                   'nh': nh_base[zone] * 10 ** draws[zone]['dlognh'], 'vturb': ZONE_VTURB[zone],
                   'v0': ZONE_V[zone]} for zone in ZONES}
    if ROW_KIND[row] == 'pcygni':
        #absorber column of each P-Cygni zone (fitted separately from the emitter's since v4)
        for zone in ZONES:
            pars[zone]['nh_abs'] = pcyg_frac(row, zone) * pars[zone]['nh']
    if row == 'jet':
        #jet alone since v4
        t_ep, zb, zr = jet_epochs()
        pars = {'jet': {'t': t_ep[epoch], 'z_b': zb[epoch], 'z_r': zr[epoch], 'kT': SS433['kT']}}
    return pars


# ----------------------------------------------------------------- model building
NPARS = {'TBabs': 1, 'diskbb': 2, 'em': 5, 'abs': 4, 'bvapec': 17, 'gaussian': 3}
PNAMES = {'TBabs': ['nH'], 'diskbb': ['Tin', 'norm'], 'em': ['logxi', 'nh', 'vturb', 'z', 'norm'],
          'abs': ['logxi', 'nh', 'vturb', 'z'],
          'bvapec': ['kT', 'He', 'C', 'N', 'O', 'Ne', 'Mg', 'Al', 'Si', 'S', 'Ar', 'Ca', 'Fe', 'Ni', 'z', 'vel', 'norm'],
          'gaussian': ['E', 'sigma', 'norm']}


def model_layout(row):
    """XSPEC expression and (label, kind) list of the components in parameter order."""
    em = 'atable{%s}' % EM_TABLE
    ab = 'mtable{%s}' % ABS_TABLE
    em_comps = [('em_' + zone, 'em') for zone in ZONES]
    kind = ROW_KIND[row]
    if kind == 'emission':
        expr = 'TBabs*(diskbb + ' + ' + '.join([em] * 4) + ')'
        layout = [('ism', 'TBabs'), ('disk', 'diskbb')] + em_comps
    elif kind == 'jet':
        #jet alone since v4 (Maxime 2026-12-03: no photoionized zones on top of it)
        expr = 'TBabs*(bvapec + bvapec + gaussian + gaussian)'
        layout = [('ism', 'TBabs'), ('jet_r', 'bvapec'), ('jet_b', 'bvapec'), ('g1', 'gaussian'), ('g2', 'gaussian')]
    else:
        expr = 'TBabs*(' + '*'.join([ab] * 4) + '*diskbb + ' + ' + '.join([em] * 4) + ')'
        layout = [('ism', 'TBabs')] + [('abs_' + zone, 'abs') for zone in ZONES] + [('disk', 'diskbb')] + em_comps
    return expr, layout


def param_index(layout):
    """{'label.parname': XSPEC parameter number}."""
    idx, i = {}, 1
    for label, kind in layout:
        for name in PNAMES[kind]:
            idx[label + '.' + name] = i
            i += 1
    return idx


def continuum_unit_fluxes():
    """Absorbed 2-10 keV flux of TBabs*diskbb (norm 1) and of TBabs*(SS 433 model), computed once on a
    dummy energy grid (must run before any data is loaded)."""
    AllModels.clear()
    AllModels.setEnergies('0.1 20 20000 log')
    m = Model('TBabs*diskbb')
    m.TBabs.nH = NH_ISM
    m.diskbb.Tin = DISK_TIN
    m.diskbb.norm = 1.
    AllModels.calcFlux('2.0 10.0')
    f_disk = m.flux[0]
    AllModels.clear()
    expr, layout = 'TBabs*(bvapec + bvapec + gaussian + gaussian)', [('ism', 'TBabs'), ('jet_r', 'bvapec'),
                                                                     ('jet_b', 'bvapec'), ('g1', 'gaussian'),
                                                                     ('g2', 'gaussian')]
    m = Model(expr)
    set_jet(m, param_index(layout), SS433['z_b'], SS433['z_r'], scale=1.)
    m(1).values = NH_ISM
    AllModels.calcFlux('2.0 10.0')
    f_jet = m.flux[0]
    AllModels.clear()
    AllModels.setEnergies('reset')
    return f_disk, f_jet


def setpar(m, i, val, lims=None, frozen=True):
    par = m(i)
    val = float(val)
    if lims is None:
        par.values = val
    else:
        par.values = [val, abs(val) * 0.01 + 1e-4, lims[0], lims[0], lims[1], lims[1]]
    par.frozen = frozen


def set_jet(m, idx, z_b, z_r, scale):
    for side in ['r', 'b']:
        lab = 'jet_' + side
        setpar(m, idx[lab + '.kT'], SS433['kT'])
        setpar(m, idx[lab + '.Ni'], SS433['Ni'])
        setpar(m, idx[lab + '.vel'], SS433['vel'])
        setpar(m, idx[lab + '.z'], z_r if side == 'r' else z_b, lims=(-0.5, 0.5))
        setpar(m, idx[lab + '.norm'], SS433['norm_' + side] * scale)
    for g in ['g1', 'g2']:
        e, s, n = SS433[g]
        setpar(m, idx[g + '.E'], e)
        setpar(m, idx[g + '.sigma'], s)
        setpar(m, idx[g + '.norm'], n * scale)


def z_link(i_ref, dv):
    """Link expression giving the redshift of parameter i_ref shifted by dv km/s (relativistic)."""
    k = (1 + z_of_v(dv))
    return '%.10f*p%d %s %.10f' % (k, i_ref, '+' if k - 1 >= 0 else '-', abs(k - 1))


def absorbed_disk_norm(lam, unit_fluxes):
    """diskbb norm of the 'absorbed' row giving the unperturbed (epoch-0) model an observed 2-10 keV flux of
    FLUX_2_10[lam]. Cached in RUN_DIR/absorbed_norm_L<lam>.json (one file per lam: parallel processes)."""
    path = os.path.join(RUN_DIR, 'absorbed_norm_L%g.json' % lam)
    if os.path.exists(path):
        return json.load(open(path))['disk_norm']
    norm_0 = FLUX_2_10[lam] / unit_fluxes[0]
    m = build_model('absorbed', lam, true_params('absorbed', 0), unit_fluxes, disk_norm=norm_0)[0]
    #the tables cover 1.5-12 keV
    AllModels.setEnergies('1.5 12. 10500 lin')
    AllModels.calcFlux('2.0 10.0')
    f_obs = m.flux[0]
    AllModels.setEnergies('reset')
    res = {'disk_norm': norm_0 * FLUX_2_10[lam] / f_obs, 'flux_obs_before': f_obs, 'flux_target': FLUX_2_10[lam],
           'factor': FLUX_2_10[lam] / f_obs}
    dump_json(res, path)
    return res['disk_norm']


def build_model(row, lam, pars, unit_fluxes, disk_norm=None):
    """Model of a row at lam L_Edd with the true parameters pars. Returns (model, index dict, list of
    the parameter numbers left free for the fit). disk_norm: imposed diskbb norm (default: from FLUX_2_10,
    observed flux of the epoch-0 model for 'absorbed')."""
    expr, layout = model_layout(row)
    kind = ROW_KIND[row]
    if disk_norm is None and kind != 'jet':
        disk_norm = absorbed_disk_norm(lam, unit_fluxes) if kind == 'absorbed' else FLUX_2_10[lam] / unit_fluxes[0]
    AllModels.clear()
    m = Model(expr)
    idx = param_index(layout)
    for i in range(1, m.nParameters + 1):
        m(i).frozen = True
    setpar(m, idx['ism.nH'], NH_ISM)
    free = []
    f_disk, f_jet = unit_fluxes
    if kind == 'jet':
        set_jet(m, idx, pars['jet']['z_b'], pars['jet']['z_r'], scale=FLUX_2_10[lam] / f_jet)
        #as in the SS 433 fit: one temperature
        m(idx['jet_b.kT']).link = 'p%d' % idx['jet_r.kT']
        free += [idx[k] for k in ['jet_r.kT', 'jet_r.z', 'jet_b.z', 'jet_r.norm', 'jet_b.norm', 'g1.norm', 'g2.norm']]
    else:
        setpar(m, idx['disk.Tin'], DISK_TIN)
        setpar(m, idx['disk.norm'], disk_norm)
        free += [idx['disk.Tin'], idx['disk.norm']]

    zlims = (-0.2, 0.2)
    #free log xi and N_H stay in the range covered by both tables (abs: log xi 1-6, N_H >= 0.01; emission:
    #log xi 0-7, N_H >= 0.1), since the linked component of the other table follows them
    for zone in ZONES if kind != 'jet' else []:
        p = pars[zone]
        e, a = 'em_' + zone, 'abs_' + zone
        if kind in ['emission', 'jet', 'pcygni']:
            dv_em = p['vturb'] / 2 if kind == 'pcygni' else 0.
            setpar(m, idx[e + '.logxi'], p['logxi'], lims=LOGXI_LIMS, frozen=False)
            setpar(m, idx[e + '.nh'], p['nh'], lims=NH_LIMS, frozen=False)
            setpar(m, idx[e + '.vturb'], p['vturb'])
            setpar(m, idx[e + '.z'], z_of_v(p['v'] + dv_em), lims=zlims, frozen=False)
            #emission norm (covering factor Omega/4pi = 1, illumination K) fixed at the truth since v4
            setpar(m, idx[e + '.norm'], OBSC_K[row] * em_norm(lam))
            free += [idx[e + '.logxi'], idx[e + '.nh'], idx[e + '.z']]
            if kind == 'pcygni':
                #absorber: same xi as the emitter, shifted by -vturb from the emission; its own N_H, free since v4
                #(v1-v3: linked to pcyg_frac * N_H(em)), down to the abs table minimum 0.01
                setpar(m, idx[a + '.vturb'], p['vturb'])
                m(idx[a + '.z']).values = [z_of_v(p['v'] - p['vturb'] / 2), 1e-4, zlims[0], zlims[0], zlims[1], zlims[1]]
                m(idx[a + '.logxi']).link = 'p%d' % idx[e + '.logxi']
                setpar(m, idx[a + '.nh'], p['nh_abs'], lims=(0.0101, NH_LIMS[1]), frozen=False)
                free.append(idx[a + '.nh'])
                m(idx[a + '.z']).link = z_link(idx[e + '.z'], -p['vturb'])
        else:
            setpar(m, idx[a + '.logxi'], p['logxi'], lims=LOGXI_LIMS, frozen=False)
            setpar(m, idx[a + '.nh'], p['nh'], lims=NH_LIMS, frozen=False)
            setpar(m, idx[a + '.vturb'], p['vturb'])
            setpar(m, idx[a + '.z'], z_of_v(p['v']), lims=zlims, frozen=False)
            free += [idx[a + '.logxi'], idx[a + '.nh'], idx[a + '.z']]
            #weak re-emission of the same gas, redshifted by vturb/2, one common covering factor
            setpar(m, idx[e + '.vturb'], p['vturb'])
            m(idx[e + '.z']).values = [z_of_v(p['v'] + p['vturb'] / 2), 1e-4, zlims[0], zlims[0], zlims[1], zlims[1]]
            m(idx[e + '.logxi']).link = 'p%d' % idx[a + '.logxi']
            m(idx[e + '.nh']).link = 'p%d' % idx[a + '.nh']
            m(idx[e + '.z']).link = z_link(idx[a + '.z'], p['vturb'] / 2)
            #covering factor Omega/4pi = 0.1, fixed at the truth (v1-v3: one common free norm, UFO apart since v2)
            setpar(m, idx[e + '.norm'], OBSC_K[row] * em_norm(lam, ABSROW_OMEGA))
    return m, idx, free


# ----------------------------------------------------------------- instrument
def pcyg_frac(row, zone):
    """N_H(abs)/N_H(em) of a P-Cygni zone: PCYG_ABS_FRAC, or for 'pcygni_ew10' the per-zone value giving an
    absorption EW of 10% of the emission EW (RUN_DIR/pcygni_ew.json, WHAT 'pcyg_ew')."""
    frac = PCYG_ABS_FRAC[row]
    if row == 'pcygni_ew10':
        calib = json.load(open(PCYG_EW_FILE))[zone]['frac_for_10%']
        if calib is not None:
            frac = calib
    #floor: the absorber N_H must stay above the abs table minimum (0.01e22) down to 0.7x the lowest true
    #emission N_H of the epochs (only binds for the UFO in 'pcygni_ew10')
    nh_low = NH_EM[zone] * 10 ** min(d[zone]['dlognh'] for d in epoch_draws().values())
    return max(frac, 0.0101 / (0.7 * nh_low))


def hpmp_fraction(rate):
    """Hp+Mp branching ratio at a total array rate (c/s), interpolated in log rate on WebPIMMS."""
    order = np.argsort(BRANCH_RATE)
    return float(np.interp(np.log10(rate), np.log10(BRANCH_RATE[order]), BRANCH_HPMP[order]))


def instrument_setup():
    """Filter and effective exposure for the model currently loaded, from its predicted total Resolve rate
    (all channels, open filter, noiseless fake, AO2 responses)."""
    AllData.clear()
    AllData.fakeit(1, FakeitSettings(response=RMF, arf=ARF_OPEN, exposure=EXPOSURE), applyStats=False, noWrite=True)
    rate_open = AllData(1).rate[3]
    AllData.clear()
    filt, rate = ('open', rate_open) if rate_open < TELEM_LIMIT else ('ND', rate_open * ND_TRANS)
    f_hpmp = hpmp_fraction(rate)
    f_telem = min(1., TELEM_LIMIT / rate)
    return {'filter': filt, 'rate_open': rate_open, 'rate': rate, 'f_hpmp': f_hpmp, 'f_telem': f_telem,
            'exposure': EXPOSURE * f_hpmp * f_telem}


def arf_for(filt):
    """AO2 arf, multiplied by the AO1 filter/open transmission if a filter is used."""
    if filt == 'open':
        return ARF_OPEN
    out = os.path.join(SIM_DIR, 'resp', os.path.basename(ARF_OPEN).replace('.arf', '_fw%s.arf' % filt))
    if not os.path.exists(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with fits.open(AO1_ARF['open']) as h_o, fits.open(AO1_ARF[filt]) as h_f, fits.open(ARF_OPEN) as h:
            e_ao1 = 0.5 * (h_o[1].data['ENERG_LO'] + h_o[1].data['ENERG_HI'])
            with np.errstate(divide='ignore', invalid='ignore'):
                ratio = np.where(h_o[1].data['SPECRESP'] > 0, h_f[1].data['SPECRESP'] / h_o[1].data['SPECRESP'], 0.)
            e = 0.5 * (h[1].data['ENERG_LO'] + h[1].data['ENERG_HI'])
            h[1].data['SPECRESP'] = h[1].data['SPECRESP'] * np.interp(e, e_ao1, ratio)
            h[1].header.add_history('multiplied by the %s/open transmission of the AO1 arfs (kp_se_simu.py)' % filt)
            h.writeto(out)
    return out


# ----------------------------------------------------------------- fake, fit, save
def spec_name(row, lam, epoch):
    return '%s_L%g_ep%d' % (row, lam, epoch)


def spec_seed(row, lam, epoch):
    """Poisson seed of one spectrum (epoch 0 = the base spectrum of the left panels)."""
    return 1000 * (ROWS.index(row) + 1) + 100 * LAM_SEED_IDX[lam] + epoch


def fake(row, lam, epoch, unit_fluxes, seed):
    """Fake one spectrum of the true model (Poisson noise, seed fixed) with the instrument setup of its count
    rate; returns (model, idx, free, pars, setup)."""
    pars = true_params(row, epoch)
    AllData.clear()
    m, idx, free = build_model(row, lam, pars, unit_fluxes)
    setup = instrument_setup()
    out = os.path.join(RUN_DIR, 'spectra', spec_name(row, lam, epoch) + '.pi')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.exists(out):
        os.remove(out)
    Xset.seed = seed
    AllData.fakeit(1, FakeitSettings(response=RMF, arf=arf_for(setup['filter']), exposure=setup['exposure'],
                                     fileName=out), applyStats=True)
    return m, idx, free, pars, setup


def save_plot_data(path):
    """Left-panel data of the loaded spectrum: rebinned data + folded model in PLOT_BAND, and the
    unbinned folded model."""
    AllData.notice('all')
    AllData.ignore('**-%.3f %.3f-**' % PLOT_BAND)
    Plot.device = '/null'
    Plot.xAxis = 'keV'
    Plot.setRebin(0, 1)
    Plot('ldata')
    x_unb, mod_unb = np.array(Plot.x()), np.array(Plot.model())
    Plot.setRebin(*PLOT_REBIN)
    Plot('ldata')
    np.savez(path, x=Plot.x(), xerr=Plot.xErr(), y=Plot.y(), yerr=Plot.yErr(), model=Plot.model(),
             x_unb=x_unb, model_unb=mod_unb)
    Plot.setRebin(0, 1)


def collect(m, idx, labels):
    """Fitted value, covariance sigma and error bounds of the given labels."""
    res = {}
    for lab in labels:
        par = m(idx[lab])
        err = par.error
        res[lab] = {'val': par.values[0], 'sigma': par.sigma, 'lo': err[0], 'hi': err[1], 'flags': err[2]}
    return res


UFO_PREFIXES = ('em_ufo.', 'abs_ufo.')


def part_out(row, lam, epoch, part):
    return os.path.join(FITS_MAIN if part == 'main' else FITS_UFO, spec_name(row, lam, epoch) + '.json')


def fit_part(m, idx, free, row, part):
    """Fit the loaded spectrum with the model m (true parameters) for one part: 'main' = every zone but the UFO
    (UFO frozen at the truth), 'ufo' = the UFO and the continuum normalisation (other zones frozen at the truth).
    1 sigma errors (error command) on the static zone and jet redshifts ('main') or the UFO ('ufo'). Returns
    (fit, err) dicts of collect()."""
    lab_of = {i: lab for lab, i in idx.items()}
    kind = ROW_KIND[row]
    pref = 'abs_' if kind == 'absorbed' else 'em_'
    if part == 'main':
        sel = [i for i in free if not lab_of[i].startswith(UFO_PREFIXES)]
        #jet row: only the jet Doppler shifts and temperature are shown
        error_labels = ['jet_r.z', 'jet_b.z', 'jet_r.kT'] if kind == 'jet' else \
            [pref + zone + '.' + p for zone in ERROR_ZONES for p in ['logxi', 'nh', 'z']]
        if kind == 'pcygni':
            error_labels += ['abs_' + zone + '.nh' for zone in ERROR_ZONES]
    else:
        #the UFO emission norm stays at its true value (Omega/4pi = 1 in the obscured rows, Maxime 2026-12-03): free,
        #it is degenerate with the N_H of this optically thin zone
        sel = [i for i in free if lab_of[i].startswith(UFO_PREFIXES) and not lab_of[i].endswith('.norm')]
        if kind == 'jet':
            #one overall normalisation of the SS 433 model: the other norms follow jet_r.norm
            ref = idx['jet_r.norm']
            for lab in ['jet_b.norm', 'g1.norm', 'g2.norm']:
                m(idx[lab]).link = '%.10g*p%d' % (m(idx[lab]).values[0] / m(ref).values[0], ref)
            sel.append(ref)
        else:
            sel.append(idx['disk.norm'])
        error_labels = [pref + 'ufo.' + p for p in ['logxi', 'nh', 'z']] + (['abs_ufo.nh'] if kind == 'pcygni' else [])
    #build_model leaves every fit parameter free: freeze them all at the truth, then free this part's only
    for i in free:
        m(i).frozen = True
    for i in sel:
        m(i).frozen = False
    Fit.statMethod = 'cstat'
    Fit.query = 'yes'
    Fit.nIterations = 1000
    Fit.criticalDelta = 0.01
    Fit.perform()
    Fit.perform()
    #error restarts from a new minimum if it finds one (flag 1 = 'T'), at most 3 times
    err_pars = ' '.join(str(idx[lab]) for lab in error_labels)
    for attempt in range(3):
        try:
            Fit.error('maximum 1000. 1.0 ' + err_pars)
        except Exception:
            #XSPEC aborts the error command when it finds a new minimum that a refit does not improve (seen on
            #weak, unconstrained UFOs at the log xi table edge): refit, then search without refitting ('nonew');
            #if that fails too, the saved bounds are unusable and the covariance sigma is used instead
            Fit.perform()
            try:
                Fit.error('nonew maximum 1000. 1.0 ' + err_pars)
            except Exception:
                print('error command failed twice (%s, %s): covariance errors only' % (row, part), flush=True)
            break
        if not any(m(idx[lab]).error[2][0] == 'T' for lab in error_labels):
            break
        Fit.perform()
    all_labels = [lab for lab in idx if m(idx[lab]).frozen is False and m(idx[lab]).link == '']
    return collect(m, idx, sorted(set(all_labels) - set(error_labels))), collect(m, idx, error_labels)


def base_files(row, lam):
    """Left-panel plot data and instrument setup of the epoch-0 spectrum (the setup json is written last)."""
    stem = os.path.join(RUN_DIR, 'plot', spec_name(row, lam, 0))
    return stem + '.npz', stem + '_setup.json'


def todo(row, lam, epoch, parts=('main', 'ufo')):
    """(parts still to fit, whether the left-panel data are still to save) for one spectrum (no UFO fit in the
    jet row since v4)."""
    left = [p for p in parts if not os.path.exists(part_out(row, lam, epoch, p))
            and not (p == 'ufo' and ROW_KIND[row] == 'jet')]
    return left, epoch == 0 and not os.path.exists(base_files(row, lam)[1])


def fit_spectrum(row, lam, epoch, unit_fluxes, parts=('main', 'ufo')):
    """Fake one spectrum of the full true model (and, for epoch 0, save the left-panel data), then fit it
    once per part (fresh model at the truth each time). Each part is saved as one json (FITS_MAIN /
    FITS_UFO); parts already saved are skipped."""
    parts, base = todo(row, lam, epoch, parts)
    if not parts and not base:
        return
    seed = spec_seed(row, lam, epoch)
    #XSPEC 13 analytic gradients give a zero derivative for the redshift of mtable AND atable components
    #(checked 2026-12-03: the atable z never moved and their covariance was garbage), so finite differences
    Xset.addModelString('DISABLE_ANALYTIC_GRAD', 'yes')
    t0 = time.time()
    m, idx, free, pars, setup = fake(row, lam, epoch, unit_fluxes, seed)
    if base:
        npz, setup_file = base_files(row, lam)
        os.makedirs(os.path.dirname(npz), exist_ok=True)
        save_plot_data(npz)
        dump_json(setup, setup_file)
        print(spec_name(row, lam, epoch), 'left-panel data saved', flush=True)
        AllData.notice('all')
    AllData.ignore('**-%.3f %.3f-**' % FIT_BAND)
    for part in parts:
        t1 = time.time()
        #fresh model at the true parameters (the data stay loaded)
        m, idx, free = build_model(row, lam, pars, unit_fluxes)
        fit, err = fit_part(m, idx, free, row, part)
        res = {'row': row, 'kind': ROW_KIND[row], 'lam': lam, 'epoch': epoch, 'part': part, 'run': RUN_TAG,
               'seed': seed, 'setup': setup, 'obsc_k': OBSC_K[row], 'true': pars, 'cstat': Fit.statistic,
               'dof': Fit.dof, 'fit': fit, 'err': err, 't_fit': time.time() - t1, 't_total': time.time() - t0}
        os.makedirs(os.path.dirname(part_out(row, lam, epoch, part)), exist_ok=True)
        dump_json(res, part_out(row, lam, epoch, part))
        print(spec_name(row, lam, epoch), part, 'done in %.0f s' % (time.time() - t1), flush=True)


def dump_json(obj, path):
    """Write through a temporary file + rename, so a run killed while writing never leaves a truncated
    result (the resume logic would otherwise skip or crash on it)."""
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1, default=float)
    os.replace(tmp, path)


# ----------------------------------------------------------------- checks
def check_table():
    """Folded AO2 count spectra (2-12 keV) of the full and reduced emission tables at node and off-node
    points: max relative difference per channel and on the 2-10 keV total."""
    points = [(4.0, 40., 300., 0.), (3.5, 5., 200., 0.0017), (4.53, 7.3, 400., -0.0017), (5.0, 1., 1000., -0.0954),
              (2.7, 300., 50., 0.003)]
    out = {}
    for name, table in [('full', EM_TABLE_FULL), ('reduced', EM_TABLE)]:
        spectra = []
        for logxi, nh, vt, z in points:
            AllData.clear()
            AllModels.clear()
            m = Model('atable{%s}' % table)
            for i, v in enumerate([logxi, nh, vt, z]):
                m(i + 1).values = [v, 0.01, -1, -1, 1e4, 1e4] if i == 3 else v
            m(5).values = 1e-9
            AllData.fakeit(1, FakeitSettings(response=RMF, arf=ARF_OPEN, exposure=5e4), applyStats=False, noWrite=True)
            AllData.ignore('**-2. 12.-**')
            spectra.append(np.array(AllData(1).values))
        out[name] = spectra
    for k, pt in enumerate(points):
        f, r = out['full'][k], out['reduced'][k]
        ok = f > 1e-6 * f.max()
        print('point logxi %.2f nh %.1f vturb %.0f z %.4f: max |r/f-1| per channel %.2e, total ratio %.8f'
              % (*pt, np.max(np.abs(r[ok] / f[ok] - 1)), r.sum() / f.sum()))


def pcyg_ew():
    """EWs (eV) of each P-Cygni zone in emission and absorption, in the band of its Fe K lines, and the
    N_H(abs)/N_H(em) ratio giving absorption EWs of 10% and 30% of the emission EW."""
    AllModels.clear()
    AllData.clear()
    ener = np.linspace(5.5, 9.5, 40001)
    AllModels.setEnergies('5.5 9.5 40000 lin')
    de = np.diff(ener)
    em_c = 0.5 * (ener[1:] + ener[:-1])
    f_disk = continuum_unit_fluxes()[0]
    AllModels.setEnergies('5.5 9.5 40000 lin')
    lam = 0.1
    #the ISM absorbs lines and continuum alike, so the EWs are computed without it
    mc = Model('diskbb')
    mc(1).values = DISK_TIN
    mc(2).values = FLUX_2_10[lam] / f_disk
    cont = np.array(mc.values(0)) / de
    pars = true_params('pcygni', 0)
    results = {}
    for zone in ZONES:
        p = pars[zone]
        z_em, z_abs = z_of_v(p['v'] + p['vturb'] / 2), z_of_v(p['v'] - p['vturb'] / 2)
        #Fe K band of this zone: 6.3-7.2 keV rest, from the emission (lowest) to the absorption (highest) shift
        band = (em_c > 6.3 / (1 + z_em)) & (em_c < 7.2 / (1 + z_abs))
        AllModels.clear()
        me = Model('atable{%s}' % EM_TABLE)
        for i, v in enumerate([p['logxi'], p['nh'], p['vturb']]):
            me(i + 1).values = v
        me(4).values = [z_em, 1e-4, -0.2, -0.2, 0.2, 0.2]
        me(5).values = OBSC_K['pcygni'] * em_norm(lam)
        ew_em = 1e3 * np.sum((np.array(me.values(0)) / de / cont)[band] * de[band])
        AllModels.clear()
        #flat powerlaw (Gamma 0, norm 1): values / bin width = transmission
        ma = Model('mtable{%s}*powerlaw' % ABS_TABLE)
        ma(5).values = 0.
        ma(6).values = 1.
        ew_abs = []
        #absorber N_H from the table minimum (0.01e22) to N_H(em)
        fracs = np.logspace(np.log10(0.0101 / p['nh']), 0, 61)
        for fr in fracs:
            for i, v in enumerate([p['logxi'], p['nh'] * fr, p['vturb']]):
                ma(i + 1).values = v
            ma(4).values = [z_abs, 1e-4, -0.2, -0.2, 0.2, 0.2]
            trans = np.array(ma.values(0)) / de
            ew_abs.append(1e3 * np.sum((1 - trans)[band] * de[band]))
        ew_abs = np.array(ew_abs)
        ratio = ew_abs / ew_em
        f0 = PCYG_ABS_FRAC['pcygni']
        res = {'ew_em': float(ew_em), 'ew_abs_at_%.2f' % f0: float(np.interp(np.log10(f0),
                                                                                  np.log10(fracs), ew_abs))}
        for target in [0.1, 0.3]:
            res['frac_for_%d%%' % (100 * target)] = float(10 ** np.interp(target, ratio, np.log10(fracs))) \
                if ratio.min() < target < ratio.max() else None
        results[zone] = res
        print(zone, res)
    AllModels.setEnergies('reset')
    return results


def ufo_overlap(nh_ufo_list=(1., 2.5), thresh=0.005, band=(2., 12.), v_ufo=ZONE_V['ufo']):
    """Does the UFO (-0.1c) overlap in energy with the features of the other zones? Base parameters,
    1 eV grid, no instrument. Emission: each zone's flux / continuum (obscured rows, K=OBSC_K, 0.1 L_Edd;
    the ratio does not depend on L). Absorption (absorbed row N_H): 1 - T / local upper envelope of T
    (95th percentile over 300 eV), so that the broad continuum suppression is not counted as a feature.
    For each UFO feature (> thresh of the continuum), prints its energy range, peak depth, and the largest
    feature of the other zones inside it, as is and with the range widened by the largest relative shift
    the draws allow (2 x DV_MAX). v_ufo: UFO velocity tested (km/s)."""
    from scipy.ndimage import percentile_filter, label
    AllModels.clear()
    AllData.clear()
    n = int(round((band[1] - band[0]) * 1000))
    AllModels.setEnergies('%g %g %d lin' % (band[0], band[1], n))
    ener = np.linspace(band[0], band[1], n + 1)
    de = np.diff(ener)
    e_c = 0.5 * (ener[1:] + ener[:-1])
    f_disk = continuum_unit_fluxes()[0]
    AllModels.setEnergies('%g %g %d lin' % (band[0], band[1], n))
    lam = 0.1
    mc = Model('diskbb')
    mc(1).values = DISK_TIN
    mc(2).values = FLUX_2_10[lam] / f_disk
    cont = np.array(mc.values(0)) / de

    def em_profile(zone, nh):
        AllModels.clear()
        me = Model('atable{%s}' % EM_TABLE)
        for i, v in enumerate([ZONE_LOGXI[zone], nh, ZONE_VTURB[zone]]):
            me(i + 1).values = v
        me(4).values = [z_of_v(zone_v[zone]), 1e-4, -0.2, -0.2, 0.2, 0.2]
        me(5).values = OBSC_K['emission'] * em_norm(lam)
        return np.array(me.values(0)) / de / cont

    def abs_profile(zone, nh):
        AllModels.clear()
        ma = Model('mtable{%s}*powerlaw' % ABS_TABLE)
        ma(5).values = 0.
        ma(6).values = 1.
        for i, v in enumerate([ZONE_LOGXI[zone], nh, ZONE_VTURB[zone]]):
            ma(i + 1).values = v
        ma(4).values = [z_of_v(zone_v[zone]), 1e-4, -0.2, -0.2, 0.2, 0.2]
        t = np.array(ma.values(0)) / de
        return 1 - t / percentile_filter(t, 95, size=301, mode='nearest')

    widen = 2 * DV_MAX / C_KMS
    zone_v = dict(ZONE_V, ufo=v_ufo)
    results = {}
    for geom, prof, nh_base in [('emission', em_profile, NH_EM), ('absorption', abs_profile, NH_ABSROW)]:
        main = np.sum([np.abs(prof(zone, nh_base[zone])) for zone in ZONES if zone != 'ufo'], axis=0)
        for nh_u in nh_ufo_list:
            ufo = np.abs(prof('ufo', nh_u))
            lab, n_feat = label(ufo > thresh)
            feats = []
            for k in range(1, n_feat + 1):
                sel = lab == k
                e_lo, e_hi = e_c[sel].min(), e_c[sel].max()
                wide = (e_c >= e_lo * (1 - widen)) & (e_c <= e_hi * (1 + widen))
                feats.append({'e_lo': float(e_lo), 'e_hi': float(e_hi), 'ufo_peak': float(ufo[sel].max()),
                              'e_peak': float(e_c[sel][np.argmax(ufo[sel])]),
                              'main_max': float(main[sel].max()), 'main_max_widened': float(main[wide].max()),
                              'e_main_widened': float(e_c[wide][np.argmax(main[wide])])})
            results['%s_nh%g' % (geom, nh_u)] = feats
            print('\n%s, UFO N_H %g e22: %d features > %.1f%% of the continuum' % (geom, nh_u, n_feat, 100 * thresh))
            for f in feats:
                print('  %.3f-%.3f keV (peak %.3f keV, %.1f%%): other zones max %.1f%% inside, %.1f%% within +-%.0f km/s '
                      '(at %.3f keV)' % (f['e_lo'], f['e_hi'], f['e_peak'], 100 * f['ufo_peak'], 100 * f['main_max'],
                                         100 * f['main_max_widened'], 2 * DV_MAX, f['e_main_widened']))
    AllModels.setEnergies('reset')
    return results


# ----------------------------------------------------------------- runner
if __name__ == '__main__':
    if len(sys.argv) > 1:
        WHAT = sys.argv[1]
    #further arguments: row names and/or Eddington ratios (e.g. "fits jet 0.01 0.1")
    args = sys.argv[2:]
    rows = [a for a in args if a in ROWS] or ROWS
    lambdas = [float(a) for a in args if a not in ROWS] or LAMBDAS
    Xset.chatter = 0
    Xset.logChatter = 0
    Xset.abund = 'angr'
    Xset.xsect = 'vern'
    #the default AtomDB of this XSPEC (3.1.2) is not installed: (b)vapec would silently be zero
    Xset.addModelString('APECROOT', '3.1.3')
    Xset.addModelString('NEIAPECROOT', '3.1.3')
    #XSPEC 13 analytic gradients give a zero derivative for mtable redshifts
    disable_anal_grad()
    os.makedirs(RUN_DIR, exist_ok=True)

    if WHAT == 'reduce_table':
        from pion_tools import reduce_table_energies
        reduce_table_energies(EM_TABLE_FULL, EM_TABLE)

    elif WHAT == 'check_table':
        check_table()

    elif WHAT == 'ephemeris':
        t_ep, zb, zr = jet_epochs()
        for t, b, r in zip(t_ep, zb, zr):
            print('t %5.1f d  z_b %+.4f (v %+7.0f km/s)  z_r %+.4f' % (t, b, v_of_z(b), r))

    elif WHAT == 'pcyg_ew':
        res = pcyg_ew()
        dump_json(res, PCYG_EW_FILE)

    elif WHAT == 'ufo_overlap':
        #optional argument: UFO velocity in km/s (default ZONE_V['ufo'])
        v_ufo = float(sys.argv[2]) if len(sys.argv) > 2 else ZONE_V['ufo']
        res = ufo_overlap(v_ufo=v_ufo)
        json.dump(res, open(os.path.join(SIM_DIR, 'ufo_overlap_v%.0f.json' % v_ufo), 'w'), indent=1)

    elif WHAT == 'import_v1':
        #v1 fits of the obscured rows at 0.01-1 L_Edd, used as the main-zone fits since v2 (Maxime 2026-12-03: their
        #main zones are kept; only the UFO is refitted, on new spectra)
        os.makedirs(FITS_MAIN, exist_ok=True)
        n = 0
        for row in ['emission', 'jet', 'pcygni', 'pcygni_ew10']:
            for lam in [0.01, 0.1, 1.]:
                for ep in range(N_EPOCHS + 1):
                    src = os.path.join(V1_DIR, 'fits', spec_name(row, lam, ep) + '.json')
                    out = part_out(row, lam, ep, 'main')
                    if os.path.exists(out) or not os.path.exists(src):
                        continue
                    r = json.load(open(src))
                    r.update({'part': 'main', 'run': 'v1', 'note': 'v1 fit (UFO at -0.1c, N_H 1e22, free in the fit): '
                                                                  'only its main zones are used since v2'})
                    dump_json(r, out)
                    n += 1
        print('imported %d v1 fits' % n)

    elif WHAT == 'run':
        #work queue shared by the parallel processes of run.sh: one unit = one spectrum (fake, left-panel data
        #for epoch 0, main and/or UFO fits). A process claims a unit by creating RUN_DIR/claims/<spectrum> (atomic),
        #so no spectrum is handled twice; run.sh empties the claims at each launch (stopped units restart).
        unit = continuum_unit_fluxes()
        claims = os.path.join(RUN_DIR, 'claims')
        os.makedirs(claims, exist_ok=True)
        units = [(row, lam, ep) for row in rows for lam in lambdas for ep in range(N_EPOCHS + 1)]
        #slowest first: spectra still needing a main fit, lowest luminosities first
        units.sort(key=lambda u: ('main' not in todo(*u)[0], LAMBDAS.index(u[1]), ROWS.index(u[0]), u[2]))
        for row, lam, ep in units:
            parts, base = todo(row, lam, ep)
            if not parts and not base:
                continue
            try:
                fd = os.open(os.path.join(claims, spec_name(row, lam, ep)), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, str(os.getpid()).encode())
                os.close(fd)
            except FileExistsError:
                continue
            try:
                fit_spectrum(row, lam, ep, unit)
            except Exception as exc:
                print(spec_name(row, lam, ep), 'FAILED', repr(exc), flush=True)
        print('queue finished', flush=True)
