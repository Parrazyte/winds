"""
Created by Claude Code, model Sonnet 5.5 (claude-sonnet-5-5), 2026-10-22.
Assisted by Claude Code, model Opus 5.5 (claude-opus-5-5), 2026-11-15: step 18 (chain behaviour figures), step 19
(parameter table).

Test of run_chain() on the MAXI J1543-564 XRISM/Resolve pion model (TBabs x 3 pion absorbers x
(powerlaw + diskbb) + pion emission table). Running the whole file does: restore the model, set the
parameter limits and priors, then the ONE run (or check) chosen by the WHAT variable below (default:
nested sampling, step 4). Each other run or check is a block selected by WHAT (steps 5-11).

Why nest and not gw: the first all-free gw chain (40 walkers x 1500 steps) did not converge (R-hat
1.3-1.45, ESS 60-90, tau about 200). The cause is absorber 1: its (log Nh, log v_rms) posterior is a
narrow curved ridge about 1.4 dex long, clipped at the v_rms = 3 km/s hard limit (step 11 plots it),
and gw samples in linear Nh and v_rms where such a ridge is a very poor shape for an affine-invariant
ensemble. nest needs no tau and no shape assumption. Its cost on this model is unknown (only tested on
a fake spectrum so far): watch the first minutes.

Why the model is restored here and not by run_chain(xcm=...): the prior ranges are the HARD limits
of the parameters, and a log-uniform prior needs a positive lower limit. The limits are set below
after the restore, and run_chain(xcm=...) would restore the xcm again and overwrite them. The
session must stay in the pion directory (the xcm names the tables by relative path, moving away
crashes the fit); run_chain does not move it when xcm is None.

Priors (family 'jeffreys' = uniform in ln(theta), p(theta) ~ 1/theta: equal probability per decade;
family 'cons' = uniform in theta):
    jeffreys  TBabs nH, powerlaw norm, diskbb norm, pion Nh and v_rms of the 3 absorbers, and the
              covering factor (pion_emit.norm)
    cons      rlogxi (already a log10, so flat is already log-uniform: jeffreys on it would be
              wrong and load_priors refuses it), absorber z (a velocity, linear in z), diskbb Tin
Only the limits of the data-constrained parameters (nH, norms, Tin) are changed, to a window far
wider than their posterior; the Nh and v_rms limits stay those of the pion tables.

Fine zone-1 model (steps 14-16, WHAT 'gw_fine...', 2026-11-02): same model, with zone 1 (pion_abs_3,
parameters 6-9) on the local fine table computed with SPEX 3.08.1 (spex/pion_runner_MAXIJ1543.py,
section zone1_fine: log xi 4.2-5.4 by 0.05, Nh 2.51-25.1 by 0.05 dex, v_rms 47.5-300 km/s by 0.02 dex)
and the other tables reduced to full resolution in 1.5-12 keV (identical models over 2-10 keV), all in
photo/pion_runs/reduced_tables with the xcm FINE_XCM, restored from that directory. The zone-1 hard
limits, hence its prior ranges, become the fine table's range: a truncation outside every sample of the
coarse-table chain. At the coarse best fit the C-stat is 16911.57 with the fine table against 16905.71
with the coarse one: the refit run_chain does first (two Fit.perform) gives the new best fit. These chains
are sampled directly with uniform priors on the covering factor and the three v_rms (priors_fine).
"""

import os
import sys

POSTERIOR_DIR = '/home/parrazyte/Documents/Work/Scripts/Python/winds/observations/spectral_analysis/posterior'
sys.path.insert(0, POSTERIOR_DIR)

import faulthandler; faulthandler.enable()
from xspec import AllModels, Xset
from chain_runner import run_chain

PION_DIR = '/run/media/parrazyte/crucial_SSD/Observ/BHLMXB/XRISM/MAXIJ1543-564/photo/pion'
XCM = 'fit_3comp1em_gamma2.xcm'
OUT_DIR = os.path.join(PION_DIR, 'posterior')
PILOT = os.path.join(OUT_DIR, 'MAXIJ1543_3pion_pilot.fits')
ALL_FREE = os.path.join(OUT_DIR, 'MAXIJ1543_3pion_all_free.fits')
#chain file read by the 'drift' and 'plot' blocks: the long gw run (3 h 53 min, R-hat 1.03-1.06, ESS 320-1130)
CHAIN_FILE = os.path.join(OUT_DIR, 'MAXIJ1543_3pion_all_free_long.fits')
#the covering factor is part of the absorber, tagged as such in the sidecar (corner plot groups)
ABSORBERS = ('mtable', 'pion_abs', 'pion_emit')
CONTINUUM = ('TBabs.nH', 'powerlaw.norm', 'diskbb.Tin', 'diskbb.norm')
#fine zone-1 model (steps 14-16): tables, xcm and chains in their own directory
FINE_DIR = '/run/media/parrazyte/crucial_SSD/Observ/BHLMXB/XRISM/MAXIJ1543-564/photo/pion_runs/reduced_tables'
FINE_XCM = 'fit_3comp1em_gamma2_fine_zone1_fine.xcm'
FINE_OUT_DIR = os.path.join(FINE_DIR, 'posterior')
FINE_PILOT = os.path.join(FINE_OUT_DIR, 'MAXIJ1543_3pion_fine_pilot.fits')
FINE_CHAIN = os.path.join(FINE_OUT_DIR, 'MAXIJ1543_3pion_fine_long.fits')

#WHAT TO RUN: one value, the rest of the file always does steps 1-3 (restore, limits, priors) first.
#    'nest'            step 4: nested sampling, ONE process, about 12 GB of memory, 1 core
#    'gw_long'         step 7: long gw chain, 20 workers, about 4 GB, 20 cores
#    'gw_pilot', 'gw_prod', 'gw_conditional', 'gw_medium'   the other gw runs (steps 5, 6, 8, 9)
#    'drift', 'plot'   steps 10, 11: read an existing chain file, no sampling
#    'gw_continue_test'  step 12: test of the append on a copy of the pilot chain (3 min)
#    'gw_continue'       step 13: append 63125 steps per walker to the long chain (about 11 h, 10 workers)
#    'gw_fine_pilot', 'gw_fine', 'gw_fine_continue'   steps 14-16: the fine zone-1 model (its own xcm,
#                      directory and chain files; steps 1-3 then restore that model)
#    'gw_fine_repair'  after step 16 was stopped: check and trim the partial chain, before continuing
#    'gw_fine_modes'   step 17: is the weight of the two zone-3 modes measured? (read only)
#    'gw_fine_behavior'  step 18: figures of the fine chain along its length and of its discard (read only)
#    'table'           step 19: parameter table of the paper from the fine chain (chain quantiles per zone-3 mode,
#                      best fit in each mode, flux on 1000 draws), JSONs + .tex + report. Restores the fine chain's
#                      _bestfit.xcm at step 1 instead of FINE_XCM. About 10-20 min, about 3 GB
#    'table_tex'       step 19: the .tex and report only, from the JSONs of 'table' (no XSPEC, steps 1-2 skipped): to
#                      change the layout or TABLE_PION_CONFIG without recomputing
#    anything else (e.g. 'setup')   only steps 1-3
#'nest' and 'gw_long' can run AT THE SAME TIME, each in its own console (24 cores, about 16-17 GB in
#total, keep 5 GB free); they write to different files, so set WHAT in each console before running.
WHAT = 'gw_fine_continue'
#gw evaluates the 20 proposals of each half-ensemble on min(n_parallel, 20) workers, in rounds (XSPEC
#Chain.cxx, ProcessManager.cxx): 10 workers = 2 rounds, as 14 does. Measured 0.0151 s per walker-step
#with 20 workers and 0.0163 s with 14: above 10 the machine (12 physical cores) is the limit, and each
#busy worker caches about 0.25 GB of pion table privately.
n_parallel_standard=10
#if the machine runs out of memory the kernel kills the process with the highecontinuest oom score first,
#normally the biggest one (nest, 12 GB, hours of work). The gw runs are the cheaper ones to lose and
#they use little memory, so they are made preferred victims: the score adjustment is inherited by the
#XSPEC worker processes forked later. Raising your own adjustment needs no privilege.
if WHAT.startswith('gw'):
    with open('/proc/self/oom_score_adj', 'w') as f:
        f.write('500')

# 1. load the model, from its directory, and stay in it: the coarse-table model from the pion
#directory, or for steps 14-16 the fine zone-1 model from FINE_DIR
FINE = WHAT.startswith('gw_fine') or WHAT.startswith('table')
#blocks that need no XSPEC model: steps 1-2 skip the restore and the limits
READ_ONLY = ('table_tex',)
os.makedirs(FINE_OUT_DIR if FINE else OUT_DIR, exist_ok=True)
os.chdir(FINE_DIR if FINE else PION_DIR)
if WHAT == 'table':
    #the table's fit part starts at the maximum-likelihood best fit of the fine chain (run_chain's refit, saved with
    #the limits of step 2 and the priors of the chain; step 19 turns bayes off)
    Xset.restore(FINE_CHAIN[:-5] + '_bestfit.xcm')
elif WHAT not in READ_ONLY:
    Xset.restore(FINE_XCM if FINE else XCM)

#finite-difference gradients instead of the XSPEC 13.0.1 analytic ones. The analytic gradient is zero
#for the mtable z of absorbers 1 and 3 (params 5, 13): LM then cannot move them and the fit covariance
#is 15 x 15 instead of 17 x 17, which breaks the "gaussian fit" walker start of gw. It only affects
#the refit that run_chain does before sampling (best fit, covariance), not the likelihood that nest
#and gw evaluate, so nest does not need it: it is left on so that the refit and the best fit saved
#in the sidecar are correct. Comment this line to go back to the XSPEC default.
Xset.addModelString('DISABLE_ANALYTIC_GRAD', 'yes')

# 2. hard limits = prior range
def set_limits(key_component, par_name, lo=None, hi=None):
    par = getattr(getattr(AllModels(1), key_component), par_name)
    val, delta, hard_min, _, _, hard_max = par.values
    lo = hard_min if lo is None else lo
    hi = hard_max if hi is None else hi
    par.values = [val, delta, lo, lo, hi, hi]
    print('%s.%s limits [%g, %g]' % (key_component, par_name, lo, hi))

if WHAT not in READ_ONLY:
    set_limits('TBabs', 'nH', lo=0.01, hi=100)           #best fit 1.85 +- 0.05, 1e22 cm-2
    set_limits('powerlaw', 'norm', lo=1e-5, hi=10)       #best fit 9e-3 +- 6e-4
    set_limits('diskbb', 'norm', lo=1, hi=1e5)           #best fit 160 +- 4
    set_limits('diskbb', 'Tin', lo=0.1, hi=5)            #best fit 0.903 +- 0.003 keV
    #covering factor: the upper limit is the physical one (4 pi covering, already in the xcm), the
    #lower one is 1/1000 of it: below that the covering factor is unconstrained by the data
    cov_max = AllModels(1).pion_emit.norm.values[5]
    set_limits('pion_emit', 'norm', lo=cov_max / 1000.)

# 3. priors
priors = {
    'TBabs.nH': 'jeffreys',
    'powerlaw.norm': 'jeffreys',
    'diskbb.norm': 'jeffreys',
    'diskbb.Tin': 'cons',
    'pion_emit.norm': 'jeffreys',
}
for comp in ('pion_abs', 'pion_abs_3', 'pion_abs_4'):
    priors[comp + '.rlogxi'] = 'cons'
    priors[comp + '.Nh/1.0e22'] = 'jeffreys'
    priors[comp + '.v_rms_[km/s]'] = 'jeffreys'
    priors[comp + '.z'] = 'cons'

#priors of the fine zone-1 chains (steps 14-16): uniform on the covering factor and the v_rms of the three
#zones, the priors of the results (contour_maker.MAXIJ1543_UNIFORM_PRIOR_PARAMS), sampled directly instead
#of reweighting a jeffreys chain (that reweighting kept a Kish ESS fraction of 0.45 on the coarse long
#chain). The plotting functions recognise these chains and skip the reweighting (contour_maker.jeffreys_keys)
priors_fine = dict(priors)
priors_fine['pion_emit.norm'] = 'cons'
for comp in ('pion_abs', 'pion_abs_3', 'pion_abs_4'):
    priors_fine[comp + '.v_rms_[km/s]'] = 'cons'

# 4. nested sampling (the run of this file). Handles the curved absorber-1 ridge and the bimodality
#flag on the covering factor without tau, and gives the evidence logZ. Every free parameter has a
#bounded prior, as nest requires. nLive (400) and the termination tolerance are XSPEC defaults, not
#run_chain arguments. There is no MCMC verdict: read nest_run['nest'] (converged, n_modes, n_like,
#logZ) and the equal-weight resampled posterior samples in the fits file.
#run_chain refuses to start if the .fits, .json, .log or _bestfit.xcm of this name already exist
#(also from an interrupted run), so rerunning the file stops here instead of overwriting hours of
#work: pass overwrite=True to start over. Resuming from the nest checkpoint (<file>.ckpt.fits) is
#untested: from the code it needs the .json, .log and _bestfit.xcm of the interrupted run deleted
#(keep the checkpoint), then a rerun with overwrite=False.
#NEST_PARALLEL: number of WORKER PROCESSES (XSPEC "parallel nest K", capped at nLive/10 = 40).
#With 20 the first attempt (2026-10-23) was killed by the kernel (out of memory, 30 GB, no swap)
#about 30 s after the start, at iteration ~300. The exact cause is not established: gw runs with 20
#parallel walkers (also XSPEC "processes") did not run out of memory, so nest's workers must use
#much more memory each than gw's (own copy of the model and of the 2.8 GB pion tables is the
#suspect), or something else was holding memory. None = a single process (safe: what the first gw
#pilots used). To speed up: start with None, look at the RSS of the python
#process (`ps -o rss= -p <pid>`, in kB, after the first minute), then set
#K <= (free memory in GB - 4) / (RSS in GB), and close the other XSPEC consoles first.
NEST_PARALLEL = None
if WHAT == 'nest':
    nest_run = run_chain(os.path.join(OUT_DIR, 'MAXIJ1543_3pion_nest.fits'), xcm=None, sampler='nest',
                         seed=2029, priors=priors, absorber_components=ABSORBERS,
                         n_parallel=NEST_PARALLEL)
    print(nest_run['nest'])

# ---- the blocks below run only if WHAT selects them. Blocks 5-9 need steps 1-3 run in the same
# ---- console (restore, limits, priors, always done); blocks 10-11 only read an existing chain file.

# 5. gw pilot (100 steps per walker): gives tau, time per step and the proposal actually used. The
#tau of a 100-step pilot is a large underestimate here (14 against about 200 measured later).
if WHAT == 'gw_pilot':
    pilot = run_chain(PILOT, xcm=None, test=True, seed=2026, overwrite=True, priors=priors,
                      absorber_components=ABSORBERS, walkers=40, n_parallel=n_parallel_standard)
    print(pilot['settings']['proposal'], pilot['diagnostics']['verdict'],
          pilot['diagnostics']['recommended_steps_per_walker'])

# 6. gw production chain, all parameters free (26 min, did NOT converge at this length). walkers=40
#(D=17: 2D=34 <= 40 <= 4D=68) divides evenly over n_parallel=n_parallel_standard: 2 rounds, no idle core. The pilot
#tau is flagged unreliable, so the length check plans with 2 x tau: with the 100-step pilot,
#steps_per_walker >= 1440, burn >= 144. Run step 5 first for the pilot sidecar.
if WHAT == 'gw_prod':
    prod = run_chain(ALL_FREE, xcm=None, seed=2027, priors=priors, absorber_components=ABSORBERS,
                     pilot=PILOT[:-5] + '.json', walkers=40, steps_per_walker=1500,
                     burn_per_walker=300, n_parallel=n_parallel_standard)

# 7. much longer gw chain, all parameters free (about 5.7 h: 40 walkers x 23100 steps at 0.022 s).
#Using the first chain's sidecar as the pilot: its tau (208) is unreliable (1500 steps = 7 tau), so
#the check plans with 2 x 208 = 416: steps_per_walker >= 20800, burn >= 2080. The tau of THIS run
#will again be a lower bound if it is shorter than 50 tau: read the post-run verdict.
if WHAT == 'gw_long':
    long_run = run_chain(os.path.join(OUT_DIR, 'MAXIJ1543_3pion_all_free_long.fits'), xcm=None, seed=2030,
                         priors=priors, absorber_components=ABSORBERS, pilot=ALL_FREE[:-5] + '.json',
                         walkers=40, steps_per_walker=21000, burn_per_walker=2100, n_parallel=n_parallel_standard)

# 8. conditional gw chain: continuum frozen at its best fit (D = 13), only the absorbers and the
#covering factor free. Flagged as conditional in the sidecar; its priors cannot include the frozen
#parameters. The pilot check warns that the free parameters differ from the pilot's: expected.
if WHAT == 'gw_conditional':
    cond_long = run_chain(os.path.join(OUT_DIR, 'MAXIJ1543_3pion_conditional_long.fits'), xcm=None,
                          seed=2031, priors={k: v for k, v in priors.items() if k not in CONTINUUM},
                          freeze=CONTINUUM, absorber_components=ABSORBERS, pilot=ALL_FREE[:-5] + '.json',
                          walkers=40, steps_per_walker=21000, burn_per_walker=2100, n_parallel=n_parallel_standard)

# 9. medium gw chain (40 walkers x 3000 steps, burn 500, about 50 min) with the finite-difference
#"gaussian fit" start, as an A/B test against the first all-free chain. Probably not informative any
#more: the ridge of absorber 1 is not fixed by a better starting ball. Needs step 5 for the pilot.
if WHAT == 'gw_medium':
    medium = run_chain(os.path.join(OUT_DIR, 'MAXIJ1543_3pion_fd_medium.fits'), xcm=None, seed=2032,
                       priors=priors, absorber_components=ABSORBERS, pilot=PILOT[:-5] + '.json',
                       walkers=40, steps_per_walker=3000, burn_per_walker=500, n_parallel=n_parallel_standard)

# 10. is a finished gw chain still drifting? read-only, works on any gw chain file of this model.
#per parameter: shift of the walker-averaged position between the first and last third of the
#chain, in units of the overall std (>> 0.3: not stationary), and the std ratio last/first third
#(far from 1: the ensemble was still expanding or contracting). Wide positive parameters in log10.
if WHAT == 'drift':
    import numpy as np
    from chain_diagnostics import read_chain
    chain = read_chain(CHAIN_FILE)
    samples, stat = chain['samples'], chain['statistic']       #(walker, step, par), (walker, step)
    n_third = samples.shape[1] // 3
    print('%-14s %8s %9s' % ('par', 'drift/sd', 'sd ratio'))
    for j, label in enumerate(chain['labels']):
        x = samples[:, :, j]
        if x.min() > 0 and x.max() / x.min() > 100:
            x = np.log10(x)
        first, last = x[:, :n_third], x[:, -n_third:]
        print('%-14s %8.2f %9.2f' % (label[:14], (last.mean() - first.mean()) / x.std(),
                                     last.std() / first.std()))
    print('FIT_STATISTIC: min %.2f, median %.2f, first third median %.2f, last third median %.2f'
          % (stat.min(), np.median(stat), np.median(stat[:, :n_third]), np.median(stat[:, -n_third:])))

# 11. shape of the posterior in (log Nh, log v_rms) for each of the three absorbers, from a gw chain
#file. Result on the first chain: a narrow curved ridge in absorber 1 clipped at v_rms = 3 km/s,
#compact round clouds in absorbers 3 and 4. Colour = step (blue early, yellow late): a cloud still
#growing in the late steps means the chain has not converged.
if WHAT == 'plot':
    import numpy as np
    import matplotlib.pyplot as plt
    from chain_diagnostics import read_chain
    chain = read_chain(CHAIN_FILE)
    samples, keys = chain['samples'], list(chain['keys'])
    n_steps = samples.shape[1]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (key_nh, key_v), title in zip(axes, [(3, 4), (7, 8), (11, 12)],
                                          ['absorber 1', 'absorber 3', 'absorber 4']):
        x = np.log10(samples[:, :, keys.index(key_nh)])
        y = np.log10(samples[:, :, keys.index(key_v)])
        step = np.broadcast_to(np.arange(n_steps), x.shape)
        pts = ax.scatter(x.ravel(), y.ravel(), c=step.ravel(), s=2, cmap='viridis')
        ax.set_xlabel('log10 Nh / 1e22'); ax.set_ylabel('log10 v_rms (km/s)'); ax.set_title(title)
    fig.colorbar(pts, ax=axes, label='step')
    #covering factor (pion_emit.norm, key 22): log10 histogram, with the two hard limits. The bimodality
    #flag (BC 0.63) may only be the pile-up at the physical upper limit plus the flat log-uniform tail
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    ax2.hist(np.log10(samples[:, :, keys.index(22)].ravel()), bins=80)
    for lim in (1.73001e-13, 1.73001e-10):
        ax2.axvline(np.log10(lim), color='r', ls='--')
    ax2.set_xlabel('log10 covering factor norm (pion_emit.norm)')
    plt.show()

# 12. test of continue_chain on a COPY of the 100-step pilot chain (about 3 minutes): appends 40 steps
#per walker and checks that (1) the rows written before are untouched, (2) the file has exactly the
#expected number of rows, (3) the first appended step of each walker continues from its last
#position (a restart from a fresh random cloud would move every walker by about one posterior width),
#(4) the sidecar of the copy gets one "continuations" entry and the backup file exists. The real chain
#is not touched. Needs the same session as the pilot_fd run: steps 1-3 above (priors and limits).
if WHAT == 'gw_continue_test':
    import shutil
    import numpy as np
    from chain_runner import continue_chain
    from chain_diagnostics import read_chain
    src = os.path.join(OUT_DIR, 'MAXIJ1543_3pion_pilot_fd')
    test_dir = os.path.join(OUT_DIR, 'append_test')
    os.makedirs(test_dir, exist_ok=True)
    dst = os.path.join(test_dir, 'append_test')
    for suffix in ('.fits', '.json'):
        shutil.copy2(src + suffix, dst + suffix)
    for leftover in ('_cont1.log', '.fits.bak_cont1'):          #from an earlier test, if any
        if os.path.exists(dst + leftover):
            os.remove(dst + leftover)
    before = read_chain(dst + '.fits')['samples']                #(walker, step, par)
    side = continue_chain(dst + '.fits', steps_per_walker=40, priors=priors, seed=3001, n_parallel=n_parallel_standard,
                          absorber_components=ABSORBERS)
    after = read_chain(dst + '.fits')['samples']
    n_w, n_before, n_par = before.shape
    print('rows: walkers %d, steps %d -> %d (expected %d)' % (n_w, n_before, after.shape[1], n_before + 40))
    print('PASS' if after.shape == (n_w, n_before + 40, n_par) else 'FAIL', ': shape')
    print('PASS' if np.array_equal(after[:, :n_before], before) else 'FAIL', ': old rows untouched')
    #a gw walker either moves (all parameters change) or rejects the move and keeps its row EXACTLY,
    #so continuity is tested on the fraction of walkers whose row is unchanged from one step to the
    #next: at the junction it must be like inside the old part (about 1 - acceptance), whereas a
    #restart from a fresh random cloud would give about 0 (a median of |differences| would be 0 in
    #both cases, as acceptance is below 50%: that first version of this test was empty)
    unchanged = np.all(after[:, 1:n_before] == after[:, :n_before - 1], axis=2).mean()
    at_junction = np.all(after[:, n_before] == after[:, n_before - 1], axis=1).mean()
    print('fraction of walkers with an unchanged row: old part %.2f, at the junction %.2f' %
          (unchanged, at_junction))
    print('PASS' if at_junction > 0.5 * unchanged > 0 else 'FAIL', ': the appended steps continue from the last rows')
    print('PASS' if len(side['continuations']) == 1 and os.path.exists(dst + '.fits.bak_cont1') else 'FAIL',
          ': sidecar entry and backup')

# 13. the real continuation of the long chain, in segments, restarting the console in between (this frees
#the table cache memory, and a crash costs at most one segment). Target 173000 steps per walker, as the
#172596 recommended by the first diagnostics.
#   continuation 1 (seed 3001, 14 workers, 2026-10-23): OOM-killed after 12875 of 76000 steps; the file was
#       trimmed to 21000 + 12875 = 33875 steps per walker and recorded as 'crashed' in the sidecar
#   continuation 2 (seed 3002): 76000 - 12875 = 63125 steps per walker, about 11 h at 0.016 s per walker-step
#   continuation 3 (seed 3003): 76000 steps per walker, reaching 173000
#Safety: the chain file is copied to <file>.bak_cont<k> first, XSPEC writes the rows to the file as it
#runs (a crash keeps what was written), the sidecar is only updated after a complete append. Needs the
#same session as the long run: steps 1-3 above. Close the other applications first (memory), and do not
#make plots of the chain while it runs.
CONTINUE_SEED = 3003
CONTINUE_STEPS = 100000
if WHAT == 'gw_continue':
    from chain_runner import continue_chain
    continue_chain(CHAIN_FILE, steps_per_walker=CONTINUE_STEPS,
                   priors=priors, seed=CONTINUE_SEED, n_parallel=n_parallel_standard,
                   absorber_components=ABSORBERS)

# 14. fine zone-1 model, pilot (100 steps per walker, a few minutes): run_chain first refits (two
#Fit.perform, from the coarse best fit), then samples. Checks that the new best fit is sensible (compare
#its C-stat with 16905.71 of the coarse tables, and look at zone 1), that the fine and reduced tables run
#in the chain workers, and gives the time per step. Its tau (a lower bound) plans step 15.
if WHAT == 'gw_fine_pilot':
    fine_pilot = run_chain(FINE_PILOT, xcm=None, test=True, seed=2040, priors=priors_fine,
                           absorber_components=ABSORBERS, walkers=40, n_parallel=n_parallel_standard)
    print(fine_pilot['best_fit'], fine_pilot['diagnostics']['verdict'],
          fine_pilot['diagnostics']['recommended_steps_per_walker'])

# 15. fine zone-1 model, long chain, first segment: the settings of the coarse long chain (step 7, 40
#walkers x 21000 steps, burn 2100). That chain needed 197000 steps per walker in total (tau up to about
#6000 steps for the absorber parameters): plan to extend this one with step 16 in the same way, judging
#from the diagnostics written after each segment. Needs step 14 (pilot sidecar for the length check).
#   first attempt (seed 2041, 2026-11-02 18:00, stopped by hand): ran on the COARSE model (step 1 only
#       restored the fine xcm for 'gw_fine_pilot'), files moved to FINE_OUT_DIR/coarse_model_by_mistake
#   second attempt (seed 2041, 210000 steps asked, 20 workers, 2026-11-03 01:09-13:39, about 0.0154 s per
#       walker-step): console killed after 73041 steps, so no sidecar. File trimmed to 73041 whole steps
#       (untrimmed copy .fits.interrupted) and the sidecar rebuilt from the pilot's ('reconstructed' entry):
#       continue it with step 16
if WHAT == 'gw_fine':
    fine_long = run_chain(FINE_CHAIN, xcm=None, seed=2041, priors=priors_fine, absorber_components=ABSORBERS,
                          pilot=FINE_PILOT[:-5] + '.json', walkers=40, steps_per_walker=210000,
                          burn_per_walker=2100, n_parallel=n_parallel_standard)

# 16. continuation of the fine long chain, in segments (one console per segment, as step 13): change the
#seed at each segment and record it here with the outcome.
#   continuation 1 (seed 3101, 10 workers, 2026-11-03 13:40 - 11-04 01:23, about 0.019 s per walker-step):
#       console killed after 55349 steps; trimmed to 128390 steps per walker in total (untrimmed copy
#       .fits.interrupted_cont1), recorded as 'interrupted' in the sidecar
#   continuation 2 (seed 3102, 2026-11-04 01:26-13:30, about 0.0136 s per walker-step): stopped after 79736
#       steps; trimmed to 208126 steps per walker (.fits.interrupted_cont2), 'interrupted' in the sidecar.
#       reassess_chain: WARN at every discard (R-hat up to 1.27-1.65, worst v_rms of zone 3), recommended
#       0.5-1.2 M steps per walker: zone 3 jumps between v_rms ~17 and ~350 km/s and the weight of the
#       two modes is still swinging (high-v fraction 0 -> 0.68 at 150k steps -> 0.38 at 208k)
#   continuation 3 (seed 3103, 8 workers, 2026-11-04 16:52-21:39, about 0.021 s per walker-step): stopped after
#       20400 steps; trimmed to 228526 steps per walker (.fits.interrupted_cont3), 'interrupted' in the sidecar
#   continuation 4 (seed 3104, 20 workers, 2026-11-04 23:26 - 11-05 13:03, about 0.0138 s per walker-step):
#       stopped after 88751 steps; trimmed to 317277 steps per walker (.fits.interrupted_cont4), 'interrupted'
#       in the sidecar
#   continuation 5 (seed 3105, probably 8 workers, 2026-11-05 13:39-18:24, about 0.0198 s per walker-step): ended
#       by the system shutdown after 21585 steps; trimmed to 338862 steps per walker (.fits.interrupted_cont5),
#       'interrupted' in the sidecar
#   continuation 6 (seed 3106, 20 workers, 2026-11-06 02:39-13:20, about 0.0137 s per walker-step): ended by the
#       system shutdown after 69909 steps; trimmed to 408771 steps per walker (.fits.interrupted_cont6),
#       'interrupted' in the sidecar
# continuation 7 (2026-11-06T15:41:38 - 2026-11-06T17:11:37):
# 6867 steps per walker appended, 408771 -> 415638; rows declared 16625520, written 16625520, kept 16625520
#   continuation 8 (seed 3108)
#continuation 8 (2026-11-06T18:02:19 - 2026-11-06T20:43:45): 11199 steps per walker appended,
#415638 -> 426837; rows declared 17073519, written 17073520, kept 17073480
#   continuation 9 (seed 3109)
# continuation 9 (2026-11-07T01:43:51 - 2026-11-07T01:44:19): 20 steps per walker appended,
# 426837 -> 426857; rows declared 17074319, written 17074320, kept 17074280
#   continuation 10 (seed 3110)
#continuation 10 (2026-11-07T01:46:17 - 2026-11-07T19:46:18): 118859 steps per walker appended,
# 426857 -> 545716; rows declared 21828679, written 21828680, kept 21828640
#continuation 11
#continuation 11 (2026-11-07T19:49:05 - 2026-11-08T13:58:47): 119348 steps per walker appended,
# 545716 -> 665064; rows declared 26602599, written 26602600, kept 26602560
#continuation 12
#continuation 12 (2026-11-08T14:01:22 - 2026-11-08T20:35:24): 33101 steps per walker appended,
# 665064 -> 698165; rows declared 27926639, written 27926640, kept 27926600
#continue 13
#continuation 13 (2026-11-09T00:32:00 - 2026-11-09T12:29:04): 80778 steps per walker appended, 698165 -> 778943;
# rows declared 31157759, written 31157760, kept 31157720
#continuation 14 (2026-11-09T13:04:11 - 2026-11-09T18:37:12): 25050 steps per walker appended, 778943 -> 803993;
# rows declared 32159735, written 32159720, kept 32159720
#continuation 15
#continuation 15 (2026-11-09T18:43:50 - 2026-11-09T20:57:44): 10626 steps per walker appended, 803993 -> 814619;
# rows declared 32584799, written 32584800, kept 32584760
#
#continuation 16
#continuation 16 (2026-11-10T02:22:44 - 2026-11-10T12:50:44): 54383 steps per walker appended, 814619 -> 869002;
# rows declared 34760119, written 34760120, kept 34760080
# continuation 17
#continuation 17 (2026-11-11T01:17:07 - 2026-11-11T12:58:52): 65569 steps per walker appended, 869002 -> 934571;
# rows declared 37382840, written 37382840, kept 37382840
#continue 18
#continuation 18 (2026-11-11T13:23:15 - 2026-11-12T01:59:13): 80189 steps per walker appended, 934571 -> 1014760;
# rows declared 40590439, written 40590440, kept 40590400
#continuation 19
#continuation 19 (2026-11-12T02:03:56 - 2026-11-12T11:24:25): 60647 steps per walker appended, 1014760 -> 1075407;
# rows declared 43016290, written 43016300, kept 43016280
#continuation 20
#continuation 20 (2026-11-12T12:09:15 - 2026-11-12T19:13:30): 37427 steps per walker appended, 1075407 -> 1112834;
#rows declared 44513399, written 44513400, kept 44513360
#continuation 21
#continuation 21 (2026-11-12T21:06:34 - 2026-11-13T11:40:23): 75461 steps per walker appended, 1112834 -> 1188295;
# rows declared 47531839, written 47531866, kept 47531800
#continuation 22
#continuation 22 (2026-11-14T01:45:50 - 2026-11-14T10:46:09): 46537 steps per walker appended, 1188295 -> 1234832;
# rows declared 49393319, written 49393344, kept 49393280
#
#   FINAL (2026-11-15): 40 walkers x 1,234,832 steps per walker. The zone-3 mode-weight check (step 17) passes all
#   its checks with discard 200000, and every result is made from this version (corner sets, compare_configs,
#   zone23_test, Notion "fine posterior remark"): an append would change the file under all of them.
#   FINE_CHAIN_FINAL = True makes 'gw_fine_continue' refuse to run; set it to False only to deliberately extend
#   the chain, and then regenerate those results.
FINE_CHAIN_FINAL = True

FINE_CONTINUE_SEED = 3123
FINE_CONTINUE_STEPS = 130000
if WHAT == 'gw_fine_continue':
    if FINE_CHAIN_FINAL:
        raise RuntimeError('the fine chain is final (FINE_CHAIN_FINAL = True, 1,234,832 steps per walker): not '
                           'appending. Set FINE_CHAIN_FINAL = False to extend it deliberately')
    from chain_runner import continue_chain
    continue_chain(FINE_CHAIN, steps_per_walker=FINE_CONTINUE_STEPS, priors=priors_fine, seed=FINE_CONTINUE_SEED,
                   n_parallel=n_parallel_standard, absorber_components=ABSORBERS)

#after a continuation stopped before its end (console killed, shutdown): WHAT 'gw_fine_repair' checks the partial
#file and trims it to whole steps (chain_runner.repair_interrupted_append), then 'gw_fine_continue' works again.
#Run it BEFORE changing FINE_CONTINUE_SEED and n_parallel_standard: they are recorded as those of the stopped run.
#FINE_REPAIR_APPLY False only prints the checks. Then record the outcome above and increase the seed.
FINE_REPAIR_APPLY = True
if WHAT == 'gw_fine_repair':
    from chain_runner import repair_interrupted_append
    repair_interrupted_append(FINE_CHAIN, seed=FINE_CONTINUE_SEED, n_parallel=n_parallel_standard,
                              apply=FINE_REPAIR_APPLY)

# 17. has the fine chain measured the weight of the two zone-3 modes (v_rms3 ~17 or ~350 km/s, key 4)? Run after
#each segment (read only, a few seconds, no XSPEC needed). chain_diagnostics.mode_weight_check: length >= 50 tau of
#the ensemble high-mode fraction, MCSE of the weight <= 0.03, halves agree, each mode stable between halves. The
#chain started all in the low mode and the fraction overshot to 0.68 (140-160k steps): discard 200000.
#   2026-11-06, 408771 steps: f_upper_bar = 0.541 +- 0.017, tau 15800 steps, 13 tau used -> about 990k steps needed
#   2026-11-15, 1234832 steps (final chain): f_upper_bar = 0.537 +- 0.009, tau 20625 steps, 50.2 tau used, halves
#       0.528 / 0.546 -> OK on all checks (walker R-hat of the indicator 1.043, reported only)
FINE_MODE_DISCARD = 200000
if WHAT == 'gw_fine_modes':
    from chain_diagnostics import mode_weight_check
    mode_weight_check(FINE_CHAIN, 4, 100., FINE_MODE_DISCARD, band=(50., 150.))

# 18. figures of the behaviour of the fine chain along its length (chain_behavior.chain_behavior_report, read only,
#about 1 min, 2 GB): exploration of the two zone-3 modes with time (v_rms3 density, mode of each walker, fraction
#f_upper of the walkers in the high-v mode by blocks against the band of the stationary chain, mode switches; the
#f_upper panel also alone as _fraction), the scan of the discard (mean f_upper after d, Geweke z(d), length in tau)
#and every parameter per mode along the chain. Same mode boundary and band as step 17. Files in FINE_OUT_DIR/behavior
#as MAXIJ1543_3pion_fine_long_{modes,fraction,fraction_paper,discard,params}.png/.pdf; the reduction of the chain is cached there
#(_reduction.pkl, recomputed when the chain file changes).
#   2026-11-15, 1234832 steps: only the 50k-step blocks starting at 0, 50k (start in the low mode, migration) and
#       400k are outside the band; mean f_upper after d flat at 0.534-0.540 for d = 75k-425k, Geweke |z| < 2 for
#       d = 75k-150k and 200k-350k: any discard >= ~100k is supported, 200k is conservative (f_upper 0.537 +- 0.009,
#       50 tau left)
if WHAT == 'gw_fine_behavior':
    import json
    import contour_maker as cm
    from chain_behavior import chain_behavior_report
    with open(FINE_CHAIN[:-5] + '.json') as f:
        fine_table = {str(row['key']): row for row in json.load(f)['parameters']}
    fine_labels, _, fine_scale = cm.maxij1543_labels_scales(fine_table)
    chain_behavior_report(FINE_CHAIN, 4, 100., FINE_MODE_DISCARD, band=(50., 150.),
                          params=cm.maxij1543_param_sets(fine_table)['all'], labels=fine_labels, scale=fine_scale,
                          save_dir=os.path.join(FINE_OUT_DIR, 'behavior'), tag='MAXIJ1543_3pion_fine_long')

# 19. parameter table of the paper (table_pion_MAXIJ1543.py), from the fine chain after FINE_MODE_DISCARD. Layout: Maxime's
#layer table of his previous paper (one group of rows per fit) with the continuum block and the prior notation of the
#empirical table (posterior_empi_MAXIJ1543.py, tab:param_empi). Values: posterior medians with 16/84% quantiles,
#one-sided 68% limits when the 68% interval reaches a prior edge (within touch_frac of its width), as tab:param_empi.
#The groups are the two zone-3 modes (v_rms3 <= / > 100 km/s, as steps 17-18): the quantiles of each group are those
#of the samples in that mode, its C-stat the best fit within the mode (the global best fit for its own mode, a refit
#with the v_rms3 limits cut at 100 km/s for the other). ('all', title) in TABLE_PION_CONFIG['groups'] adds a group of
#whole-posterior values. The continuum does not depend on the mode (< 0.3 sigma): one set of values, the whole
#posterior. Outputs in TABLE_PION_DIR: _chain.json, _fit.json ('table'), .tex and _report.txt ('table' and 'table_tex')
TABLE_PION_DIR = os.path.join(FINE_OUT_DIR, 'table')
TABLE_PION_FLUX_DRAWS = 1000
#zone-3 modes: (parameter key, threshold), as FINE_MODE_DISCARD's check (step 17)
TABLE_PION_MODE = (4, 100.)
TABLE_PION_CONFIG = dict(
    touch_frac=0.05,
    #errors needing at least this many decimals are written X.Xe-Y
    sci_decimals=3,
    #rows of each group: (label, keys of log xi, N_H, v_rms, z, covering factor (None: no emission, written 0 dagger))
    zones=[('zone 1', dict(xi='6', nh='7', v='8', z='9', omega='22')),
           ('zone 2', dict(xi='10', nh='11', v='12', z='13', omega=None)),
           ('zone 3', dict(xi='2', nh='3', v='4', z='5', omega=None))],
    #groups of rows: (mode 'lower' / 'upper' / 'all', title; FRAC = percentage of the posterior in the mode)
    groups=[('all', r'global posterior'),
            ('lower', r'zone 3 in its low-$v_{turb}$ mode (FRAC\% of the posterior)'),
            ('upper', r'zone 3 in its high-$v_{turb}$ mode (FRAC\% of the posterior)')],
    #fixed text instead of a value, {(group mode, key): text}: the global v_rms of zone 3 is bimodal (17 / 370 km/s), the
    #one-sided rule would give a misleading "< 344" (Maxime 2026-11-15)
    cell_text={('all', '4'): 'bimodal'},
    #continuum: samples used ('all'), keys, significant digits of the smaller error (as tab:param_empi); gamma is read
    #from the sidecar (frozen)
    continuum=dict(mode='all', keys=dict(nh='1', tin='16', pl='15', disk='17'), sig_digits=1,
                   title=r'Resolve continuum in the photoionization fit \texttt{(TBabs(diskbb+powerlaw))}'),
    layers_title=r'Photoionization layers (3 \texttt{pion} zones)',
    label='tab:param_pion',
    caption=r'\todo{TBD.} Parameters of the photoionization model of MAXI J1543-564 fitted to the Resolve spectrum:'
            r' continuum and \texttt{pion} layers, grouped by the mode of the posterior of zone 3.',
    footnote=r'''\todo{UPDATE}
Values: posterior median and 16--84\% quantiles. Layers: quantiles of the global posterior, then within each mode of
zone 3 ($v_{turb,3}$ below or above 100\,\kmps{}; the global values of zone 3 straddle both modes); the weight of each
mode depends on the prior of $v_{turb,3}$ (uniform). C-stat: maximum likelihood (global, then within the mode). In the
high-$v_{turb}$ mode, $\log\xi$ and $v_{turb}$ of zone 1 and $v_{out}$ of zone 2 have two peaks. Continuum: global
posterior (identical in both modes).\\
$\mathcal{U}^{(a,b)}$, $\log\mathcal{U}^{(a,b)}$: prior uniform in the parameter or in its logarithm between $a$ and $b$.\\
$\dagger$ frozen or at the limit of the parameter space.\\
$\ddagger$ does not include the correction of \todo{update} +22 \kmps{} due to the relative motion of Earth in the
Solar System on the date of the observation.\\
$^\star$ Normalized to 1 w.r.t. a 4$\pi$ angular distribution at 8kpc.\\
''')
TABLE_PION_CHAIN_JSON = os.path.join(TABLE_PION_DIR, 'MAXIJ1543_pion_table_chain.json')
TABLE_PION_FIT_JSON = os.path.join(TABLE_PION_DIR, 'MAXIJ1543_pion_table_fit.json')
if WHAT == 'table':
    from xspec import Fit
    from table_pion_MAXIJ1543 import chain_part, fit_part
    os.makedirs(TABLE_PION_DIR, exist_ok=True)
    print('table: chain part', flush=True)
    chain_part(FINE_CHAIN, FINE_MODE_DISCARD, TABLE_PION_CHAIN_JSON, *TABLE_PION_MODE, band=(50., 150.),
               n_flux_draws=TABLE_PION_FLUX_DRAWS)
    print('table: fit part (from the restored best fit, bayes off)', flush=True)
    Fit.bayes = 'off'
    fit_part(TABLE_PION_CHAIN_JSON, TABLE_PION_FIT_JSON)
if WHAT in ('table', 'table_tex'):
    import json
    from table_pion_MAXIJ1543 import build_table
    with open(TABLE_PION_CHAIN_JSON) as f:
        table_chain = json.load(f)
    with open(TABLE_PION_FIT_JSON) as f:
        table_fit = json.load(f)
    with open(FINE_CHAIN[:-5] + '.json') as f:
        TABLE_PION_CONFIG['continuum']['gamma'] = [row['value'] for row in json.load(f)['parameters']
                                                   if row['component'] == 'powerlaw' and row['name'] == 'PhoIndex'][0]
    latex, report = build_table(table_chain, table_fit, TABLE_PION_CONFIG)
    for path, text in ((os.path.join(TABLE_PION_DIR, 'MAXIJ1543_pion_table.tex'), latex),
                       (os.path.join(TABLE_PION_DIR, 'MAXIJ1543_pion_table_report.txt'), '\n'.join(report) + '\n')):
        with open(path, 'w') as f:
            f.write(text)
        print('written %s' % path)
    print('\n'.join(report))
    print(latex)
