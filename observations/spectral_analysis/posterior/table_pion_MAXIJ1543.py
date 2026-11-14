"""
Created by Claude Code, model Opus 5.5 (claude-opus-5-5), 2026-11-15.

Parameter table of the photoionization model of MAXI J1543-564 (XRISM/Resolve, TBabs x 3 pion absorbers x
(powerlaw + diskbb) + pion emission), from the fine zone-1 chain of posterior_pion_MAXIJ1543.py (steps 14-16).
WHAT = 'table' in that script calls the three steps below, 'table_tex' only build_table:

    chain_part   (no XSPEC) posterior quantiles of every free parameter, for the whole posterior and within each
                 mode of zone 3 (v_rms of zone 3 below / above a threshold), weight of the upper mode
                 (chain_diagnostics.mode_weight_check, on the unthinned chain), sample of lowest C-stat in each
                 mode, random draws for the flux
    fit_part     (XSPEC session at the maximum-likelihood best fit, bayes off) C-stat and dof of the best fit and of
                 the best fit within each mode (zone-3 v_rms limits cut at the threshold, refit from that mode's
                 lowest-C sample), absorbed 2-10 keV flux of the model on the draws
    build_table  LaTeX table and a plain-text report of every number behind it. Layout: the layer table of Maxime's
                 previous paper (one group of rows per fit, here per zone-3 mode) and the continuum block and prior
                 notation of tab:param_empi (table_empi_MAXIJ1543.py)

Values (as tab:param_empi, table_empi_MAXIJ1543.decide): posterior median and 16/84% quantiles; one-sided 68%
limit when the 68% interval reaches a hard limit (= prior edge). Within a mode: the quantiles of the samples in
that mode (posterior conditional on the mode).

Why one group per mode: the zone-3 v_rms posterior is bimodal (~17 and ~370 km/s, f_upper ~0.54 with the uniform
v_rms prior), zone-3 log xi and v_out move with it (3.78 vs 3.41, 272 vs 164 km/s), zones 1 and 2 by 0.3-0.5
sigma, the continuum by < 0.3 sigma. Whole-posterior quantiles of zone 3 would straddle the gap between the modes.
"""

import json
import os

import numpy as np

from contour_maker import C_KMS, load_chain
from table_empi_MAXIJ1543 import _cl, _num, check_columns, decide, quantiles

MODES = ('all', 'lower', 'upper')


def chain_c_stat(samples, keys, table, statistic):
    '''
    C-stat of chain samples: XSPEC stores C + (-2 ln prior) in FIT_STATISTIC with bayes on, i.e. C + 2 sum(ln x)
    over the jeffreys-prior parameters (StatManager.cxx; unnormalized priors, uniform priors add nothing)
    '''
    jeff = [j for j, key in enumerate(keys) if (table[str(key)].get('prior') or ['cons'])[0] == 'jeffreys']
    return statistic - 2. * np.log(samples[:, jeff]).sum(axis=1), [str(keys[j]) for j in jeff]


def chain_part(chain_file, discard, out_json, mode_key, mode_threshold, band=None, n_flux_draws=1000,
               max_samples=1000000, seed=0):
    '''
    Posterior quantities from the chain (no XSPEC).

    mode_key, mode_threshold: the modes are mode_key <= mode_threshold ('lower') and > mode_threshold ('upper')
    band: hysteresis band of mode_weight_check (switch counting only)
    Writes and returns a dict:
        params      {mode: {key: quantiles (raw XSPEC units) with 'limits', 'prior', 'component', 'name'}} for
                    mode in MODES ('all' = the whole posterior)
        modes       per mode: fraction of the thinned samples, chain C-stat (prior term removed) min and quantiles,
                    the sample of lowest C; 'weight' = mode_weight_check output (unthinned chain)
        best_fit    the sidecar's best fit (run_chain's refit, bayes off: maximum likelihood) and its mode
        chain       sample counts, thin
        flux_draws  n_flux_draws random samples (rows of the free keys) and their mode, for fit_part
    '''

    from chain_diagnostics import mode_weight_check

    chain = load_chain(chain_file, discard=discard, max_samples=max_samples)
    keys, samples, table, side = chain['keys'], chain['samples'], chain['table'], chain['sidecar']
    str_keys = [str(key) for key in keys]
    print('chain %s: %d walkers x %d steps per walker in the file, discard %d, thin %d -> %d samples'
          % (os.path.basename(chain_file), chain['n_walkers'], chain['n_steps'], discard, chain['thin'],
             len(samples)), flush=True)
    x_mode = samples[:, str_keys.index(str(mode_key))]
    masks = {'all': np.ones(len(samples), bool), 'lower': x_mode <= mode_threshold, 'upper': x_mode > mode_threshold}
    c_stat, jeff = chain_c_stat(samples, keys, table, chain['statistic'])

    out = {'mode_key': str(mode_key), 'mode_threshold': mode_threshold, 'params': {}, 'modes': {}}
    for mode in MODES:
        mask = masks[mode]
        out['params'][mode] = {}
        for j, key in enumerate(str_keys):
            row = table[key]
            out['params'][mode][key] = dict(quantiles(samples[mask, j]), limits=(row['hard_min'], row['hard_max']),
                                            prior=row['prior'][0], component=row['component'], name=row['name'])
        i_min = int(np.argmin(np.where(mask, c_stat, np.inf)))
        out['modes'][mode] = {'fraction': float(mask.mean()), 'n_samples': int(mask.sum()),
                              'c_stat': quantiles(c_stat[mask]), 'c_stat_min': float(c_stat[i_min]),
                              'c_stat_min_sample': {key: float(samples[i_min, j]) for j, key in enumerate(str_keys)}}
    out['modes']['jeffreys_keys_removed_from_statistic'] = jeff
    print('mode weight on the unthinned chain:', flush=True)
    out['modes']['weight'] = mode_weight_check(chain_file, mode_key, mode_threshold, discard, band=band,
                                               within_mode=False)

    best = {str(row['key']): row['value'] for row in side['parameters'] if row['free']}
    out['best_fit'] = {'values': best, 'statistic': side['best_fit']['statistic'], 'dof': side['best_fit']['dof'],
                       'mode': 'upper' if best[str(mode_key)] > mode_threshold else 'lower'}
    out['chain'] = {'file': chain_file, 'n_samples': len(samples), 'thin': chain['thin'],
                    'n_walkers': chain['n_walkers'], 'n_steps_file': chain['n_steps'], 'discard': discard,
                    'statistic': quantiles(chain['statistic'])}
    idx = np.sort(np.random.default_rng(seed).choice(len(samples), n_flux_draws, replace=False))
    out['flux_draws'] = {'keys': str_keys, 'rows': samples[idx].tolist(), 'upper': masks['upper'][idx].tolist(),
                         'seed': seed}
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, 'w') as f:
        json.dump(out, f, indent=1)
    print('written %s' % out_json, flush=True)
    return out


def fit_part(chain_json, out_json, flux_band=(2., 10.), n_perform=2, boundary_frac=0.01):
    '''
    XSPEC quantities. Needs the session at the maximum-likelihood best fit (the chain's _bestfit.xcm restored) with
    bayes off, the model as model 1 (unnamed) on spectrum 1, no other model.

    -best fit: n_perform Fit.perform from the restored values, C-stat, dof, values
    -absorbed flux in flux_band (keV) at the best fit and on the chain draws of chain_json
    -best fit within each zone-3 mode: the hard and soft limits of the mode parameter cut at the threshold, start
     from the lowest-C chain sample of the mode, n_perform Fit.perform. A result within boundary_frac x threshold of
     the threshold is flagged (no local minimum inside the mode). The limits and the best fit are restored and
     checked after each mode
    '''

    from xspec import AllData, AllModels, Fit, Xset

    if Fit.bayes != 'off':
        raise RuntimeError('fit_part needs bayes off (likelihood fit), got %s' % Fit.bayes)
    with open(chain_json) as f:
        chain_out = json.load(f)
    model = AllModels(1)
    keys = [int(key) for key in chain_out['flux_draws']['keys']]
    free_now = sorted(i for i in range(1, model.nParameters + 1) if not model(i).frozen and not model(i).link)
    if sorted(keys) != free_now:
        raise RuntimeError('the free parameters of the session %s differ from the chain %s' % (free_now, keys))
    mode_key, threshold = int(chain_out['mode_key']), chain_out['mode_threshold']

    chatter, Xset.chatter = Xset.chatter, 0
    log_chatter, Xset.logChatter = Xset.logChatter, 0
    try:
        c_restored = Fit.statistic
        for _ in range(n_perform):
            Fit.perform()
        c_best, dof = Fit.statistic, Fit.dof
        best_vals = {key: model(key).values[0] for key in keys}
        out = {'statistic': c_best, 'dof': dof, 'statistic_as_restored': c_restored,
               'values': {str(key): val for key, val in best_vals.items()},
               'mode': 'upper' if best_vals[mode_key] > threshold else 'lower'}
        print('best fit: C = %.3f (as restored %.3f), %d dof; sidecar of the chain: C = %.3f, %d dof; zone-3 mode %s'
              % (c_best, c_restored, dof, chain_out['best_fit']['statistic'], chain_out['best_fit']['dof'],
                 out['mode']), flush=True)

        # flux
        def flux():
            AllModels.calcFlux('%g %g' % flux_band)
            values = AllData(1).flux
            if len(values) != 6:
                raise RuntimeError('expected the flux of one model on spectrum 1, got %s' % (values,))
            return values[0]

        flux_best = flux()
        fluxes = []
        for i_draw, vec in enumerate(chain_out['flux_draws']['rows']):
            model.setPars({key: val for key, val in zip(keys, vec)})
            fluxes.append(flux())
            if (i_draw + 1) % 100 == 0:
                print('    flux draws: %d/%d' % (i_draw + 1, len(chain_out['flux_draws']['rows'])), flush=True)
        model.setPars(best_vals)
        fluxes = np.array(fluxes)
        upper = np.array(chain_out['flux_draws']['upper'], bool)
        out['flux'] = {'band_keV': flux_band, 'best_fit': flux_best, 'n_draws': len(fluxes),
                       'draws': {'all': quantiles(fluxes), 'lower': quantiles(fluxes[~upper]),
                                 'upper': quantiles(fluxes[upper])}}
        print('absorbed %g-%g keV flux: best fit %.5e, draws median %.5e erg/cm2/s' % (flux_band + (
            flux_best, out['flux']['draws']['all']['q50'])), flush=True)

        # best fit within each mode
        par = model(mode_key)
        limits_saved = list(par.values)
        out['modes'] = {}
        for mode in ('lower', 'upper'):
            lo, hi = (limits_saved[2], threshold) if mode == 'lower' else (threshold, limits_saved[5])
            start = {int(key): val for key, val in chain_out['modes'][mode]['c_stat_min_sample'].items()}
            model.setPars({key: val for key, val in start.items() if key != mode_key})
            par.values = [start[mode_key], limits_saved[1], lo, lo, hi, hi]
            c_start = Fit.statistic
            for _ in range(n_perform):
                Fit.perform()
            vals = {str(key): model(key).values[0] for key in keys}
            at_edge = abs(vals[str(mode_key)] - threshold) <= boundary_frac * threshold
            entry = {'limits': (lo, hi), 'c_start': c_start, 'statistic_refit': Fit.statistic, 'dof': Fit.dof,
                     'values': vals, 'at_threshold': bool(at_edge)}
            #the global best fit counts for its own mode
            entry['statistic'] = min(Fit.statistic, c_best) if out['mode'] == mode else Fit.statistic
            out['modes'][mode] = entry
            par.values = limits_saved
            model.setPars(best_vals)
            c_back = Fit.statistic
            entry['c_restored'] = c_back
            print('    %s mode: v limits [%g, %g], start C = %.3f (chain min %.3f), refit C = %.3f, %s = %.4g%s;'
                  ' restored C = %.3f' % (mode, lo, hi, c_start, chain_out['modes'][mode]['c_stat_min'],
                                          entry['statistic_refit'], mode_key,
                                          vals[str(mode_key)], ' AT THE THRESHOLD' if at_edge else '', c_back),
                  flush=True)
            if abs(c_back - c_best) > 1e-3 or Fit.dof != dof or list(par.values) != limits_saved:
                raise RuntimeError('best fit not restored after the %s mode: C %.4f vs %.4f' % (mode, c_back, c_best))
    finally:
        Xset.chatter, Xset.logChatter = chatter, log_chatter

    with open(out_json, 'w') as f:
        json.dump(out, f, indent=1)
    print('written %s' % out_json, flush=True)
    return out


# ------------------------------------------------------------------------------------------- formatting

def _bound(x):
    '''prior bound: powers of ten below 0.01 or from 1e4 as 10^n (table_empi_MAXIJ1543._num), integers from 100,
    3 significant digits below'''
    text = _num(x)
    if '10^' in text:
        return text
    return '%.0f' % x if abs(x) >= 100 else '%.3g' % x


def prior_text(par, scale=1.):
    '''prior of par in LaTeX without subscript: U^(lo,hi) or U^(+-hi), log in front for a jeffreys prior'''
    lo, hi = sorted((par['limits'][0] * scale + 0., par['limits'][1] * scale + 0.))
    bounds = r'(\pm%s)' % _bound(hi) if np.isclose(lo, -hi) else '(%s,%s)' % (_bound(lo), _bound(hi))
    return '$%s\\mathcal{U}^{%s}$' % (r'\log' if par['prior'] == 'jeffreys' else '', bounds)


N_COLS = 8
#columns: 1 labels, 2 blank, 3-8 main (layers: log xi, N_H, v_turb, v_out, Omega, C-stat/dof; continuum: N_H, kT_in,
#Gamma, N_PL, N_disk, F_2-10)
LEFT, MAIN = (1, 1), (3, 8)


def _double():
    return _cl(LEFT, MAIN) + '\\vspace{-1.25em}\\\\\n' + _cl(LEFT, MAIN)


def build_table(chain_out, fit_out, config):
    '''
    LaTeX table (string) and the report lines (list of strings). config: the script's TABLE_CONFIG
    (posterior_pion_MAXIJ1543.py): zones [(label, {'xi', 'nh', 'v', 'z', 'omega' (or None): key})], continuum keys,
    groups [(mode, title)], texts
    '''

    touch, sci = config['touch_frac'], config.get('sci_decimals', 3)
    params_by_mode = chain_out['params']
    frac_upper = chain_out['modes']['weight']['f_upper']
    fractions = {'all': 1., 'lower': 1. - frac_upper, 'upper': frac_upper}
    report = ['values: posterior median, 16/84%% quantiles (of the samples of the group\'s zone-3 mode); one-sided 68%%'
              ' limits (< q68, > q32) when the 68%% interval is within %.2f x its width of a hard limit (d_lo, d_hi ='
              ' distance / width)' % touch,
              '%-40s %10s %10s %10s %10s %10s %7s %7s  %-10s %s'
              % ('entry', 'q16', 'q32', 'q50', 'q68', 'q84', 'd_lo', 'd_hi', 'kind', 'LaTeX')]

    def entry(name, qs, limits, scale=1., n_sig=None):
        text, info = decide(qs, limits, scale, touch, False, sci, n_sig)
        d = ['%7.3f' % info[k] if info[k] is not None else '%7s' % '-' for k in ('d_lo', 'd_hi')]
        report.append('%-40s %10.4g %10.4g %10.4g %10.4g %10.4g %s %s  %-10s %s'
                      % ((name,) + tuple(info[k] for k in ('q16', 'q32', 'q50', 'q68', 'q84')) + tuple(d)
                         + (info['kind'], text)))
        return text

    def scale_of(qty, par):
        #raw XSPEC units -> table units: z -> v_out = cz (km/s, same sign as z: negative = blueshift), covering factor
        #norm -> Omega = norm / its hard maximum (the 4 pi value)
        return {'z': C_KMS, 'omega': 1. / par['limits'][1]}.get(qty, 1.)

    lines_out = []

    # ---- continuum (one set of values: it does not depend on the zone-3 mode)
    cont = config['continuum']
    cpar = params_by_mode[cont['mode']]
    n_sig = cont.get('sig_digits')
    ck = cont['keys']
    flux_q = fit_out['flux']['draws'][cont['mode']]
    report.append('---- continuum (%s samples)' % cont['mode'])
    cont_vals = [entry('nH ISM', cpar[ck['nh']], cpar[ck['nh']]['limits'], n_sig=n_sig),
                 entry('kT_in', cpar[ck['tin']], cpar[ck['tin']]['limits'], n_sig=n_sig),
                 '%g$^\\dagger$' % cont['gamma'],
                 entry('PL norm', cpar[ck['pl']], cpar[ck['pl']]['limits'], n_sig=n_sig),
                 entry('diskbb norm', cpar[ck['disk']], cpar[ck['disk']]['limits'], n_sig=n_sig),
                 entry('F_2-10 abs (1e-10 cgs, %d draws)' % fit_out['flux']['n_draws'], flux_q, (None, None), 1e10,
                       n_sig=n_sig)]
    cont_priors = [prior_text(cpar[ck['nh']]), prior_text(cpar[ck['tin']]), '', prior_text(cpar[ck['pl']]),
                   prior_text(cpar[ck['disk']]), '']
    lines_out.append(_cl(MAIN) + '\\vspace{-1.25em}\\\\\n' + _cl(MAIN))
    lines_out.append(' & & \\multicolumn{6}{c}{%s}\\T\\B\\\\\n' % cont['title'])
    lines_out.append(_double())
    lines_out.append('Parameter & & $N_H$ & kT$_{in}$ & $\\Gamma$ & $N_{\\rm PL}$ & $N_{\\rm disk}$ & '
                     'F$_{2-10}^{abs}$ \\T\\B\\\\\n')
    lines_out.append('Unit & & 10$^{22}$ cm$^{-2}$ & keV & & & & 10$^{-10}$cgs \\T\\B\\\\\n')
    lines_out.append('Prior & & %s \\T\\B\\\\\n' % ' & '.join(cont_priors))
    lines_out.append('Value & & %s \\T\\B\\\\\n' % ' & '.join(cont_vals))
    lines_out.append(_double())

    # ---- photoionization layers: header, priors, one group per mode
    lines_out.append('Layer & & \\multicolumn{5}{c}{%s} & Fit\\T\\B\\\\\n' % config['layers_title'])
    lines_out.append(_double())
    lines_out.append('Parameter & & log$\\xi$ & $N_H$ & $v_{turb}$ & $v^{raw\\ddagger}_{out}$ & $\\Omega^\\star$ & '
                     'C-stat/d.o.f.\\T\\B\\\\\n')
    lines_out.append('Unit & & & 10$^{22}$ cm$^{-2}$ & \\kmps{} & \\kmps{} & & \\T\\B\\\\\n')
    lines_out.append(_cl(LEFT, MAIN))
    lines_out.append(' & & \\multicolumn{5}{c}{Priors} & \\T\\B\\\\\n')
    lines_out.append(_cl(LEFT, MAIN))
    qtys = ('xi', 'nh', 'v', 'z', 'omega')
    apar = params_by_mode['all']
    for label, zkeys in config['zones']:
        cells = [prior_text(apar[zkeys[q]], scale_of(q, apar[zkeys[q]])) if zkeys.get(q) else '--' for q in qtys]
        lines_out.append('%s & & %s & \\T\\B\\\\\n' % (label, ' & '.join(cells)))

    #lowest C found: the best fit of fit_part, or a refit within a mode if lower (on the fine chain, 2026-11-15, the refit
    #of the lower mode from its lowest-C sample went 2.6 below run_chain's best fit)
    best_mode = min(('lower', 'upper'), key=lambda m: fit_out['modes'][m]['statistic_refit'])
    if fit_out['modes'][best_mode]['statistic_refit'] < fit_out['statistic']:
        c_min, best_values = fit_out['modes'][best_mode]['statistic_refit'], fit_out['modes'][best_mode]['values']
        best_source = 'refit within the %s mode' % best_mode
    else:
        c_min, best_values, best_mode, best_source = fit_out['statistic'], fit_out['values'], fit_out['mode'], 'fit_part'
    for mode, title in config['groups']:
        params = params_by_mode[mode]
        c_mode = c_min if mode == 'all' else fit_out['modes'][mode]['statistic']
        report.append('---- group %s (%.1f%% of the samples; C-stat %.3f / %d)'
                      % (mode, 100. * fractions[mode], c_mode, fit_out['dof']))
        lines_out.append(_double())
        lines_out.append(' & & \\multicolumn{5}{c}{%s} & \\T\\B\\\\\n'
                         % title.replace('FRAC', '%.0f' % (100. * fractions[mode])))
        lines_out.append(_cl(LEFT, MAIN))
        for i_zone, (label, zkeys) in enumerate(config['zones']):
            cells = []
            for q in qtys:
                if not zkeys.get(q):
                    cells.append('0$^\\dagger$')
                    continue
                par = params[zkeys[q]]
                text = entry('%s %s %s (p%s)' % (mode, label, q, zkeys[q]), par, par['limits'], scale_of(q, par))
                #fixed text instead of the value (config 'cell_text': {(mode, key): text}), e.g. a bimodal posterior
                if (mode, zkeys[q]) in config.get('cell_text', {}):
                    text = config['cell_text'][(mode, zkeys[q])]
                    report.append('%-40s replaced by %r (cell_text)' % ('', text))
                cells.append(text)
            fit_cell = '\\multirow{%d}{*}{$%.0f/%d$}' % (len(config['zones']), c_mode, fit_out['dof']) \
                if i_zone == 0 else ''
            lines_out.append('%s & & %s & %s\n\\T\\B\\\\\n' % (label, ' & '.join(cells), fit_cell))
    lines_out.append(_cl(LEFT, MAIN))

    latex = ('\\begin{table*}\n\\begin{center}\n'
             + '\\caption{%s}\n\\label{%s}\n' % (config['caption'], config['label'])
             + '\\begin{tabular}{l c %s}\n' % ('c' * (N_COLS - 2))
             + ''.join(lines_out)
             + '\\end{tabular}\\\\\n\\vspace{1em}\n\\raggedright\n%s\n\\end{center}\n\\end{table*}\n'
             % config['footnote'])
    check_columns(latex, N_COLS)

    # ---- report only: modes, best fits, chain statistic, flux
    modes = chain_out['modes']
    weight = modes['weight']
    report.append('')
    report.append('zone-3 modes: key %s <= / > %g; f_upper = %.4f +- %.4f (MCSE, unthinned chain after discard %d, %.1f'
                  ' tau of f_upper(t)); thinned samples: lower %d, upper %d'
                  % (chain_out['mode_key'], chain_out['mode_threshold'], weight['f_upper'], weight['mcse'],
                     weight['discard'], weight['ess_fraction'], modes['lower']['n_samples'], modes['upper']['n_samples']))
    report.append('C-stat of the chain samples = FIT_STATISTIC - 2 sum(ln x) over the jeffreys keys %s'
                  % modes['jeffreys_keys_removed_from_statistic'])
    report.append('best fit (maximum likelihood, bayes off): C = %.3f / %d dof (as restored from the _bestfit.xcm %.3f;'
                  ' sidecar %.3f), in the %s mode' % (fit_out['statistic'], fit_out['dof'],
                                                     fit_out['statistic_as_restored'], chain_out['best_fit']['statistic'],
                                                     fit_out['mode']))
    for mode in ('lower', 'upper'):
        fm, cm = fit_out['modes'][mode], modes[mode]
        report.append('%s mode: best fit C = %.3f (refit from the lowest-C sample %.3f, limits of p%s %s%s); chain C min'
                      ' %.3f, median %.3f' % (mode, fm['statistic'], fm['statistic_refit'], chain_out['mode_key'],
                                              fm['limits'], ', ENDED AT THE THRESHOLD' if fm['at_threshold'] else '',
                                              cm['c_stat_min'], cm['c_stat']['q50']))
    report.append('Delta C (upper - lower best fits) = %.3f'
                  % (fit_out['modes']['upper']['statistic'] - fit_out['modes']['lower']['statistic']))
    report.append('')
    report.append('lowest C found: %.3f (%s, %s mode)' % (c_min, best_source, best_mode))
    report.append('lowest-C fit vs posterior median (whole posterior and the fit\'s mode), raw XSPEC units;'
                  ' shift = (best - median) / half the 68% width')
    report.append('%-5s %-24s %13s %13s %8s %13s %8s' % ('key', 'parameter', 'best fit', 'median all', 'shift',
                                                        'median mode', 'shift'))
    for key, qs in apar.items():
        best = best_values[key]
        qm = params_by_mode[best_mode][key]
        report.append('%-5s %-24s %13.6g %13.6g %8.3f %13.6g %8.3f'
                      % (key, '%s.%s' % (qs['component'], qs['name']), best, qs['q50'],
                         (best - qs['q50']) / (0.5 * (qs['q84'] - qs['q16'])), qm['q50'],
                         (best - qm['q50']) / (0.5 * (qm['q84'] - qm['q16']))))
    report.append('')
    report.append('continuum by mode (median, 16/84%), to check that one set of values is enough:')
    for name, key in ck.items():
        parts = []
        for mode in MODES:
            q = params_by_mode[mode][key]
            parts.append('%s %.5g [%.5g, %.5g]' % (mode, q['q50'], q['q16'], q['q84']))
        report.append('    %-5s p%-3s %s' % (name, key, '  '.join(parts)))
    info = chain_out['chain']
    report.append('chain %s: %d samples kept (%d walkers, %d steps per walker in the file, discard %d, thin %d)'
                  % (os.path.basename(info['file']), info['n_samples'], info['n_walkers'], info['n_steps_file'],
                     info['discard'], info['thin']))
    flux = fit_out['flux']
    report.append('absorbed %g-%g keV flux (erg/cm2/s): best fit %.5e; draws (%d) %s'
                  % (tuple(flux['band_keV']) + (flux['best_fit'], flux['n_draws'])
                     + ('  '.join('%s %.5e [%.5e, %.5e]' % (mode, q['q50'], q['q16'], q['q84'])
                                  for mode, q in flux['draws'].items()),)))
    return latex, report
