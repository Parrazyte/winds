"""
Created by Claude Code, model Opus 5.5 (claude-opus-5-5), 2026-11-10.

Parameter table of the empirical XRISM/Resolve model of MAXI J1543-564 (paper table tab:param_empi), from
the converged chain of posterior_empi_MAXIJ1543.py (WHAT = 'table' calls the three steps below):

    chain_part   (own process, empty XSPEC session) posterior quantiles of every free parameter, of the
                 tied norms, and of the equivalent widths of each line complex (contour_maker.
                 gaussian_equivalent_widths), on the chain after the burn-in; random chain draws for the flux
    fit_part     (XSPEC session at the best fit, i.e. after steps 1-4 of the script) best-fit C-stat and dof,
                 absorbed 2-10 keV flux of the source model on the chain draws, Delta C-stat of each line
                 complex (norms set to 0 and frozen, refit, C - C_best)
    build_table  LaTeX table and a plain-text report of every number and decision behind it

Values in the table: posterior median and 16/84% quantiles (marginal 1D 68% interval). A parameter is
'at a limit' when its 68% interval reaches a hard limit (= prior edge): the 16% quantile is within
touch_frac x (q84 - q16) of the lower limit, or the 84% quantile of the upper one. It is then quoted as a
one-sided 68% limit: < q68 (lower limit reached), > q32 (upper limit reached), so that 68% of the
posterior lies between the limit and the quoted value.
"""

import json
import os
import re

import numpy as np

from contour_maker import C_KMS, gaussian_equivalent_widths, load_chain

PERCENTILES = (16., 32., 50., 68., 84.)


def resolve_link(table, key):
    '''
    (free key, factor) of a parameter: itself and 1 if free, otherwise its '= p<n>[*/ number]' link
    followed down to a free parameter
    '''
    factor = 1.
    row = table[str(key)]
    while row['link']:
        link = re.fullmatch(r'=\s*p?(\d+)\s*(?:([*/])\s*([-+0-9.eE]+))?', row['link'].strip())
        if link is None:
            raise ValueError('cannot parse the link %r of parameter %s' % (row['link'], key))
        if link.group(2):
            factor *= float(link.group(3)) if link.group(2) == '*' else 1. / float(link.group(3))
        row = table[link.group(1)]
    if row['frozen']:
        raise ValueError('parameter %s leads to the frozen parameter %s' % (key, row['key']))
    return row['key'], factor


def component_param(table, key, name):
    '''row of the parameter called name in the component of parameter key (source model)'''
    comp = table[str(key)]['component']
    rows = [row for row in table.values() if row['model'] == '' and row['component'] == comp
            and row['name'] == name]
    if len(rows) != 1:
        raise ValueError('component %s of parameter %s: %d parameters %s' % (comp, key, len(rows), name))
    return rows[0]


def quantiles(x):
    vals = np.percentile(x, PERCENTILES)
    out = {'q%02d' % q: float(v) for q, v in zip(PERCENTILES, vals)}
    out.update(mean=float(x.mean()), std=float(x.std()), min=float(x.min()), max=float(x.max()))
    return out


def chain_part(chain_file, discard, complexes, out_json, n_flux_draws=1000, max_samples=1000000, seed=0):
    '''
    Posterior quantities from the chain. Needs an empty XSPEC session (equivalent widths): run it in its
    own process.

    complexes: list of dicts with 'lines': [(ID, norm key), ...] (keys of free or tied norms), as in the
               script's TABLE_COMPLEXES
    Writes and returns a dict:
        params      {key: quantiles} of every free parameter (raw XSPEC units), with 'limits' and 'prior'
        best_fit    {key: value} of the sidecar (run_chain's refit, bayes off) and its statistic and dof
        ew          {'each': {free norm key: quantiles of its own EW}, 'linked_sum': {free norm key: EW of
                    the line + the lines tied to it}, 'complex': {i_complex: EW of the sum of all its lines}}
                    in eV, with 'limits'
        chain       sample counts, statistic min (and the sample there), thin
        flux_draws  n_flux_draws random samples (rows of the free keys) for fit_part
    '''

    chain = load_chain(chain_file, discard=discard, max_samples=max_samples)
    keys, samples, table = chain['keys'], chain['samples'], chain['table']
    side = chain['sidecar']
    params = {str(key): samples[:, j] for j, key in enumerate(keys)}
    print('chain %s: %d walkers x %d steps per walker in the file, discard %d, thin %d -> %d samples'
          % (os.path.basename(chain_file), chain['n_walkers'], chain['n_steps'], discard, chain['thin'],
             len(samples)), flush=True)

    out = {'params': {}, 'ew': {'each': {}, 'linked_sum': {}, 'complex': {}}}
    for j, key in enumerate(keys):
        row = table[str(key)]
        out['params'][str(key)] = dict(quantiles(samples[:, j]), limits=(row['hard_min'], row['hard_max']),
                                       prior=row['prior'][0], component=row['component'], name=row['name'])

    # equivalent widths: per free norm (own line only), per free norm with its tied lines, per complex
    free_norms = sorted({resolve_link(table, key)[0] for comp in complexes for _, key in comp['lines']})
    vel_of = {}
    for comp in complexes:
        for _, key in comp['lines']:
            vel_of[resolve_link(table, key)[0]] = comp['v']
    ew_each = gaussian_equivalent_widths({key: vel_of[key] for key in free_norms}, sum_linked=False)(params, table)
    ew_sum = gaussian_equivalent_widths({key: vel_of[key] for key in free_norms}, sum_linked=True)(params, table)
    for key in free_norms:
        out['ew']['each'][str(key)] = dict(quantiles(ew_each[key][0]), limits=ew_each[key][1])
        out['ew']['linked_sum'][str(key)] = dict(quantiles(ew_sum[key][0]), limits=ew_sum[key][1])
    for i_comp, comp in enumerate(complexes):
        comp_free = sorted({resolve_link(table, key)[0] for _, key in comp['lines']})
        #every line of the complex must be one of these free norms or tied to one of them, and every line tied
        #to them must be in the complex (otherwise the linked sum would add a line of another complex)
        linked_to = {str(row['key']) for row in table.values() if row['model'] == '' and row['name'] == 'norm'
                     and row['link'] and resolve_link(table, row['key'])[0] in comp_free}
        if linked_to != {str(key) for _, key in comp['lines'] if table[str(key)]['link']}:
            raise ValueError('complex %d: tied norms %s vs lines %s' % (i_comp, sorted(linked_to), comp['lines']))
        total = sum(ew_sum[key][0] for key in comp_free)
        out['ew']['complex'][str(i_comp)] = dict(quantiles(total), limits=(None, 0.), free_norms=comp_free)

    # best fit of the sidecar, chain statistic
    stat = chain['statistic']
    i_min = int(np.argmin(stat))
    out['best_fit'] = {'values': {str(row['key']): row['value'] for row in side['parameters'] if row['free']},
                       'statistic': side['best_fit']['statistic'], 'dof': side['best_fit']['dof']}
    out['chain'] = {'n_samples': len(samples), 'thin': chain['thin'], 'n_walkers': chain['n_walkers'],
                    'n_steps_file': chain['n_steps'], 'discard': discard,
                    'statistic': quantiles(stat), 'stat_min_sample': {str(key): float(samples[i_min, j])
                                                                       for j, key in enumerate(keys)}}
    idx = np.random.default_rng(seed).choice(len(samples), n_flux_draws, replace=False)
    out['flux_draws'] = {'keys': [str(key) for key in keys], 'rows': samples[idx].tolist(), 'seed': seed}
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, 'w') as f:
        json.dump(out, f, indent=1)
    print('written %s' % out_json, flush=True)
    return out


def fit_part(chain_json, complexes, extra_groups, velocity_groups, out_json, flux_band=(2., 10.), n_perform=2):
    '''
    XSPEC quantities. Needs the session at the best fit, with bayes off (the script's steps 1-4: xcm restored,
    prior ranges set as hard limits, refit), the source model as model 1 (unnamed) on spectrum 1.

    -best-fit C-stat and dof, values of the free parameters
    -absorbed flux in flux_band (keV) of the source model (the first model of spectrum 1's flux tuple, nxb1
     after it), at the best fit and on the chain draws of chain_json
    -Delta C-stat of each complex and of each extra group ({name: [norm keys]}): the free norms of its lines
     set to 0 and frozen (their tied lines follow), every velocity or width that then shapes no line with a
     free norm frozen as well (it would be unconstrained), refit (n_perform Fit.perform), Delta C = C - C_best.
     The best fit (values, frozen flags) is restored after each group and checked

    velocity_groups: {velocity key: [keys of the group]}, as the script's VELOCITY_GROUPS (the velocity of
    a group is frozen when all its norms are)
    '''

    from xspec import AllData, AllModels, Fit, Xset
    from chain_runner import build_param_table

    if Fit.bayes != 'off':
        raise RuntimeError('fit_part needs bayes off (likelihood fit), got %s' % Fit.bayes)
    with open(chain_json) as f:
        chain_out = json.load(f)
    table = {str(row['key']): row for row in build_param_table(('vashift', 'gaussian'))}
    model = AllModels(1)
    free_keys = sorted(int(key) for key, row in table.items() if row['free'])
    best_vals = {key: model(key).values[0] for key in free_keys}
    c_best, dof = Fit.statistic, Fit.dof
    out = {'statistic': c_best, 'dof': dof, 'values': {str(key): val for key, val in best_vals.items()}}
    print('best fit: C = %.3f, %d dof (sidecar of the chain: C = %.3f, %d dof)'
          % (c_best, dof, chain_out['best_fit']['statistic'], chain_out['best_fit']['dof']), flush=True)

    # norms -> free width key (links followed)
    norm_keys = {int(row['key']) for row in table.values() if row['model'] == '' and row['name'] == 'norm'
                 and row['free'] and row['component'].startswith('gaussian')}
    width_of = {key: resolve_link(table, component_param(table, key, 'Sigma')['key'])[0] for key in norm_keys}
    velocity_of = {key: vel for vel, keys in velocity_groups.items() for key in keys if key in norm_keys}

    chatter, Xset.chatter = Xset.chatter, 0
    log_chatter, Xset.logChatter = Xset.logChatter, 0
    try:
        # flux of the source model
        def source_flux():
            AllModels.calcFlux('%g %g' % flux_band)
            flux = AllData(1).flux
            if len(flux) != 12:
                raise RuntimeError('expected the flux of 2 models on spectrum 1, got %s' % (flux,))
            return flux[0], flux[6]

        flux_best, flux_nxb = source_flux()
        #which model is first in the tuple: change a source parameter (powerlaw norm x 2), only the source
        #flux may change
        pl_norm = [int(row['key']) for row in table.values() if row['model'] == '' and row['component'] ==
                   'powerlaw' and row['name'] == 'norm'][0]
        model.setPars({pl_norm: 2 * best_vals[pl_norm]})
        flux_test = source_flux()
        model.setPars(best_vals)
        print('absorbed %g-%g keV flux at the best fit: source %.5e erg/cm2/s, nxb1 %.3e; with the source'
              ' powerlaw norm x 2: %.5e, %.3e' % (flux_band + (flux_best, flux_nxb) + flux_test), flush=True)
        if not (flux_test[0] > 1.01 * flux_best and flux_test[1] == flux_nxb):
            raise RuntimeError('the first flux of the tuple does not behave as the source model')
        draw_keys = [int(key) for key in chain_out['flux_draws']['keys']]
        if sorted(draw_keys) != free_keys:
            raise RuntimeError('the free parameters of the session %s differ from the chain %s'
                               % (free_keys, draw_keys))
        fluxes = []
        for i_draw, vec in enumerate(chain_out['flux_draws']['rows']):
            model.setPars({key: val for key, val in zip(draw_keys, vec)})
            fluxes.append(source_flux()[0])
            if (i_draw + 1) % 200 == 0:
                print('    flux draws: %d/%d' % (i_draw + 1, len(chain_out['flux_draws']['rows'])), flush=True)
        model.setPars(best_vals)
        out['flux'] = {'band_keV': flux_band, 'best_fit': flux_best, 'nxb_best_fit': flux_nxb,
                       'draws': quantiles(np.array(fluxes)), 'n_draws': len(fluxes)}

        # Delta C-stat
        groups = []
        for i_comp, comp in enumerate(complexes):
            groups.append(('complex %d' % i_comp, sorted({resolve_link(table, key)[0] for _, key in comp['lines']})))
            #complexes of separate lines (not doublets): also one group per line, the table entries
            if comp.get('separate'):
                groups += [('complex %d line %d' % (i_comp, i_line), [key])
                           for i_line, (_, key) in enumerate(comp['lines'])]
        groups += [(name, sorted(keys)) for name, keys in extra_groups.items()]
        out['delta_c'] = {}
        for name, zeroed in groups:
            left = norm_keys - set(zeroed)
            extra = sorted({width_of[key] for key in zeroed} - {width_of[key] for key in left}) \
                + sorted({velocity_of[key] for key in zeroed if key in velocity_of}
                         - {velocity_of[key] for key in left if key in velocity_of})
            model.setPars({key: 0. for key in zeroed})
            for key in zeroed + extra:
                model(key).frozen = True
            for _ in range(n_perform):
                Fit.perform()
            c_without, dof_without = Fit.statistic, Fit.dof
            refit = {str(key): model(key).values[0] for key in free_keys if key not in zeroed + extra}
            for key in zeroed + extra:
                model(key).frozen = False
            model.setPars(best_vals)
            c_back = Fit.statistic
            out['delta_c'][name] = {'zeroed': zeroed, 'also_frozen': extra, 'c_without': c_without,
                                    'delta_c': c_without - c_best, 'dof_without': dof_without, 'refit_values': refit,
                                    'c_restored': c_back}
            print('    %-12s norms %-10s zeroed, also frozen %-10s: C = %.3f, Delta C = %8.3f (restored C = %.3f)'
                  % (name, zeroed, extra, c_without, c_without - c_best, c_back), flush=True)
            if abs(c_back - c_best) > 1e-3 or Fit.dof != dof:
                raise RuntimeError('best fit not restored after %s: C %.4f vs %.4f, dof %d vs %d'
                                   % (name, c_back, c_best, Fit.dof, dof))
    finally:
        Xset.chatter, Xset.logChatter = chatter, log_chatter

    with open(out_json, 'w') as f:
        json.dump(out, f, indent=1)
    print('written %s' % out_json, flush=True)
    return out


# ------------------------------------------------------------------------------------------- formatting

def _digits(err, n_sig=None):
    '''decimals of a value whose smaller error is err, never fewer than 0: n_sig significant digits on err, or
    with n_sig None 2 if the error's first three digits are below 355, else 1 (Particle Data Group rule)'''
    if not err > 0:
        return 0
    exp = int(np.floor(np.log10(err)))
    if n_sig is None:
        lead = err / 10 ** (exp - 2)
        n_sig = 2 if lead < 355 else 1
    return max(0, n_sig - 1 - exp)


def _fmt(val, dec):
    return '%.*f' % (dec, val)


def decide(qs, limits, scale=1., touch_frac=0.05, flip=False, sci_decimals=4, n_sig=None):
    '''
    Table entry of a posterior: qs = quantiles dict (raw units), limits = (lo, hi) hard limits (None = none),
    scale = factor to the table units, flip = change the sign (absorption as positive numbers).
    sci_decimals: errors needing at least this many decimals are written as X.Xe-Y (mantissa with the same
    significant digits), the value keeping its decimals (e.g. 0.898 with errors 3e-3)
    n_sig: significant digits of the smaller error (None: Particle Data Group rule, see _digits)
    Returns (LaTeX string, dict of the decision: quantiles in table units, distances to the limits in units of
    the 68% width, kind 'two-sided' / 'upper' / 'lower')
    '''
    q = {name: qs[name] * scale for name in ('q16', 'q32', 'q50', 'q68', 'q84')}
    lo, hi = [None if lim is None else lim * scale for lim in limits]
    if scale < 0:
        lo, hi = hi, lo
    if flip:
        q = {'q16': -q['q84'], 'q32': -q['q68'], 'q50': -q['q50'], 'q68': -q['q32'], 'q84': -q['q16']}
        lo, hi = (None if hi is None else -hi), (None if lo is None else -lo)
    width = q['q84'] - q['q16']
    d_lo = None if lo is None else (q['q16'] - lo) / width
    d_hi = None if hi is None else (hi - q['q84']) / width
    at_lo, at_hi = d_lo is not None and d_lo <= touch_frac, d_hi is not None and d_hi <= touch_frac
    info = dict(q, lo=lo, hi=hi, d_lo=d_lo, d_hi=d_hi)
    if at_lo and not at_hi:
        val = q['q68']
        info['kind'] = 'upper'
        return '$<%s$' % _fmt(val, _digits(abs(val) / 10)), info
    if at_hi and not at_lo:
        val = q['q32']
        info['kind'] = 'lower'
        return '$>%s$' % _fmt(val, _digits(abs(val) / 10)), info
    info['kind'] = 'two-sided' if not (at_lo and at_hi) else 'two-sided (both limits reached!)'
    err_lo, err_hi = q['q50'] - q['q16'], q['q84'] - q['q50']
    small = min(err_lo, err_hi)
    dec = _digits(small, n_sig)
    if dec >= sci_decimals:
        exp = int(np.floor(np.log10(small)))
        errs = [r'%s\mathrm{e}{%d}' % (_fmt(err / 10 ** exp, dec + exp), exp) for err in (err_lo, err_hi)]
    else:
        errs = [_fmt(err, dec) for err in (err_lo, err_hi)]
    return '$%s_{-%s}^{+%s}$' % ((_fmt(q['q50'], dec),) + tuple(errs)), info


def _num(x):
    '''short number for the prior bounds (LaTeX math): %g, powers of ten below 0.01 or from 1e4 as 10^n'''
    if x != 0 and (abs(x) < 0.01 or abs(x) >= 1e4):
        exp = np.log10(abs(x))
        if abs(exp - round(exp)) < 1e-9:
            return '%s10^{%d}' % ('-' if x < 0 else '', round(exp))
    return '%g' % x


def prior_string(par, scale=1., var=''):
    '''prior of par in LaTeX: U_var^(lo,hi), or U_var^(+-hi) for a symmetric range, with log in front for a
    prior uniform in the log of the parameter (jeffreys); var = the parameter, as a short plain subscript'''
    #+ 0. turns a -0. (limit 0 times a negative scale) into 0.
    lo, hi = sorted((par['limits'][0] * scale + 0., par['limits'][1] * scale + 0.))
    bounds = r'(\pm%s)' % _num(hi) if lo == -hi else '(%s,%s)' % (_num(lo), _num(hi))
    return '$%s\\mathcal{U}_{%s}^{%s}$' % (r'\log' if par['prior'] == 'jeffreys' else '', var, bounds)


def prior_group(items):
    '''several priors of the same kind (all uniform or all log-uniform) in one LaTeX formula, the later ones
    sharing the first U: U_a^(..)|_b^(..)|_c^(..). items: [(par, scale, var), ...] as for prior_string'''
    texts = [prior_string(par, scale, var)[1:-1] for par, scale, var in items]
    head = [text.split('_{', 1)[0] for text in texts]
    if len(set(head)) != 1:
        raise ValueError('priors of different kinds in one group: %s' % texts)
    return '$' + texts[0] + ''.join('|_{' + text.split('_{', 1)[1] for text in texts[1:]) + '$'


def is_default(par, default):
    '''whether par has a uniform prior over default = (lo, hi), in raw units'''
    return par['prior'] != 'jeffreys' and np.allclose(sorted(par['limits']), sorted(default))


N_COLS = 12
#columns (1-based): 1-2 labels, 3 blank, 4 priors, 5 blank, 6-12 main. The Resolve-only continuum block has 7
#parameters over 6-12 (its priors in its two title rows, CONT_PRIOR_GROUPS); the lines block 6 main entries, its last one
#(Sign.) spanning 11-12; the Resolve-NuSTAR block (frequentist, no priors) has its labels over 1-4 (LABEL)
LEFT, PRIOR, MAIN, BLANK, LABEL = (1, 2), (4, 4), (6, 12), (3, 5), (1, 4)
#columns of the lines block (SIGN_COL rendered as \multicolumn{2} over 11-12)
E_COL, V_COL, S_COL, EW_COL, DC_COL, SIGN_COL = 6, 7, 8, 9, 10, 11
PRIOR_COL = 4
#priors of the Resolve-only continuum block, (key, name): the uniform ones (first title row, after 'Priors:'), then
#the log-uniform ones (second title row)
CONT_PRIOR_GROUPS = [[('74', 'kt')], [('1', 'nH'), ('75', 'n,disk'), ('3', 'n,pl')]]


def _cl(*segments):
    return ''.join(r'\cline{%d-%d}' % seg for seg in segments) + '\n'


def _double(*segments):
    return _cl(*segments) + '\\vspace{-1.25em}\\\\\n' + _cl(*segments)


def check_columns(latex, n_cols=N_COLS):
    '''raises if a row of the tabular spans more than n_cols columns (multicolumns counted), or fewer except the
    second title rows of the blocks (a single multicolumn over the label and prior columns)'''
    body = latex.split('\\begin{tabular}{', 1)[1].split('}', 1)[1].split('\\end{tabular}')[0]
    #rows end at the \\\\ outside braces (a \\shortstack holds \\\\ line breaks)
    rows, depth, start, i = [], 0, 0, 0
    while i < len(body):
        if body[i] == '{':
            depth += 1
        elif body[i] == '}':
            depth -= 1
        elif body.startswith('\\\\', i) and depth == 0:
            rows.append(body[start:i])
            start = i + 2
            i += 1
        i += 1
    rows.append(body[start:])
    for row in rows:
        cells = re.sub(r'\\cline\{[^}]*\}', '', row).replace('\\vspace{-1.25em}', '')
        if not cells.replace('\\T', '').replace('\\B', '').replace('\\vspace{0.3em}', '').strip():
            continue
        n = cells.count('&') + 1 + sum(int(m) - 1 for m in re.findall(r'\\multicolumn\{(\d+)\}', cells))
        if n != n_cols and not (n == LABEL[1] and cells.strip().startswith('\\multicolumn{%d}' % LABEL[1])):
            raise RuntimeError('row with %d columns instead of %d: %s' % (n, n_cols, cells.strip()[:150]))


def resolve_nustar_block():
    '''the Resolve-NuSTAR continuum block as given by Maxime (frequentist fit, values unchanged), with its
    label columns widened over the line labels and the prior column (no prior section in this block)'''
    return (_double(MAIN)
            + '& & & & & \\multicolumn{7}{c}{Resolve-NuSTAR Continuum (TBabs*thcomp*diskbb)}\\T\\B\\\\\n'
            + _double(LABEL, MAIN)
            + '\\multicolumn{4}{c}{Parameter} \n& & $N_H$ & kT$_{in}$ & $\\Gamma$ & $f_{cov}$& kT$_e$ & '
              'F$_{2-10}^{abs}$$^\\star$ & \\multirow{2}{*}{$\\dfrac{\\mathrm{C-stat^*}}{\\mathrm{d.o.f.}}$}\n\\T\\B\\\\\n'
            + '\\multicolumn{4}{c}{Unit} \n& & 10$^{22}$ cm$^{-2}$ & keV & & $10^{-3}$ & keV & 10$^{-10}$cgs & \n'
              '\\T\\B\\\\\n'
            + '\\multicolumn{4}{c}{Value} \n& & $20.3_{-0.1}^{+0.1}$ & $0.62_{-0.01}^{+0.01}$ & 2.74$^\\dagger$ & '
              '$7.7_{-0.5}^{+0.3}$ & 150$^\\dagger$ & $9.5_{-0.1}^{+0.1}$ & $\\dfrac{33930}{31920}$\n\\vspace{0.3em}\n'
              '\\T\\B\\\\\n'
            + _double(LABEL, MAIN))


def build_table(chain_out, fit_out, config):
    '''
    LaTeX table (string) and the report lines (list of strings) of every entry: quantiles in table units,
    distances to the limits, decision. config: the script's TABLE_CONFIG (see posterior_empi_MAXIJ1543.py)
    '''

    params, ew, touch = chain_out['params'], chain_out['ew'], config['touch_frac']
    flip = config['absorption_positive']
    sci = config.get('sci_decimals', 4)
    #default uniform priors of the lines block, raw XSPEC units: {'norm': (lo, hi), 'v': (lo, hi), 'sigma': (lo, hi)}
    defaults = config['default_line_priors']
    sidecar_rows = config['table']
    report = ['values: posterior median, 16/84%% quantiles; one-sided 68%% limits (< q68, > q32) when the 68%%'
              ' interval is within %.2f x its width of a hard limit (d_lo, d_hi = distance / width)' % touch,
              '%-46s %10s %10s %10s %10s %10s %7s %7s  %-10s %s'
              % ('entry', 'q16', 'q32', 'q50', 'q68', 'q84', 'd_lo', 'd_hi', 'kind', 'LaTeX')]

    def entry(name, qs, limits, scale=1., sign_flip=False, n_sig=None):
        text, info = decide(qs, limits, scale, touch, sign_flip, sci, n_sig)
        d = ['%7.3f' % info[k] if info[k] is not None else '%7s' % '-' for k in ('d_lo', 'd_hi')]
        report.append('%-46s %10.4g %10.4g %10.4g %10.4g %10.4g %s %s  %-10s %s'
                      % ((name,) + tuple(info[k] for k in ('q16', 'q32', 'q50', 'q68', 'q84')) + tuple(d)
                         + (info['kind'], text)))
        return text

    lines_out = []

    # ---- Resolve-only continuum
    cont = config['continuum']
    flux_q = fit_out['flux']['draws']
    #continuum errors with cont['sig_digits'] significant digits (None: the PDG rule of the lines)
    n_sig = cont.get('sig_digits')
    cont_vals = [entry('nH', params['1'], params['1']['limits'], n_sig=n_sig),
                 entry('kT_in', params['74'], params['74']['limits'], n_sig=n_sig),
                 '%g$^\\dagger$' % cont['gamma'],
                 entry('PL norm', params['3'], params['3']['limits'], n_sig=n_sig),
                 entry('diskbb norm', params['75'], params['75']['limits'], n_sig=n_sig),
                 entry('F_2-10 abs (1e-10 cgs, %d draws)' % fit_out['flux']['n_draws'], flux_q, (None, None), 1e10,
                       n_sig=n_sig)]
    c_dof = '$\\dfrac{%.0f}{%d}$' % (fit_out['statistic'], fit_out['dof'])
    #priors in the two title rows of the block, over the label and prior columns (LABEL): 'Priors:' and the uniform
    #ones, then the log-uniform ones (CONT_PRIOR_GROUPS)
    uniform, log_uniform = (prior_group([(params[key], 1., var) for key, var in group]) for group in CONT_PRIOR_GROUPS)
    lines_out.append('\\multicolumn{4}{c}{Priors: %s} & & \\multicolumn{7}{c}{%s}\\T\\B\\\\\n' % (uniform, cont['title']))
    lines_out.append('\\multicolumn{4}{c}{%s} \\T\\B\\\\\n' % log_uniform)
    lines_out.append(_double(LEFT, PRIOR, MAIN))
    lines_out.append('\\multicolumn{2}{c}{Parameter} & & & & $N_H$ & kT$_{in}$ & $\\Gamma$ & $N_{\\rm PL}$ & '
                     '$N_{\\rm disk}$ & F$_{2-10}^{abs}$$^\\star$ & '
                     '\\multirow{2}{*}{$\\dfrac{\\mathrm{C-stat^*}}{\\mathrm{d.o.f.}}$}\n\\T\\B\\\\\n')
    lines_out.append('\\multicolumn{2}{c}{Unit} & & & & 10$^{22}$ cm$^{-2}$ & keV & & %s & %s & 10$^{-10}$cgs & '
                     '\n\\T\\B\\\\\n' % (cont['pl_unit'], cont['disk_unit']))
    lines_out.append('\\multicolumn{2}{c}{Value} & & & & %s & %s\n\\vspace{0.3em}\n\\T\\B\\\\\n'
                     % (' & '.join(cont_vals), c_dof))
    lines_out.append(_double(LEFT, PRIOR, MAIN))
    report.append('C-stat / dof at the best fit: %.3f / %d' % (fit_out['statistic'], fit_out['dof']))

    # ---- lines: one grid of cells, rows = lines, columns 1..SIGN_COL; cell = (text, rowspan) or None (covered by
    #a multirow from above). no_cline: (row, column) pairs with no rule between row and row + 1
    complexes = config['complexes']
    rows_of, n_rows = [], 0
    for comp in complexes:
        rows_of.append(list(range(n_rows, n_rows + len(comp['lines']))))
        n_rows += len(comp['lines'])
    grid = [[('', 1)] * (SIGN_COL + 1) for _ in range(n_rows)]       #index 0 unused
    no_cline = set()

    def put(col, rows, text):
        grid[rows[0]][col] = (text, len(rows))
        for r in rows[1:]:
            grid[r][col] = None

    def put_two(col, rows, top, bottom):
        '''two stacked texts centred on rows (multirow over n - 1 rows from the first two rows), no rule inside'''
        if len(rows) == 1:
            grid[rows[0]][col] = (top + (', ' + bottom if bottom else ''), 1)
            return
        if not bottom:
            put(col, rows, top)
            return
        n = len(rows)
        grid[rows[0]][col] = ('\\multirow{%d}{*}{%s}' % (n - 1, top) if n > 2 else top, 1)
        grid[rows[1]][col] = ('\\multirow{%d}{*}{%s}' % (n - 1, bottom) if n > 2 else bottom, 1)
        for r in rows[2:]:
            grid[r][col] = None
        no_cline.update((r, col) for r in rows[:-1])

    def runs(attrs):
        '''consecutive complexes sharing the same values of attrs -> list of (values, row list)'''
        out, i = [], 0
        while i < len(complexes):
            j = i
            while j + 1 < len(complexes) and all(complexes[j + 1][a] == complexes[i][a] for a in attrs):
                j += 1
            out.append((tuple(complexes[i][a] for a in attrs), sum(rows_of[i:j + 1], [])))
            i = j + 1
        return out

    def by_norms(entries, norms, field):
        '''the entry of entries (dict) whose field lists exactly the norm keys norms (the stored results are
        indexed by the complex order of their run: looked up by content, so that the rows can be reordered)'''
        found = [val for val in entries.values() if sorted(val[field]) == sorted(norms)]
        if len(found) != 1:
            raise ValueError('%d stored entries with %s = %s' % (len(found), field, sorted(norms)))
        return found[0]

    norm_priors = set()
    for i_comp, comp in enumerate(complexes):
        rows = rows_of[i_comp]
        top, bottom = comp['name']
        if len(rows) == 1:
            put(1, rows, top + (' ' + bottom if bottom else ''))
        else:
            put_two(1, rows, top, bottom)
            no_cline.difference_update((r, 1) for r in rows)
        for r, (line_id, key) in zip(rows, comp['lines']):
            energy = component_param(sidecar_rows, key, 'LineE')['value']
            grid[r][2] = (line_id, 1)
            grid[r][E_COL] = ('%.1f%s' % (1e3 * energy, '' if comp['v'] is not None else '$^\\dagger$'), 1)
            free_key = resolve_link(sidecar_rows, key)[0]
            norm_priors.add(is_default(params[str(free_key)], defaults['norm']))
        if comp.get('separate'):
            #separate lines: EW and Delta C of each line (its own norm, free, nothing tied to it)
            cells = []
            for i_line, (line_id, key) in enumerate(comp['lines']):
                if sidecar_rows[str(key)]['link']:
                    raise ValueError('separate complex %d: line %s has a tied norm' % (i_comp, key))
                cells.append(([rows[i_line]], 'EW %s %s' % (' '.join(comp['name']), line_id), ew['each'][str(key)],
                              [key], line_id))
        else:
            name = 'EW %s (sum of %d lines)' % (' '.join(comp['name']), len(rows)) if len(rows) > 1 \
                else 'EW %s' % ' '.join(comp['name'])
            comp_free = sorted({resolve_link(sidecar_rows, key)[0] for _, key in comp['lines']})
            cells = [(rows, name, by_norms(ew['complex'], comp_free, 'free_norms'), comp_free, '')]
        for cell_rows, name, ew_q, zeroed, line_id in cells:
            put(EW_COL, cell_rows, entry(name, ew_q, ew_q['limits'], 1., flip))
            dc = by_norms(fit_out['delta_c'], zeroed, 'zeroed')
            put(DC_COL, cell_rows, '%.0f' % dc['delta_c'])
            report.append('%-46s Delta C = %.2f (norms %s zeroed, also frozen %s)'
                          % ('dC %s %s' % (' '.join(comp['name']), line_id), dc['delta_c'], dc['zeroed'],
                             dc['also_frozen']))
            put(SIGN_COL, cell_rows, '')
    if norm_priors != {True}:
        raise NotImplementedError('a line norm has a non-default prior: not supported (no norm column)')

    # velocities and widths: one multirow per run of complexes sharing the parameter
    #home run of each width: the run holding a complex with width_home=True (the width is quoted there without mark
    #and its prior given there), else its first run; its other runs get the mark
    width_runs = runs(('sigma',))
    home = {}
    for i_run, ((s_key,), rows) in enumerate(width_runs):
        if any(complexes[i]['sigma'] == s_key and complexes[i].get('width_home') for i in range(len(complexes))
               if rows_of[i][0] in rows):
            home[s_key] = i_run
    for i_run, ((s_key,), rows) in enumerate(width_runs):
        home.setdefault(s_key, i_run)
    home_rows = {s_key: width_runs[i_run][1] for s_key, i_run in home.items()}
    for (v_key,), rows in runs(('v',)):
        if v_key is None:
            put(V_COL, rows, '--')
            continue
        put(V_COL, rows, entry('v p%d (km/s)' % v_key, params[str(v_key)], params[str(v_key)]['limits']))
    for i_run, ((s_key,), rows) in enumerate(width_runs):
        mark = '$^\\S$' if home[s_key] != i_run else ''
        text = entry('sigma p%d (eV)%s' % (s_key, ' again' if mark else ''), params[str(s_key)],
                     params[str(s_key)]['limits'], 1e3)
        put(S_COL, rows, text + mark)
    # prior column: per run of complexes sharing both v and sigma, the priors of the parameters not given above
    shown_v = set()
    for (v_key, s_key), rows in runs(('v', 'sigma')):
        items = []
        if v_key is not None and v_key not in shown_v:
            if not is_default(params[str(v_key)], defaults['v']):
                items.append(prior_string(params[str(v_key)], var='v'))
            shown_v.add(v_key)
        #the width prior in the v-sigma run that starts the width's home run (v-sigma runs split the sigma runs)
        if rows[0] == home_rows[s_key][0] and not is_default(params[str(s_key)], defaults['sigma']):
            items.append(prior_string(params[str(s_key)], 1e3, var=r'\sigma'))
        if items:
            put_two(PRIOR_COL, rows, items[0], items[1] if len(items) > 1 else '')

    def rendered(r, c):
        cell = grid[r][c]
        text, span = ('', 1) if cell is None else cell
        text = '\\multirow{%d}{*}{%s}' % (span, text) if span > 1 else text
        return '\\multicolumn{2}{c}{%s}' % text if c == SIGN_COL else text

    def continues(r, c):
        '''a cell of column c continues from row r to row r + 1 (no rule between them)'''
        return grid[r + 1][c] is None or (r, c) in no_cline

    #default priors (norm: shared by all the lines; v and sigma: all the rows without a prior in the prior column) in
    #the two title rows of the block, over the label and prior columns. N_LINES in the title is replaced by the number
    #of gaussians (= table rows)
    default_text = prior_group([(dict(limits=defaults[name], prior='cons'), scale, var)
                                for name, scale, var in (('norm', -1 if flip else 1, 'norm'), ('v', 1, 'v'),
                                                         ('sigma', 1e3, r'\sigma'))])
    lines_out.append('\\multicolumn{4}{c}{Default Priors:} & & \\multicolumn{7}{c}{%s}\\T\\B\\\\\n'
                     % config['lines_title'].replace('N_LINES', str(n_rows)))
    lines_out.append('\\multicolumn{4}{c}{%s} \\T\\B\\\\\n' % default_text)
    lines_out.append(_double(LEFT, PRIOR, MAIN))
    lines_out.append('\\multicolumn{2}{c}{Line} & & non-default & & $E_{\\rm rest}$ & $v^{raw\\ddagger}_{out}$ & '
                     '$\\sigma$ & EW & $\\Delta$C-stat & \\multicolumn{2}{c}{Sign.} \\T\\B \\\\\n')
    lines_out.append('complex & ID & & prior & & eV & km s$^{-1}$ & eV & eV & & \\multicolumn{2}{c}{MC$^\\diamond$}'
                     '\\T\\B \\\\\n')
    lines_out.append(_cl(LEFT, PRIOR, MAIN))
    for r in range(n_rows):
        lines_out.append(' & '.join(rendered(r, c) for c in range(1, SIGN_COL + 1)) + '\n\\T\\B \\\\\n')
        if r + 1 < n_rows and any(r + 1 == rows[0] for rows in rows_of):
            #complex boundary: rule over every column whose cell ends here (the Sign. column covers 11-12)
            cols = [c for c in range(1, SIGN_COL + 1) if c not in BLANK and not continues(r, c)]
            segments, start = [], None
            for c in range(1, SIGN_COL + 2):
                if c in cols and start is None:
                    start = c
                if c not in cols and start is not None:
                    segments.append((start, c - 1 if c - 1 != SIGN_COL else N_COLS))
                    start = None
            lines_out.append(_cl(*segments))
    lines_out.append(_cl(LEFT, PRIOR, MAIN) + _cl(LEFT, PRIOR, MAIN))

    latex = ('\\begin{table*}\n%\\begin{deluxetable}\n\\begin{center}\n'
             + '\\caption{%s}\n\\label{tab:param_empi}\n' % config['caption']
             + '\\begin{tabular}{l%s}\n' % ('c' * (N_COLS - 1))
             + resolve_nustar_block() + ''.join(lines_out)
             + '\\end{tabular}\\\\\n\\vspace{1em}\n\\tablefoot{%s}\n\\end{center}\n%%\\end{deluxetable}\n\\end{table*}\n'
             % config['footnote'])
    check_columns(latex)

    # ---- checks, report only: best fit against the posterior, chain statistic, every Delta C group
    report.append('')
    report.append('best fit (maximum likelihood, bayes off, step 4 refit) vs posterior median, raw XSPEC units;'
                  ' shift = (best - median) / half the 68% width')
    report.append('%-5s %-22s %13s %13s %13s %8s' % ('key', 'parameter', 'best fit', 'sidecar best', 'median', 'shift'))
    for key, qs in params.items():
        best = fit_out['values'][key]
        report.append('%-5s %-22s %13.6g %13.6g %13.6g %8.3f'
                      % (key, '%s.%s' % (qs['component'], qs['name']), best, chain_out['best_fit']['values'][key],
                         qs['q50'], (best - qs['q50']) / (0.5 * (qs['q84'] - qs['q16']))))
    info = chain_out['chain']
    stat = info['statistic']
    report.append('chain: %d samples kept (%d walkers, %d steps per walker in the file, discard %d, thin %d)'
                  % (info['n_samples'], info['n_walkers'], info['n_steps_file'], info['discard'], info['thin']))
    report.append('chain statistic column: min %.3f, q16 %.3f, median %.3f, q84 %.3f; best-fit C %.3f'
                  % (stat['min'], stat['q16'], stat['q50'], stat['q84'], fit_out['statistic']))
    flux = fit_out['flux']
    report.append('absorbed %g-%g keV source flux: best fit %.5e, draws median %.5e [%.5e, %.5e] erg/cm2/s'
                  ' (%d draws); nxb1 at the best fit %.3e'
                  % (tuple(flux['band_keV']) + (flux['best_fit'], flux['draws']['q50'], flux['draws']['q16'],
                                                flux['draws']['q84'], flux['n_draws'], flux['nxb_best_fit'])))
    report.append('Delta C-stat groups (all; C_best = %.3f, %d dof):' % (fit_out['statistic'], fit_out['dof']))
    for name, dc in fit_out['delta_c'].items():
        #dof of the refit = best-fit dof + the parameters frozen for it
        report.append('    %-22s norms %-14s also frozen %-10s C = %.3f, dof %d, Delta C = %.3f, restored C = %.3f'
                      % (name, dc['zeroed'], dc['also_frozen'], dc['c_without'],
                         fit_out['dof'] + len(dc['zeroed']) + len(dc['also_frozen']), dc['delta_c'], dc['c_restored']))
    return latex, report


# ------------------------------------------------------------------------------------- extra quantities

#Gaussian-equivalent 1, 2, 3 sigma two-sided quantiles (in %)
SIGMA_PERCENTILES = {1: (15.865525, 84.134475), 2: (2.275013, 97.724987), 3: (0.134990, 99.865010)}


def _sigma_summary(x, walker_shape, limits=(None, None), touch_frac=0.05, n_blocks=8):
    '''
    median and 1/2/3 sigma two-sided quantiles of x (flattened step-major samples of n_walkers chains,
    walker_shape = (n_steps, n_walkers)), with the Monte-Carlo error and ESS of each 3 sigma quantile (arviz,
    walkers taken as chains: approximate for an ensemble sampler) and, per level, whether the interval reaches a
    hard limit (within touch_frac of its width, as the table rule) with the one-sided bound then
    '''
    import arviz as az

    chains = np.ascontiguousarray(x.reshape(walker_shape).T)
    out = {'median': float(np.median(x)), 'n_samples': int(x.size)}
    for level, (p_lo, p_hi) in SIGMA_PERCENTILES.items():
        q_lo, q_hi = np.percentile(x, [p_lo, p_hi])
        width = q_hi - q_lo
        lo, hi = limits
        at_lo = lo is not None and (q_lo - lo) <= touch_frac * width
        at_hi = hi is not None and (hi - q_hi) <= touch_frac * width
        entry = {'q_lo': float(q_lo), 'q_hi': float(q_hi), 'err_lo': float(out['median'] - q_lo),
                 'err_hi': float(q_hi - out['median']), 'at_lo': bool(at_lo), 'at_hi': bool(at_hi)}
        #one-sided bound holding the same mass (68.27, 95.45, 99.73%) between the limit and the bound
        mass = (p_hi - p_lo)
        if at_lo and not at_hi:
            entry['one_sided'] = ('<', float(np.percentile(x, mass)))
        elif at_hi and not at_lo:
            entry['one_sided'] = ('>', float(np.percentile(x, 100. - mass)))
        if level == 3:
            entry['mcse'] = [float(az.mcse(chains, method='quantile', prob=p / 100.)) for p in (p_lo, p_hi)]
            entry['ess'] = [float(az.ess(chains, method='quantile', prob=p / 100.)) for p in (p_lo, p_hi)]
            #batch means: the quantile in n_blocks consecutive step blocks (all walkers), scatter / sqrt(n_blocks).
            #More robust than arviz for tail quantiles of an ensemble (walkers are not independent chains)
            blocks = np.array_split(x.reshape(walker_shape), n_blocks, axis=0)
            per_block = np.array([np.percentile(block, [p_lo, p_hi]) for block in blocks])
            entry['mcse_batch'] = [float(elem) for elem in per_block.std(axis=0, ddof=1) / np.sqrt(n_blocks)]
        out['%dsigma' % level] = entry
    return out


def extra_part(chain_file, discard, out_json, ew_lines, sums, ratios, widths, velocities, max_samples=1000000):
    '''
    Posterior quantities beyond the table (Maxime's requests of 2026-11-10), from the chain after discard, as
    1/2/3 sigma quantiles (_sigma_summary). Needs an empty XSPEC session (equivalent widths): own process.

    ew_lines:   {norm key: velocity key or None} of the free line norms (as EW_LINES of the script). The EW of
                every transition is computed: the free norm's own line, and each line tied to it (= EW with the
                tied lines, gaussian_equivalent_widths(sum_linked=True), minus the own one; only one tied line
                per free norm is supported), plus the sum of both for the doublets
    sums:       {name: tuple of EW entry names}: extra EW entries, sums of others (e.g. two free norms of a doublet)
    ratios:     {name: (numerator, denominator)}, each a tuple of EW entry names (summed), e.g.
                ('p7',) / ('p10',)
    widths:     {width key: reference energy in keV}: width in eV and in km/s at that energy
    velocities: [velocity keys], km/s
    EW entry names: 'p<key>' (free norm, own line), 'p<tied key>' (tied line), 'p<key>+tied' (doublet sum)
    '''

    chain = load_chain(chain_file, discard=discard, max_samples=max_samples)
    keys, samples, table = chain['keys'], chain['samples'], chain['table']
    n_walk = chain['n_walkers']
    if len(samples) % n_walk:
        raise RuntimeError('samples are not whole steps of %d walkers' % n_walk)
    walker_shape = (len(samples) // n_walk, n_walk)
    #step-major: row i = step i // n_walk of walker i % n_walk
    if not (np.all(chain['walker'][:n_walk] == np.arange(n_walk)) and np.all(chain['step'][:n_walk] == chain['step'][0])):
        raise RuntimeError('unexpected sample order')
    params = {str(key): samples[:, j] for j, key in enumerate(keys)}
    print('chain %s: %d walkers x %d steps per walker in the file, discard %d, thin %d -> %d samples (%d per walker)'
          % (os.path.basename(chain_file), n_walk, chain['n_steps'], discard, chain['thin'], len(samples),
             walker_shape[0]), flush=True)

    own = gaussian_equivalent_widths(ew_lines, sum_linked=False)(params, table)
    with_tied = gaussian_equivalent_widths(ew_lines, sum_linked=True)(params, table)
    ew = {}
    for key in ew_lines:
        ew['p%d' % key] = own[key][0]
        tied = [row['key'] for row in table.values() if row['model'] == '' and row['name'] == 'norm' and row['link']
                and resolve_link(table, row['key'])[0] == key]
        if len(tied) > 1:
            raise NotImplementedError('norm %d has %d tied lines' % (key, len(tied)))
        if tied:
            ew['p%d' % tied[0]] = with_tied[key][0] - own[key][0]
            ew['p%d+tied' % key] = with_tied[key][0]
    for name, parts in sums.items():
        ew[name] = sum(ew[elem] for elem in parts)

    out = {'chain': {'file': chain_file, 'discard': discard, 'thin': chain['thin'], 'n_samples': len(samples),
                     'n_walkers': n_walk}, 'ew': {}, 'ratios': {}, 'widths': {}, 'velocities': {}}
    for name, vals in ew.items():
        out['ew'][name] = _sigma_summary(vals, walker_shape, limits=(None, 0.))
    for name, (num, den) in ratios.items():
        out['ratios'][name] = _sigma_summary(sum(ew[elem] for elem in num) / sum(ew[elem] for elem in den),
                                             walker_shape)
        out['ratios'][name]['definition'] = '(%s) / (%s)' % (' + '.join(num), ' + '.join(den))
    for key, e_ref in widths.items():
        row = table[str(key)]
        x = params[str(key)]
        out['widths']['p%d' % key] = {'eV': _sigma_summary(1e3 * x, walker_shape, (1e3 * row['hard_min'], 1e3 * row['hard_max'])),
                                      'km/s': _sigma_summary(C_KMS * x / e_ref, walker_shape,
                                                             (C_KMS * row['hard_min'] / e_ref, C_KMS * row['hard_max'] / e_ref)),
                                      'e_ref_keV': e_ref}
    for key in velocities:
        row = table[str(key)]
        x = params[str(key)]
        out['velocities']['p%d' % key] = _sigma_summary(x, walker_shape, (row['hard_min'], row['hard_max']))
        out['velocities']['p%d' % key].update(prior=(row['hard_min'], row['hard_max']),
                                              frac_above_90pc_of_hi=float(np.mean(x > 0.9 * row['hard_max'])),
                                              max=float(x.max()), min=float(x.min()))
    with open(out_json, 'w') as f:
        json.dump(out, f, indent=1)
    print('written %s' % out_json, flush=True)
    return out


def extra_report(extra, labels):
    '''plain-text report of extra_part's output; labels = {entry name: description}'''

    lines = []

    def fmt(name, s, unit, levels=(1, 3)):
        parts = ['%-40s median %10.4g' % (labels.get(name, name), s['median'])]
        for level in levels:
            e = s['%dsigma' % level]
            text = '%ds [%9.4g, %9.4g] (-%.3g +%.3g)' % (level, e['q_lo'], e['q_hi'], e['err_lo'], e['err_hi'])
            if 'one_sided' in e:
                #(sign, bound): a list once read back from the JSON
                text += ' LIMIT REACHED -> %s %.4g' % tuple(e['one_sided'])
            parts.append(text)
        if 3 in levels:
            e = s['3sigma']
            parts.append('3s-quantile MCSE batch (%.2g, %.2g), arviz (%.2g, %.2g)'
                         % tuple(e['mcse_batch'] + e['mcse']))
        lines.append('  '.join(parts) + ('  ' + unit if unit else ''))

    c = extra['chain']
    lines.append('chain %s, discard %d, thin %d, %d samples, %d walkers; quantiles: 1s 15.87/84.13%%, 3s 0.135/99.865%%;'
                 ' MCSE of the two 3s quantiles: batch = scatter of 8 consecutive step blocks / sqrt(8), arviz = walkers as chains'
                 % (os.path.basename(c['file']), c['discard'], c['thin'], c['n_samples'], c['n_walkers']))
    lines.append('')
    lines.append('equivalent widths (eV, negative = absorption)')
    for name, s in extra['ew'].items():
        fmt(name, s, 'eV')
    lines.append('')
    lines.append('EW ratios')
    for name, s in extra['ratios'].items():
        fmt(name, s, s['definition'])
    lines.append('')
    lines.append('widths')
    for name, s in extra['widths'].items():
        fmt(name + ' (eV)', s['eV'], 'eV')
        fmt(name + ' (km/s)', s['km/s'], 'km/s at %.4f keV' % s['e_ref_keV'])
    lines.append('')
    lines.append('velocities (km/s, vashift sign: positive = redshift)')
    for name, s in extra['velocities'].items():
        fmt(name, s, 'prior [%g, %g], fraction above 0.9 x upper edge %.4f, max %.0f'
            % (tuple(s['prior']) + (s['frac_above_90pc_of_hi'], s['max'])))
    return lines
