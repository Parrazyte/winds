"""
Created by Claude Code, model Opus 5.5 (claude-opus-5-5), 2026-11-15.

Figures of the behaviour of a long Goodman-Weare chain along its length, for a posterior with two modes
separated along one parameter (MAXI J1543 fine chain: zone-3 v_rms ~17 or ~350 km/s), and of the choice of the
steps discarded at its start. No PyXspec needed. Companion of chain_diagnostics.mode_weight_check (same mode
boundary, same tau of the ensemble fraction): that function gives the verdict, this module the figures.

Notation: f_upper(t) = fraction of the walkers in the upper mode at step t; f_upper_bar = its mean over the steps
kept (the weight of the upper mode in the posterior, as in chain_diagnostics.mode_weight_check).

chain_behavior_report(chain_file, key, threshold, discard, ...) makes four figures:
    <tag>_modes     the exploration of the two modes with time:
                    (a) density of the mode parameter per step bin (each column normalised to its maximum)
                    (b) fraction of the time each walker spends in the upper mode, per step bin
                    (c) f_upper(t): per bin, and its means over blocks of `block` steps against the band
                        f_upper_bar +- 2 sigma_block. Everything in the band is COMPUTED from the steps after the
                        chosen discard: f_upper_bar, and sigma_block = sd(f_upper) sqrt(tau / block) with the sd and
                        the tau of f_upper there. sigma_block is the scatter that the block means would have if the
                        chain after the discard were stationary (a valid approximation for block >> tau, slightly
                        too wide for block of a few tau): a block outside the band is not compatible with the
                        stationary part of the chain. The blocks before the discard are an independent test; the
                        blocks after it enter f_upper_bar and sd themselves, so for them it is a consistency check
                    (d) cumulative number of mode switches per walker (hysteresis band as mode_weight_check)
    <tag>_fraction  panel (c) of <tag>_modes alone
    <tag>_fraction_paper   the same for a paper: no title, short legend, no continuation ticks, steps in 10^5
    <tag>_discard   the choice of the discard d (scan over candidate d):
                    (a) f_upper_bar(d) estimated from the steps after d, +- 2 MCSE
                    (b) Geweke z(d): mean of f_upper over the first 10% of the steps after d against the last 50% of the
                        chain (Geweke 1992; the variance of both means from the spectral density at zero of the
                        last 50%, sd^2 tau, since the start of a non-stationary segment has no reliable own tau)
                    (c) length after d in units of the tau of f_upper after d (50 tau: the length rule)
                    (d) median fit statistic per step bin, all samples and per mode
    <tag>_params    per step bin, median and 16-84% range of every parameter and of the fit statistic: all
                    samples, and each mode separately. The overall marginal moves with the mode weight; within a
                    mode it should not move after the discard
The steps where continue_chain appended to the chain (sidecar 'continuations') are marked by grey ticks on top of
the time axes: a jump there would point to a restart problem.

Memory: one column of the chain at a time (the fine MAXI J1543 chain: 400 MB per column, about 2 GB peak). The
reduction of the chain (reduce_chain, a few minutes) can be cached in a pickle file: the figures are then remade in
seconds (the cache is ignored if the chain file or the arguments changed).
"""

import os
import pickle

import numpy as np
from astropy.io import fits

import matplotlib.pyplot as plt

from chain_diagnostics import integrated_tau, parse_column_name
from contour_maker import DEFAULT_COLORS, find_sidecar

#colors of the lower and upper mode, and of all samples
MODE_COLORS = {'all': 'black', 'lower': DEFAULT_COLORS[0], 'upper': DEFAULT_COLORS[1]}
QUANTILES = (0.16, 0.5, 0.84)


def _wide(y):
    '''True for a positive quantity spanning more than 2 decades (plotted on a log axis, as the drift check)'''
    return bool(np.nanmin(y) > 0 and np.nanmax(y) / np.nanmin(y) > 100)


def _binned_quantiles(arr, q, min_count=100):
    '''
    Quantiles q of each row of arr (n_bins, n_values), ignoring NaN (masked or padding values). Rows with fewer than
    min_count values give NaN. Linear interpolation, as np.quantile.
    '''
    arr = np.sort(arr, axis=1)                    #NaN last
    count = np.count_nonzero(~np.isnan(arr), axis=1)
    out = np.full((len(q), len(arr)), np.nan)
    ok = count >= min_count
    rows = np.where(ok)[0]
    for i, qq in enumerate(q):
        pos = qq * (count[ok] - 1)
        lo = np.floor(pos).astype(int)
        hi = np.minimum(lo + 1, count[ok] - 1)
        frac = pos - lo
        out[i, ok] = arr[rows, lo] * (1 - frac) + arr[rows, hi] * frac
    return out


def reduce_chain(chain_file, key, threshold, band=None, bin_steps=2000, n_ybins=120, cache=None):
    '''
    One pass over a gw chain file (one column at a time, memory-mapped), keeping what the figures need.

    key, threshold: the mode parameter (key as in read_chain) and the mode boundary (upper mode = values >
    threshold). band: (low, high) hysteresis for the mode switches (None = (threshold, threshold)).
    bin_steps: steps per walker in each time bin of the binned quantities. cache: None or a pickle file path.

    Returns a dict with
        n_walkers, n_steps, bin_edges (steps), keys, labels, columns (FITS names, FIT_STATISTIC last)
        frac          (n_steps,) fraction of the walkers in the upper mode at each step
        occupancy     (n_walkers, n_bins) fraction of the steps of the bin each walker spends in the upper mode
        switches      (n_walkers, n_bins) cumulative number of mode switches of each walker at the end of each bin
        density, y_edges, mode_log   histogram (n_bins, n_ybins) of the mode parameter (log10 if mode_log)
        quantiles     {column: {'all'|'lower'|'upper': (3, n_bins) QUANTILES}}, wide {column: log axis}
        junctions     [(step, continuation index)] where continue_chain appended to the chain
    '''

    band = (threshold, threshold) if band is None else tuple(band)
    args = (os.path.getsize(chain_file), os.path.getmtime(chain_file), str(key), threshold, band, bin_steps, n_ybins)
    if cache is not None and os.path.isfile(cache):
        with open(cache, 'rb') as f:
            saved = pickle.load(f)
        if saved.get('args') == args:
            print('chain reduction read from the cache %s' % cache)
            return saved
        print('cache %s is for another chain state or other arguments: recomputing' % cache)

    with fits.open(chain_file, memmap=True) as hdul:
        hdu = hdul['CHAIN']
        n_w = int(hdu.header['NWALKERS'])
        columns = [elem for elem in hdu.columns.names if elem != 'FIT_STATISTIC'] + ['FIT_STATISTIC']
        keys = [str(parse_column_name(elem)) for elem in columns[:-1]]
        if str(key) not in keys:
            raise ValueError('no column for parameter %s in %s (keys %s)' % (key, chain_file, keys))

        def column(name):
            #(walker, step), rows being step-major
            return np.asarray(hdu.data[name], dtype=float).reshape(-1, n_w).T

        x = column(columns[keys.index(str(key))])
        n_steps = x.shape[1]
        n_bins = int(np.ceil(n_steps / bin_steps))
        bin_edges = np.minimum(np.arange(n_bins + 1) * bin_steps, n_steps)
        pad = n_bins * bin_steps - n_steps

        def binned(y):
            #(n_walkers, n_steps) -> (n_walkers, n_bins, bin_steps), NaN-padded last bin
            return np.pad(y, ((0, 0), (0, pad)), constant_values=np.nan).reshape(n_w, n_bins, bin_steps)

        upper = x > threshold
        frac = upper.mean(axis=0)
        occupancy = np.nanmean(binned(upper.astype(float)), axis=2)

        #mode switches with hysteresis: state 1 above band[1], 0 below band[0], the last definite state in between
        state = np.where(x > band[1], 1, np.where(x < band[0], 0, -1)).astype(np.int8)
        idx = np.where(state >= 0, np.arange(n_steps), 0)
        np.maximum.accumulate(idx, axis=1, out=idx)
        state = np.take_along_axis(state, idx, axis=1)
        del idx
        switch = (state[:, 1:] != state[:, :-1]) & (state[:, :-1] >= 0)
        del state
        cum = np.concatenate([np.zeros((n_w, 1), dtype=np.int32), np.cumsum(switch, axis=1, dtype=np.int32)], axis=1)
        del switch
        switches = cum[:, bin_edges[1:] - 1]
        del cum

        #density of the mode parameter per bin
        mode_log = _wide(x)
        y = np.log10(x) if mode_log else x
        y_edges = np.linspace(y.min(), y.max(), n_ybins + 1)
        iy = np.clip(np.digitize(y, y_edges) - 1, 0, n_ybins - 1)
        ib = np.broadcast_to(np.arange(n_steps) // bin_steps, y.shape)
        density = np.bincount((ib * n_ybins + iy).ravel(), minlength=n_bins * n_ybins).reshape(n_bins, n_ybins)
        del y, iy, ib, x

        #quantiles per bin, all samples and per mode
        up_b = binned(upper.astype(float)).transpose(1, 0, 2).reshape(n_bins, -1)
        quantiles, wide = {}, {}
        for name in columns:
            print('    quantiles per bin of %s' % name)
            col = column(name)
            wide[name] = _wide(col)
            yb = binned(col).transpose(1, 0, 2).reshape(n_bins, -1)
            del col
            quantiles[name] = {'all': _binned_quantiles(yb, QUANTILES),
                               'lower': _binned_quantiles(np.where(up_b == 0, yb, np.nan), QUANTILES),
                               'upper': _binned_quantiles(np.where(up_b == 1, yb, np.nan), QUANTILES)}
            del yb

    junctions = []
    sidecar = find_sidecar(chain_file)
    if sidecar is not None:
        import json
        with open(sidecar) as f:
            side = json.load(f)
        junctions = [(int(elem['steps_per_walker_before']), elem.get('index'))
                     for elem in side.get('continuations', []) if elem.get('steps_per_walker_before')]

    out = {'args': args, 'chain_file': chain_file, 'key': str(key), 'threshold': threshold, 'band': band,
           'n_walkers': n_w, 'n_steps': n_steps, 'bin_steps': bin_steps, 'bin_edges': bin_edges,
           'columns': columns, 'keys': keys, 'labels': [elem.split('__')[0] for elem in columns[:-1]],
           'frac': frac, 'occupancy': occupancy, 'switches': switches, 'density': density, 'y_edges': y_edges,
           'mode_log': mode_log, 'quantiles': quantiles, 'wide': wide, 'junctions': junctions}
    if cache is not None:
        with open(cache, 'wb') as f:
            pickle.dump(out, f)
    return out


def discard_scan(frac, discards, chosen, block=50000, first=0.1, last=0.5):
    '''
    Weight of the upper mode as a function of the discard d, from the ensemble fraction f_upper(t) (reduce_chain
    'frac'). For each d of discards (steps per walker): f_upper_bar(d), MCSE(d) = sd sqrt(tau/n), tau(d) and n/tau of f after d, and
    the Geweke z(d) (module docstring). For the chosen discard: f_upper_bar, MCSE, tau, halves, and the block means of `block`
    steps over the whole chain with their z against f_upper_bar (sigma_block = sd sqrt(tau/block), sd and tau after the
    chosen discard).
    '''

    n = len(frac)
    ref = frac[int(n * (1 - last)):]
    tau_ref = float(integrated_tau(ref[None, :])[0])
    s0_ref = ref.var() * tau_ref                      #spectral density at zero (x 2 pi) of the last part

    rows = []
    for d in discards:
        sub = frac[d:]
        tau = float(integrated_tau(sub[None, :])[0])
        seg = frac[d:d + max(int(first * (n - d)), 2)]
        z = (seg.mean() - ref.mean()) / np.sqrt(s0_ref / len(seg) + s0_ref / len(ref))
        rows.append((d, float(sub.mean()), float(sub.std() * np.sqrt(tau / len(sub))), tau, len(sub) / tau, float(z)))
    scan = {name: np.array(vals) for name, vals in zip(('discard', 'f_upper', 'mcse', 'tau', 'n_tau', 'geweke_z'),
                                                         zip(*rows))}

    sub = frac[chosen:]
    tau = float(integrated_tau(sub[None, :])[0])
    sd = float(sub.std())
    starts = np.arange(0, n, block)
    means = np.array([frac[i:i + block].mean() for i in starts])
    lengths = np.minimum(starts + block, n) - starts
    sigma = sd * np.sqrt(tau / lengths)
    scan['chosen'] = {'discard': chosen, 'f_upper': float(sub.mean()), 'mcse': sd * np.sqrt(tau / len(sub)), 'tau': tau,
                      'n_tau': len(sub) / tau, 'halves': (float(sub[:len(sub) // 2].mean()),
                                                          float(sub[len(sub) // 2:].mean())),
                      'block': block, 'block_starts': starts, 'block_lengths': lengths, 'block_means': means,
                      'block_sigma': sigma, 'block_z': (means - sub.mean()) / sigma}
    return scan


def _kilo(steps):
    return np.asarray(steps) / 1e3


def _mark(ax, red, discard):
    '''discard line, and ticks on top of the axis at the continuation junctions'''
    ax.axvline(_kilo(discard), color='k', ls='--', lw=1)
    if red['junctions']:
        ax.vlines(_kilo([elem[0] for elem in red['junctions']]), 0.95, 1., transform=ax.get_xaxis_transform(),
                  color='0.5', lw=0.8)


def _sci_steps(val, _pos=None):
    '''tick label of a step number as m x 10^5 (0 alone)'''
    return '0' if val == 0 else r'$%g\times10^5$' % (val / 1e5)


def _fraction_panel(ax, red, scan, prefix='', paper=False):
    '''
    f_upper(t) per bin, and its means over blocks against the band f_upper_bar +- 2 sigma_block, f_upper_bar, sd and
    tau being computed from the steps after the chosen discard (discard_scan).
    paper: x in steps (not thousands), no title, legend without the bin curve and the color code of the blocks
    '''

    x_unit = 1. if paper else 1e3
    x_edges = red['bin_edges'] / x_unit
    centers = 0.5 * (x_edges[1:] + x_edges[:-1])
    bin_frac = [red['frac'][a:b].mean() for a, b in zip(red['bin_edges'][:-1], red['bin_edges'][1:])]
    ax.plot(centers, bin_frac, color='0.6', lw=0.6, label='_nolegend_' if paper else 'per %d-step bin' % red['bin_steps'])
    ch = scan['chosen']
    starts, lengths = ch['block_starts'], ch['block_lengths']
    for s, ln, m, z in zip(starts, lengths, ch['block_means'], ch['block_z']):
        ax.hlines(m, s / x_unit, (s + ln) / x_unit, color='k' if abs(z) <= 2 else MODE_COLORS['upper'], lw=2.2)
    x_blk = np.append(starts, starts[-1] + lengths[-1]) / x_unit
    sig = np.append(ch['block_sigma'], ch['block_sigma'][-1])
    ax.fill_between(x_blk, ch['f_upper'] - 2 * sig, ch['f_upper'] + 2 * sig, step='post', color=MODE_COLORS['upper'],
                    alpha=0.12, lw=0, label=r'$\bar f_{\rm upper} \pm 2\sigma_{\rm block}$' +
                    ('' if paper else ' (steps after the discard)'))
    ax.axhline(ch['f_upper'], color=MODE_COLORS['upper'], lw=0.8)
    ax.plot([], [], color='k', lw=2.2, label=r'$\langle f_{\rm upper}\rangle_{\rm block}$'
            if paper else '%d-step blocks (red: |z| > 2)' % ch['block'])
    ax.set_ylim(-0.02, 1.02)
    ax.set_ylabel(r'$f_{\rm upper}$')
    if not paper:
        ax.set_title(prefix + r'fraction of the walkers in the upper mode $f_{\rm upper}(t)$; after the discard: '
                     r'$\bar f_{\rm upper}$ = %.3f $\pm$ %.3f (MCSE), $\tau$ = %.0f steps, %.1f $\tau$, halves %.3f / %.3f'
                     % (ch['f_upper'], ch['mcse'], ch['tau'], ch['n_tau'], *ch['halves']), fontsize=9, loc='left')
    ax.legend(fontsize=9 if paper else 8, loc='lower right', ncol=2 if paper else 3)


def plot_fraction(red, scan, discard):
    '''Figure <tag>_fraction: panel (c) of <tag>_modes alone'''

    fig, ax = plt.subplots(figsize=(12, 4.2))
    _fraction_panel(ax, red, scan)
    _mark(ax, red, discard)
    ax.set_xlim(_kilo(red['bin_edges'][0]), _kilo(red['bin_edges'][-1]))
    ax.set_xlabel('step per walker (thousands)')
    fig.tight_layout()
    return fig


def plot_fraction_paper(red, scan, discard, figsize=(7.2, 3.)):
    '''
    Figure <tag>_fraction_paper: <tag>_fraction for a paper (no title, short legend, no continuation ticks, steps in
    units of 10^5 every 2 x 10^5). The dashed line is the discard, to be described in the caption with the colors
    (red blocks: |z| > 2 against the band)
    '''

    from matplotlib.ticker import FuncFormatter, MultipleLocator

    fig, ax = plt.subplots(figsize=figsize)
    _fraction_panel(ax, red, scan, paper=True)
    ax.axvline(discard, color='k', ls='--', lw=1)
    ax.set_xlim(red['bin_edges'][0], red['bin_edges'][-1])
    ax.xaxis.set_major_locator(MultipleLocator(2e5))
    ax.xaxis.set_major_formatter(FuncFormatter(_sci_steps))
    ax.set_xlabel('steps per walker')
    fig.tight_layout()
    return fig


def plot_modes(red, scan, discard, mode_label=None):
    '''Figure <tag>_modes (module docstring)'''

    x_edges = _kilo(red['bin_edges'])
    fig, axes = plt.subplots(4, 1, figsize=(12, 13), sharex=True, gridspec_kw=dict(height_ratios=(1.2, 1.2, 1, 0.8)))
    mode_label = mode_label or red['key']

    # (a) density of the mode parameter, each bin normalised to its maximum
    ax = axes[0]
    dens = red['density'] / np.maximum(red['density'].max(axis=1, keepdims=True), 1)
    y_edges = 10 ** red['y_edges'] if red['mode_log'] else red['y_edges']
    im = ax.pcolormesh(x_edges, y_edges, dens.T, cmap='Greys', vmin=0, vmax=1, rasterized=True)
    if red['mode_log']:
        ax.set_yscale('log')
    for val, ls in ((red['threshold'], '-'), (red['band'][0], ':'), (red['band'][1], ':')):
        ax.axhline(val, color=MODE_COLORS['upper'], ls=ls, lw=0.8)
    ax.set_ylabel(mode_label)
    ax.set_title('(a) density of %s per %d-step bin (normalised to the maximum of each bin); boundary %g, band %s'
                 % (mode_label, red['bin_steps'], red['threshold'], red['band']), fontsize=9, loc='left')
    fig.colorbar(im, cax=ax.inset_axes([1.01, 0, 0.012, 1]))

    # (b) occupancy of the upper mode per walker
    ax = axes[1]
    im = ax.pcolormesh(x_edges, np.arange(red['n_walkers'] + 1), red['occupancy'], cmap='coolwarm', vmin=0, vmax=1,
                       rasterized=True)
    ax.set_ylabel('walker')
    ax.set_title('(b) fraction of the time each walker spends in the upper mode (%s > %g)'
                 % (mode_label, red['threshold']), fontsize=9, loc='left')
    fig.colorbar(im, cax=ax.inset_axes([1.01, 0, 0.012, 1]))

    # (c) fraction of the walkers in the upper mode
    _fraction_panel(axes[2], red, scan, '(c) ')

    # (d) cumulative switches per walker
    ax = axes[3]
    sw = red['switches']
    x_end = x_edges[1:]
    for row in sw:
        ax.plot(x_end, row, color='0.75', lw=0.4)
    ax.plot(x_end, np.median(sw, axis=0), color='k', lw=1.5, label='median walker')
    i_d = np.searchsorted(red['bin_edges'][1:], discard)
    rate = np.median(sw[:, -1] - sw[:, i_d]) / (red['n_steps'] - red['bin_edges'][1:][i_d]) * 1e5
    ax.set_ylabel('mode switches')
    ax.set_title('(d) cumulative mode switches per walker (band %s); after the discard: median %.1f per walker per '
                 '100k steps' % (red['band'], rate), fontsize=9, loc='left')
    ax.legend(fontsize=8, loc='upper left')
    ax.set_xlabel('step per walker (thousands)')

    for ax in axes:
        _mark(ax, red, discard)
    ax.set_xlim(x_edges[0], x_edges[-1])
    fig.tight_layout()
    return fig


def plot_discard(red, scan, discard, stat_label='fit statistic'):
    '''Figure <tag>_discard (module docstring)'''

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    d = _kilo(scan['discard'])
    ch = scan['chosen']

    ax = axes[0, 0]
    ax.fill_between(d, scan['f_upper'] - 2 * scan['mcse'], scan['f_upper'] + 2 * scan['mcse'], color=MODE_COLORS['upper'], alpha=0.2,
                    lw=0)
    ax.plot(d, scan['f_upper'], 'o-', color=MODE_COLORS['upper'], ms=3)
    ax.axhspan(ch['f_upper'] - 2 * ch['mcse'], ch['f_upper'] + 2 * ch['mcse'], color='k', alpha=0.08, lw=0)
    ax.set_ylabel(r'$\bar f_{\rm upper}(d)$')
    ax.set_title(r'(a) $\bar f_{\rm upper}$ estimated from the steps after the discard d, $\pm$ 2 MCSE (grey: chosen d)', fontsize=9, loc='left')

    ax = axes[0, 1]
    ax.axhspan(-2, 2, color='k', alpha=0.08, lw=0)
    ax.plot(d, scan['geweke_z'], 'o-', color='k', ms=3)
    ax.set_ylabel('Geweke z(d)')
    ax.set_title('(b) first 10% of the steps after d vs the last 50% of the chain (|z| < 2: same mean)',
                 fontsize=9, loc='left')

    ax = axes[1, 0]
    ax.plot(d, scan['n_tau'], 'o-', color='k', ms=3)
    ax.axhline(50, color=MODE_COLORS['upper'], ls=':', lw=1)
    ax.set_ylabel(r'length after d / $\tau$ of $f_{\rm upper}$')
    ax2 = ax.twinx()
    ax2.plot(d, _kilo(scan['tau']), 's--', color='0.5', ms=2.5, lw=0.8)
    ax2.set_ylabel(r'$\tau$ of $f_{\rm upper}$ after d (thousand steps, grey)', color='0.4')
    ax.set_title(r'(c) length used, in units of the $\tau$ of $f_{\rm upper}$ (dotted: 50 $\tau$)', fontsize=9,
                 loc='left')
    ax.set_xlabel('discard d (thousand steps per walker)')

    ax = axes[1, 1]
    x_edges = _kilo(red['bin_edges'])
    centers = 0.5 * (x_edges[1:] + x_edges[:-1])
    q = red['quantiles']['FIT_STATISTIC']
    for mode in ('all', 'lower', 'upper'):
        ax.plot(centers, q[mode][1], color=MODE_COLORS[mode], lw=0.9,
                label={'all': 'all samples', 'lower': 'lower mode', 'upper': 'upper mode'}[mode])
    ax.set_ylabel('median %s per bin' % stat_label)
    ax.set_xlabel('step per walker (thousands)')
    ax.legend(fontsize=8)
    ax.set_title('(d) median %s per %d-step bin' % (stat_label, red['bin_steps']), fontsize=9, loc='left')
    _mark(ax, red, discard)

    for ax in axes[:, 0].tolist() + [axes[0, 1]]:
        ax.axvline(_kilo(discard), color='k', ls='--', lw=1)
    fig.tight_layout()
    return fig


def plot_params(red, discard, params=None, labels=None, scale=None, n_cols=3):
    '''
    Figure <tag>_params (module docstring). params: parameter keys (str) in panel order (None = file order); the fit
    statistic is always last. labels, scale: {str(key): axis label}, {str(key): factor}, as
    contour_maker.maxij1543_labels_scales (z -> km/s, covering factor -> Omega).
    '''

    labels, scale = labels or {}, scale or {}
    keys = [str(elem) for elem in (params if params is not None else red['keys'])] + ['FIT_STATISTIC']
    x_edges = _kilo(red['bin_edges'])
    centers = 0.5 * (x_edges[1:] + x_edges[:-1])
    n_rows = int(np.ceil(len(keys) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 2.6 * n_rows), sharex=True, squeeze=False)

    for ax, key in zip(axes.ravel(), keys):
        name = key if key == 'FIT_STATISTIC' else red['columns'][red['keys'].index(key)]
        fac = scale.get(key, 1.)
        for mode in ('all', 'lower', 'upper'):
            lo, med, hi = red['quantiles'][name][mode] * fac
            ax.plot(centers, med, color=MODE_COLORS[mode], lw=0.9 if mode == 'all' else 0.7)
            ax.fill_between(centers, lo, hi, color=MODE_COLORS[mode], alpha=0.12 if mode == 'all' else 0.15, lw=0)
        if red['wide'][name] and fac > 0:
            ax.set_yscale('log')
        ax.set_ylabel(labels.get(key, 'fit statistic' if key == 'FIT_STATISTIC' else
                                 red['labels'][red['keys'].index(key)] + ' (%s)' % key), fontsize=9)
        _mark(ax, red, discard)
    for ax in axes.ravel()[len(keys):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel('step per walker (thousands)')
    for col, ax in enumerate(axes[-1]):
        if not ax.get_visible():
            axes[-2, col].xaxis.set_tick_params(labelbottom=True)
            axes[-2, col].set_xlabel('step per walker (thousands)')
    handles = [plt.Line2D([], [], color=MODE_COLORS[m], label=t) for m, t in
               (('all', 'all samples'), ('lower', 'lower mode'), ('upper', 'upper mode'))]
    fig.legend(handles=handles, loc='upper center', ncol=3, fontsize=9,
               title='median and 16-84%% range per %d-step bin; dashed: discard %d; grey ticks: continuations'
                     % (red['bin_steps'], discard), title_fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.6 / (2.6 * n_rows)))
    return fig


def chain_behavior_report(chain_file, key, threshold, discard, band=None, bin_steps=2000, block=50000,
                          discards=None, params=None, labels=None, scale=None, save_dir=None, tag=None,
                          formats=('png', 'pdf'), cache=True, show=False):
    '''
    Makes the figures of the module docstring and prints the discard scan.

    key, threshold, band: the mode parameter, boundary and switch band (as mode_weight_check). discard: the chosen
    discard (steps per walker). bin_steps: time bins of the binned quantities. block: blocks compared with the band
    of the stationary chain in <tag>_modes (c) and <tag>_fraction(_paper). discards: candidate discards of the scan
    (None = every 25000 steps up to half the chain). params, labels, scale: see plot_params (labels[key] also labels the mode parameter).
    save_dir: output directory (None = no files); tag: file name prefix (None = chain file name).
    cache: True = <save_dir>/<tag>_reduction.pkl, False = none, or a path.
    Returns (reduction, scan, {name: figure}).
    '''

    tag = tag or os.path.basename(chain_file).replace('.fits', '')
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
    if cache is True:
        cache = os.path.join(save_dir, tag + '_reduction.pkl') if save_dir is not None else None
    elif cache is False:
        cache = None

    red = reduce_chain(chain_file, key, threshold, band=band, bin_steps=bin_steps, cache=cache)
    if discards is None:
        discards = np.arange(0, red['n_steps'] // 2 + 1, 25000)
    scan = discard_scan(red['frac'], discards, discard, block=block)

    print('discard scan of f_upper, fraction in %s > %g (%d steps per walker):' % (key, threshold, red['n_steps']))
    print('%9s %8s %7s %8s %7s %9s' % ('discard', 'f_upper', 'MCSE', 'tau', 'n/tau', 'Geweke z'))
    for row in zip(*(scan[elem] for elem in ('discard', 'f_upper', 'mcse', 'tau', 'n_tau', 'geweke_z'))):
        print('%9d %8.3f %7.3f %8.0f %7.1f %9.2f' % row)
    ch = scan['chosen']
    out_blocks = [int(s) for s, z in zip(ch['block_starts'], ch['block_z']) if abs(z) > 2]
    print('chosen discard %d: f_upper_bar = %.3f +- %.3f, tau %.0f, %.1f tau; %d-step blocks with |z| > 2 start at %s'
          % (discard, ch['f_upper'], ch['mcse'], ch['tau'], ch['n_tau'], block, out_blocks))

    mode_label = (labels or {}).get(str(key))
    figs = {'modes': plot_modes(red, scan, discard, mode_label=mode_label),
            'fraction': plot_fraction(red, scan, discard),
            'fraction_paper': plot_fraction_paper(red, scan, discard),
            'discard': plot_discard(red, scan, discard),
            'params': plot_params(red, discard, params=params, labels=labels, scale=scale)}
    if save_dir is not None:
        for name, fig in figs.items():
            for fmt in formats:
                path = os.path.join(save_dir, '%s_%s.%s' % (tag, name, fmt))
                fig.savefig(path, dpi=150)
                print('saved %s' % path)
    if show:
        plt.show()
    return red, scan, figs
