"""
Visualisation tools for the thermal wind/disk velocity analysis of MAXI J1543-564.

Created by Claude Code, model Opus 5.5
"""

import numpy as np
import matplotlib.pyplot as plt
from astropy.constants import c


def plot_vkep_proj(r_min=1e2, r_max=1e6, incl_range=(55, 80),
                   n_pts=500, ax=None):
    """
    Shades the projected keplerian velocity v_kep*sin(i) as a function of radius,
    between the two inclinations in incl_range.

    r_min, r_max: radius range in R_g (v_kep = c/sqrt(R/R_g), so independent of the BH mass)
    incl_range: (lower, upper) inclinations in degrees

    The top axis gives the redshift velocity c*z of a keplerian absorber at R, with z the sum of the
    gravitational (GM/c²R) and transverse Doppler (GM/2c²R) redshifts, i.e. z = 3GM/2c²R
    (first order in R_g/R, see Matsunaga et al. 2026, ApJL 1006 L61, Sect. 4).
    """

    c_kms = c.to('km/s').value

    r = np.logspace(np.log10(r_min), np.log10(r_max), n_pts)
    v_kep = c_kms / np.sqrt(r)

    v_low, v_high = [v_kep * np.sin(np.deg2rad(i)) for i in incl_range]

    if ax is None:
        fig, ax = plt.subplots()

    ax.fill_between(r, v_low, v_high, alpha=0.4,
                    label=rf'$v_{{\rm K}}\,\sin\,i$, $i\in[{incl_range[0]},{incl_range[1]}]^\circ$')
    ax.set_xscale('log')
    ax.set_xlabel(r'R ($R_g$)')
    ax.set_ylabel(r'$v_{\rm K}\,\sin\,i$ (km/s)')
    ax.set_xlim(r_min, r_max)
    ax.set_ylim(0, None)
    ax.legend()

    # v_z = 1.5c/R and R = 1.5c/v_z are the same function, so it is its own inverse
    def r_to_vz(x):
        # matplotlib also evaluates the function at 0 internally
        with np.errstate(divide='ignore'):
            return 1.5 * c_kms / np.asarray(x, dtype=float)

    secax = ax.secondary_xaxis('top', functions=(r_to_vz, r_to_vz))
    secax.set_xlabel(r'$z_{\rm grav+TD}$ (km/s)')

    return ax


#posterior tools (contour_maker) and the empirical-model chain of posterior/posterior_empi_MAXIJ1543.py
POSTERIOR_DIR = '/home/parrazyte/Documents/Work/Scripts/Python/winds/observations/spectral_analysis/posterior'
EMPI_CHAIN = '/run/media/parrazyte/crucial_SSD/Observ/BHLMXB/XRISM/MAXIJ1543-564/902003010_repro/analysis_tr/sp/' \
             'posterior/MAXIJ1543_empi_all_free.fits'


def chain_velocity_width(chain_file=EMPI_CHAIN, v_key=61, sigma_key=63, e_ref_kev=6.9732, discard=5000,
                         max_samples=1000000):
    """
    Posterior samples of a line velocity shift and width from a chain_runner chain (contour_maker.load_chain).

    v_key:      key of the vashift velocity (km/s, XSPEC sign: positive = redshift)
    sigma_key:  key of the gaussian Sigma (keV), converted to km/s as c sigma / e_ref_kev
    Defaults: the broad, redshifted Fe XXVI Ly-alpha component of the empirical chain (v 61, sigma 63, at the
    Ly-alpha 3/2 energy as in the corner plots), first 5000 steps per walker discarded (converged chain, OK verdict)

    Returns (v, sigma) in km/s
    """

    import sys
    if POSTERIOR_DIR not in sys.path:
        sys.path.insert(0, POSTERIOR_DIR)
    from contour_maker import load_chain

    chain = load_chain(chain_file, discard=discard, max_samples=max_samples)
    samples, keys = chain['samples'], chain['keys']
    c_kms = c.to('km/s').value
    return samples[:, keys.index(v_key)], c_kms * samples[:, keys.index(sigma_key)] / e_ref_kev


def plot_velocity_width_contours(v, sigma, ax, levels=None, bins=60, smooth=1., color='C3', label=None,
                                 fill=True, v_offset=0., width_factor=1.):
    """
    Draws the 2D credible contours of (velocity shift, width) samples on a plot_vkep_proj axis: each velocity
    shift v is placed at the radius where it equals the redshift of a keplerian absorber, R = 1.5 c / v (the
    top axis of plot_vkep_proj), and the width on the y axis.

    The contours are computed in the (v, width) plane, as in the corner plots (2D histogram, gaussian
    smoothing of smooth bins, highest-density regions, contour_maker._contour_thresholds), then mapped to R:
    they are the same credible regions as in the corner plots, not recomputed in R.

    v, sigma:     samples in km/s (chain_velocity_width)
    levels:       2D masses; None = contour_maker.SIGMA_LEVELS_2D[:2], the 2D-Gaussian 1 and 2 sigma (39.3, 86.5%),
                  as in the corner plots. (0.68, 0.95) for 68/95% regions
    v_offset:     km/s added to v before the mapping (e.g. the Earth-motion correction, not applied by default)
    width_factor: y = width_factor x sigma (1: the gaussian sigma; the conversion of a width into v_K sin i
                  depends on the line-profile model, so it is left to the caller)
    fill:         fill the innermost region (alpha 0.3)
    Samples with v + v_offset <= 0 have no keplerian radius: they count in the masses but are outside the
    drawn grid (the fraction is printed; a contour reaching v = 0 is then cut).

    Returns the matplotlib contour set
    """

    import sys
    if POSTERIOR_DIR not in sys.path:
        sys.path.insert(0, POSTERIOR_DIR)
    from scipy.ndimage import gaussian_filter
    from contour_maker import SIGMA_LEVELS_2D, _contour_thresholds

    c_kms = c.to('km/s').value
    levels = SIGMA_LEVELS_2D[:2] if levels is None else levels
    v = np.asarray(v) + v_offset
    y = width_factor * np.asarray(sigma)

    hist, v_edges, y_edges = np.histogram2d(v, y, bins=bins)
    if smooth:
        hist = gaussian_filter(hist, smooth)
    thr = _contour_thresholds(hist, sorted(levels, reverse=True))
    v_mid, y_mid = 0.5 * (v_edges[1:] + v_edges[:-1]), 0.5 * (y_edges[1:] + y_edges[:-1])

    positive = v_mid > 0
    n_neg = np.mean(v <= 0)
    if n_neg:
        print('plot_velocity_width_contours: %.2g of the samples have v <= 0 (no keplerian radius)' % n_neg)
    r_mid = 1.5 * c_kms / v_mid[positive]
    r_grid, y_grid = np.meshgrid(r_mid, y_mid, indexing='ij')
    hist = hist[positive]

    if fill:
        ax.contourf(r_grid, y_grid, hist, levels=[thr[-1], hist.max() * (1 + 1e-6)], colors=[color], alpha=0.3)
    cs = ax.contour(r_grid, y_grid, hist, levels=thr, colors=[color], linewidths=1.2)
    if label is not None:
        ax.plot([], [], color=color, label=label)
        ax.legend()
    return cs


def plot_vkep_empi_MAXIJ1543(ax=None, levels=None, color='C3', **kwargs):
    """
    plot_vkep_proj with the 2D posterior contours (default: 2D-Gaussian 1 and 2 sigma) of the broad, redshifted
    Fe XXVI Ly-alpha component of the empirical XRISM/Resolve chain: velocity shift (p61, placed at R = 1.5 c / v)
    against its gaussian width (p63, km/s at 6.9732 keV). Placeholder for the zone 2 pion fit, to be added once
    its chain has converged.

    kwargs: passed to plot_vkep_proj (r_min, r_max, incl_range, n_pts)
    Returns ax
    """

    ax = plot_vkep_proj(ax=ax, **kwargs)
    v, sigma = chain_velocity_width()
    plot_velocity_width_contours(v, sigma, ax, levels=levels, color=color,
                                 label=r'broad Fe XXVI Ly$\alpha$ (empirical): $\sigma$ vs $R(v)$')
    return ax
