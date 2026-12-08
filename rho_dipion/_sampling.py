"""Piecewise constant rejection envelope in y, M and u=-t.

Each box uses an analytic upper bound, so unweighting has no pilot-sample
maximum or interpolation bias. Boxes concentrate near threshold, the rho
peak, and forward t.
"""
import numpy as np
from numba import njit

import photoproductionmodel as pm
from .rate import mass_edges, photon_flux, transfer_limits


def _regge_bound(slow, shigh, ulo, uhi, intercept, slope):
    # log |R| = (intercept-1-slope*u)*log(s*slope) is bilinear.
    return np.exp(np.maximum.reduce(np.broadcast_arrays(*[
        (intercept-1-slope*u)*np.log(s*slope)
        for u in (ulo, uhi) for s in (slow, shigh)
    ])))


def _bound(ylo, yhi, mlo, mhi, ulo, uhi, span, cut, params, width):
    slow, shigh = pm.mp**2 + span*ylo, pm.mp**2 + span*yhi
    rp = _regge_bound(slow, shigh, ulo, uhi, params[12], pm.alpha_prime_P)
    rr = _regge_bound(slow, shigh, ulo, uhi, params[22], pm.alpha_prime_R_plus)
    rr *= pm.g_f2Rpp/(3*pm.M0*pm.beta_PNN)
    a = abs(params[18])*rp + abs(params[20])*rr
    b = abs(params[17])*rp + abs(params[21])*rr
    ff = np.exp(np.maximum(-params[19]*ulo, -params[19]*uhi))
    natural = (9*pm.units*pm.alpha_EM/8)*(pm.f_rho*pm.beta_PNN/pm.m_rho)**2
    natural *= ff*((mhi**2+uhi)*a+b)**2

    # Bound each pole and monopole at the smallest u in the box.
    amp = np.zeros_like(ulo)
    for meson, g, gn, ln, lv in [
        (pm.m_pi, pm.g_pi_gam_rho, params[0], params[2], params[15]),
        (pm.m_eta, pm.g_eta_gam_rho, params[1], params[3], params[16]),
    ]:
        numerator = abs(g*gn*(ln**2-meson**2)*(lv**2-meson**2))
        amp += numerator/((ulo+meson**2)*(ulo+ln**2)*(ulo+lv**2))
    unnatural = pm.units*pm.alpha_EM*uhi*((mhi**2+uhi)*amp)**2
    unnatural /= 16*pm.m_rho**2*(span*ylo)**2

    # Gamma(M) is monotone. Bound numerator and denominator separately.
    glo = pm._rho_running_width(mlo, width)
    ghi = pm._rho_running_width(mhi, width)
    distance = max(0., mlo**2-pm.m_rho**2, pm.m_rho**2-mhi**2)
    spectral = 2*mhi**2*ghi/(np.pi*(distance**2+(mlo*glo)**2))
    flux = pm.alpha_EM/(2*np.pi*ylo)*(1+(1-ylo)**2)*np.log(cut*(1-ylo)/(pm.me*ylo)**2)
    return (1+1e-10)*flux*spectral*(natural+unnatural)


def _boxes(span, y_max, max_mass, cut, params, width):
    threshold = 2*pm.m_pi_charged
    ymin = threshold*(2*pm.mp+threshold)/span
    yedges = np.geomspace(ymin, y_max, 17)
    medges = np.union1d(mass_edges(max_mass, width), np.linspace(threshold, max_mass, 25))
    records = []
    for ylo, yhi in zip(yedges[:-1], yedges[1:]):
        smax = pm.mp**2+span*yhi
        for mlo, mhi in zip(medges[:-1], medges[1:]):
            if smax <= (pm.mp+mlo)**2:
                break
            mhi = min(mhi, span*yhi/(np.sqrt(smax)+pm.mp))
            if mhi <= mlo:
                continue
            # Fixed-t mass endpoint grows with s: these limits enclose the box.
            umin, umax = transfer_limits(smax, mlo)
            if umax <= umin:
                continue
            shift = pm.m_pi**2
            uedges = np.geomspace(umin+shift, umax+shift, 25)-shift
            ulo, uhi = uedges[:-1], uedges[1:]
            bound = _bound(ylo, yhi, mlo, mhi, ulo, uhi, span, cut, params, width)
            records.append(np.column_stack(np.broadcast_arrays(ylo,yhi,mlo,mhi,ulo,uhi,bound)))
    if not records:
        raise ValueError("no accessible dipion phase space")
    boxes = np.concatenate(records)
    volume = np.prod(boxes[:,1:6:2] - boxes[:,0:6:2], axis=1)
    weights = boxes[:,-1]*volume
    if not np.all(np.isfinite(weights)):
        raise ValueError("nonfinite cross section bound for these parameters")
    if weights.sum() <= 0:
        raise ValueError("cannot sample a zero cross section")
    keep = weights > 0
    return boxes[keep], np.cumsum(weights[keep]/weights[keep].sum())


@njit
def _density(ys, masses, us, span, cut, params, width):
    result = np.empty(len(ys))
    for i in range(len(ys)):
        W = np.sqrt(pm.mp**2 + span*ys[i])
        result[i] = photon_flux(ys[i], cut)*pm.dsig_dM_dt_rho_pipi(
            W, -us[i], masses[i], params, width)
    return result


def production_sample(n, rng, span, y_max, max_mass, cut, params, width):
    boxes, cdf = _boxes(span, y_max, max_mass, cut, params, width)
    cdf[-1] = 1.0
    samples = []
    remaining = n
    while remaining:
        size = min(65536, max(256, 4*remaining))
        box = boxes[np.searchsorted(cdf, rng.random(size), side="right")]
        points = box[:,0:6:2] + rng.random((size,3))*(box[:,1:6:2]-box[:,0:6:2])
        density = _density(*points.T, span, cut, params, width)
        if not np.isfinite(density).all() or np.any(density > box[:,-1]):
            raise ArithmeticError("rejection bound failed for the supplied kinematics")
        accepted = points[rng.random(size)*box[:,-1] < density][:remaining]
        samples.append(accepted)
        remaining -= len(accepted)
    return np.concatenate(samples).T
