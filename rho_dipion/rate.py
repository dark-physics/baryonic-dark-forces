"""Integrated transverse WW flux and deterministic phase-space quadrature."""
from dataclasses import dataclass

import numpy as np
from numba import njit
from numpy.polynomial.legendre import leggauss

import photoproductionmodel as pm


@dataclass(frozen=True)
class CrossSection:
    """Cross section and successive quadrature difference, both in microbarn."""
    sigma_ub: float
    error_ub: float


def inputs(s_cm, params, q2_max, pole_width):
    params = np.ascontiguousarray(params, dtype=float)
    if params.shape != (23,) or not np.isfinite(params).all():
        raise ValueError("params must contain the 23 finite fit parameters in module order")
    if not np.isfinite([s_cm, q2_max, pole_width]).all():
        raise ValueError("s_cm, q2_max and pole_width must be finite")
    if s_cm < pm.mp**2 or q2_max <= 0 or pole_width <= 0:
        raise ValueError("require s_cm >= mp**2, q2_max > 0 and pole_width > 0")
    # Positive solution of me**2 * y**2 = q2_max * (1-y).
    y_max = 2 / (1 + np.sqrt(1 + 4*pm.me**2/q2_max))
    span = s_cm - pm.mp**2
    # Rationalized Wmax-mp also handles zero incident energy.
    max_mass = span*y_max / (np.sqrt(pm.mp**2 + span*y_max) + pm.mp)
    return params, span, y_max, max_mass


@njit
def photon_flux(y, q2_max):
    """Transverse photons per dy, integrated over Q² in GeV²."""
    if not 0 < y < 1:
        return 0.0
    log_ratio = np.log(q2_max*(1-y)/(pm.me*y)**2)
    if log_ratio <= 0:
        return 0.0
    rem = log_ratio + np.expm1(-log_ratio)
    if log_ratio < 1e-4:
        rem = 0.5 * log_ratio**2 * (1 - log_ratio/3)
    return pm.alpha_EM/(2*np.pi*y) * (y*y*log_ratio + 2*(1-y)*rem)


@njit
def transfer_limits(s, mass):
    """Positive -t at forward and backward scattering."""
    W = np.sqrt(s)
    prod = (s - (pm.mp + mass)**2)*(s - (pm.mp - mass)**2)
    momentum = np.sqrt(np.maximum(prod, 0.0))/(2*W)
    photon = (s - pm.mp**2)/(2*W)
    energy = (s + mass**2 - pm.mp**2)/(2*W)
    backward = 2*photon*(energy + momentum) - mass**2
    forward = pm.mp**2 * mass**4 / (s * backward)
    return forward, backward


def mass_edges(max_mass, width):
    """Resolve the pole and the tails even in a narrow-width scan."""
    lo = 2*pm.m_pi_charged
    offset = width / 2
    edges = [lo, max_mass, pm.m_rho, (lo+pm.m_rho)/2]
    while offset < max(pm.m_rho - lo, abs(max_mass - pm.m_rho)):
        edges.extend((pm.m_rho - offset, pm.m_rho + offset))
        offset *= 3
    return np.unique(np.clip(edges, lo, max_mass))


@njit
def _quadrature(span, y_max, q2_max, params, width, edges, nodes, weights):
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        for i, xm in enumerate(nodes):
            mass = lo + (hi-lo)*xm
            y_min = mass*(2*pm.mp + mass)/span
            log_y = np.log(y_max/y_min)
            for j, z in enumerate(nodes):
                y = y_max*np.exp(-log_y*z*z)
                jac_y = 2*y*z*log_y
                s = pm.mp**2 + span*y
                umin, umax = transfer_limits(s, mass)
                # Logarithmic -t coordinates resolve forward pseudoscalar exchange.
                shift = pm.m_pi**2
                log_u = np.log((umax+shift)/(umin+shift))
                tint = 0.0
                for k, xt in enumerate(nodes):
                    shifted_u = (umin+shift)*np.exp(log_u*xt)
                    t = shift - shifted_u
                    density = pm.dsig_dM_dt_rho_pipi(np.sqrt(s), t, mass, params, width)
                    tint += weights[k]*shifted_u*log_u*density
                total += (hi-lo)*weights[i]*weights[j]*jac_y*photon_flux(y, q2_max)*tint
    return total


def total_cross_section(s_cm, params, *, q2_max, pole_width=pm.Gamma_rho, rtol=3e-4):
    """Return the resonant EPA rate and an estimated numerical error in microbarn.

    s_cm and the required upper photon virtuality q2_max are in GeV².
    The pointlike charged-pion channel saturates pole_width (GeV).
    The error estimates quadrature convergence, excluding model uncertainties.
    """
    params, span, y_max, max_mass = inputs(s_cm, params, q2_max, pole_width)
    if not np.isfinite(rtol) or not 0 < rtol < 1:
        raise ValueError("rtol must lie between 0 and 1")
    if max_mass <= 2*pm.m_pi_charged:
        return CrossSection(0.0, 0.0)
    edges = mass_edges(max_mass, pole_width)
    previous = None
    for order in (10, 20, 40, 80, 160):
        nodes, weights = leggauss(order)
        value = _quadrature(span, y_max, q2_max, params, pole_width, edges,
                            (1+nodes)/2, weights/2)
        if previous is not None:
            error = abs(value-previous)
            if error <= rtol*value:
                return CrossSection(value, error)
        previous = value
    raise ArithmeticError("quadrature did not reach rtol; last estimate and change "
                          f"were {value:g} and {error:g} microbarn")
