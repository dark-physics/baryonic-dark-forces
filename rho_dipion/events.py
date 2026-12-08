"""Polarized decays and lab-frame four-momenta for unweighted events."""
from dataclasses import dataclass
import operator

import numpy as np
from numba import njit

import photoproductionmodel as pm
from .rate import inputs, transfer_limits
from ._sampling import production_sample


@dataclass(frozen=True)
class Events:
    """Arrays for accepted events; four-vectors are (E,px,py,pz) in GeV.

    +z is the incident electron beam. mass, t and photon energy fraction y
    are also returned for reconstructing and checking the production event.
    """
    E_pipi: np.ndarray
    cos_theta: np.ndarray
    p_plus: np.ndarray
    p_minus: np.ndarray
    y: np.ndarray
    mass: np.ndarray
    t: np.ndarray


@njit
def spin_density(W, t, mass, params):
    """Unnormalized Hermitian rho spin matrix at a physical production point.

    Cartesian axes in the dipion rest frame: z along the incoming photon,
    x toward the incoming proton transverse to z, y = z cross x.
    Trace equals d sigma_prod/dt (microbarn/GeV²). The natural tensor
    retains the leading-s approximation of the fitted scalar kernel.
    """
    u = -t
    d = mass**2 + u
    a, b = pm._rho_natural_coefficients(W**2, t, params)
    # For x/y linear photon polarizations, the leading tensor current has
    # spatial components (jx,0,jz) and (0,jy,0) in the Gottfried-Jackson frame.
    jx = a*d + b*(mass**2-u)/d
    jy = a*d + b
    jz = b*2*mass*np.sqrt(u)/d
    unnatural = pm._rho_production_minus(W, t, mass, params)
    rho = np.zeros((3,3), dtype=np.complex128)
    rho[0,0] = (abs(jx)**2+unnatural)/2
    rho[1,1] = (abs(jy)**2+unnatural)/2
    rho[2,2] = abs(jz)**2/2
    rho[0,2] = jx*np.conj(jz)/2
    rho[2,0] = np.conj(rho[0,2])
    return rho


@njit
def _decay_matrices(W, t, mass, params):
    matrices = np.empty((len(W),3,3))
    for i in range(len(W)):
        rho = spin_density(W[i], t[i], mass[i], params).real
        matrices[i] = rho/np.trace(rho)
    return matrices


def _decay_directions(rng, matrices):
    # Each isotropic trial has acceptance n.rho.n for trace-one rho.
    directions = np.empty((len(matrices),3))
    pending = np.arange(len(matrices))
    while len(pending):
        trials = rng.normal(size=(len(pending),3))
        trials /= np.linalg.norm(trials,axis=1)[:,None]
        accept = rng.random(len(pending)) < np.einsum(
            "ni,nij,nj->n", trials, matrices[pending], trials)
        directions[pending[accept]] = trials[accept]
        pending = pending[~accept]
    return directions


def sample_events(s_cm, params, n_events, *, q2_max, seed=None, pole_width=pm.Gamma_rho):
    """Draw unweighted resonant EPA events, including the polarized P-wave decay.

    s_cm and q2_max are in GeV². Pass an integer seed or numpy Generator.
    A positive event count requires a nonzero accessible cross section.
    """
    params, span, y_max, max_mass = inputs(s_cm, params, q2_max, pole_width)
    n_events = operator.index(n_events)
    if n_events < 0:
        raise ValueError("n_events must be nonnegative")
    if n_events == 0:
        empty = np.empty(0)
        return Events(empty, empty, np.empty((0,4)), np.empty((0,4)), empty, empty, empty)
    if max_mass <= 2*pm.m_pi_charged:
        raise ValueError("no accessible dipion phase space")
    rng = np.random.default_rng(seed)
    y, mass, u = production_sample(n_events, rng, span, y_max, max_mass, q2_max,
                                    params, pole_width)
    omega = span*y/(2*pm.mp)
    W = np.sqrt(pm.mp**2+span*y)
    # Recoil fixes E. The photon invariant fixes Pz, and the product of
    # distances to the t endpoints gives PT² without subtracting E²-Pz².
    energy = omega-u/(2*pm.mp)
    pz = energy-(mass**2+u)/(2*omega)
    umin, umax = transfer_limits(W**2, mass)
    pt = W*np.sqrt(np.maximum(0., (u-umin)*(umax-u)))/(span*y)
    phi = rng.uniform(0, 2*np.pi, n_events)
    momentum = np.column_stack((pt*np.cos(phi), pt*np.sin(phi), pz))

    # Inverse rotation-free boost of a unit-energy photon to the dipion rest frame.
    velocity4 = momentum/mass[:,None]
    gamma = energy/mass
    photon_axis = velocity4*(velocity4[:,2]/(gamma+1)-1)[:,None]
    photon_axis[:,2] += 1
    photon_axis /= np.linalg.norm(photon_axis,axis=1)[:,None]
    normal = np.column_stack((np.sin(phi), -np.cos(phi), np.zeros_like(phi)))
    transverse = np.cross(normal, photon_axis)

    direction = _decay_directions(rng, _decay_matrices(W,-u,mass,params))
    rest_direction = (transverse*direction[:,0,None] + normal*direction[:,1,None]
                      + photon_axis*direction[:,2,None])
    rest_momentum = np.sqrt(mass**2/4-pm.m_pi_charged**2)[:,None]*rest_direction
    energy_shift = np.einsum("ij,ij->i", velocity4, rest_momentum)
    momentum_shift = rest_momentum + velocity4*(energy_shift/(gamma+1))[:,None]
    plus = np.column_stack((energy/2+energy_shift, momentum/2+momentum_shift))
    minus = np.column_stack((energy/2-energy_shift, momentum/2-momentum_shift))
    pair = plus+minus
    cosine = pair[:,3]/np.linalg.norm(pair[:,1:],axis=1)
    return Events(pair[:,0], cosine, plus, minus, y, mass, -u)
