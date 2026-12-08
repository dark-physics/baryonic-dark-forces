import numpy as np
from scipy.integrate import quad, solve_ivp
from numba import njit
import pandas as pd

# Function used for integration

# def integrate(func,a,b):
#     f = lambda t,y: func(t)
#     sol = solve_ivp(f,[a,b],[0],atol=1e-12,rtol=1e-12)
#     output = sol.y[0,-1]
#     return output

# def integrate(func,a,b):
#     f = lambda t: func(t)
#     sol = quad(f, a, b)
#     output = sol[0]
#     return output

def integrate(func,a,b):

    # Integrand
    f = lambda t: func(t)

    # Iterative approach
    # Compute int_c^b dt f(t) where c -> a iteratively until convergence is reached
    
    # Initial guess
    c = -10
    
    # If a > c, just do the integral
    if a > c:
        output = quad(f, a, b)[0]
        return output

    # Else do an iterative approach
    converged = False
    output = quad(f, c, b)[0]

    max_steps = 100
    for i in range(max_steps):

        # New contribution
        new_output = output + quad(f, c - 10, c)[0]
        # print(i, c - 10, c, output, new_output)
        
        # Convergence test
        # Relative tolerance
        rtol = 1e-6
        if np.abs(new_output/output - 1) < rtol:

            return new_output

        else:

            output = new_output
            c = c - 10

    else:
        raise Exception(f'integrate failed to converge after {max_steps} steps')


# File used for converting reading csv into dictionary of np.arrays
def read_csv(file):

    # Load csv file as pandas.DataFrame
    df = pd.read_csv(file)

    # Convert to dict
    output = {}
    for key in df.columns:
        output[key] = np.array(df[key])

    try:
        output['t'] = - np.abs(output['t'])
    except:
        pass

    return output
    
# Fixed numerical inputs

g_pi_gam_omega = 1.83 # Updated
g_eta_gam_omega = 0.35

g_pi_gam_rho = 0.57
g_eta_gam_rho = 1.22

g_pi_gam_phi = 0.138 
g_eta_gam_phi = 0.704

f_omega = 0.201 # GeV
f_phi = 0.228 # GeV
f_rho = 0.220 # GeV

# Pomeron fixed parameters
beta_PNN = 1.87 # 1/GeV
alpha_prime_P = 0.25 # 1/GeV^2

# f2 Reggeon fixed parameters (Ewerz et al 2013)
g_f2Rpp = 11.04
M0 = 1 # GeV
alpha_prime_R_plus = 0.9 # 1/GeV^-2

alpha_EM = 1/137.035999139

mp = 0.9382720813 # GeV
me = 0.511e-3 # GeV
m_omega = 0.78266 # GeV Updated
m_rho = 0.77526  # GeV
m_phi = 1.019461 # GeV
m_pi = 0.1349770 # GeV
m_pi_charged = 0.13957039 # GeV
m_eta = 0.547862 # GeV

Gamma_omega = 8.68e-3 # GeV Updated
Gamma_phi = 4.249e-3 # GeV
Gamma_rho = 0.1474 # GeV

units = 389.3793656 # Conversion from 1/GeV^2 to mu_barn

# Mandatory phenomenological model parameters:
#  params[0] = g_pi_NN
#  params[1] = g_eta_NN
#  params[2] = Lambda_pi_NN
#  params[3] = Lambda_eta_NN
#  params[4] = Lambda_pi_gam_omega
#  params[5] = Lambda_eta_gam_omega
#  params[6] = Lambda_pi_gam_phi
#  params[7] = Lambda_eta_gam_phi
#  params[8] = b_Pom_omega_omega
#  params[9] = b_Pom_phi_phi
#  params[10] = B_omega (form factor slope)
#  params[11] = B_phi (form factor slope)
#  params[12] = alpha_Pom (Pomeron trajectory intercept)
#  params[13] = a_Pom_omega_omega
#  params[14] = a_Pom_phi_phi 
#  params[15] = Lambda_pi_gam_rho
#  params[16] = Lambda_eta_gam_rho
#  params[17] = b_Pom_rho_rho
#  params[18] = a_Pom_rho_rho
#  params[19] = B_rho (form factor slope)

# Optional parameters for f2
#  params[20] = a_f2_rho_rho
#  params[21] = b_f2_rho_rho
#  params[22] = alpha_R_plus (Reggeon trajectory intercept)

@njit
def f2_corr(params, s, t):

    # Optional inclusion of f2 parameters
    if len(params) > 20:
        
        a_f2_rho_rho = params[20]
        b_f2_rho_rho = params[21]
        alpha_R_plus_0 = params[22]
    
        # f2 Reggeon terms
        alpha_R_plus = alpha_R_plus_0 + t * alpha_prime_R_plus

        # Pomeron terms
        a_P_rho_rho = params[18] 
        b_P_rho_rho = params[17]
        alpha_P_0 = params[12]
        alpha_P = alpha_P_0 + alpha_prime_P * t
    
        # Corrections due to f2 terms
        trajectory_ratio = (-1j * s * alpha_prime_R_plus)**(alpha_R_plus - 1) / (-1j * s * alpha_prime_P)**(alpha_P - 1)
        a_f2_corr = g_f2Rpp * a_f2_rho_rho / (3 * M0 * beta_PNN * a_P_rho_rho) * trajectory_ratio
        b_f2_corr = g_f2Rpp * b_f2_rho_rho / (3 * M0 * beta_PNN * b_P_rho_rho) * trajectory_ratio

    # No f2 parameters
    else:
        a_f2_corr = 0.0 + 0.0j
        b_f2_corr = 0.0 + 0.0j

    return a_f2_corr, b_f2_corr

# Differential cross sections
# Note: plus = pomeron exchange
#       minus = pseudoscalar exchange
# rho cross sections are incomplete and do not describe data at low s 
# (need sigma-meson exchange or other terms)

# Photoproduction

@njit
def dsig_dt_omega_plus(W,t,params):

    if W < m_omega + mp:
        return 0.0
    
    s = W**2
    
    a_P_omega_omega = params[13]
    b_P_omega_omega = params[8]
    B_omega = params[10]
    
    prefactor = alpha_EM * f_omega**2 / m_omega**2 / 8
    form_factor = np.exp(0.5*B_omega*t)
    
    alpha_P_0 = params[12]
    s0 = 1/alpha_prime_P
    alpha_P = alpha_P_0 + t/s0
    exponent = 2*alpha_P - 2 
    
    term1 = b_P_omega_omega**2 + 2 * a_P_omega_omega * b_P_omega_omega * m_omega**2
    term2 = (m_omega**2 - t)**2 * a_P_omega_omega**2
    factor_PVV = term1 + term2  
    
    dsig_dt = prefactor * beta_PNN**2 * factor_PVV * form_factor**2 * (s/s0)**exponent
    
    return dsig_dt * units

@njit
def dsig_dt_rho_plus(W,t,params):
    
    if W < m_rho + mp:
        return 0.0

    return _rho_production_plus(W, t, m_rho, params)

@njit
def _rho_natural_coefficients(s, t, params):
    """Complex a,b coefficients including the common cross-section normalization."""
    pomeron = (-1j * s * alpha_prime_P)**(params[12] + alpha_prime_P*t - 1)
    a = params[18] * pomeron
    b = params[17] * pomeron
    if len(params) > 20:
        reggeon = (-1j * s * alpha_prime_R_plus)**(params[22] + alpha_prime_R_plus*t - 1)
        reggeon *= g_f2Rpp / (3 * M0 * beta_PNN)
        a += params[20] * reggeon
        b += params[21] * reggeon
    scale = 3 * np.sqrt(units*alpha_EM/8) * f_rho * beta_PNN / m_rho
    scale *= np.exp(params[19]*t/2)
    return scale*a, scale*b

@njit
def _rho_production_plus(W, t, mass, params):
    a, b = _rho_natural_coefficients(W**2, t, params)
    return (abs(b + mass**2*a)**2
            + (-t)*(2*mass**2 - t)*abs(a)**2)

@njit
def dsig_dt_phi_plus(W,t,params):

    if W < m_phi + mp:
        return 0.0

    s = W**2
    
    a_P_phi_phi = params[14]
    b_P_phi_phi = params[9]
    B_phi = params[11]
    
    prefactor = alpha_EM * f_phi**2 / m_phi**2 / 4
    form_factor = np.exp(0.5*B_phi*t)
    
    alpha_P_0 = params[12]
    s0 = 1/alpha_prime_P
    alpha_P = alpha_P_0 + t/s0
    exponent = 2*alpha_P - 2 
    
    term1 = b_P_phi_phi**2 + 2 * a_P_phi_phi * b_P_phi_phi * m_phi**2
    term2 = (m_phi**2 - t)**2 * a_P_phi_phi**2 
    factor_PVV = term1 + term2 
    
    dsig_dt = prefactor * beta_PNN**2 * factor_PVV * form_factor**2 * (s/s0)**exponent
    
    return dsig_dt * units

@njit
def dsig_dt_omega_minus(W,t,params):

    if W < m_omega + mp:
        return 0.0

    s = W**2
    
    g_pi_NN = params[0]
    g_eta_NN = params[1]
    L_pi_NN = params[2]
    L_eta_NN = params[3]
    L_pi_gam_omega = params[4]
    L_eta_gam_omega = params[5]
    
    def F(Lambda,m): 
        return (Lambda**2 - m**2) / (Lambda**2 - t)
    
    A_omega_pi = g_pi_NN * g_pi_gam_omega * F(L_pi_NN,m_pi) * F(L_pi_gam_omega,m_pi) / (t - m_pi**2)
    A_omega_eta = g_eta_NN * g_eta_gam_omega * F(L_eta_NN,m_eta) * F(L_eta_gam_omega,m_eta) / (t - m_eta**2)
    A_tot = A_omega_pi + A_omega_eta
    
    prefactor = - alpha_EM * t * (t - m_omega**2)**2 / (16 * m_omega**2 * (s - mp**2)**2 )
    
    dsig_dt = prefactor * np.abs(A_tot)**2
    
    return dsig_dt * units

@njit
def dsig_dt_phi_minus(W,t,params):

    if W < m_phi + mp:
        return 0.0

    s = W**2
    
    g_pi_NN = params[0]
    g_eta_NN = params[1]
    L_pi_NN = params[2]
    L_eta_NN = params[3]
    L_pi_gam_phi = params[6]
    L_eta_gam_phi = params[7]
    
    def F(Lambda,m): 
        return (Lambda**2 - m**2) / (Lambda**2 - t)
    
    A_phi_pi = g_pi_NN * g_pi_gam_phi * F(L_pi_NN,m_pi) * F(L_pi_gam_phi,m_pi) / (t - m_pi**2)
    A_phi_eta = g_eta_NN * g_eta_gam_phi * F(L_eta_NN,m_eta) * F(L_eta_gam_phi,m_eta) / (t - m_eta**2)
    A_tot = A_phi_pi + A_phi_eta
    
    prefactor = - alpha_EM * t * (t - m_phi**2)**2 / (16 * m_phi**2 * (s - mp**2)**2 )
    
    dsig_dt = prefactor * np.abs(A_tot)**2
    
    return dsig_dt * units

@njit
def dsig_dt_rho_minus(W,t,params):

    if W < m_rho + mp:
        return 0.0

    return _rho_production_minus(W, t, m_rho, params)

@njit
def _rho_production_minus(W, t, mass, params):

    s = W**2
    
    g_pi_NN = params[0]
    g_eta_NN = params[1]
    L_pi_NN = params[2]
    L_eta_NN = params[3]

    # Changed to include rho
    L_pi_gam_rho = params[15]
    L_eta_gam_rho = params[16]
    
    def F(Lambda,m): 
        return (Lambda**2 - m**2) / (Lambda**2 - t)
    
    A_rho_pi = g_pi_NN * g_pi_gam_rho * F(L_pi_NN,m_pi) * F(L_pi_gam_rho,m_pi) / (t - m_pi**2)
    A_rho_eta = g_eta_NN * g_eta_gam_rho * F(L_eta_NN,m_eta) * F(L_eta_gam_rho,m_eta) / (t - m_eta**2)
    A_tot = A_rho_pi + A_rho_eta
    
    prefactor = - alpha_EM * t * (t - mass**2)**2 / (16 * m_rho**2 * (s - mp**2)**2 )
    
    dsig_dt = prefactor * np.abs(A_tot)**2
    
    return dsig_dt * units

@np.vectorize(excluded=[2])
def dsig_dt_rho(W,t,params):
    return dsig_dt_rho_plus(W,t,params) + dsig_dt_rho_minus(W,t,params)

@njit
def _rho_running_width(M, pole_width):
    ratio_sq = (M**2 - 4*m_pi_charged**2) / (m_rho**2 - 4*m_pi_charged**2)
    return pole_width * max(0.0, ratio_sq)**1.5 * (m_rho/M)**2

@njit
def dsig_dM_dt_rho_pipi(W, t, M, params, pole_width=Gamma_rho):
    """Resonant real-photon d^2 sigma/(dM dt) in microbarn/GeV^3.

    Scalar kinematics in GeV and GeV^2. The charged-pion channel saturates
    the running width. Vary pole_width at fixed unit branching fraction
    for the narrow-width check.
    """
    if pole_width <= 0:
        raise ValueError("pole_width must be positive")
    if M <= 2*m_pi_charged or W <= mp + M or t >= 0:
        return 0.0

    # At fixed recoil energy the largest M occurs for forward proton recoil.
    photon_energy = (W**2 - mp**2) / (2*mp)
    recoil_kinetic = -t / (2*mp)
    recoil_momentum = np.sqrt(recoil_kinetic**2 - t)
    mass_squared_max = t + 2*photon_energy*(-t)/(recoil_momentum + recoil_kinetic)
    if M**2 > mass_squared_max:
        return 0.0

    width = _rho_running_width(M, pole_width)
    denominator = (M**2 - m_rho**2)**2 + (M * width)**2
    mass_density = 2 * M**2 * width / (np.pi * denominator)
    production = _rho_production_plus(W, t, M, params) + _rho_production_minus(W, t, M, params)
    return mass_density * production

@np.vectorize(excluded=[2])
def dsig_dt_omega(W,t,params):
    return dsig_dt_omega_plus(W,t,params) + dsig_dt_omega_minus(W,t,params)

@np.vectorize(excluded=[2])
def dsig_dt_phi(W,t,params):
    return dsig_dt_phi_plus(W,t,params) + dsig_dt_phi_minus(W,t,params)

# General function for computing dsig/dcosth
def dsig_dcosth(W,costh,params,mV,dsig_dt_func):
    
    s = W**2
    
    # Initial photon kinematics
    Eq1 = 0.5*(s - mp**2)/W
    q1 = Eq1
    
    # Final vector kinematics
    Eq2 = 0.5*(s - mp**2 + mV**2)/W
    q2 = np.sqrt(Eq2**2 - mV**2)
    
    # Compute t
    t = mV**2 - 2*Eq1*Eq2 + 2*q1*q2*costh
    
    # Jacobian
    J = 2*q1*q2
    
    # Diff cross sec
    try:
        dsig_dt = dsig_dt_func(W,t,params)
    except:
        dsig_dt = dsig_dt_func(W,t,params,mV)
        
    return dsig_dt * J
    
def dsig_dcosth_omega(W,costh,params):
    return dsig_dcosth(W,costh,params,m_omega,dsig_dt_omega)

def dsig_dcosth_rho(W,costh,params):
    return dsig_dcosth(W,costh,params,m_rho,dsig_dt_rho)

def dsig_dcosth_phi(W,costh,params):
    return dsig_dcosth(W,costh,params,m_phi,dsig_dt_phi)

def dsig_dcosth_omega_plus(W,costh,params):
    return dsig_dcosth(W,costh,params,m_omega,dsig_dt_omega_plus)

def dsig_dcosth_rho_plus(W,costh,params):
    return dsig_dcosth(W,costh,params,m_rho,dsig_dt_rho_plus)

def dsig_dcosth_phi_plus(W,costh,params):
    return dsig_dcosth(W,costh,params,m_phi,dsig_dt_phi_plus)

def dsig_dcosth_omega_minus(W,costh,params):
    return dsig_dcosth(W,costh,params,m_omega,dsig_dt_omega_minus)

def dsig_dcosth_rho_minus(W,costh,params):
    return dsig_dcosth(W,costh,params,m_rho,dsig_dt_rho_minus)

def dsig_dcosth_phi_minus(W,costh,params):
    return dsig_dcosth(W,costh,params,m_phi,dsig_dt_phi_minus)


# General quantile function
def quantile(func,chain,q,*args):
    
    # Only one quantile
    if np.ndim(q) == 0:
        
        # Check dim of func for single parameter point
        try:
            size = len(func(*args,chain[0]))
        
            # Initialize array
            arr = np.zeros((len(chain),size))
            for i,p in enumerate(chain):
                arr[i] = func(*args,chain[i])
                
        except:
            arr = np.zeros(len(chain))
            for i,p in enumerate(chain):
                arr[i] = func(*args,chain[i])
        
        return np.quantile(arr,q,axis=0)
    
    # More than one quantile
    else:
        return [quantile(func,chain,qi,*args) for qi in q]
    
def dsig_dt_omega_quantile(W,t,chain,q):
    return quantile(dsig_dt_omega,chain,q,W,t)

def dsig_dt_phi_quantile(W,t,chain,q):
    return quantile(dsig_dt_phi,chain,q,W,t)

def dsig_dcosth_omega_quantile(W,costh,chain,q):
    return quantile(dsig_dcosth_omega,chain,q,W,costh)

def dsig_dcosth_phi_quantile(W,costh,chain,q):
    return quantile(dsig_dcosth_phi,chain,q,W,costh)
              
def sig(func,W,params,mV):
    
    s = W**2
    
    # Initial photon kinematics
    Eq1 = 0.5*(s - mp**2)/W
    q1 = Eq1
    
    # Final vector kinematics
    Eq2 = 0.5*(s - mp**2 + mV**2)/W
    q2 = np.sqrt(Eq2**2 - mV**2)
    
    # Compute t
    tmin = mV**2 - 2*Eq1*Eq2 - 2*q1*q2
    tmax = mV**2 - 2*Eq1*Eq2 + 2*q1*q2
    
    if np.ndim(W) == 0:
        try:
            f = lambda x: func(W,x,params)
            # return quad(f,tmin,tmax,epsrel=1e-14,epsabs=1e-14)[0]
            return integrate(f,tmin,tmax)
        except:
            f = lambda x: func(W,x,params,mV)
            # return quad(f,tmin,tmax,epsrel=1e-14,epsabs=1e-14)[0]
            return integrate(f,tmin,tmax)
    else:
        return np.array([sig(func,Wi,params,mV) for Wi in W])
    
def sig_omega(W,params):
    return sig(dsig_dt_omega,W,params,m_omega)

def sig_omega_plus(W,params):
    return sig(dsig_dt_omega_plus,W,params,m_omega)

def sig_omega_minus(W,params):
    return sig(dsig_dt_omega_minus,W,params,m_omega)

def sig_rho(W,params):
    return sig(dsig_dt_rho,W,params,m_rho)

def sig_phi(W,params):
    return sig(dsig_dt_phi,W,params,m_phi)

def sig_phi_plus(W,params):
    return sig(dsig_dt_phi_plus,W,params,m_phi)

def sig_phi_minus(W,params):
    return sig(dsig_dt_phi_minus,W,params,m_phi)

def sig_omega_quantile(W,chain,q):
    return quantile(sig_omega,chain,q,W)

def sig_phi_quantile(W,chain,q):
    return quantile(sig_phi,chain,q,W)

def sig_rho_quantile(W,chain,q):
    return quantile(sig_rho,chain,q,W)

def dsig_dt_B_plus(W,t,params,mB):

    if W < mB + mp:
        return 0.0

    s = W**2
    
    alpha_P_0 = params[12]
    s0 = 1/alpha_prime_P
    alpha_P = alpha_P_0 + t/s0
    exponent = 2*alpha_P - 2 
    
    a_P_omega_omega = params[13]
    b_P_omega_omega = params[8]
    b_omega = params[10]
    
    a_P_phi_phi = params[14]
    b_P_phi_phi = params[9]
    b_phi = params[11]
    
    F_omega = 1/(1 - mB**2/m_omega**2 - 1j*Gamma_omega/m_omega)
    F_phi = 1/(1 - mB**2/m_phi**2 - 1j*Gamma_phi/m_phi)
    
    F_p_omega = np.exp(0.5*b_omega*t)
    F_p_phi = np.exp(0.5*b_phi*t)
    
    c_omega = f_omega**2 * F_omega * F_p_omega / m_omega**2
    c_phi = f_phi**2 * F_phi * F_p_phi / m_phi**2
    
    a_P_gamma_B = c_omega * a_P_omega_omega - c_phi * a_P_phi_phi
    b_P_gamma_B = c_omega * b_P_omega_omega - c_phi * b_P_phi_phi
    
    prefactor = np.pi * alpha_EM/9 * beta_PNN**2 * (s/s0)**exponent
    
    terms = np.abs(a_P_gamma_B)**2 * (mB**2 - t)**2 + np.abs(b_P_gamma_B)**2 
    terms += 2 * np.real(a_P_gamma_B*np.conjugate(b_P_gamma_B)) * mB**2
    
    return prefactor * terms * units
    
def dsig_dt_B_minus(W,t,params,mB):
    
    if W < mB + mp:
        return 0.0

    s = W**2
    
    g_pi_NN = params[0]
    g_eta_NN = params[1]
    L_pi_NN = params[2]
    L_eta_NN = params[3]
    L_pi_gam_omega = params[4]
    L_eta_gam_omega = params[5]
    L_pi_gam_phi = params[6]
    L_eta_gam_phi = params[7]
    
    def F(Lambda,m): 
        return (Lambda**2 - m**2) / (Lambda**2 - t)
    
    F_omega = 1/(1 - mB**2/m_omega**2 - 1j*Gamma_omega/m_omega)
    F_phi = 1/(1 - mB**2/m_phi**2 - 1j*Gamma_phi/m_phi)
    
    A_omega_pi = g_pi_NN * g_pi_gam_omega * F(L_pi_NN,m_pi) * F(L_pi_gam_omega,m_pi) / (t - m_pi**2) 
    A_omega_eta = g_eta_NN * g_eta_gam_omega * F(L_eta_NN,m_eta) * F(L_eta_gam_omega,m_eta) / (t - m_eta**2)
    A_omega_tot = np.sqrt(2) * (A_omega_pi + A_omega_eta) * f_omega * F_omega / m_omega**2
    
    A_phi_pi = g_pi_NN * g_pi_gam_phi * F(L_pi_NN,m_pi) * F(L_pi_gam_phi,m_pi) / (t - m_pi**2)
    A_phi_eta = g_eta_NN * g_eta_gam_phi * F(L_eta_NN,m_eta) * F(L_eta_gam_phi,m_eta) / (t - m_eta**2)
    A_phi_tot = (A_phi_pi + A_phi_eta) * f_phi * F_phi / m_phi**2
    
    prefactor = np.pi * alpha_EM * np.abs(t) * (t - mB**2)**2 / (36 * s**2)
    
    dsig_dt = prefactor * np.abs(A_phi_tot + A_omega_tot)**2
    
    return dsig_dt * units

def dsig_dt_B(W,t,params,mB):
    
    return dsig_dt_B_plus(W,t,params,mB) + dsig_dt_B_minus(W,t,params,mB)

def sig_B(W,mB,params):
    return sig(dsig_dt_B,W,params,mB)

def sig_B_plus(W,mB,params):
    return sig(dsig_dt_B_plus,W,params,mB)

def sig_B_minus(W,mB,params):
    return sig(dsig_dt_B_minus,W,params,mB)

def sig_B_quantile(W,mB,chain,q):
    return quantile(sig_B,chain,q,W,mB)

def dsig_dcosth_B(W,costh,params,mB):
    return dsig_dcosth(W,costh,params,mB,dsig_dt_B)

def dsig_dcosth_B_plus(W,costh,params,mB):
    return dsig_dcosth(W,costh,params,mB,dsig_dt_B_plus)

def dsig_dcosth_B_minus(W,costh,params,mB):
    return dsig_dcosth(W,costh,params,mB,dsig_dt_B_minus)

# Electroproduction

@njit
def dsigT_dt_omega_plus(W,t,Q2,params):
    
    if W < m_omega + mp:
        return 0.0

    s = W**2
    
    alpha_P_0 = params[12]
    s0 = 1/alpha_prime_P
    alpha_P = alpha_P_0 + t/s0
    exponent = 2*alpha_P - 2 
    
    a_P_omega_omega = params[13]
    b_P_omega_omega = params[8]
    B_omega = params[10]
    
    F_p_omega = np.exp(0.5*B_omega*t)
    
    prefactor = alpha_EM * f_omega**2 / 8 / m_omega**2 * beta_PNN**2 * (s/s0)**exponent * (1 + 0.5 * Q2/s)**2 * F_p_omega**2
    
    terms = np.abs(a_P_omega_omega)**2 * ((m_omega**2 - t)**2 - 2 * Q2 * m_omega**2 + Q2**2)
    terms += np.abs(b_P_omega_omega)**2 
    terms += 2 * (m_omega**2 - Q2) * np.real(a_P_omega_omega*np.conjugate(b_P_omega_omega))
    
    return prefactor * terms * units

@njit
def dsigT_dt_rho_plus(W,t,Q2,params):
    
    if W < m_rho + mp:
        return 0.0

    s = W**2
    
    alpha_P_0 = params[12]
    s0 = 1/alpha_prime_P
    alpha_P = alpha_P_0 + t/s0
    exponent = 2*alpha_P - 2 
    
    a_P_rho_rho = params[18] 
    b_P_rho_rho = params[17]
    B_rho = params[19]
    
    F_p_rho = np.exp(0.5*B_rho*t)

    # Optional corrections from f2 exchange
    a_f2_corr, b_f2_corr = f2_corr(params, s, t)
    a_P_rho_rho_eff = a_P_rho_rho * (1 + a_f2_corr)
    b_P_rho_rho_eff = b_P_rho_rho * (1 + b_f2_corr)

    prefactor = 9 * alpha_EM * f_rho**2 / 8 / m_rho**2 * beta_PNN**2 * (s/s0)**exponent * (1 + 0.5 * Q2/s)**2 * F_p_rho**2
    
    terms = np.abs(a_P_rho_rho_eff)**2 * ((m_rho**2 - t)**2 - 2 * Q2 * m_rho**2 + Q2**2)
    terms += np.abs(b_P_rho_rho_eff)**2 
    terms += 2 * (m_rho**2 - Q2) * np.real(a_P_rho_rho_eff * np.conjugate(b_P_rho_rho_eff))
    
    return prefactor * terms * units

@njit
def dsigT_dt_phi_plus(W,t,Q2,params):
    
    if W < m_phi + mp:
        return 0.0

    s = W**2
    
    alpha_P_0 = params[12]
    s0 = 1/alpha_prime_P
    alpha_P = alpha_P_0 + t/s0
    exponent = 2*alpha_P - 2 
    
    a_P_phi_phi = params[14]
    b_P_phi_phi = params[9]
    B_phi = params[11]
 
    F_p_phi = np.exp(0.5*B_phi*t)
    
    prefactor = 2 * alpha_EM * f_phi**2 / 8 / m_phi**2 * beta_PNN**2 * (s/s0)**exponent * (1 + 0.5 * Q2/s)**2 * F_p_phi**2
    
    terms = np.abs(a_P_phi_phi)**2 * ((m_phi**2 - t)**2 - 2 * Q2 * m_phi**2 + Q2**2)
    terms += np.abs(b_P_phi_phi)**2 
    terms += 2 * (m_phi**2 - Q2) * np.real(a_P_phi_phi * np.conjugate(b_P_phi_phi))
    
    return prefactor * terms * units

@njit
def dsigL_dt_omega_plus(W,t,Q2,params):
    
    if W < m_omega + mp:
        return 0.0

    s = W**2
    
    alpha_P_0 = params[12]
    s0 = 1/alpha_prime_P
    alpha_P = alpha_P_0 + t/s0
    exponent = 2*alpha_P - 2 
    
    a_P_omega_omega = params[13]
    B_omega = params[10]
    
    F_p_omega = np.exp(0.5*B_omega*t)
    
    prefactor = alpha_EM * f_omega**2 / 2 / m_omega**2 * beta_PNN**2 * (s/s0)**exponent * (1 + 0.5 * Q2/s)**2 * F_p_omega**2 
    terms = np.abs(a_P_omega_omega)**2 * (m_omega**2 - t) * Q2
    
    return prefactor * terms * units

@njit
def dsigL_dt_rho_plus(W,t,Q2,params):
    
    if W < m_rho + mp:
        return 0.0

    s = W**2
    
    alpha_P_0 = params[12]
    s0 = 1/alpha_prime_P
    alpha_P = alpha_P_0 + t/s0
    exponent = 2*alpha_P - 2 
    
    a_P_rho_rho = params[18] 
    b_P_rho_rho = params[17]
    B_rho = params[19]

    F_p_rho = np.exp(0.5*B_rho*t)
    
    # Optional corrections from f2 exchange
    a_f2_corr, b_f2_corr = f2_corr(params, s, t)
    a_P_rho_rho_eff = a_P_rho_rho * (1 + a_f2_corr)
    
    prefactor = 9 * alpha_EM * f_rho**2 / 2 / m_rho**2 * beta_PNN**2 * (s/s0)**exponent * (1 + 0.5 * Q2/s)**2 * F_p_rho**2 
    terms = np.abs(a_P_rho_rho_eff)**2 * (m_rho**2 - t) * Q2
    
    return prefactor * terms * units

@njit
def dsigL_dt_phi_plus(W,t,Q2,params):
    
    if W < m_phi + mp:
        return 0.0

    s = W**2
    
    alpha_P_0 = params[12]
    s0 = 1/alpha_prime_P
    alpha_P = alpha_P_0 + t/s0
    exponent = 2*alpha_P - 2 
    
    a_P_phi_phi = params[14]
    b_P_phi_phi = params[9]
    B_phi = params[11]
 
    F_p_phi = np.exp(0.5*B_phi*t)
    
    prefactor = 2 * alpha_EM * f_phi**2 / 2 / m_phi**2 * beta_PNN**2 * (s/s0)**exponent * (1 + 0.5 * Q2/s)**2 * F_p_phi**2 
    terms = np.abs(a_P_phi_phi)**2 * (m_phi**2 - t) * Q2
    
    return prefactor * terms * units

@njit
def dsigT_dt_B_plus(W,t,Q2,params,mB):
    
    if W < mB + mp:
        return 0.0

    s = W**2
    
    alpha_P_0 = params[12]
    s0 = 1/alpha_prime_P
    alpha_P = alpha_P_0 + t/s0
    exponent = 2*alpha_P - 2 
    
    a_P_omega_omega = params[13]
    b_P_omega_omega = params[8]
    B_omega = params[10]
    
    a_P_phi_phi = params[14]
    b_P_phi_phi = params[9]
    B_phi = params[11]
    
    F_omega_1 = 1/(1 - mB**2/m_omega**2 - 1j*Gamma_omega/m_omega)
    F_omega_2 = 1/(1 + Q2/m_omega**2 - 1j*Gamma_omega/m_omega)
    
    F_phi_1 = 1/(1 - mB**2/m_phi**2 - 1j*Gamma_phi/m_phi)
    F_phi_2 = 1/(1 + Q2/m_phi**2 - 1j*Gamma_phi/m_phi)
    
    F_p_omega = np.exp(0.5*B_omega*t)
    F_p_phi = np.exp(0.5*B_phi*t)
    
    C_omega = f_omega**2/m_omega**2 * F_omega_1 * F_omega_2 * F_p_omega
    C_phi = f_phi**2/m_phi**2 * F_phi_1 * F_phi_2 * F_p_phi
    
    a_P_gamma_B = C_omega * a_P_omega_omega - C_phi * a_P_phi_phi
    b_P_gamma_B = C_omega * b_P_omega_omega - C_phi * b_P_phi_phi
    
    prefactor = np.pi * alpha_EM/9 * beta_PNN**2 * (s/s0)**exponent * (1 + 0.5 * Q2/s)**2
    
    terms = np.abs(a_P_gamma_B)**2 * ((mB**2 - t)**2 - 2 * Q2 * mB**2 + Q2**2)
    terms += np.abs(b_P_gamma_B)**2 
    terms += 2 * (mB**2 - Q2) * np.real(a_P_gamma_B * np.conjugate(b_P_gamma_B))
    
    return prefactor * terms * units
   
@njit
def dsigL_dt_B_plus(W,t,Q2,params,mB):
    
    if W < mB + mp:
        return 0.0

    s = W**2
    
    alpha_P_0 = params[12]
    s0 = 1/alpha_prime_P
    alpha_P = alpha_P_0 + t/s0
    exponent = 2*alpha_P - 2 
    
    a_P_omega_omega = params[13]
    B_omega = params[10]
    
    a_P_phi_phi = params[14]
    B_phi = params[11]
    
    F_omega_1 = 1/(1 - mB**2/m_omega**2 - 1j*Gamma_omega/m_omega)
    F_omega_2 = 1/(1 + Q2/m_omega**2 - 1j*Gamma_omega/m_omega)
    
    F_phi_1 = 1/(1 - mB**2/m_phi**2 - 1j*Gamma_phi/m_phi)
    F_phi_2 = 1/(1 + Q2/m_phi**2 - 1j*Gamma_phi/m_phi)
    
    F_p_omega = np.exp(0.5*B_omega*t)
    F_p_phi = np.exp(0.5*B_phi*t)
    
    C_omega = f_omega**2/m_omega**2 * F_omega_1 * F_omega_2 * F_p_omega
    C_phi = f_phi**2/m_phi**2 * F_phi_1 * F_phi_2 * F_p_phi
    
    a_P_gamma_B = C_omega * a_P_omega_omega - C_phi * a_P_phi_phi
    
    prefactor = 4*np.pi * alpha_EM/9 * beta_PNN**2 * (s/s0)**exponent * (1 + 0.5 * Q2/s)**2
    
    terms = np.abs(a_P_gamma_B)**2 * (mB**2 - t) * Q2 
    
    return prefactor * terms * units

@njit
def dsigT_dt_omega_minus(W,t,Q2,params):

    if W < m_omega + mp:
        return 0.0

    s = W**2
    
    g_pi_NN = params[0]
    g_eta_NN = params[1]
    L_pi_NN = params[2]
    L_eta_NN = params[3]
    L_pi_gam_omega = params[4]
    L_eta_gam_omega = params[5]
    
    def F(Lambda,m): 
        return (Lambda**2 - m**2) / (Lambda**2 - t)
    
    A_omega_pi = g_pi_NN * g_pi_gam_omega * F(L_pi_NN,m_pi) * F(L_pi_gam_omega,m_pi) / (t - m_pi**2) 
    A_omega_eta = g_eta_NN * g_eta_gam_omega * F(L_eta_NN,m_eta) * F(L_eta_gam_omega,m_eta) / (t - m_eta**2)
    A_omega_tot = (A_omega_pi + A_omega_eta) / m_omega
    
    prefactor = alpha_EM * np.abs(t) * ((t - m_omega**2)**2 + Q2**2 + 2 * Q2 * m_omega**2) / (16 * s * (s + Q2))
    
    dsig_dt = prefactor * np.abs(A_omega_tot)**2
    
    return dsig_dt * units

@njit
def dsigT_dt_rho_minus(W,t,Q2,params):

    if W < m_rho + mp:
        return 0.0

    s = W**2
    
    g_pi_NN = params[0]
    g_eta_NN = params[1]
    L_pi_NN = params[2]
    L_eta_NN = params[3]
    L_pi_gam_rho = params[15]
    L_eta_gam_rho = params[16]
    
    def F(Lambda,m): 
        return (Lambda**2 - m**2) / (Lambda**2 - t)
    
    A_rho_pi = g_pi_NN * g_pi_gam_rho * F(L_pi_NN,m_pi) * F(L_pi_gam_rho,m_pi) / (t - m_pi**2) 
    A_rho_eta = g_eta_NN * g_eta_gam_rho * F(L_eta_NN,m_eta) * F(L_eta_gam_rho,m_eta) / (t - m_eta**2)
    A_rho_tot = (A_rho_pi + A_rho_eta) / m_omega
    
    prefactor = alpha_EM * np.abs(t) * ((t - m_rho**2)**2 + Q2**2 + 2 * Q2 * m_rho**2) / (16 * s * (s + Q2))
    
    dsig_dt = prefactor * np.abs(A_rho_tot)**2
    
    return dsig_dt * units

@njit
def dsigT_dt_phi_minus(W,t,Q2,params):

    if W < m_phi + mp:
        return 0.0

    s = W**2
    
    g_pi_NN = params[0]
    g_eta_NN = params[1]
    L_pi_NN = params[2]
    L_eta_NN = params[3]
    L_pi_gam_phi = params[6]
    L_eta_gam_phi = params[7]
    
    def F(Lambda,m): 
        return (Lambda**2 - m**2) / (Lambda**2 - t)
    
    A_phi_pi = g_pi_NN * g_pi_gam_phi * F(L_pi_NN,m_pi) * F(L_pi_gam_phi,m_pi) / (t - m_pi**2) 
    A_phi_eta = g_eta_NN * g_eta_gam_phi * F(L_eta_NN,m_eta) * F(L_eta_gam_phi,m_eta) / (t - m_eta**2)
    A_phi_tot = (A_phi_pi + A_phi_eta) / m_omega
    
    prefactor = alpha_EM * np.abs(t) * ((t - m_phi**2)**2 + Q2**2 + 2 * Q2 * m_phi**2) / (16 * s * (s + Q2))
    
    dsig_dt = prefactor * np.abs(A_phi_tot)**2
    
    return dsig_dt * units
    
def dsigT_dt_B_minus(W,t,Q2,params,mB):

    if W < mB + mp:
        return 0.0

    s = W**2
    
    g_pi_NN = params[0]
    g_eta_NN = params[1]
    L_pi_NN = params[2]
    L_eta_NN = params[3]
    L_pi_gam_omega = params[4]
    L_eta_gam_omega = params[5]
    L_pi_gam_phi = params[6]
    L_eta_gam_phi = params[7]
    
    def F(Lambda,m): 
        return (Lambda**2 - m**2) / (Lambda**2 - t)
    
    F_omega_1 = 1/(1 - mB**2/m_omega**2 - 1j*Gamma_omega/m_omega)
    F_omega_2 = 1/(1 + Q2/m_omega**2 - 1j*Gamma_omega/m_omega)
    
    F_phi_1 = 1/(1 - mB**2/m_phi**2 - 1j*Gamma_phi/m_phi)
    F_phi_2 = 1/(1 + Q2/m_phi**2 - 1j*Gamma_phi/m_phi)
    
    A_omega_pi = g_pi_NN * g_pi_gam_omega * F(L_pi_NN,m_pi) * F(L_pi_gam_omega,m_pi) / (t - m_pi**2) 
    A_omega_eta = g_eta_NN * g_eta_gam_omega * F(L_eta_NN,m_eta) * F(L_eta_gam_omega,m_eta) / (t - m_eta**2)
    A_omega_tot = np.sqrt(2) * (A_omega_pi + A_omega_eta) * f_omega * F_omega_1 * F_omega_2 / m_omega**2
    
    A_phi_pi = g_pi_NN * g_pi_gam_phi * F(L_pi_NN,m_pi) * F(L_pi_gam_phi,m_pi) / (t - m_pi**2)
    A_phi_eta = g_eta_NN * g_eta_gam_phi * F(L_eta_NN,m_eta) * F(L_eta_gam_phi,m_eta) / (t - m_eta**2)
    A_phi_tot = (A_phi_pi + A_phi_eta) * f_phi * F_phi_1 * F_phi_2 / m_phi**2
    
    prefactor = np.pi * alpha_EM * np.abs(t) * ((t - mB**2)**2 + Q2**2 + 2 * Q2 * mB**2) / (36 * s * (s + Q2))
    
    dsig_dt = prefactor * np.abs(A_phi_tot + A_omega_tot)**2
    
    return dsig_dt * units
    
@njit
def dsigL_dt_omega_minus(W,t,Q2,params):

    if W < m_omega + mp:
        return 0.0

    s = W**2
    
    g_pi_NN = params[0]
    g_eta_NN = params[1]
    L_pi_NN = params[2]
    L_eta_NN = params[3]
    L_pi_gam_omega = params[4]
    L_eta_gam_omega = params[5]
    
    def F(Lambda,m): 
        return (Lambda**2 - m**2) / (Lambda**2 - t)
    
    A_omega_pi = g_pi_NN * g_pi_gam_omega * F(L_pi_NN,m_pi) * F(L_pi_gam_omega,m_pi) / (t - m_pi**2) 
    A_omega_eta = g_eta_NN * g_eta_gam_omega * F(L_eta_NN,m_eta) * F(L_eta_gam_omega,m_eta) / (t - m_eta**2)
    A_omega_tot = (A_omega_pi + A_omega_eta) / m_omega
    
    prefactor = alpha_EM * np.abs(t)**2 * Q2 / (4 * s * (s + Q2))
    
    dsig_dt = prefactor * np.abs(A_omega_tot)**2
    
    return dsig_dt * units

@njit
def dsigL_dt_rho_minus(W,t,Q2,params):

    if W < m_rho + mp:
        return 0.0

    s = W**2
    
    g_pi_NN = params[0]
    g_eta_NN = params[1]
    L_pi_NN = params[2]
    L_eta_NN = params[3]
    L_pi_gam_rho = params[15]
    L_eta_gam_rho = params[16]
    
    def F(Lambda,m): 
        return (Lambda**2 - m**2) / (Lambda**2 - t)
    
    A_rho_pi = g_pi_NN * g_pi_gam_rho * F(L_pi_NN,m_pi) * F(L_pi_gam_rho,m_pi) / (t - m_pi**2) 
    A_rho_eta = g_eta_NN * g_eta_gam_rho * F(L_eta_NN,m_eta) * F(L_eta_gam_rho,m_eta) / (t - m_eta**2)
    A_rho_tot = (A_rho_pi + A_rho_eta) / m_omega
    
    prefactor = alpha_EM * np.abs(t)**2 * Q2 / (4 * s * (s + Q2))
    
    dsig_dt = prefactor * np.abs(A_rho_tot)**2
    
    return dsig_dt * units

@njit
def dsigL_dt_phi_minus(W,t,Q2,params):

    if W < m_phi + mp:
        return 0.0

    s = W**2
    
    g_pi_NN = params[0]
    g_eta_NN = params[1]
    L_pi_NN = params[2]
    L_eta_NN = params[3]
    L_pi_gam_phi = params[6]
    L_eta_gam_phi = params[7]
    
    def F(Lambda,m): 
        return (Lambda**2 - m**2) / (Lambda**2 - t)
    
    A_phi_pi = g_pi_NN * g_pi_gam_phi * F(L_pi_NN,m_pi) * F(L_pi_gam_phi,m_pi) / (t - m_pi**2) 
    A_phi_eta = g_eta_NN * g_eta_gam_phi * F(L_eta_NN,m_eta) * F(L_eta_gam_phi,m_eta) / (t - m_eta**2)
    A_phi_tot = (A_phi_pi + A_phi_eta) / m_omega
    
    prefactor = alpha_EM * np.abs(t)**2 * Q2 / (4 * s * (s + Q2))
    
    dsig_dt = prefactor * np.abs(A_phi_tot)**2
    
    return dsig_dt * units
    
def dsigL_dt_B_minus(W,t,Q2,params,mB):
    
    if W < mB + mp:
        return 0.0
    
    s = W**2
    
    g_pi_NN = params[0]
    g_eta_NN = params[1]
    L_pi_NN = params[2]
    L_eta_NN = params[3]
    L_pi_gam_omega = params[4]
    L_eta_gam_omega = params[5]
    L_pi_gam_phi = params[6]
    L_eta_gam_phi = params[7]
    
    def F(Lambda,m): 
        return (Lambda**2 - m**2) / (Lambda**2 - t)
    
    F_omega_1 = 1/(1 - mB**2/m_omega**2 - 1j*Gamma_omega/m_omega)
    F_omega_2 = 1/(1 + Q2/m_omega**2 - 1j*Gamma_omega/m_omega)
    
    F_phi_1 = 1/(1 - mB**2/m_phi**2 - 1j*Gamma_phi/m_phi)
    F_phi_2 = 1/(1 + Q2/m_phi**2 - 1j*Gamma_phi/m_phi)
    
    A_omega_pi = g_pi_NN * g_pi_gam_omega * F(L_pi_NN,m_pi) * F(L_pi_gam_omega,m_pi) / (t - m_pi**2) 
    A_omega_eta = g_eta_NN * g_eta_gam_omega * F(L_eta_NN,m_eta) * F(L_eta_gam_omega,m_eta) / (t - m_eta**2)
    A_omega_tot = np.sqrt(2) * (A_omega_pi + A_omega_eta) * f_omega * F_omega_1 * F_omega_2 / m_omega**2
    
    A_phi_pi = g_pi_NN * g_pi_gam_phi * F(L_pi_NN,m_pi) * F(L_pi_gam_phi,m_pi) / (t - m_pi**2)
    A_phi_eta = g_eta_NN * g_eta_gam_phi * F(L_eta_NN,m_eta) * F(L_eta_gam_phi,m_eta) / (t - m_eta**2)
    A_phi_tot = (A_phi_pi + A_phi_eta) * f_phi * F_phi_1 * F_phi_2 / m_phi**2
    
    prefactor = np.pi * alpha_EM * np.abs(t) * t**2 * Q2 / (9 * s * (s + Q2))
    
    dsig_dt = prefactor * np.abs(A_phi_tot + A_omega_tot)**2
    
    return dsig_dt * units

@np.vectorize(excluded=[3])
def dsigT_dt_omega(W,t,Q2,params):
    return dsigT_dt_omega_plus(W,t,Q2,params) + dsigT_dt_omega_minus(W,t,Q2,params)

@np.vectorize(excluded=[3])
def dsigT_dt_rho(W,t,Q2,params):
    return dsigT_dt_rho_plus(W,t,Q2,params) + dsigT_dt_rho_minus(W,t,Q2,params)

@np.vectorize(excluded=[3])
def dsigT_dt_phi(W,t,Q2,params):
    return dsigT_dt_phi_plus(W,t,Q2,params) + dsigT_dt_phi_minus(W,t,Q2,params)

@np.vectorize(excluded=[3])
def dsigL_dt_omega(W,t,Q2,params):
    return dsigL_dt_omega_plus(W,t,Q2,params) + dsigL_dt_omega_minus(W,t,Q2,params)

@np.vectorize(excluded=[3])
def dsigL_dt_rho(W,t,Q2,params):
    return dsigL_dt_rho_plus(W,t,Q2,params) + dsigL_dt_rho_minus(W,t,Q2,params)

@np.vectorize(excluded=[3])
def dsigL_dt_phi(W,t,Q2,params):
    return dsigL_dt_phi_plus(W,t,Q2,params) + dsigL_dt_phi_minus(W,t,Q2,params)

def dsigT_dt_B(W,t,Q2,params,mB):
    return dsigT_dt_B_plus(W,t,Q2,params,mB) + dsigT_dt_B_minus(W,t,Q2,params,mB)

def dsigL_dt_B(W,t,Q2,params,mB):
    return dsigL_dt_B_plus(W,t,Q2,params,mB) + dsigL_dt_B_minus(W,t,Q2,params,mB)
    
def sig_electro(func,W,Q2,params,mV):
       
    if (np.ndim(W) == 0) and (np.ndim(Q2) == 0):
    
        if (W < mV + mp):
            return 0

        # Initial photon kinematics
        Eq1 = 0.5*(W**2 - mp**2 - Q2)/W
        q1 = np.sqrt(Eq1**2 + Q2)

        # Final state V kinematics
        Eq2 = 0.5*(W**2 - mp**2 + mV**2)/W
        q2 = np.sqrt(Eq2**2 - mV**2)

        # Compute t
        tmin = mV**2 - Q2 - 2*Eq1*Eq2 - 2*q1*q2
        tmax = mV**2 - Q2 - 2*Eq1*Eq2 + 2*q1*q2

        try:
            f = lambda t: func(W,t,Q2,params,mV)
            return integrate(f,tmin,tmax)
        
        except:
            f = lambda t: func(W,t,Q2,params)
            return integrate(f,tmin,tmax)
            
            
        return integrate(f,tmin,tmax)

    # Other cases to handle array inputs
    elif (np.ndim(Q2) == 0):
        return np.array([sig_electro(func,Wi,Q2,params,mV) for Wi in W])

    elif (np.ndim(W) == 0):
        return np.array([sig_electro(func,W,Q2i,params,mV) for Q2i in Q2])

    else:
        return np.array([sig_electro(func,Wi,Q2i,params,mV) for Wi,Q2i in zip(W,Q2)])

def sigT_B_plus(W,Q2,mB,params):
    return sig_electro(dsigT_dt_B_plus,W,Q2,params,mB)

def sigL_B_plus(W,Q2,mB,params):
    return sig_electro(dsigL_dt_B_plus,W,Q2,params,mB)

def sigT_B_minus(W,Q2,mB,params):
    return sig_electro(dsigT_dt_B_minus,W,Q2,params,mB)

def sigL_B_minus(W,Q2,mB,params):
    return sig_electro(dsigL_dt_B_minus,W,Q2,params,mB)

def sigT_B(W,Q2,mB,params):
    return sig_electro(dsigT_dt_B,W,Q2,params,mB)

def sigL_B(W,Q2,mB,params):
    return sig_electro(dsigL_dt_B,W,Q2,params,mB)

def sigT_omega(W,Q2,params):
    return sig_electro(dsigT_dt_omega,W,Q2,params,m_omega)

def sigL_omega(W,Q2,params):
    return sig_electro(dsigL_dt_omega,W,Q2,params,m_omega)

def sigT_rho(W,Q2,params):
    return sig_electro(dsigT_dt_rho,W,Q2,params,m_rho)

def sigL_rho(W,Q2,params):
    return sig_electro(dsigL_dt_rho,W,Q2,params,m_rho)

def sigT_phi(W,Q2,params):
    return sig_electro(dsigT_dt_phi,W,Q2,params,m_phi)

def sigL_phi(W,Q2,params):
    return sig_electro(dsigL_dt_phi,W,Q2,params,m_phi)

def Gamma_T(Q2,y):
    prefactor = alpha_EM / (2*np.pi * Q2 * y)
    return prefactor * (1 + (1-y)**2 - 2 * me**2 * y**2 /Q2)

def Gamma_L(Q2,y):
    prefactor = alpha_EM / (np.pi * Q2 * y)
    return prefactor * (1-y)

def sigT_B_quantile(W,Q2,mB,chain,q):
    return quantile(sigT_B,chain,q,W,Q2,mB)

def sigL_B_quantile(W,Q2,mB,chain,q):
    return quantile(sigL_B,chain,q,W,Q2,mB)

def epsilon(Q2,y):
    return Gamma_L(Q2,y) / Gamma_T(Q2,y)

def sig_virtual_omega(s_tot,W,Q2,params):

    y = (W**2 - mp**2 + Q2) / (s_tot - mp**2)

    return sigT_omega(W,Q2,params) + epsilon(Q2,y) * sigL_omega(W,Q2,params)

def sig_virtual_rho(s_tot,W,Q2,params):

    y = (W**2 - mp**2 + Q2) / (s_tot - mp**2)

    return sigT_rho(W,Q2,params) + epsilon(Q2,y) * sigL_rho(W,Q2,params)

def sig_virtual_phi(s_tot,W,Q2,params):

    y = (W**2 - mp**2 + Q2) / (s_tot - mp**2)

    return sigT_phi(W,Q2,params) + epsilon(Q2,y) * sigL_phi(W,Q2,params)

def dsig_dt_virtual_rho(s_tot,W,Q2,t,params):

    y = (W**2 - mp**2 + Q2) / (s_tot - mp**2)

    return dsigT_dt_rho(W,t,Q2,params) + epsilon(Q2,y) * dsigL_dt_rho(W,t,Q2,params)

def dsig_dt_virtual_omega(s_tot,W,Q2,t,params):

    y = (W**2 - mp**2 + Q2) / (s_tot - mp**2)

    return dsigT_dt_omega(W,t,Q2,params) + epsilon(Q2,y) * dsigL_dt_omega(W,t,Q2,params)

def dsig_dt_virtual_phi(s_tot,W,Q2,t,params):

    y = (W**2 - mp**2 + Q2) / (s_tot - mp**2)

    return dsigT_dt_phi(W,t,Q2,params) + epsilon(Q2,y) * dsigL_dt_phi(W,t,Q2,params)


# Total photon-proton inclusive cross section
def sig_gamma_proton_tot(s,params):

    alpha_P = params[12] 
    eps_P = alpha_P - 1
    s0 = 1/alpha_prime_P
    
    prefactor = 6 * np.pi * alpha_EM * beta_PNN * np.cos(np.pi * eps_P / 2) * (s / s0)**eps_P

    b_Pom_rho_rho = params[17]
    b_Pom_omega_omega = params[8]
    b_Pom_phi_phi = params[9]
    
    term1 = f_rho**2 / m_rho**2 * b_Pom_rho_rho
    term2 = f_omega**2 / m_omega**2 * b_Pom_omega_omega / 9
    term3 = 2 * f_phi**2 / m_phi**2 * b_Pom_phi_phi / 9

    return prefactor * (term1 + term2 + term3)
    

# Organize cross sections in a class

# Default parameters: taken from Ben Othman et al
# Except guesses for rho parameters
default_params = np.zeros(23, dtype='float')
default_params[0] = 14.0 # g_pi_NN
default_params[1] = 4.10 # g_eta_NN
default_params[2] = 0.74 # Lambda_pi_NN
default_params[3] = 0.70 # Lambda_eta_NN
default_params[4] = 0.80 # Lambda_pi_gam_omega
default_params[5] = 0.80 # Lambda_eta_gam_omega
default_params[6] = 0.50 # Lambda_pi_gam_phi
default_params[7] = 0.60 # Lambda_eta_gam_phi
default_params[8] = 7.40 # b_Pom_omega_omega
default_params[9] = 2.00 # b_Pom_phi_phi
default_params[10] = 7.40 # B_omega (form factor slope)
default_params[11] = 3.10 # B_phi (form factor slope)
default_params[12] = 1.091 # alpha_Pom (Pomeron trajectory)
default_params[13] = 0.2 # a_Pom_omega_omega
default_params[14] = 0.9 # a_Pom_phi_phi 
default_params[15] = 0.80 # Lambda_pi_gam_rho
default_params[16] = 0.80 # Lambda_eta_gam_rho
default_params[17] = 7.40 # b_Pom_rho_rho
default_params[18] = 0.2 # a_Pom_rho_rho
default_params[19] = 7.4 # B_rho (form factor slope)
default_params[20] = 1 # a_f2R_rho_rho
default_params[21] = 1 # b_f2R_rho_rho
default_params[22] = 0.55 # B_rho (form factor slope)


# class model:

#     def __init__(self,params=default_params):
        
#         # Phenomenological model parameters
#         self.params = params

#     # Real photoproduction cross sections
#     # photon + proton -> vector meson + proton
#     # for vector mesons = omega, rho^0, phi
    
#     def dsig_dt_omega(self,W,t):
#         return cs.dsig_dt_omega(W,t,self.params)

#     def dsig_dt_rho(self,W,t):
#         return cs.dsig_dt_rho(W,t,self.params)

#     def dsig_dt_phi(self,W,t):
#         return cs.dsig_dt_phi(W,t,self.params)

#     def dsig_dcosth_omega(self,W,costh):
#         return cs.dsig_dcosth_omega(W,costh,self.params)

#     def dsig_dcosth_rho(self,W,costh):
#         return cs.dsig_dcosth_rho(W,costh,self.params)

#     def dsig_dcosth_phi(self,W,costh):
#         return cs.dsig_dcosth_phi(W,costh,self.params)

#     def sig_omega(self,W):
#         return cs.sig_omega(W,self.params)

#     def sig_rho(self,W):
#         return cs.sig_rho(W,self.params)

#     def sig_phi(self,W):
#         return cs.sig_phi(W,self.params)

#     # Virtual photoproduction cross sections via 
#     # photon^* + proton -> vector meson + proton
#     # for vector mesons = omega, rho^0, phi
    
#     def sigv_omega(self,s_tot,W,Q2):
#         return cs.sig_virtual_omega(s_tot,W,Q2,self.params)

#     def sigv_rho(self,s_tot,W,Q2):
#         return cs.sig_virtual_rho(s_tot,W,Q2,self.params)

#     def sigv_phi(self,s_tot,W,Q2):
#         return cs.sig_virtual_phi(s_tot,W,Q2,self.params)
