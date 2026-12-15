# <----------------------------- This file is to generate simulations with designated amplitude bounds -------------------------------->
import numpy as np
import scipy.stats as ss
import os
from glob import glob
from tqdm import tqdm
import argparse

import astropy.units as u

import eztao
from eztao.carma import DHO_term, CARMA_term, DRW_term
from eztao.ts import gpSimFull, gpSimByTime, addNoise
from eztao.ts.carma_fit import sample_carma


# <--------------------------------------------- Args --------------------------------------------->
parser = argparse.ArgumentParser(description='Parameters for single-band DRW + periodic simulations')

parser.add_argument('--N', help='Number of light curves per job', type=int)
parser.add_argument('--savedir', help='Name of save directory - defaults to `drw_periodic_data/', type=str, default='drw_periodic_data/')
parser.add_argument('--amp_low', help='Minimum accepted doppler boosting amplitude - defaults to 0.015', type=float, default=0.015)
parser.add_argument('--amp_high', help='Maximum accepted doppler boosting amplitude - defaults to 0.75', type=float, default=0.75)
parser.add_argument('--cadence', help='Cadence of simulated light curves', type=int, default=4)
args = parser.parse_args()

N = args.N
amp_low = args.amp_low
amp_high = args.amp_high
savedir = args.savedir
cadence = args.cadence

# <--------------------------------------- Defining Sine/Periodic Mean --------------------------------------->

class SineMean: # Don't need for right now
    def __init__(self, A, P, phase, off):
        self.A = A
        self.P = P
        self.phase = phase
        self.off = off
        
    def __call__(self, t):
         # Positive for sine-only simulation. Would be `return -self.A * np.sin(...) + self.off` for DRW + sine / magnitudes
        return self.A * np.sin(2 * np.pi * t / self.P + self.phase) + self.off
    
# For generating the periodic signal!
G_cgs = 6.6743e-8
c_cgs = 2.9979246e10
Msun_cgs = 1.988409870698051e33
twopi = 2.0 * np.pi
c2 = c_cgs * c_cgs
eps = 1.e-14

class PeriodicMean: 
    def __init__(self, Mtot, q, P, inc, ecc, fs, pomega, alphanu, vbary=0.):
        self._ecc = float(ecc)
        self._sin_i = np.sin(inc)
        self._cos_i = np.cos(inc)
        self._sin_w = np.sin(pomega)
        self._cos_w = np.cos(pomega)
        self._fs = float(fs)
        self._alpha = float(alphanu)
        self._q = float(q)

        self._Ps = float(P) * 86400. # Periodic in seconds
        self._Mtot_g = float(Mtot) * Msun_cgs
        self._vbary_cms = float(vbary) * 1e5

        self._a = (self._Ps / twopi)**(2. / 3) * (G_cgs * self._Mtot_g)**(1. / 3)

        self._M1 = self._Mtot_g / (1. + self._q)
        self._M2 = self._M1 * self._q

        self._a1 = self._M2 / self._Mtot_g * self._a
        self._a2 = self._M1 / self._Mtot_g * self._a

        n = twopi / self._Ps
        inv_sqrt_1me2 = 1. / np.sqrt(1. - self._ecc * self._ecc)

        self._k1 = n * self._a1 * self._sin_i * inv_sqrt_1me2
        self._k2 = n * self._a2 * self._sin_i * inv_sqrt_1me2

        self._m1frac2 = (self._M1 / self._Mtot_g)**2.
        self._m2frac2 = (self._M2 / self._Mtot_g)**2.
        self._one_minus_fs = 1. - self._fs

    @staticmethod
    def _eccentric_anomaly_from_mean(M, ecc, tol=eps, max_iter=30):
        '''
        Grabs eccentric anomaly from mean anomaly
        '''
        M = np.asarray(M, dtype=np.float64)
        M = np.mod(M + np.pi, 2. * np.pi) - np.pi

        E = M + ecc * np.sin(M) * (1. + ecc * np.cos(M))

        for _ in range(max_iter):
            s = np.sin(E)
            c = np.cos(E)
            f = E - ecc * s - M
            fp = 1. - ecc * c
            dE = -f / fp
            E += dE
            if np.max(np.abs(dE)) < tol:
                break

        return E

    def __call__(self, t): # Just call PeriodicMean() to call this function
        t = np.asarray(t, dtype=np.float64)
        M = twopi * t / self._Ps
        E = self._eccentric_anomaly_from_mean(M, self._ecc)

        sinE = np.sin(E)
        cosE = np.cos(E)

        one_minus_e_cosE = 1. - self._ecc * cosE
        sqrt1me2 = np.sqrt(1. - self._ecc * self._ecc)

        # True anomaly via sin/cos
        sin_nu = sqrt1me2 * sinE / one_minus_e_cosE
        cos_nu = (cosE - self._ecc) / one_minus_e_cosE

        # cos(w + nu), sin(w + nu)
        cos_w_nu = self._cos_w * cos_nu - self._sin_w * sin_nu
        sin_w_nu = self._sin_w * cos_nu - self._cos_w * sin_nu

        fkep = one_minus_e_cosE
        r = self._a * fkep
        r1 = self._a1 * fkep
        r2 = self._a2 * fkep

        # Radial velocities
        common = cos_w_nu + self._ecc * self._cos_w
        vr1 = self._vbary_cms + self._k1 * common
        vr2 = self._vbary_cms - self._k2 * common

        # orbital speeds and Doppler factors
        mu_over_r = G_cgs * self._Mtot_g * (2. / r - 1. / self._a) / c2
        v1_sqr = np.minimum(self._m2frac2 * mu_over_r, 1. - 1.e-10)
        v2_sqr = np.minimum(self._m1frac2 * mu_over_r, 1. - 1.e-10)

        gam1 = 1. / np.sqrt(1. - v1_sqr)
        gam2 = 1. / np.sqrt(1. - v2_sqr)

        dop1 = 1. / (gam1 * (1. - vr1 / c_cgs))**(3. - self._alpha)
        dop2 = 1. / (gam2 * (1. - vr2 / c_cgs))**(3. - self._alpha)

        # Positions
        x1 = -r1 * sin_w_nu * self._cos_i
        y1 = r1 * cos_w_nu
        z1 = r1 * sin_w_nu * self._sin_i
        x2 = -x1 / self._q
        y2 = -y1 / self._q
        z2 = -z1 / self._q

        # Finding which mass is in front
        flip = z1 < 0.
        ml = np.where(flip, self._M2, self._M1)
        dl = np.where(flip, -z2, -z1)
        ds = np.where(flip, -z1, -z2)
        dl = ds - dl
        dr = np.hypot(x1 - x2, y1 - y2)
        re = np.sqrt(4. * G_cgs * ml * dl / c2)
        ur = dr / (re + 1.e-12)

        mlens = (ur * ur + 2.0) / (ur * np.sqrt(ur * ur + 4.0))
        
        magni = self._one_minus_fs * dop1 + self._fs * dop2 * mlens
        magni = np.where(flip, self._one_minus_fs * dop1 * mlens + self._fs * dop2, magni)

        return np.nan_to_num(magni, nan=0.0, posinf=0.0, neginf=0.0), dop1, dop2

# Function to ensure (part of the) periodic signal amplitude doesn't exceed 0.5
def rdb_amp_pass(i, theta, t, lower=0.015, upper=0.75, return_params=False, return_amp=False):
    Mtot, q, P, inc, ecc, fs, pomega, anu = theta
    rdb_pass = False

    if i % 2 == 1:
        periodic_mean = np.ones_like(t)
        rdb_amp = 0
    else:
        while not rdb_pass:
            periodic_mean, d1, d2 = PeriodicMean(
                Mtot=Mtot, q=q, P=P, inc=inc, ecc=ecc, fs=fs, pomega=pomega, 
                alphanu=anu, vbary=0.,
            )(t * 86400)
            d1_mag = -2.5 * np.log10(d1 * (1 - fs))
            d2_mag = -2.5 * np.log10(d2 * fs)
            rdb_amp = max(np.max(d1_mag) - np.min(d1_mag), np.max(d2_mag) - np.min(d2_mag)) / 2.

            if rdb_amp >= upper:
                Mtot /= 4
            elif rdb_amp <= lower:
                if np.random.randint(2):
                    # Mtot *= 3
                    inc += 0.1
                else:
                    P /= 1.15
            else:
                rdb_pass = True

    periodic_mag = -2.5 * np.log10(periodic_mean)

    if return_amp & return_params:
        return periodic_mag, rdb_amp, Mtot, P, inc
    elif return_amp & (not return_amp):
        return periodic_mag, Mtot, P, inc
    else:
        return periodic_mag

# <--------------------------------------------- Defining Parameter Ranges --------------------------------------------->

sig_sdss = np.sqrt(0.0132 + np.exp(2.0 * (17. - 23.36)))
tau_pars = np.array([2.99025448, 0.4991456, -1.4055701])

sigmin, sigmax = sig_sdss / 5., sig_sdss * 5. # Sigma range in magnitudes
taumin, taumax = 0.0001 * 10 * 365.25, 15 * 10 * 365.25 # Tau range in days
Mtotmin, Mtotmax = 5e7, 5e10 # Mass in solar masses
qmin, qmax = 0.002, 1.
pmin, pmax = 40, 365.25 * 10 # period in days
anumin, anumax = -2, -1
incmin, incmax = np.radians(np.pi / 10.), np.radians(89.85)
fsmin, fsmax = 0, 1
perimin, perimax = 0.01, 2*np.pi - 0.01
eccmin, eccmax = 0, .999 # Eccentricity limited for binlite purposes

# For multiband
urmin, urmax = 15, 24

# <--------------------------------------------- Defining Parameter Distributions --------------------------------------------->

# Periodic
Mtot_dist = np.random.uniform(Mtotmin, Mtotmax, size=N)
q_dist = np.random.uniform(qmin, qmax, size=N)
P_dist = np.random.uniform(pmin, pmax, size=N)
inc_dist = np.random.uniform(incmin, incmax, size=N)
ecc_dist = np.random.uniform(eccmin, eccmax, size=N)
fs_dist = np.random.uniform(fsmin, fsmax, size=N)
pomega_dist = np.random.uniform(perimin, perimax, size=N)
anu_dist = np.random.uniform(anumin, anumax, size=N)

# General
sigma_dist = 10**np.random.uniform(np.log10(sig_sdss / 5.), np.log10(sig_sdss * 5.), size=N)
tau_dist = 10**ss.skewnorm.rvs(tau_pars[2], loc=tau_pars[0], scale=tau_pars[1], size=N)

err_dist = np.random.uniform(0.005, 0.05, size=N)
cad = int(np.random.choice([3, 5, 8, 12, 20, 30], p=[0.15, 0.2, 0.2, 0.15, 0.15, 0.15]))

# Mean
ur_dist = np.random.uniform(urmin, urmax, size=N)

# <--------------------------------------------- Begin Simulation --------------------------------------------->

# Define survey parameters
duration_yr = 10 # yr
duration_d = duration_yr * 365.25
cadence_d = cadence # days
cad = 0.5
skip = int(cadence_d / cad)
t_ = np.arange(0, duration_d + cadence_d, cad)
t = t_[::skip]

ps = []
lcs = []
rdb_amps = []

for i in tqdm(range(N)):
    # Loading parameters:
    sigma, tau = sigma_dist[i], tau_dist[i]
    Mtot, q, P, inc, ecc = Mtot_dist[i], q_dist[i], P_dist[i], inc_dist[i], ecc_dist[i]
    fs, pomega, anu = fs_dist[i], pomega_dist[i], anu_dist[i]

    # Damped Random Walk - could just as well use tinygp
    DRW_kernel = DRW_term(np.log(sigma), np.log(tau))
    _, drw_save, _ = gpSimByTime(DRW_kernel, SNR=1., t=t_)
    drw = drw_save - np.mean(drw_save)

    # Doppler Boosting amplitude check!
    theta_periodic = (Mtot, q, P, inc, ecc, fs, pomega, anu)
    ps_mag, rdb_amp, Mtot_new, P_new, inc_new = rdb_amp_pass(
        i=i, theta=theta_periodic, t=t_, lower=0.015, upper=0.75, 
        return_params=True, return_amp=True
    )
    # Update Mass, Period and Inclination
    Mtot_dist[i] = Mtot_new
    P_dist[i] = P_new
    inc_dist[i] = inc_new

    rdb_amps.append(float(rdb_amp))

    # Downsample signals
    ps_mag = ps_mag[::skip]
    drw = drw[::skip]
    lc = drw + ps_mag

    ps.append(ps_mag)
    lcs.append(lc)

rdb_amps = np.array(rdb_amps)

# Save
ps_save = np.concat([np.arange(N, dtype='int')[:, None], np.array(ps)], axis=1)
lcs_save = np.concat([np.arange(N, dtype='int')[:, None], np.array(lcs)], axis=1)
thetas = np.stack([np.arange(N, dtype='int'), Mtot_dist, q_dist, P_dist, inc_dist, ecc_dist, fs_dist, pomega_dist, anu_dist]).T

try:
    os.makedirs(savedir)
except OSError:
    if not os.path.isdir(savedir):
        raise

np.savetxt(f'{savedir}/time.txt', t)
np.savetxt(f'{savedir}/ps.txt', ps_save)
np.savetxt(f'{savedir}/lightcurves.txt', lcs_save)
np.savetxt(f'{savedir}/params.txt', thetas)