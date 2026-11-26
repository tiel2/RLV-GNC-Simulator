"""U.S. Standard Atmosphere 1976 and the wind model.

The 1976 model is evaluated once on a 50 m grid up to 150 km and interpolated
(log-linear in density and pressure), which is exact to the table resolution
and about twenty times cheaper than the layer formulas inside the integrator.
Above 86 km the model's kinetic-temperature region is replaced by an
exponential tail; the booster's aerodynamics there are negligible.

Wind: a mean profile with a jet-stream peak plus first-order Gauss-Markov
turbulence (a Dryden-like spectrum with a fixed scale length), both in local
east-north-up axes.
"""
import math

import numpy as np

from .params import P

R_AIR = 287.05287
GAMMA = 1.4
G0 = 9.80665
R_GEOPOT = 6356766.0
P_SL = 101325.0
MU_REF, T_REF, S_SUTH = 1.716e-5, 273.15, 110.4

LAYERS = [(0.0, 288.15, -0.0065), (11000.0, 216.65, 0.0),
          (20000.0, 216.65, 0.0010), (32000.0, 228.65, 0.0028),
          (47000.0, 270.65, 0.0), (51000.0, 270.65, -0.0028),
          (71000.0, 214.65, -0.0020), (84852.0, 186.946, 0.0)]


def us76(z):
    """Layer formulas: (density, pressure, temperature) at geometric altitude z."""
    h = R_GEOPOT * z / (R_GEOPOT + z)
    p = P_SL
    for i, (hb, tb, a) in enumerate(LAYERS):
        top = LAYERS[i + 1][0] if i + 1 < len(LAYERS) else float("inf")
        hh = min(h, top)
        if abs(a) < 1e-12:
            pt = p * math.exp(-G0 * (hh - hb) / (R_AIR * tb))
            t = tb
        else:
            t = tb + a * (hh - hb)
            pt = p * (t / tb) ** (-G0 / (a * R_AIR))
        if h <= top:
            return pt / (R_AIR * t), pt, t
        p = pt
    raise AssertionError


class Atmosphere:
    DZ = 50.0
    Z_TOP = 150000.0

    def __init__(self):
        z = np.arange(0.0, self.Z_TOP + self.DZ, self.DZ)
        rows = [us76(min(zz, 86000.0)) for zz in z]
        rho = np.array([r[0] for r in rows])
        p = np.array([r[1] for r in rows])
        t = np.array([r[2] for r in rows])
        # exponential tail above 86 km at the 86 km scale height
        above = z > 86000.0
        hs = R_AIR * t[~above][-1] / G0
        rho[above] = rho[~above][-1] * np.exp(-(z[above] - 86000.0) / hs)
        p[above] = p[~above][-1] * np.exp(-(z[above] - 86000.0) / hs)
        self._lr = np.log(rho).tolist()
        self._lp = np.log(p).tolist()
        self._t = t.tolist()
        self._n = len(z) - 1
        self.rho_scale = 1.0           # density dispersion (truth atmosphere only)

    def state(self, z):
        """(density, pressure, temperature, speed of sound) at geometric altitude z."""
        if z <= 0.0:
            i, f = 0, 0.0
        else:
            s = z / self.DZ
            i = int(s)
            if i >= self._n:
                return 0.0, 0.0, self._t[-1], math.sqrt(GAMMA * R_AIR * self._t[-1])
            f = s - i
        lr, lp, t = self._lr, self._lp, self._t
        rho = self.rho_scale * math.exp(lr[i] + f * (lr[i + 1] - lr[i]))
        p = math.exp(lp[i] + f * (lp[i + 1] - lp[i]))
        tt = t[i] + f * (t[i + 1] - t[i])
        return rho, p, tt, math.sqrt(GAMMA * R_AIR * tt)


def viscosity(t):
    """Sutherland's law [Pa s]."""
    return MU_REF * (t / T_REF) ** 1.5 * (T_REF + S_SUTH) / (t + S_SUTH)


class Wind:
    """Mean jet-stream profile plus Gauss-Markov turbulence, ENU [m/s]."""

    def __init__(self, rng=None, peak=None, direction=None, gust_sigma=None):
        self.peak = P("environment.wind_peak") if peak is None else peak
        self.h_peak = P("environment.wind_peak_alt")
        self.width = P("environment.wind_peak_width")
        self.surface = P("environment.wind_surface")
        az = math.radians(P("environment.wind_azimuth") if direction is None else direction)
        self.dir = (math.sin(az), math.cos(az))          # direction the wind blows toward
        self.sigma = P("environment.wind_gust_sigma") if gust_sigma is None else gust_sigma
        self.length = P("environment.wind_gust_length")
        self.rng = rng
        self.gust = [0.0, 0.0, 0.0]

    def mean_speed(self, h):
        if h < 0.0:
            h = 0.0
        jet = self.peak * math.exp(-0.5 * ((h - self.h_peak) / self.width) ** 2)
        base = self.surface * max(0.0, 1.0 - h / self.h_peak)
        return jet + base if h < 3.0 * self.h_peak else 0.0

    def step(self, dt, h, airspeed):
        """Advance the turbulence; intensity fades above 20 km."""
        if self.rng is None or self.sigma <= 0.0:
            return
        sig = self.sigma * max(0.0, 1.0 - h / 20000.0)
        tau = self.length / max(airspeed, 10.0)
        a = math.exp(-dt / tau)
        b = sig * math.sqrt(1.0 - a * a)
        n = self.rng.standard_normal(3)
        self.gust = [a * g + b * float(k) for g, k in zip(self.gust, n)]

    def enu(self, h):
        w = self.mean_speed(h)
        g = self.gust if h < 20000.0 else (0.0, 0.0, 0.0)
        return (w * self.dir[0] + g[0], w * self.dir[1] + g[1], 0.2 * g[2])
