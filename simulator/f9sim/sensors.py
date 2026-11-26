"""Sensor models: strapdown IMU, GNSS receiver, radar altimeter.

All measurements come from the true state only. The IMU delivers angle and
velocity increments over each 5 ms interval, integrated from the dynamics by
Simpson's rule over the RK4 stages, with the error model

    d_theta_m = (I + S_g + M_g) d_theta + b_g dt + n_g
    d_v_m     = (I + S_a + M_a) d_v     + b_a dt + n_a

b = turn-on bias + first-order Gauss-Markov in-run bias; S diagonal scale
factor; M small misalignment / non-orthogonality; n white with the angle and
velocity random walk densities. Increments are quantised with the residual
carried forward, as a real IMU's pulse counters do, and saturate at the
sensor range.

GNSS: antenna position and velocity in ECEF with white noise (vertical noisier
than horizontal by the dilution ratio), a slowly varying Gauss-Markov position
error, a fixed latency, and scheduled outages.

Radar altimeter: a wide-beam pulse altimeter tracks the leading edge of the
ground return, which comes from the nearest point of the surface inside the
beam. Over the flat landing plane that is the point straight below, so while
the nadir lies inside the beam the measured range is the antenna's height,
independent of attitude (a narrow-beam laser would instead measure the slant
range along its boresight). Noise, bias and a range-proportional scale error.
"""
import math

import numpy as np

from . import earth as E
from .params import P


def _gm_step(x, sigma, tau, dt, rng):
    a = math.exp(-dt / tau)
    return a * x + sigma * math.sqrt(1.0 - a * a) * rng.standard_normal(np.shape(x))


class IMU:
    def __init__(self, rng, grade=1.0, quantise=True, scale=None):
        """grade scales every error source (1 = LN-200S class); scale
        multiplies single sources of the truth only (the filter keeps its
        nominal tuning): keys bias, scale_factor, misalignment, noise."""
        self.rng = rng
        self.rate = P("navigation.imu_rate")
        self.dt = 1.0 / self.rate
        g0 = P("environment.g0")
        k = grade
        sc = scale or {}
        kb, ks, km, kn = (k * sc.get(n, 1.0) for n in ("bias", "scale_factor", "misalignment", "noise"))
        self.bg0 = rng.normal(0.0, kb * math.radians(P("navigation.gyro_bias") / 3600.0), 3)
        self.ba0 = rng.normal(0.0, kb * P("navigation.accel_bias") * g0, 3)
        self.sig_bg = kb * math.radians(P("navigation.gyro_bias_instability") / 3600.0)
        self.sig_ba = kb * P("navigation.accel_bias_instability") * g0
        self.tau_b = P("navigation.bias_correlation_time")
        self.bg1 = np.zeros(3)
        self.ba1 = np.zeros(3)
        self.Sg = np.diag(rng.normal(0.0, ks * P("navigation.gyro_scale_factor"), 3))
        self.Sa = np.diag(rng.normal(0.0, ks * P("navigation.accel_scale_factor"), 3))
        mis = P("navigation.imu_misalignment") * km
        self.Mg = rng.normal(0.0, mis, (3, 3)) * (1 - np.eye(3))
        self.Ma = rng.normal(0.0, mis, (3, 3)) * (1 - np.eye(3))
        self.Kg = np.eye(3) + self.Sg + self.Mg
        self.Ka = np.eye(3) + self.Sa + self.Ma
        self.arw = kn * math.radians(P("navigation.gyro_arw")) / 60.0      # rad/sqrt(s)
        self.vrw = kn * P("navigation.accel_vrw") / 60.0                   # m/s/sqrt(s)
        self.q_g = P("navigation.gyro_quantum") if quantise else 0.0
        self.q_a = P("navigation.accel_quantum") if quantise else 0.0
        self.rng_g = math.radians(P("navigation.gyro_range"))
        self.rng_a = P("navigation.accel_range") * g0
        self._res_g = np.zeros(3)
        self._res_a = np.zeros(3)

    @property
    def bias_g(self):
        return self.bg0 + self.bg1

    @property
    def bias_a(self):
        return self.ba0 + self.ba1

    def _quantise(self, x, quantum, residual):
        if quantum <= 0.0:
            return x, residual
        tot = x + residual
        out = np.round(tot / quantum) * quantum
        return out, tot - out

    def measure(self, dtheta, dv):
        """dtheta, dv: true increments over dt in body axes."""
        dt = self.dt
        self.bg1 = _gm_step(self.bg1, self.sig_bg, self.tau_b, dt, self.rng)
        self.ba1 = _gm_step(self.ba1, self.sig_ba, self.tau_b, dt, self.rng)
        w = np.clip(np.asarray(dtheta) / dt, -self.rng_g, self.rng_g) * dt
        f = np.clip(np.asarray(dv) / dt, -self.rng_a, self.rng_a) * dt
        dth = self.Kg @ w + self.bias_g * dt + self.rng.normal(0.0, self.arw * math.sqrt(dt), 3)
        dvm = self.Ka @ f + self.bias_a * dt + self.rng.normal(0.0, self.vrw * math.sqrt(dt), 3)
        dth, self._res_g = self._quantise(dth, self.q_g, self._res_g)
        dvm, self._res_a = self._quantise(dvm, self.q_a, self._res_a)
        return dth, dvm


class GNSS:
    def __init__(self, rng, earth, outages=(), sigma_scale=1.0, latency=None, corr_scale=1.0):
        """sigma_scale degrades the noise and reports it (the filter weights
        the fixes accordingly); latency and corr_scale change the truth only."""
        self.rng = rng
        self.earth = earth
        self.rate = P("navigation.gnss_rate")
        self.s_p = sigma_scale * P("navigation.gnss_pos_sigma")
        self.s_v = sigma_scale * P("navigation.gnss_vel_sigma")
        self.k_vert = P("navigation.gnss_vert_factor")
        self.s_c = corr_scale * P("navigation.gnss_corr_sigma")
        self.tau_c = P("navigation.gnss_corr_time")
        self.latency = P("navigation.gnss_latency") if latency is None else latency
        self.outages = list(outages)
        self.corr = rng.normal(0.0, self.s_c, 3)   # ENU correlated error, stationary at turn-on
        self._t_last = None
        self.lever = np.array([P("geometry.gnss_antenna"), 0.0, P("geometry.gnss_antenna_radius")])

    def available(self, t):
        return not any(a <= t < b for a, b in self.outages)

    def measure(self, t_meas, r_ant_i, v_ant_i, dt_since_last):
        """Measurement of the antenna state at t_meas (delivered later)."""
        R = self.earth.eci_to_ecef(t_meas)
        r_e = R @ r_ant_i
        v_e = R @ (v_ant_i - np.cross([0.0, 0.0, self.earth.omega], r_ant_i))
        lat, lon, _ = E.ecef_to_geodetic(*r_e)
        enu = E.enu_axes(lat, lon)
        # the slow error evolves over the time since the last fix, outages included
        dt_c = dt_since_last if self._t_last is None else max(t_meas - self._t_last, 0.0)
        self._t_last = t_meas
        self.corr = _gm_step(self.corr, self.s_c, self.tau_c, dt_c, self.rng)
        k = np.array([1.0, 1.0, self.k_vert])
        n_p = enu.T @ (self.rng.normal(0.0, self.s_p, 3) * k + self.corr * k)
        n_v = enu.T @ (self.rng.normal(0.0, self.s_v, 3) * k)
        return {"t": t_meas, "r": r_e + n_p, "v": v_e + n_v,
                "R_pos": enu.T @ np.diag((self.s_p * k) ** 2) @ enu,
                "R_vel": enu.T @ np.diag((self.s_v * k) ** 2) @ enu}


class RadarAltimeter:
    def __init__(self, rng, enabled=True, bias=None, scale_error=None):
        """bias, scale_error: fix this unit's errors instead of drawing them."""
        self.rng = rng
        self.enabled = enabled
        self.rate = P("navigation.radar_alt_rate")
        self.max_range = P("navigation.radar_alt_range")
        self.bias = rng.normal(0.0, P("navigation.radar_alt_bias"))
        self.sigma = P("navigation.radar_alt_sigma")
        self.scale = P("navigation.radar_alt_scale")
        self.half_beam = math.radians(P("navigation.radar_beam_halfangle"))
        self.x = P("geometry.x_radar")
        self.sf = rng.normal(0.0, self.scale)        # this unit's scale error
        if bias is not None:
            self.bias = bias
        if scale_error is not None:
            self.sf = scale_error

    def measure(self, h_agl, cos_tilt):
        """h_agl: height of the antenna above the landing plane; cos_tilt:
        cosine of the angle between the boresight (-x body) and the local
        down. No return while the nadir is outside the beam or out of range."""
        if not self.enabled or cos_tilt < math.cos(self.half_beam) or h_agl <= 0.0 \
                or h_agl > self.max_range:
            return None
        meas = h_agl * (1.0 + self.sf) + self.bias + self.rng.normal(0.0, self.sigma)
        return {"range": meas, "sigma": self.sigma}
