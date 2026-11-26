#!/usr/bin/env python3
"""The exported f9sim flight flown again in JSBSim.

JSBSim supplies the equations of motion, the WGS-84 Earth and its rotation,
its own J2 gravity, its own 1976 standard atmosphere, geodetic position and
its own integrators; the vehicle is a point mass whose weight is set every
step. Python supplies the forces: the engine levels and gimbals, the fin and
RCS forces and the attitude are f9sim's inputs, and the thrust and body
aerodynamics are evaluated (threedof.Model) from JSBSim's altitude, air data
and velocity. The force is applied in JSBSim's local (geodetic NED) frame at
the centre of mass, so JSBSim's own attitude plays no part.

    PYTHONPATH=<jsbsim, ambiance, pymap3d> python3 xcheck/jsbsim_run.py IN.npz OUT.json [dt]
"""
import json
import math
import os
import sys
import tempfile

import jsbsim
import numpy as np
import pymap3d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from threedof import Model, dcm, segments          # noqa: E402

FT, LBF, LB = 0.3048, 4.4482216152605, 0.45359237
SLUG_FT3, PSF = 515.378818, 47.880258889

XML = """<?xml version="1.0"?>
<fdm_config name="pm" version="2.0" release="ALPHA">
 <metrics>
  <wingarea unit="FT2">1</wingarea><wingspan unit="FT">1</wingspan><chord unit="FT">1</chord>
  <location name="AERORP" unit="M"><x>0</x><y>0</y><z>0</z></location>
  <location name="EYEPOINT" unit="M"><x>0</x><y>0</y><z>0</z></location>
  <location name="VRP" unit="M"><x>0</x><y>0</y><z>0</z></location>
 </metrics>
 <mass_balance>
  <ixx unit="KG*M2">1e7</ixx><iyy unit="KG*M2">1e7</iyy><izz unit="KG*M2">1e7</izz>
  <emptywt unit="KG">0.001</emptywt>
  <location name="CG" unit="M"><x>0</x><y>0</y><z>0</z></location>
  <pointmass name="stage"><weight unit="KG">1000</weight>
   <location unit="M"><x>0</x><y>0</y><z>0</z></location></pointmass>
 </mass_balance>
 <external_reactions>
%s
 </external_reactions>
 <ground_reactions/>
 <aerodynamics><axis name="DRAG"/><axis name="SIDE"/><axis name="LIFT"/></aerodynamics>
</fdm_config>
""" % "\n".join(
    '  <force name="f%s" frame="LOCAL" unit="N"><location unit="M"><x>0</x><y>0</y><z>0</z></location>'
    '<direction><x>%d</x><y>%d</y><z>%d</z></direction></force>' % (n, *e)
    for n, e in zip("ned", ((1, 0, 0), (0, 1, 0), (0, 0, 1))))


def ned_axes(lat, lon):
    """Rows: north, east, down in ECEF (geodetic)."""
    sl, cl, so, co = math.sin(lat), math.cos(lat), math.sin(lon), math.cos(lon)
    return np.array([[-sl * co, -sl * so, cl], [-so, co, 0.0], [-cl * co, -cl * so, -sl]])


class Flight:
    def __init__(self, root, dt):
        self.root, self.dt = root, dt

    def start(self, r_e, v_e, mass):
        """A fresh JSBSim run at the ECEF state (r_e, v_e). Its initial
        position is set geodetically; the residual against the requested
        ECEF point is removed by iteration."""
        f = jsbsim.FGFDMExec(self.root, None)
        f.set_debug_level(0)
        f.load_model("pm")
        f.set_dt(self.dt)
        target = np.array(r_e)
        aim = target.copy()
        for _ in range(4):
            lat, lon, h = pymap3d.ecef2geodetic(*aim)
            f["ic/lat-geod-deg"], f["ic/long-gc-deg"], f["ic/h-sl-ft"] = lat, lon, h / FT
            N = ned_axes(*f_latlon(lat, lon))
            vn = N @ np.array(v_e)
            f["ic/vn-fps"], f["ic/ve-fps"], f["ic/vd-fps"] = vn / FT
            f["ic/psi-true-deg"] = f["ic/theta-deg"] = f["ic/phi-deg"] = 0.0
            f["inertia/pointmass-weight-lbs[0]"] = mass / LB
            f.run_ic()
            err = self.r(f) - target
            if np.linalg.norm(err) < 1e-4:
                break
            aim = aim - err
        self.f = f
        return f

    @staticmethod
    def r(f):
        return np.array([f["position/ecef-%s-ft" % c] for c in "xyz"]) * FT

    @staticmethod
    def v(f):
        return np.array([f["velocities/ecef-%s-fps" % c] for c in "xyz"]) * FT


def f_latlon(lat, lon):
    return math.radians(lat), math.radians(lon)


def sutherland(T):
    return 1.716e-5 * (T / 273.15) ** 1.5 * (273.15 + 110.4) / (T + 110.4)


def run(path_in, path_out, dt=0.001):
    d = np.load(path_in)
    M = Model(d)
    meta = M.meta
    om = M.om
    t, x0, x1 = M.t, M.x0, d["x1"]
    root = tempfile.mkdtemp()
    os.makedirs(os.path.join(root, "aircraft", "pm"))
    with open(os.path.join(root, "aircraft", "pm", "pm.xml"), "w") as fh:
        fh.write(XML)
    k0, k_sep, k_end, segs = segments(M, d)

    def to_ecef(tt, r, v):
        c, s = math.cos(om * tt), math.sin(om * tt)
        R = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
        r_e = R @ r
        return r_e, R @ v - np.cross([0.0, 0.0, om], r_e)

    fl = Flight(root, dt)
    r_e, v_e = to_ecef(t[k0], x0[k0, 0:3], x0[k0, 3:6])
    mp = x0[k0, 13]
    out_t, out_dr, out_dv = [], [], []
    res = {}
    for a, b in segs:
        stacked = bool(M.stacked[a])
        if a == k_sep:
            _, q, w = M.inputs(t[a], a)
            db = np.array([meta["sep_xcg"][1] - meta["sep_xcg"][0], 0.0, 0.0])
            c, s = math.cos(om * t[a]), math.sin(om * t[a])
            R = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
            C = dcm(q)
            r_e = r_e + R @ (C @ db)
            v_e = v_e + R @ (C @ np.cross(w, db))
        m_of = lambda mp_: meta["m_dry"] + max(mp_, 0.0) + (meta["m_upper"] if stacked else 0.0)
        f = fl.start(r_e, v_e, m_of(mp))
        tt = t[a]
        def apply(tf, mpf):
            """Set the force and weight for time tf. JSBSim integrates each
            step with the derivative it computed at the end of the previous
            one, so the force set before a step is the one at its end: the
            inputs and the mass are taken there, the air data and velocity
            from JSBSim's state one step earlier (a 1-ms lag, negligible)."""
            kf = min(max(M.step_of(tf, "left" if tf > t[a] else "right"), a), b - 1)
            u, q, w = M.inputs(tf, kf)
            lat, lon = f["position/lat-geod-rad"], f["position/long-gc-rad"]
            rho = f["atmosphere/rho-slugs_ft3"] * SLUG_FT3
            p = f["atmosphere/P-psf"] * PSF
            T = f["atmosphere/T-R"] / 1.8
            a_snd = f["atmosphere/a-fps"] * FT
            levels, gim = u[0:9], u[9:27].reshape(9, 2)
            Fb = np.zeros(3)
            thrust = 0.0
            for L, (gy, gz) in zip(levels, gim):
                if L > 0.0:
                    Ti = max(0.0, L * M.T_vac - M.A_e * p)
                    Fb += Ti * np.array([math.sqrt(max(0.0, 1.0 - gy * gy - gz * gz)), gy, gz])
                    thrust += Ti
            Fb += u[27:30] + u[30:33]
            c, s = math.cos(om * tf), math.sin(om * tf)
            R = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
            C = dcm(q)
            if rho > 1e-9:
                ub = C.T @ (R.T @ Flight.v(f))          # air-relative, body axes
                V = float(np.linalg.norm(ub))
                retro = thrust / (0.5 * rho * V * V * M.S) if thrust > 0 and ub[0] < 0 and V > 1 else 0.0
                Fb += M.aero("stack" if stacked else "booster", ub, w, u[33], rho, a_snd,
                             sutherland(T), thrust > 0 and ub[0] > 0, retro)
            Fn = ned_axes(lat, lon) @ (R @ (C @ Fb))
            f["external_reactions/fn/magnitude"] = Fn[0] / LBF
            f["external_reactions/fe/magnitude"] = Fn[1] / LBF
            f["external_reactions/fd/magnitude"] = Fn[2] / LBF
            f["inertia/pointmass-weight-lbs[0]"] = m_of(mpf) / LB
            return float(np.sum(levels)) * M.mdot_full if mpf > 0.0 else 0.0

        # the initial derivative, with the force in place
        mdot = apply(tt, mp)
        f.run_ic()
        # whole steps of f9sim's 5 ms (dt must divide it), counted, not summed
        per = int(round(0.005 / dt))
        assert abs(per * dt - 0.005) < 1e-12, "dt must divide 5 ms"
        n_steps = (b if b < len(t) else len(t) - 1) - a
        for i in range(n_steps * per):
            # propellant over the step by the trapezoid (the end's flow is
            # evaluated with the end's propellant, which it barely depends on)
            mdot2 = apply(tt + dt, mp - dt * mdot)
            mp_next = mp - 0.5 * dt * (mdot + mdot2)
            mdot2 = apply(tt + dt, mp_next)
            f.run()
            mp, mdot = mp_next, mdot2
            tt = t[a] + (i + 1) * dt
            # compare at the step starts f9sim logged
            if (i + 1) % per == 0 and ((i + 1) // per) % 200 == 0 and a + (i + 1) // per < b:
                j = a + (i + 1) // per
                re_, ve_ = to_ecef(t[j], x0[j, 0:3], x0[j, 3:6])
                out_t.append(float(t[j]))
                out_dr.append(float(np.linalg.norm(Flight.r(f) - re_)))
                out_dv.append(float(np.linalg.norm(Flight.v(f) - ve_)))
        r_e, v_e = Flight.r(f), Flight.v(f)
        kk = b - 1 if b < len(t) else len(t) - 1
        rr, vv = to_ecef(t[kk] + d["dt"][kk], x1[kk, 0:3], x1[kk, 3:6])
        key = "sep" if b == k_sep else "end"
        res["dr_" + key] = float(np.linalg.norm(r_e - rr))
        res["dv_" + key] = float(np.linalg.norm(v_e - vv))
    res.update(t=out_t, dr=out_dr, dv=out_dv, dt=dt, dr_max=max(out_dr + [res["dr_end"]]),
               dv_max=max(out_dv + [res["dv_end"]]))
    with open(path_out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, list)}, indent=1))


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 0.001)
