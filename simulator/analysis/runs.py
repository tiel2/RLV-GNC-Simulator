"""Flight configuration records and simulation history extraction."""
import math

import numpy as np

DOUBLE = ("x", "r_imu", "v_imu", "nav_r", "nav_v")


def job(name, key, keep="full", seed=0, disperse=False, closure=False, **cfg):
    return {"name": name, "key": key, "keep": keep, "seed": seed, "disperse": disperse,
            "closure": closure, "cfg": cfg}


def extract(res, keep):
    sim = res.sim
    sm = res.summary()
    out = {"summary": sm, "fm_events": res.fm_events, "events": res.events, "outcome": res.outcome}
    if keep == "end":
        out["x_end"] = res.x[-1].tolist()
        out["t_end"] = float(res.t[-1])
        return out
    om = np.array([0.0, 0.0, sim.earth.omega])
    t = res.t
    # Earth-relative kinematics and the position in the landing target's frame
    p_tgt, v_rel, gam = [], [], []
    for ti, xi in zip(t, res.x):
        R = sim.earth.eci_to_ecef(ti)
        re = R @ xi[0:3]
        p_tgt.append(sim.fm.target_enu @ (re - sim.fm.target_ecef))
        ve = R @ (xi[3:6] - np.cross(om, xi[0:3]))
        v_rel.append(np.linalg.norm(ve))
        gam.append(math.degrees(math.asin(max(-1.0, min(1.0, ve @ re / (np.linalg.norm(ve) * np.linalg.norm(re) + 1e-9))))))
    pad = sim.mission.pad_ecef()
    from f9sim import earth as E
    rng = [E.surface_distance(sim.earth.eci_to_ecef(ti) @ xi[0:3], pad) for ti, xi in zip(t, res.x)]
    derived = {"p_tgt": np.array(p_tgt), "v_rel": np.array(v_rel), "gamma": np.array(gam),
               "downrange": np.array(rng)}
    nis = {}
    for tt, kind, v, n in res.nis:
        nis.setdefault(kind, []).append((tt, v, n))
    out["nis"] = {k: np.array(v) for k, v in nis.items()}
    out["rejected"] = res.rejected
    out["rescues"] = res.rescues
    out["contact_t"] = res.contact_t
    out["align_end"] = res.align_log[-1] if res.align_log else None
    if keep == "light":
        idx = np.unique(np.searchsorted(t, np.arange(t[0], t[-1], 1.0)))
        idx = np.union1d(idx, np.arange(max(0, len(t) - 40), len(t)))
        out["series"] = {k: np.asarray(getattr(res, k))[idx] for k in
                         ("t", "h", "nav_err", "nav_sig9", "nees", "qbar", "alpha", "throttle")}
        out["series"]["mode"] = [res.mode[i] for i in idx]
        for k in ("p_tgt", "downrange", "v_rel"):
            out["series"][k] = derived[k][idx]
        return out
    out["series"] = {}
    for k in res.SCALARS + res.VECTORS:
        a = np.asarray(getattr(res, k))
        out["series"][k] = a if k in DOUBLE else a.astype(np.float32)
    out["series"]["mode"] = list(res.mode)
    out["series"].update(derived)
    out["align_log"] = res.align_log
    out["rcs_gas"] = res.rcs_gas
    out["rcs_nozzles"] = sim.rcs.layout()
    out["target_enu"] = sim.fm.target_enu
    return out
