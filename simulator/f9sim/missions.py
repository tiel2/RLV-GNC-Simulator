"""Mission definitions and the webcast telemetry used to validate them.

A mission fixes what differs from flight to flight: launch site and azimuth,
recovery profile and landing site, payload, booster block, upper-stage shape
and the event times read off the webcast telemetry. Applying a mission sets
the corresponding ledger overrides, so every model downstream sees the same
numbers.
"""
import json
import math
import os

import numpy as np

from . import earth as E
from .params import DATA, P


def _load():
    with open(os.path.join(DATA, "missions.json"), encoding="utf-8") as fh:
        return json.load(fh)


class Mission:
    def __init__(self, key):
        raw = _load()
        m = raw["missions"][key]
        self.key = key
        self.raw = m
        self.title = m["title"]
        self.profile = m["profile"]
        self.block = m["block"]
        self.thrust_sl_each = raw["blocks"][self.block]["thrust_sl_each"]
        self.retro_drag_factor = raw["blocks"][self.block].get("retro_drag_factor")
        self.site = raw["sites"][m["site"]]
        self.site_name = m["site"]
        self.azimuth = m["azimuth"]
        self.payload = m["payload"]
        self.upper = m["upper"]
        self.bucket = m.get("throttle_bucket")
        self.throttle = m.get("throttle", [1.0, P("mission.throttle_maxq"), 1.0])
        h = m.get("throttle_history")
        self.throttle_history = (np.array([a for a, _ in h]), np.array([b for _, b in h])) if h else None
        self.t_meco = m["meco"]
        self.boostback = m.get("boostback")
        self.entry = m.get("entry")
        self.landing_t = m.get("landing_burn")
        self.ascent_only = m.get("ascent_only", False)
        if self.profile == "rtls":
            self.lz = raw["sites"][m["landing"]]
            self.lz_name = m["landing"]
        else:
            self.lz = None
            self.lz_name = "ASDS"
            self.droneship_range = m.get("droneship_downrange", 600000.0)
        self.entry_alt = m.get("entry_alt")
        self.pitch_program = m.get("pitch_program", "gravity_turn")
        prog = m.get("attitude_program")
        if prog and self.pitch_program == "attitude":
            self.pitch_program = (np.array([a for a, _ in prog]), np.array([b for _, b in prog]))
        self.entry_dv = m.get("entry_dv")

    def apply(self):
        """Ledger overrides for this flight (block thrust)."""
        P.reset_overrides()
        ratio = P("propulsion.thrust_vac_total") / P("propulsion.thrust_sl_total")
        P.override("propulsion.thrust_sl_total", 9.0 * self.thrust_sl_each)
        P.override("propulsion.thrust_vac_total", 9.0 * self.thrust_sl_each * ratio)
        if self.retro_drag_factor:
            P.override("aerodynamics.retro_drag_factor", self.retro_drag_factor)
        if "pitch_kick" in self.raw:
            P.override("mission.pitch_kick", self.raw["pitch_kick"])

    # -- geometry ------------------------------------------------------------
    def pad_ecef(self):
        return E.site_ecef(self.site[0], self.site[1], 0.0)

    def landing_ecef(self):
        """Landing point on the ellipsoid: the LZ, or the droneship station
        down the launch azimuth."""
        if self.lz is not None:
            return E.site_ecef(self.lz[0], self.lz[1], 0.0)
        if self.droneship_range == "auto":
            return None                      # placed at the predicted impact point
        lat0, lon0 = math.radians(self.site[0]), math.radians(self.site[1])
        az = math.radians(self.azimuth)
        d = self.droneship_range / E.A
        lat = math.asin(math.sin(lat0) * math.cos(d) + math.cos(lat0) * math.sin(d) * math.cos(az))
        lon = lon0 + math.atan2(math.sin(az) * math.sin(d) * math.cos(lat0),
                                math.cos(d) - math.sin(lat0) * math.sin(lat))
        return np.array(E.geodetic_to_ecef(lat, lon, 0.0))

    # -- telemetry ------------------------------------------------------------
    def telemetry(self):
        path = os.path.join(DATA, "telemetry", self.key + "_analysed.json")
        if not os.path.exists(path):
            return None
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        return {"t": np.array(d["time"], float),
                "speed": np.array(d["velocity"], float),
                "h": np.array(d["altitude"], float) * 1e3,
                "v_up": np.array(d["velocity_y"], float),
                "v_h": np.array(d["velocity_x"], float),
                "downrange": np.array(d["downrange_distance"], float) * 1e3,
                "gamma": np.array(d["angle"], float),
                "q": np.array(d["q"], float)}


def all_missions():
    return list(_load()["missions"].keys())
