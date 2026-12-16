"""Merlin cluster and cold-gas reaction control.

Each of the nine engines is modelled individually: its gimbal point on the
octaweb, a two-axis gimbal, and a thrust level with start-up, throttle and
shut-down dynamics. Thrust follows ambient pressure through the nozzle exit
area implied by the published sea-level / vacuum thrust pair:

    T = level * T_vac - A_e * p_amb,     mdot = level * T_vac / (g0 Isp_vac)

Engine 0 is the centre engine; 1-8 sit on a ring of radius r_e at 45 deg
spacing. The burn sets used by the booster are named after their engines:
"nine" (ascent), "three" (centre plus two opposite outer engines: boostback
and entry burns) and "one" (centre engine: landing burn).
"""
import math

from .params import P

ENGINE_SETS = {"nine": tuple(range(9)), "three": (0, 1, 5), "one": (0,), "none": ()}


class Engine:
    __slots__ = ("y", "z", "phi", "level", "cmd", "on", "t_on", "gimbal")

    def __init__(self, y, z, phi):
        self.y, self.z, self.phi = y, z, phi
        self.level = 0.0
        self.cmd = 0.0
        self.on = False
        self.t_on = 0.0
        self.gimbal = [0.0, 0.0]      # lateral thrust direction components (y, z) [rad]


class Cluster:
    def __init__(self, geom):
        self.T_vac = P("propulsion.thrust_vac_total") * 1e3 / 9.0
        self.T_sl = P("propulsion.thrust_sl_total") * 1e3 / 9.0
        self.isp_vac = P("propulsion.isp_vac")
        self.g0 = P("environment.g0")
        self.A_e = (self.T_vac - self.T_sl) / 101325.0
        self.mdot_full = self.T_vac / (self.g0 * self.isp_vac)
        self.throttle_min = P("propulsion.throttle_min")
        self.throttle_max = 1.06       # a flown booster may sit a few percent above the block rating
        self.t_start = P("propulsion.startup_time")
        self.tau_throttle = P("propulsion.throttle_tau")
        self.tau_off = P("propulsion.shutdown_tau")
        self.gimbal_max = math.radians(P("propulsion.gimbal_max"))
        self.gimbal_rate = math.radians(P("propulsion.gimbal_rate_max"))
        self.tau_gimbal = P("control.tvc_tau")
        self.x_g = geom.x_gimbal
        r = geom.r_engines
        ph0 = math.radians(P("geometry.engine_ring_phase"))
        self.engines = [Engine(0.0, 0.0, 0.0)]
        for k in range(8):
            ph = ph0 + k * math.pi / 4.0
            self.engines.append(Engine(r * math.cos(ph), r * math.sin(ph), ph))
        self.active = ()
        self.gimbal_cmd = [[0.0, 0.0] for _ in range(9)]
        self.perturb = [1.0] * 9         # per-engine thrust multiplier (dispersions)
        self.misalign = [(0.0, 0.0)] * 9 # fixed thrust misalignment [rad]
        self._t0 = None                  # start of the current integration step

    # -- commands -----------------------------------------------------------
    def command(self, engine_set, throttle, t):
        """Select the burning engines and the throttle; engines leaving the set
        shut down, engines joining it start."""
        new = ENGINE_SETS[engine_set]
        throttle = min(self.throttle_max, max(self.throttle_min, throttle)) if new else 0.0
        for i, e in enumerate(self.engines):
            if i in new:
                if not e.on:
                    e.on, e.t_on = True, t
                e.cmd = throttle
            else:
                e.on = False
                e.cmd = 0.0
        self.active = new

    def step(self, dt, t):
        """Start a step of dt from t: the levels and gimbal positions at its
        start are kept, set_time() gives them at any time inside it (the
        integrator calls it at every stage), and they are left at its end."""
        self._t0, self._h = t, dt
        self._L0 = [e.level for e in self.engines]
        self._G0 = [tuple(e.gimbal) for e in self.engines]
        self.set_time(t + dt)

    @staticmethod
    def rate_limit_exit_time(error, tau, rate):
        """Time until the servo leaves its linear ramp, positive when rate limited."""
        return (abs(error) - tau * rate) / rate

    @staticmethod
    def lag(g0, c, s, tau, rate):
        """Exact solution at time s of g' = clip((c - g)/tau, -rate, rate)."""
        d = c - g0
        s1 = Cluster.rate_limit_exit_time(d, tau, rate)
        if s1 > 0.0:
            if s <= s1:
                return g0 + math.copysign(rate * s, d)
            g0, s = c - math.copysign(tau * rate, d), s - s1
        return c + (g0 - c) * math.exp(-s / tau)

    def set_time(self, t):
        """Levels and gimbal positions at time t inside the current step:
        the start-up S-curve, the first-order throttle and shut-down lags and
        the rate-limited first-order gimbal, each solved exactly for the
        command held over the step."""
        if self._t0 is None:
            return
        s = min(max(t - self._t0, 0.0), self._h)
        for i, e in enumerate(self.engines):
            L0 = self._L0[i]
            if e.on:
                r = (t - e.t_on) / self.t_start if self.t_start > 0 else 1.0
                if r < 1.0:
                    e.level = e.cmd * (3.0 * r * r - 2.0 * r ** 3)
                elif self.t_start > 0 and self._t0 - e.t_on < self.t_start:
                    e.level = e.cmd
                else:
                    e.level = e.cmd + (L0 - e.cmd) * math.exp(-s / self.tau_throttle)
            elif L0 > 0.0:
                e.level = L0 * math.exp(-s / self.tau_off)
                if e.level < 1e-4 and s >= self._h:
                    e.level = 0.0
            else:
                e.level = 0.0
            for k in range(2):
                c = max(-self.gimbal_max, min(self.gimbal_max, self.gimbal_cmd[i][k]))
                g0 = self._G0[i][k]
                e.gimbal[k] = c if c == g0 else self.lag(g0, c, s, self.tau_gimbal, self.gimbal_rate)

    # -- forces --------------------------------------------------------------
    def thrust_each(self, p_amb, level):
        return max(0.0, level * self.T_vac - self.A_e * p_amb)

    def mdot(self):
        return sum(e.level for e in self.engines) * self.mdot_full

    def mdot_r2(self):
        """Mass flow times the squared radial distance of each nozzle (roll
        jet damping) [kg m^2/s]."""
        return sum(e.level * (e.y * e.y + e.z * e.z) for e in self.engines) * self.mdot_full

    def forces(self, p_amb, x_cg, slope_g=(0.0, 0.0)):
        """Body force and moment about the centre of mass, and total thrust.

        slope_g: structural rotation at the gimbal plane from bending (about
        y, z) -- the thrust follows the deformed structure."""
        fx = fy = fz = mx = my = mz = tsum = 0.0
        lx = self.x_g - x_cg
        for i, e in enumerate(self.engines):
            if e.level <= 0.0:
                continue
            T = self.thrust_each(p_amb, e.level) * self.perturb[i]
            if T <= 0.0:
                continue
            gy = e.gimbal[0] + self.misalign[i][0] + slope_g[1]
            gz = e.gimbal[1] + self.misalign[i][1] - slope_g[0]
            dx = math.sqrt(max(0.0, 1.0 - gy * gy - gz * gz))
            ex, ey, ez = T * dx, T * gy, T * gz
            fx += ex
            fy += ey
            fz += ez
            # r = (lx, y, z) relative to the centre of mass
            mx += e.y * ez - e.z * ey
            my += e.z * ex - lx * ez
            mz += lx * ey - e.y * ex
            tsum += T
        return (fx, fy, fz), (mx, my, mz), tsum

    def max_lateral_moment(self, p_amb, x_cg):
        """Pitch/yaw moment available from full gimbal of the burning engines."""
        T = sum(self.thrust_each(p_amb, e.level) for e in self.engines)
        return T * abs(self.x_g - x_cg) * math.sin(self.gimbal_max)


class RCS:
    """Cold-gas nitrogen thrusters near the top of the interstage.

    Positions and force directions use the body frame. Exhaust points
    opposite to force. Thrust is a continuous time-averaged value.
    """

    LAYOUTS = ("paired8", "legacy20")
    DEFAULT_LAYOUT = "legacy20"

    def __init__(self, geom, layout=DEFAULT_LAYOUT):
        if layout not in self.LAYOUTS:
            raise ValueError(f"RCS layout must be one of {', '.join(self.LAYOUTS)}")
        self.layout_name = layout
        self.F = P("propulsion.rcs_thrust") * 1e3
        self.x = geom.x_booster_top - P("propulsion.rcs_offset_from_top")
        self.r = geom.r
        self.isp = P("propulsion.rcs_isp")
        self.g0 = P("environment.g0")
        self.cmd = (0.0, 0.0, 0.0)
        self.impulse = 0.0
        self.positions, self.directions, self.names = [], [], []
        self.banks = []

        if layout == "paired8":
            # Pods at +y, +z, -y, -z. A signed tangential force at a pod
            # uses one of its two opposed nozzles.
            for pod, (dy, dz) in enumerate(((0, 1), (-1, 0), (0, -1), (1, 0)), 1):
                position = (self.x, self.r * dz, -self.r * dy)
                for sign in (1, -1):
                    self._nozzle(position, (0.0, sign * dy, sign * dz), f"pod{pod}{sign:+d}")
        else:
            self._legacy_layout()

    def _nozzle(self, position, direction, name):
        self.positions.append(position)
        self.directions.append(direction)
        self.names.append(name)
        return len(self.positions) - 1

    def _legacy_layout(self):
        self.n_pitch = P("propulsion.rcs_pairs_pitch")
        if self.n_pitch < 2 or self.n_pitch % 2 != 0:
            raise ValueError("RCS pitch/yaw banks require an even nozzle count of at least two")
        self.n_pitch = int(self.n_pitch)
        roll = []
        for sign in (1, -1):
            bank = []
            for side in (1, -1):
                bank.append(self._nozzle((self.x, side * self.r, 0.0), (0.0, 0.0, sign * side),
                                         "roll%+d-%d" % (sign, len(bank) + 1)))
            roll.append(bank)
        self.banks.append(roll)
        span = P("propulsion.rcs_pod_length")
        if not math.isfinite(span) or span < 0.0:
            raise ValueError("RCS pod length must be finite and nonnegative")
        per_pod = self.n_pitch // 2
        offsets = [span * (j / (per_pod - 1) - 0.5) if per_pod > 1 else 0.0
                   for j in range(per_pod)]
        for axis, name in ((1, "pitch"), (2, "yaw")):
            banks = []
            for sign in (1, -1):
                bank = []
                for side in (1, -1):
                    for offset in offsets:
                        position = ((self.x + offset, side * self.r, 0.0) if axis == 1
                                    else (self.x + offset, 0.0, side * self.r))
                        direction = (0.0, 0.0, -sign) if axis == 1 else (0.0, sign, 0.0)
                        bank.append(self._nozzle(position, direction,
                                                 "%s%+d-%d" % (name, sign, len(bank) + 1)))
                banks.append(bank)
            self.banks.append(banks)

    def layout(self):
        """Serializable nozzle geometry and the engineering assumption used."""
        geometry = ("Four shared pairs of opposed tangential nozzles" if self.layout_name == "paired8"
                    else "Independent roll/pitch/yaw banks")
        return {"positions": self.positions, "directions": self.directions,
                "names": self.names, "nominal_thrust_n": self.F, "layout": self.layout_name,
                "assumption": f"{geometry} with continuous average thrust; assumed geometry."}

    def limits(self, x_cg):
        """Individual axis maxima. The shared pairs couple simultaneous limits."""
        arm = abs(self.x - x_cg)
        if self.layout_name == "paired8":
            return (4.0 * self.F * self.r, 2.0 * self.F * arm, 2.0 * self.F * arm)
        return (2.0 * self.F * self.r, self.n_pitch * self.F * arm, self.n_pitch * self.F * arm)

    def thrusts(self, x_cg):
        """Allocate the moment request to nonnegative nozzle thrusts."""
        if not all(math.isfinite(demand) for demand in self.cmd):
            raise ValueError("RCS moment command must be finite")
        if self.layout_name == "paired8":
            return self._paired_thrusts(x_cg)

        forces = [0.0] * len(self.positions)
        authority = (2.0 * self.F * self.r,
                     self.n_pitch * self.F * (self.x - x_cg),
                     self.n_pitch * self.F * (self.x - x_cg))
        for axis, demand in enumerate(self.cmd):
            if demand == 0.0 or authority[axis] == 0.0:
                continue
            bank = self.banks[axis][0 if demand * authority[axis] > 0.0 else 1]
            force = self.F * min(abs(demand / authority[axis]), 1.0)
            for i in bank:
                forces[i] = force
        return forces

    def _paired_thrusts(self, x_cg):
        roll, pitch, yaw = self.cmd
        arm = self.x - x_cg
        # Opposite pods' force differences set pitch/yaw. Their force
        # sums set roll, with pitch/yaw retaining priority at saturation.
        pitch_split = max(-self.F, min(self.F, -pitch / (2.0 * arm))) if arm else 0.0
        yaw_split = max(-self.F, min(self.F, -yaw / (2.0 * arm))) if arm else 0.0
        pitch_room = self.F - abs(pitch_split)
        yaw_room = self.F - abs(yaw_split)
        roll_sum = min(abs(roll) / (2.0 * self.r), pitch_room + yaw_room)

        # A sum up to the corresponding difference's magnitude costs no
        # extra thrust. Use those intervals first, then split the excess.
        pitch_free = min(roll_sum, abs(pitch_split), pitch_room)
        yaw_free = min(roll_sum - pitch_free, abs(yaw_split), yaw_room)
        excess = roll_sum - pitch_free - yaw_free
        pitch_min = max(0.0, excess - (yaw_room - yaw_free))
        pitch_max = min(excess, pitch_room - pitch_free)
        pitch_extra = max(pitch_min, min(pitch_max, 0.5 * excess))
        pitch_center = math.copysign(pitch_free + pitch_extra, roll)
        yaw_center = math.copysign(yaw_free + excess - pitch_extra, roll)

        forces = []
        for force in (pitch_center + pitch_split, yaw_center + yaw_split,
                      pitch_center - pitch_split, yaw_center - yaw_split):
            forces.extend((min(self.F, max(force, 0.0)), min(self.F, max(-force, 0.0))))
        return forces

    def forces(self, x_cg, thrusts=None):
        """Sum delivered nozzle forces and r cross F about the current CG."""
        thrusts = self.thrusts(x_cg) if thrusts is None else thrusts
        fx = fy = fz = mx = my = mz = 0.0
        for force, position, direction in zip(thrusts, self.positions, self.directions):
            if force == 0.0:
                continue
            ex, ey, ez = (force * d for d in direction)
            x, y, z = position[0] - x_cg, position[1], position[2]
            fx += ex; fy += ey; fz += ez
            mx += y * ez - z * ey
            my += z * ex - x * ez
            mz += x * ey - y * ex
        return (fx, fy, fz), (mx, my, mz)

    def gas_flow(self, x_cg, thrusts=None):
        """Nitrogen mass flow from the sum of delivered nozzle thrusts [kg/s]."""
        thrusts = self.thrusts(x_cg) if thrusts is None else thrusts
        return sum(thrusts) / (self.isp * self.g0)

    def angular_flux(self, x_cg, rates, thrusts):
        """Angular momentum carried out by gas with the nozzle's local velocity."""
        result = [0.0, 0.0, 0.0]
        for force, position in zip(thrusts, self.positions):
            if force == 0.0:
                continue
            r = (position[0] - x_cg, position[1], position[2])
            r2 = sum(v * v for v in r)
            rw = sum(a * b for a, b in zip(r, rates))
            flow = force / (self.isp * self.g0)
            for j in range(3):
                result[j] += flow * (r2 * rates[j] - r[j] * rw)
        return tuple(result)
