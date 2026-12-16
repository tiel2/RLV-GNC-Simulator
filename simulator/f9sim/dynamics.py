"""Equations of motion: 6-DOF rigid body with propellant slosh and bending.

State (27)
    0-2   r       position, ECI [m]
    3-5   v       velocity, ECI [m/s]
    6-9   q       attitude quaternion, body -> ECI (scalar first)
    10-12 w       body rate relative to ECI, body axes [rad/s]
    13    m_p     stage-1 propellant mass [kg]
    14-17 LOX slosh mass: lateral displacement y, z and their rates
    18-21 RP-1 slosh mass: same
    22-25 first bending mode: eta_y, eta_z and their rates (unit modal mass)
    26    m_gas   RCS nitrogen [kg]: cumulative use (unlimited) or remaining stock (finite)

Translation is that of the whole system (rigid part plus slosh masses), so
the slosh spring forces, being internal, do not enter it:

    r'' = C(q) F_ext / m + g_J2(r)

Rotation is that of the rigid part about its own centre of mass, with the
inertia from the mass model (slosh masses removed when slosh is on), the
I_dot w term of the draining stage and the jet damping of the exhaust, which
leaves with the lateral velocity of the nozzle exit (Thomson):

    I w' = M_ext + M_slosh - w x (I w) - I_dot w - mdot r_e^2 w_perp

I_dot < 0 while propellant drains, so the two variable-mass terms oppose;
jet damping, with the nozzle exit farther from the centre of mass than the
propellant, wins.

Each slosh mass is a spring-mass in its tank, the spring set by the axial
specific force (the "gravity" of an accelerating tank):

    s'' = -(k/m1) s - 2 zeta w1 s' - f_wall(x_s),   k = k' f_x

and it acts on the vehicle with the spring force at its station plus the
moment of its axial inertia force at its lateral offset. Below a small axial
specific force (coast) the liquid is assumed settled by ullage thrust and the
mode is held at rest.

Bending: eta'' + 2 zeta w_b eta' + w_b^2 eta = phi(x_g) F_lat,engines +
phi(x_fin) F_lat,fins, and the thrust follows the local slope at the gimbal.
"""
import math

from .atmosphere import viscosity
from .earth import ecef_to_geodetic
from .params import P

N_STATE = 27


class Effectors:
    """Everything the integrator holds constant over a step."""

    def __init__(self):
        self.stacked = True
        self.config = "stack"
        self.fins_deployed = False
        self.fins = [0.0, 0.0, 0.0, 0.0]
        self.slosh = False
        self.flex = False
        self.transverse_inertia_scale = 1.0
        self.contact_force = (0.0, 0.0, 0.0)      # landing-leg reaction, body axes
        self.contact_moment = (0.0, 0.0, 0.0)


class RigidBody:
    def __init__(self, earth, atmosphere, wind, mass_model, aero, cluster, rcs,
                 flex_tables=None, unlimited_rcs=False):
        self.earth = earth
        self.atm = atmosphere
        self.wind = wind
        self.mm = mass_model
        self.aero = aero
        self.cluster = cluster
        self.rcs = rcs
        self.unlimited_rcs = unlimited_rcs
        self.flex_tables = flex_tables or {}
        self.eff = Effectors()
        self.zeta_slosh = P("structures.slosh_damping")
        self.zeta_flex = P("structures.bending_damping")
        self.f_settle = 0.5
        self.s_lim = 0.5 * mass_model.geom.r_tank
        self.m_dry = mass_model.m_dry
        self.x_imu = mass_model.geom.x_imu
        self.x_exit = P("geometry.x_nozzle_exit")

    def gas_mass(self, x):
        """Nitrogen contribution used by the mass-properties model."""
        if self.unlimited_rcs:
            return self.mm.m_gas_initial
        return max(x[26], 0.0) if len(x) > 26 else self.mm.m_gas_initial

    def mass(self, m_p, m_gas=None):
        gas = self.mm.m_gas_initial if m_gas is None else m_gas
        return (self.m_dry + m_p + gas - self.mm.m_gas_initial
                + (self.mm.m_upper if self.eff.stacked else 0.0))

    def evaluate(self, t, x, need_aux=False, main_flow_limit=None, gas_flow_limit=None):
        eff = self.eff
        # actuators at this stage's time: their first-order lags are solved
        # exactly over the step (the commands are held), so the Runge-Kutta
        # stages see the thrust and gimbal they would have
        self.cluster.set_time(t)
        fs = getattr(self, "fin_source", None)
        if fs is not None:
            eff.fins = fs.fins_at(t)
        # -- attitude --------------------------------------------------------------
        q0, q1, q2, q3 = x[6], x[7], x[8], x[9]
        n = 1.0 / math.sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3)
        q0, q1, q2, q3 = q0 * n, q1 * n, q2 * n, q3 * n
        c00 = 1 - 2 * (q2 * q2 + q3 * q3); c01 = 2 * (q1 * q2 - q0 * q3); c02 = 2 * (q1 * q3 + q0 * q2)
        c10 = 2 * (q1 * q2 + q0 * q3); c11 = 1 - 2 * (q1 * q1 + q3 * q3); c12 = 2 * (q2 * q3 - q0 * q1)
        c20 = 2 * (q1 * q3 - q0 * q2); c21 = 2 * (q2 * q3 + q0 * q1); c22 = 1 - 2 * (q1 * q1 + q2 * q2)
        rx, ry, rz = x[0], x[1], x[2]
        vx, vy, vz = x[3], x[4], x[5]
        wx, wy, wz = x[10], x[11], x[12]
        m_p = x[13] if x[13] > 0.0 else 0.0
        m_gas = self.gas_mass(x)

        # -- environment -----------------------------------------------------------
        om = self.earth.omega
        ct, st = math.cos(om * t), math.sin(om * t)
        ex, ey, ez = ct * rx + st * ry, -st * rx + ct * ry, rz
        lat, lon, h = ecef_to_geodetic(ex, ey, ez)
        rho, p_amb, temp, a_snd = self.atm.state(h)
        # air-relative velocity: v - w_e x r - wind
        ax_, ay_, az_ = vx + om * ry, vy - om * rx, vz
        if rho > 1e-9:
            we, wn, wu = self.wind.enu(h)
            if we != 0.0 or wn != 0.0 or wu != 0.0:
                sl, cl, so, co = math.sin(lat), math.cos(lat), math.sin(lon), math.cos(lon)
                wxe = -so * we - sl * co * wn + cl * co * wu
                wye = co * we - sl * so * wn + cl * so * wu
                wze = cl * wn + sl * wu
                ax_ -= ct * wxe - st * wye
                ay_ -= st * wxe + ct * wye
                az_ -= wze
        ub = (c00 * ax_ + c10 * ay_ + c20 * az_,
              c01 * ax_ + c11 * ay_ + c21 * az_,
              c02 * ax_ + c12 * ay_ + c22 * az_)

        # -- mass properties ---------------------------------------------------------
        row = self.mm.lookup(m_p, eff.stacked, eff.slosh, m_gas)
        m_tot = self.mass(m_p, m_gas)
        xcg, I_r, I_p = row[2], row[3], row[4]
        I_p *= eff.transverse_inertia_scale

        # -- bending: structural rotation at the gimbal plane -----------------------
        if eff.flex:
            fl_row = self.flex_tables[eff.stacked].lookup(m_p)
            om_b, phi_g, sig_g, phi_i, sig_i, phi_f = fl_row[:6]
            slope_g = (-sig_g * x[23], sig_g * x[22])
        else:
            slope_g = (0.0, 0.0)

        # -- external forces ------------------------------------------------------------
        Fe, Me, T = self.cluster.forces(p_amb, xcg, slope_g)
        requested_flow = self.cluster.mdot()
        # A step's final partial burn is represented by its average firing
        # fraction. Scale the complete wrench, including back-pressure, with
        # the same fraction as the flow. The RK stages share this flow cap.
        available_flow = main_flow_limit if main_flow_limit is not None else (
            requested_flow if m_p > 0.0 else 0.0)
        mdot = min(requested_flow, max(available_flow, 0.0))
        firing_fraction = mdot / requested_flow if requested_flow > 0.0 else 0.0
        Fe = tuple(f * firing_fraction for f in Fe)
        Me = tuple(m * firing_fraction for m in Me)
        T *= firing_fraction
        Fx, Fy, Fz = Fe
        Mx, My, Mz = Me
        nozzle_thrusts = self.rcs.thrusts(xcg)
        requested_gas_flow = self.rcs.gas_flow(xcg, nozzle_thrusts)
        gas_flow = requested_gas_flow
        if not self.unlimited_rcs:
            available = gas_flow_limit if gas_flow_limit is not None else (
                requested_gas_flow if m_gas > 0.0 else 0.0)
            gas_flow = min(requested_gas_flow, max(available, 0.0))
        inventory_flow = 0.0 if self.unlimited_rcs else gas_flow
        gas_fraction = gas_flow / requested_gas_flow if requested_gas_flow > 0.0 else 0.0
        nozzle_thrusts = [f * gas_fraction for f in nozzle_thrusts]
        Fr, Mr = self.rcs.forces(xcg, nozzle_thrusts)
        if gas_fraction > 0.0:
            Fx += Fr[0]; Fy += Fr[1]; Fz += Fr[2]
            Mx += Mr[0]; My += Mr[1]; Mz += Mr[2]
        mach = qbar = alpha = 0.0
        Ffin = (0.0, 0.0, 0.0)
        q_aero = (0.0, 0.0)
        if rho > 1e-9:
            V = math.sqrt(ub[0] ** 2 + ub[1] ** 2 + ub[2] ** 2)
            retro_ct = 0.0
            if T > 0.0 and ub[0] < 0.0 and V > 1.0:
                retro_ct = T / (0.5 * rho * V * V * self.aero.S)
            Fa, Ma, mach, qbar, alpha = self.aero.body(
                eff.config, ub, (wx, wy, wz), xcg, rho, a_snd, viscosity(temp),
                T > 0.0 and ub[0] > 0.0, retro_ct)
            up_ = math.sqrt(ub[1] * ub[1] + ub[2] * ub[2])
            if eff.flex and up_ > 1e-9:
                # generalised force of the distributed normal force on the
                # first mode: the strip loads of the normal-force model
                # weighted by the mode shape (tabulated with the mode)
                bd = self.aero.bodies[eff.config]
                a_r = math.radians(alpha)
                nf = alpha <= 90.0
                ap = a_r if nf else math.pi - a_r
                km = 1.0 + bd.k_nose_sup * min(max(mach - 1.0, 0.0), 1.0)
                wpp, wpn = (fl_row[8], fl_row[9]) if nf else (fl_row[10], fl_row[11])
                mc = mach * math.sin(a_r)
                qa = qbar * self.aero.mult["cn"] * (
                    math.sin(2.0 * ap) * math.cos(0.5 * ap) * (km * wpp + bd.kappa_bt * wpn)
                    + bd.corr.eta(bd.fineness, mc) * bd.corr.crossflow_cd(mc) * math.sin(a_r) ** 2 * fl_row[12])
                q_aero = (-qa * ub[1] / up_, -qa * ub[2] / up_)
            Fx += Fa[0]; Fy += Fa[1]; Fz += Fa[2]
            My += Ma[1]; Mz += Ma[2]
            if eff.fins_deployed:
                Ffin, Mf = self.aero.gridfins(ub, (wx, wy, wz), xcg, rho, a_snd, eff.fins)
                Fx += Ffin[0]; Fy += Ffin[1]; Fz += Ffin[2]
                Mx += Mf[0]; My += Mf[1]; Mz += Mf[2]
        cf, cm = eff.contact_force, eff.contact_moment
        Fx += cf[0]; Fy += cf[1]; Fz += cf[2]
        Mx += cm[0]; My += cm[1]; Mz += cm[2]

        fbx, fby, fbz = Fx / m_tot, Fy / m_tot, Fz / m_tot

        # -- slosh forces on the rigid part ------------------------------------------
        slosh = None
        if eff.slosh:
            slosh = []
            settled = fbx > self.f_settle
            for k in range(2):
                m1, xs, kpa = row[5 + 3 * k], row[6 + 3 * k], row[7 + 3 * k]
                i = 14 + 4 * k
                l = xs - xcg
                if m1 <= 1.0 or not settled:
                    slosh.append((0.0, 0.0, 0.0, m1, l))
                    continue
                kk = kpa * fbx
                cc = 2.0 * self.zeta_slosh * math.sqrt(kk * m1)
                sy, sz = x[i], x[i + 1]
                # beyond about half the tank radius the free surface breaks
                # and the linear analogue no longer holds: stiffen smoothly
                sr = math.sqrt(sy * sy + sz * sz) / self.s_lim
                kk_eff = kk * (1.0 + sr ** 4)
                Fsy, Fsz = kk_eff * sy + cc * x[i + 2], kk_eff * sz + cc * x[i + 3]
                # spring force at (l, 0, 0); axial inertia force -m1 f_x at (l, sy, sz)
                My += -l * Fsz - sz * m1 * fbx
                Mz += l * Fsy + sy * m1 * fbx
                slosh.append((Fsy, Fsz, kk, m1, l))

        # -- rotation --------------------------------------------------------------------
        Ir_dot, Ip_dot = self.mm.inertia_rate(m_p, eff.stacked, mdot, eff.slosh, m_gas, inventory_flow)
        Ip_dot *= eff.transverse_inertia_scale
        if mdot > 0.0:
            # jet damping: mdot r_e^2 about the pitch/yaw axes, the nozzle
            # radii about the roll axis
            Ir_dot += self.cluster.mdot_r2() * firing_fraction
            Ip_dot += mdot * (xcg - self.x_exit) ** 2
        rcs_flux = self.rcs.angular_flux(xcg, (wx, wy, wz), nozzle_thrusts)
        wdx = (Mx - rcs_flux[0] - Ir_dot * wx) / I_r
        By = My - rcs_flux[1] - (I_r - I_p) * wz * wx - Ip_dot * wy
        Bz = Mz - rcs_flux[2] - (I_p - I_r) * wx * wy - Ip_dot * wz
        act = [k for k in range(2) if slosh is not None and slosh[k][2] > 0.0]
        if not act:
            wdy, wdz = By / I_p, Bz / I_p
        else:
            # the rotation is written about P, the centre of mass with the
            # slosh masses at rest, with an inertia that leaves them out; the
            # structure, and the tank walls with it, accelerates laterally at
            # f_P = f - sum c_i s_i'' (c_i = m1_i / m), and the slosh masses'
            # reaction on P carries sum m1 l f_P. Per lateral plane the pitch
            # (yaw) acceleration and the two slosh accelerations are then
            # coupled linearly; they are solved by elimination:
            #   s_j'' = R_j + S -/+ l_j w',  S = sum c_i s_i''
            c0 = cl_ = ml = 0.0
            Rz, Ry = [], []
            for k in act:
                Fsy, Fsz, kk, m1, l = slosh[k]
                c = m1 / m_tot
                c0 += c
                cl_ += c * l
                ml += m1 * l
                Ry.append(-Fsy / m1 - fby - wx * wy * l)
                Rz.append(-Fsz / m1 - fbz - wx * wz * l)
            cry = sum(m1c * r for m1c, r in zip([slosh[k][3] / m_tot for k in act], Ry))
            crz = sum(m1c * r for m1c, r in zip([slosh[k][3] / m_tot for k in act], Rz))
            den = I_p - ml * cl_ / (1.0 - c0)
            wdy = (By - ml * fbz + ml * crz / (1.0 - c0)) / den
            wdz = (Bz + ml * fby - ml * cry / (1.0 - c0)) / den
            Sz = (crz + wdy * cl_) / (1.0 - c0)
            Sy = (cry - wdz * cl_) / (1.0 - c0)
            sacc = {}
            for j, k in enumerate(act):
                l = slosh[k][4]
                sacc[k] = (Ry[j] + Sy - l * wdz, Rz[j] + Sz + l * wdy)

        # -- translation -------------------------------------------------------------------
        g = self.earth.gravity(rx, ry, rz)
        dx = [0.0] * N_STATE
        dx[0], dx[1], dx[2] = vx, vy, vz
        dx[3] = c00 * fbx + c01 * fby + c02 * fbz + g[0]
        dx[4] = c10 * fbx + c11 * fby + c12 * fbz + g[1]
        dx[5] = c20 * fbx + c21 * fby + c22 * fbz + g[2]
        dx[6] = 0.5 * (-q1 * wx - q2 * wy - q3 * wz)
        dx[7] = 0.5 * (q0 * wx + q2 * wz - q3 * wy)
        dx[8] = 0.5 * (q0 * wy - q1 * wz + q3 * wx)
        dx[9] = 0.5 * (q0 * wz + q1 * wy - q2 * wx)
        dx[10], dx[11], dx[12] = wdx, wdy, wdz
        dx[13] = -mdot
        dx[26] = gas_flow if self.unlimited_rcs else -gas_flow

        # -- slosh states ------------------------------------------------------------------
        if slosh is not None:
            for k, (Fsy, Fsz, kk, m1, l) in enumerate(slosh):
                i = 14 + 4 * k
                if kk > 0.0:
                    # the spring force against the specific force of the tank
                    # wall at the slosh station (solved with the rotation above)
                    dx[i], dx[i + 1] = x[i + 2], x[i + 3]
                    dx[i + 2], dx[i + 3] = sacc[k]
                else:
                    # settled-liquid assumption in coast: relax to rest
                    dx[i], dx[i + 1] = x[i + 2], x[i + 3]
                    dx[i + 2], dx[i + 3] = -2.0 * x[i + 2] - x[i], -2.0 * x[i + 3] - x[i + 1]

        # -- bending --------------------------------------------------------------------------
        if eff.flex:
            qy = phi_g * Fe[1] + phi_f * Ffin[1] + q_aero[0]
            qz = phi_g * Fe[2] + phi_f * Ffin[2] + q_aero[1]
            c2 = 2.0 * self.zeta_flex * om_b
            w2 = om_b * om_b
            dx[22], dx[23] = x[24], x[25]
            dx[24] = qy - c2 * x[24] - w2 * x[22]
            dx[25] = qz - c2 * x[25] - w2 * x[23]

        if not need_aux:
            return dx, None
        # sensor quantities at the IMU: rigid rate plus the local bending
        # rotation rate; specific force with the lever arm, the Coriolis term
        # of the centre of mass migrating through the structure (l' = -x_cg';
        # the l'' term is added by the simulator as the step change of l'),
        # and the local bending. The sensor axes turn with the local slope
        # theta = (0, -s_i eta_z, s_i eta_y), so the specific force is
        # resolved in them, f_s = f - theta x f: the axial thrust acceleration
        # leaks into the lateral axes, and the lateral into the axial, exactly
        # as much as the gyros say the frame has turned. (Leaving out the
        # axial part is not negligible: the lateral thrust that bends the
        # stage and the slope it causes always share a sign, and the product
        # integrates into metres of vertical error over a landing burn.)
        gyro = [wx, wy, wz]
        l_imu = self.x_imu - xcg
        ld = -self.mm.xcg_rates(m_p, eff.stacked, mdot, eff.slosh, m_gas, inventory_flow)[0]
        # the IMU station relative to the system centre of mass, rho = (l, d):
        # the lever along the axis, lengthening as the centre of mass
        # migrates, and a lateral offset d -- the structure moving against
        # the slosh masses (-sum m1 s / m) and the bending displacement of the
        # station (phi_i eta) -- with its rates and accelerations
        # (the coefficients m1/m and phi_i change as the propellant drains:
        # their rates enter d' and, doubled, d'')
        dy = dz = ddy = ddz = ady = adz = 0.0
        dmp = 1.0
        if slosh is not None:
            row2 = self.mm.lookup(max(m_p - dmp, 0.0), eff.stacked, eff.slosh, m_gas) if mdot > 0.0 else row
            m2 = self.mass(max(m_p - dmp, 0.0), m_gas)
            for k, (_, _, _, m1, _) in enumerate(slosh):
                i = 14 + 4 * k
                c = m1 / m_tot
                cd = -mdot * (c - row2[5 + 3 * k] / m2) / dmp if mdot > 0.0 else 0.0
                cd += m1 * inventory_flow / (m_tot * m_tot)
                dy -= c * x[i]; dz -= c * x[i + 1]
                ddy -= c * x[i + 2] + cd * x[i]; ddz -= c * x[i + 3] + cd * x[i + 1]
                ady -= c * dx[i + 2] + 2.0 * cd * x[i + 2]; adz -= c * dx[i + 3] + 2.0 * cd * x[i + 3]
        pd = sd = 0.0
        if eff.flex:
            if mdot > 0.0:
                fl2 = self.flex_tables[eff.stacked].lookup(max(m_p - dmp, 0.0))
                pd = -mdot * (phi_i - fl2[3]) / dmp
                sd = -mdot * (sig_i - fl2[4]) / dmp
            dy += phi_i * x[22]; dz += phi_i * x[23]
            ddy += phi_i * x[24] + pd * x[22]; ddz += phi_i * x[25] + pd * x[23]
            ady += phi_i * dx[24] + 2.0 * pd * x[24]; adz += phi_i * dx[25] + 2.0 * pd * x[25]
        # its specific force: f/m + w' x rho + w x (w x rho) + 2 w x rho' + rho''
        # (the axial l'' is added by the simulator as the step change of l')
        px, py, pz = l_imu, dy, dz
        vx_, vy_, vz_ = ld, ddy, ddz
        cx, cy, cz = wy * pz - wz * py, wz * px - wx * pz, wx * py - wy * px          # w x rho
        fimu = [fbx + (wdy * pz - wdz * py) + (wy * cz - wz * cy) + 2.0 * (wy * vz_ - wz * vy_),
                fby + (wdz * px - wdx * pz) + (wz * cx - wx * cz) + 2.0 * (wz * vx_ - wx * vz_) + ady,
                fbz + (wdx * py - wdy * px) + (wx * cy - wy * cx) + 2.0 * (wx * vy_ - wy * vx_) + adz]
        # gravity differs between the centre of mass and the IMU by the
        # gradient across the lever arm; the accelerometer feels the
        # difference (about 6e-5 m/s^2 at 20 m, which an unaided INS
        # integrates into metres over a flight)
        rr = math.sqrt(rx * rx + ry * ry + rz * rz)
        li = (c00 * px + c01 * py + c02 * pz, c10 * px + c11 * py + c12 * pz, c20 * px + c21 * py + c22 * pz)
        ul = (rx * li[0] + ry * li[1] + rz * li[2]) / rr
        kg = self.earth.mu / (rr * rr * rr)
        gl = (kg * (3.0 * rx / rr * ul - li[0]), kg * (3.0 * ry / rr * ul - li[1]),
              kg * (3.0 * rz / rr * ul - li[2]))
        fimu[0] -= c00 * gl[0] + c10 * gl[1] + c20 * gl[2]
        fimu[1] -= c01 * gl[0] + c11 * gl[1] + c21 * gl[2]
        fimu[2] -= c02 * gl[0] + c12 * gl[1] + c22 * gl[2]
        if eff.flex:
            # the sensor frame is turned by theta = (0, -s_i eta_z, s_i eta_y)
            # from the body: the accelerometers read R(theta)^T f, the gyros
            # the rate of the turned frame in its own axes,
            # R(theta)^T w + J_r(theta) theta', J_r = I - [theta x]/2 + ...
            ty, tz = -sig_i * x[23], sig_i * x[22]
            tdy, tdz = -sig_i * x[25] - sd * x[23], sig_i * x[24] + sd * x[22]
            th2 = ty * ty + tz * tz
            if th2 > 0.0:
                th = math.sqrt(th2)
                sa, ca = math.sin(th) / th, (1.0 - math.cos(th)) / th2
            else:
                sa, ca = 1.0, 0.5

            def rot_t(v):
                # R^T v = v - sa (theta x v) + ca theta x (theta x v)
                c1 = (ty * v[2] - tz * v[1], tz * v[0], -ty * v[0])
                c2 = (ty * c1[2] - tz * c1[1], tz * c1[0], -ty * c1[0])
                return [v[0] - sa * c1[0] + ca * c2[0], v[1] - sa * c1[1] + ca * c2[1],
                        v[2] - sa * c1[2] + ca * c2[2]]
            fimu = rot_t(fimu)
            g0_ = rot_t(gyro)
            # J_r theta' = theta' - (theta x theta') / 2 (theta x theta' is axial)
            gyro = [g0_[0] - 0.5 * (ty * tdz - tz * tdy), g0_[1] + tdy, g0_[2] + tdz]
        aux = {"t": t, "h": h, "lat": lat, "lon": lon, "rho": rho, "p": p_amb,
               "a": a_snd, "mach": mach, "qbar": qbar, "alpha": alpha,
               "thrust": T, "engine_force_b": Fe, "m": m_tot, "xcg": xcg, "I": (I_r, I_p, I_p),
               "nominal_transverse_inertia": row[4],
               "levels": [e.level * firing_fraction for e in self.cluster.engines],
               "rcs_gas_remaining": None if self.unlimited_rcs else m_gas,
               "rcs_mdot": gas_flow, "rcs_inventory_mdot": inventory_flow,
               "rcs": Mr, "rcs_thrust_n": nozzle_thrusts,
               "rcs_angular_flux": rcs_flux,
               "f_b": (fbx, fby, fbz), "wdot": (wdx, wdy, wdz),
               "gyro": tuple(gyro), "f_imu": tuple(fimu), "u_b": ub,
               "F_b": (Fx, Fy, Fz), "M_b": (Mx, My, Mz), "g": g, "mdot": mdot,
               "C": ((c00, c01, c02), (c10, c11, c12), (c20, c21, c22))}
        return dx, aux

    def step(self, t, x, dt):
        """Classical RK4 over dt.

        Returns the new state and the aux dicts at t, the two midpoint stages
        and t + dt, from which the IMU integrates its increments (Simpson).
        The last burn uses a step-averaged firing fraction so its impulse and
        mass loss use the same remaining-propellant budget. RCS nitrogen has
        an independent flow cap in finite-tank mode. Legacy 26-element
        inputs receive the initial gas state for the selected supply model."""
        if dt <= 0.0:
            raise ValueError("integration step must be positive")
        if len(x) == 26:
            x = list(x) + [0.0 if self.unlimited_rcs else self.mm.m_gas_initial]
        main_flow_limit = max(x[13], 0.0) / dt
        gas_flow_limit = self.gas_mass(x) / dt
        k1, a1 = self.evaluate(t, x, True, main_flow_limit, gas_flow_limit)
        h2 = 0.5 * dt
        x2 = [xi + h2 * ki for xi, ki in zip(x, k1)]
        k2, a2 = self.evaluate(t + h2, x2, True, main_flow_limit, gas_flow_limit)
        x3 = [xi + h2 * ki for xi, ki in zip(x, k2)]
        k3, a3 = self.evaluate(t + h2, x3, True, main_flow_limit, gas_flow_limit)
        x4 = [xi + dt * ki for xi, ki in zip(x, k3)]
        k4, a4 = self.evaluate(t + dt, x4, True, main_flow_limit, gas_flow_limit)
        d6 = dt / 6.0
        xn = [xi + d6 * (a + 2.0 * b + 2.0 * c + d)
              for xi, a, b, c, d in zip(x, k1, k2, k3, k4)]
        nq = 1.0 / math.sqrt(xn[6] ** 2 + xn[7] ** 2 + xn[8] ** 2 + xn[9] ** 2)
        if xn[6] < 0.0:
            nq = -nq
        xn[6] *= nq; xn[7] *= nq; xn[8] *= nq; xn[9] *= nq
        # Remove roundoff left by the final partial burn (less than a microgram).
        if xn[13] < 1e-9:
            xn[13] = 0.0
        if not self.unlimited_rcs and xn[26] < 1e-9:
            xn[26] = 0.0
        return xn, (a1, a2, a3, a4)
