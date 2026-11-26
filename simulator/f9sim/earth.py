"""WGS-84 Earth: J2 gravity, rotation, geodetic coordinates, local frames.

ECI is the launch-epoch inertial frame: coincident with ECEF at t = 0, z along
the spin axis. Every function here is scalar Python on 3-tuples or plain
floats, because it sits inside the integrator and numpy's per-call overhead on
3-vectors costs more than the arithmetic.
"""
import math

import numpy as np

from .params import P

A = 6378137.0                       # semi-major axis [m]
F_FLAT = 1.0 / 298.257223563
B = A * (1.0 - F_FLAT)
E2 = F_FLAT * (2.0 - F_FLAT)
EP2 = E2 / (1.0 - E2)


class Earth:
    def __init__(self):
        self.mu = P("environment.mu_earth")
        self.j2 = P("environment.j2")
        self.omega = P("environment.omega_earth")
        self.radius = A

    # -- gravity -------------------------------------------------------------
    def gravity(self, x, y, z):
        """J2 gravitational acceleration in ECI (or ECEF: J2 is axisymmetric)."""
        r2 = x * x + y * y + z * z
        r = math.sqrt(r2)
        k = -self.mu / (r2 * r)
        c = 1.5 * self.j2 * (A * A / r2)
        zr2 = 5.0 * z * z / r2
        return (k * x * (1.0 + c * (1.0 - zr2)),
                k * y * (1.0 + c * (1.0 - zr2)),
                k * z * (1.0 + c * (3.0 - zr2)))

    def gravity_gradient(self, r):
        """Point-mass gravity gradient dg/dr (3x3), adequate for the filter."""
        r = np.asarray(r, float)
        n = np.linalg.norm(r)
        u = r / n
        return self.mu / n ** 3 * (3.0 * np.outer(u, u) - np.eye(3))

    # -- rotation ---------------------------------------------------------------
    def eci_to_ecef(self, t):
        c, s = math.cos(self.omega * t), math.sin(self.omega * t)
        return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])

    def ecef_to_eci_vec(self, t, r_e):
        c, s = math.cos(self.omega * t), math.sin(self.omega * t)
        return (c * r_e[0] - s * r_e[1], s * r_e[0] + c * r_e[1], r_e[2])

    def eci_to_ecef_vec(self, t, r_i):
        c, s = math.cos(self.omega * t), math.sin(self.omega * t)
        return (c * r_i[0] + s * r_i[1], -s * r_i[0] + c * r_i[1], r_i[2])

    def air_velocity(self, x, y, z, vx, vy, vz):
        """Velocity relative to the rotating atmosphere, in ECI axes."""
        w = self.omega
        return (vx + w * y, vy - w * x, vz)


# -- geodetic ---------------------------------------------------------------
def geodetic_to_ecef(lat, lon, h):
    sl, cl = math.sin(lat), math.cos(lat)
    n = A / math.sqrt(1.0 - E2 * sl * sl)
    return ((n + h) * cl * math.cos(lon), (n + h) * cl * math.sin(lon),
            (n * (1.0 - E2) + h) * sl)


def ecef_to_geodetic(x, y, z):
    """Bowring's closed form: latitude error below 1e-9 rad under 1000 km."""
    p = math.sqrt(x * x + y * y)
    lon = math.atan2(y, x)
    th = math.atan2(z * A, p * B)
    st, ct = math.sin(th), math.cos(th)
    lat = math.atan2(z + EP2 * B * st * st * st, p - E2 * A * ct * ct * ct)
    sl, cl = math.sin(lat), math.cos(lat)
    h = p * cl + z * sl - A * math.sqrt(1.0 - E2 * sl * sl)
    return lat, lon, h


def enu_axes(lat, lon):
    """Rows: east, north, up unit vectors in ECEF (geodetic up)."""
    sl, cl, so, co = math.sin(lat), math.cos(lat), math.sin(lon), math.cos(lon)
    return np.array([[-so, co, 0.0],
                     [-sl * co, -sl * so, cl],
                     [cl * co, cl * so, sl]])


def site_ecef(lat_deg, lon_deg, h=0.0):
    return np.array(geodetic_to_ecef(math.radians(lat_deg), math.radians(lon_deg), h))


def surface_distance(r1_ecef, r2_ecef):
    """Great-circle distance between the ground points below two positions."""
    a = np.asarray(r1_ecef, float)
    b = np.asarray(r2_ecef, float)
    c = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    return A * math.acos(max(-1.0, min(1.0, c)))
