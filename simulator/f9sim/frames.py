"""Quaternion algebra.

Conventions
-----------
Quaternions are scalar-first, Hamilton product. ``q`` maps body to inertial:
``v_i = rotate(q, v_b)``.

Body  x along the vehicle axis toward the nose, origin at the centre of mass;
      y, z lateral. Pitch is about y, yaw about z.
The Earth frames (ECI, ECEF, local east-north-up) live in earth.py.
"""
import numpy as np


def quat_mul(p, q):
    p0, p1, p2, p3 = p
    q0, q1, q2, q3 = q
    return np.array([p0 * q0 - p1 * q1 - p2 * q2 - p3 * q3,
                     p0 * q1 + p1 * q0 + p2 * q3 - p3 * q2,
                     p0 * q2 - p1 * q3 + p2 * q0 + p3 * q1,
                     p0 * q3 + p1 * q2 - p2 * q1 + p3 * q0])


def quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_normalize(q):
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q)
    return q if q[0] >= 0.0 else -q


def quat_to_dcm(q):
    """DCM C with v_i = C @ v_b."""
    q0, q1, q2, q3 = q
    return np.array([
        [1 - 2 * (q2 * q2 + q3 * q3), 2 * (q1 * q2 - q0 * q3), 2 * (q1 * q3 + q0 * q2)],
        [2 * (q1 * q2 + q0 * q3), 1 - 2 * (q1 * q1 + q3 * q3), 2 * (q2 * q3 - q0 * q1)],
        [2 * (q1 * q3 - q0 * q2), 2 * (q2 * q3 + q0 * q1), 1 - 2 * (q1 * q1 + q2 * q2)]])


def dcm_to_quat(C):
    tr = np.trace(C)
    if tr > 0.0:
        s = 2.0 * np.sqrt(tr + 1.0)
        q = [0.25 * s, (C[2, 1] - C[1, 2]) / s, (C[0, 2] - C[2, 0]) / s,
             (C[1, 0] - C[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(C)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * np.sqrt(1.0 + C[i, i] - C[j, j] - C[k, k])
        q = np.zeros(4)
        q[0] = (C[k, j] - C[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (C[j, i] + C[i, j]) / s
        q[1 + k] = (C[k, i] + C[i, k]) / s
    return quat_normalize(q)


def rotate(q, v):
    return quat_to_dcm(q) @ v


def rotate_inv(q, v):
    return quat_to_dcm(q).T @ v


def quat_deriv(q, w_b):
    return 0.5 * quat_mul(q, np.array([0.0, *w_b]))


def quat_exp(dtheta):
    """Quaternion of a rotation vector (used by the strapdown attitude update)."""
    a = np.linalg.norm(dtheta)
    if a < 1e-12:
        return np.array([1.0, *(0.5 * dtheta)])
    return np.array([np.cos(0.5 * a), *(np.sin(0.5 * a) * dtheta / a)])


def quat_from_axes(x_i, y_i):
    """Attitude whose body x and y axes point along x_i and (y_i made orthogonal)."""
    x = x_i / np.linalg.norm(x_i)
    y = y_i - np.dot(y_i, x) * x
    y = y / np.linalg.norm(y)
    return dcm_to_quat(np.column_stack([x, y, np.cross(x, y)]))
