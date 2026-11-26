"""Convex hull of the bounded thrust sector for the fixed-mass PDG benchmark."""

import clarabel
import numpy as np
from scipy import sparse


def solve_relaxation(moments, targets, lower, upper, cosine, iterations, budget):
    """Keep the original quadratic effort and both endpoint moment equalities.

    Eliminating the lifted magnitude sigma from norm(u) <= sigma,
    lower <= sigma <= upper, u_up >= cosine * sigma gives the two cones
    and one half-space below. The caller checks the original thrust floor.
    """
    dimension = targets.shape[1]
    count = moments.shape[1]
    identity = sparse.eye(dimension * count, format="csc")
    equality = sparse.kron(moments, sparse.eye(dimension), format="csc")
    cones = [clarabel.ZeroConeT(2 * dimension)]
    if dimension == 1:
        # Upright commands form the exact interval [lower, upper].
        bounds = sparse.vstack([identity, -identity])
        rhs = np.repeat([upper, -lower], count)
        cones.append(clarabel.NonnegativeConeT(2 * count))
    else:
        up = np.array([0., 0., 1.])
        axes = np.eye(3)
        # Clarabel uses A*x + slack = b. Each block of slack is
        # (upper, u), (u_up, cosine*u), (u_up - cosine*lower).
        block = np.vstack([np.zeros(3), -axes, -up, -cosine * axes, -up])
        bounds = sparse.kron(sparse.eye(count), block, format="csc")
        rhs = np.tile([upper, 0., 0., 0., 0., 0., 0., 0., -cosine * lower], count)
        cones.extend([clarabel.SecondOrderConeT(4), clarabel.SecondOrderConeT(4),
                      clarabel.NonnegativeConeT(1)] * count)
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_iter = iterations
    settings.max_threads = 1
    settings.time_limit = budget
    constraints = sparse.vstack([equality, bounds], format="csc")
    model = clarabel.DefaultSolver(2 * identity / count, np.zeros(identity.shape[0]),
                                   constraints, np.r_[targets.ravel(), rhs], cones, settings)
    return model.solve()
