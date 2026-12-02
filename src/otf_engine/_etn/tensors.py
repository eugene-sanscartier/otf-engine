"""Cartesian vectors and symmetric tensors as the components of an ETN tensor head.

A head outputs the components m = -l .. l of each of its l, in the basis of the real harmonics that build the
input of the ETN. The bases here are orthonormal, so a squared error over the components equals the squared
Cartesian error. Each function takes a leading batch shape.
"""

from __future__ import annotations

import numpy
from numpy import float64

_SQRT2, _SQRT3, _SQRT6 = numpy.sqrt(2.0), numpy.sqrt(3.0), numpy.sqrt(6.0)


def harmonic_vector(vector):
    """Return the l=1 components of the vectors (..., 3), (y, z, x) for m = -1, 0, 1."""
    v = numpy.asarray(vector, dtype=float64)
    components = v[..., [1, 2, 0]]
    return components


def cartesian_vector(components):
    """Return the vectors (..., 3) of the l=1 components (..., 3)."""
    c = numpy.asarray(components, dtype=float64)
    vector = c[..., [2, 0, 1]]
    return vector


def harmonic_tensor(tensor):
    """Return the l=0 and l=2 components (..., 6) of the symmetric tensors (..., 3, 3), for a head with ls [0, 2]."""
    t = numpy.asarray(tensor, dtype=float64)
    xx, yy, zz = t[..., 0, 0], t[..., 1, 1], t[..., 2, 2]
    xy, yz, xz = t[..., 0, 1], t[..., 1, 2], t[..., 0, 2]
    components = numpy.stack([(xx + yy + zz) / _SQRT3, _SQRT2 * xy, _SQRT2 * yz, (2 * zz - xx - yy) / _SQRT6, _SQRT2 * xz, (xx - yy) / _SQRT2], axis=-1)
    return components


def cartesian_tensor(components):
    """Return the symmetric tensors (..., 3, 3) of the l=0 and l=2 components (..., 6)."""
    c = numpy.asarray(components, dtype=float64)
    trace, xy, yz, z2, xz, x2y2 = (c[..., k] for k in range(6))
    xx = trace / _SQRT3 - z2 / _SQRT6 + x2y2 / _SQRT2
    yy = trace / _SQRT3 - z2 / _SQRT6 - x2y2 / _SQRT2
    zz = trace / _SQRT3 + 2 * z2 / _SQRT6
    tensor = numpy.stack([numpy.stack([xx, xy / _SQRT2, xz / _SQRT2], axis=-1),
                          numpy.stack([xy / _SQRT2, yy, yz / _SQRT2], axis=-1),
                          numpy.stack([xz / _SQRT2, yz / _SQRT2, zz], axis=-1)], axis=-2)
    return tensor
