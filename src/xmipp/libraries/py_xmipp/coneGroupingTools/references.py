"""Generate and deduplicate cone reference orientations."""

from __future__ import annotations

import math

import numpy as np

from .euler import EulerAngles, eulerZyzToMatrix
from .symmetry import symmetryAdjustedDirections


# Implementation by Oier Lauzirika Zarrabeitia, copied with permission
# from Factorem (https://github.com/oierlauzi/factorem).
# Docstring added by Andrés Contreras.
def sampleProjectionDirections(n: int) -> np.ndarray:
    """
    Generate approximately uniform directions over a hemisphere.

    Directions are generated using a Fibonacci (golden-angle) lattice.
    Since antipodal directions represent the same projection direction,
    only the hemisphere with z >= 0 is sampled.

    Parameters
    ----------
    n : int
        Number of directions to generate.

    Returns
    -------
    np.ndarray
        Array of shape (n, 2), where each row contains the azimuthal
        angle phi and polar angle theta, in radians.
    """
    out = np.empty((n, 2))

    K = math.pi * (3 - math.sqrt(5))
    i = np.arange(n)
    out[:, 0] = K * i

    z = np.linspace(0.0, 1.0, n)
    np.arccos(z, out=out[:, 1])

    return out


def generateReferenceOrientations(
    n: int,
) -> tuple[EulerAngles, np.ndarray]:
    """Generate reference orientations over the hemisphere with z >= 0.

    Viewing directions follow the Fibonacci sampling used by
    ``sampleProjectionDirections``. Each reference has zero psi,
    fixing the target in-plane orientation for subsequent alignment.

    Parameters
    ----------
    n : int
        Positive number of reference orientations.

    Returns
    -------
    angles : EulerAngles
        Reference Euler angles in radians, each with shape ``(n,)``.
    matrices : np.ndarray
        Xmipp orientation matrices with shape ``(n, 3, 3)``.
        Viewing directions are available as ``matrices[:, 2, :]``.
    """
    if n <= 0:
        raise ValueError("The number of references must be positive")

    spherical = sampleProjectionDirections(n)
    angles = EulerAngles(
        rot=spherical[:, 0],
        tilt=spherical[:, 1],
        psi=np.zeros(n),
    )
    return angles, eulerZyzToMatrix(angles)


def deduplicateWithSymmetry(
    directions: np.ndarray,
    symmetries: np.ndarray,
    angularDistanceThreshold: float,
    batchSize: int,
    considerMirrors: bool,
) -> np.ndarray:
    """
    Eliminate from the set of directions those that are closer than a certain
    distance threshold, taking symmetries into account.

    Directions are processed in their original order. If two references are
    equivalent, the first one is retained.

    Parameters
    ----------
    directions : np.ndarray
        Array of shape ``(n, 3)`` whose elements are vectors on the unit sphere.
    symmetries : np.ndarray
        Array of shape ``(m, 3, 3)`` whose elements are rotation matrices corresponding
        to the symmetries of the volume.
    angularDistanceThreshold : float
        Threshold in radians under which two references are considered to be equivalent.
    batchSize : int
        Batch size for processing the references when computing pairwise distances.
        The full distance matrix has shape ``(m, n, n)`` when accounting for symmetries,
        so batching can be used to reduce the memory cost of this function.
    considerMirrors : bool
        If True, antipodal (or sufficiently close to antipodal) viewing directions
        are considered equivalent.

    Returns
    -------
    np.ndarray
        Boolean mask of shape ``(n,)`` indicating which directions should be kept.
    """
    # Convert angular distance to a cosine value
    cosineThreshold = np.cos(angularDistanceThreshold)
    nReferences = len(directions)

    available = np.ones(nReferences, dtype=bool)

    symmetricReferences = symmetryAdjustedDirections(directions, symmetries)

    for i in range(nReferences):
        # An eliminated reference must not eliminate other references
        if not available[i]:
            continue

        referenceSym = symmetricReferences[i]  # (m, 3)

        # Only compare with later references to avoid self-comparison
        # and ensure first reference wins
        for start in range(i + 1, nReferences, batchSize):
            end = min(start + batchSize, nReferences)

            candidates = directions[start:end]

            # referenceSym: (m, 3)
            # candidates:    (batch, 3)
            # cosines:       (m, batch)
            cosines = referenceSym @ candidates.T

            if considerMirrors:
                np.abs(cosines, out=cosines)

            # Minimum angular distance over all equivalent orientations corresponds to
            # maximum cosine similarity
            maxCosines = np.max(cosines, axis=0)

            eliminate = maxCosines > cosineThreshold

            # Bitwise AND to ensure eliminated references stay eliminated
            available[start:end] &= ~eliminate

    return available


def minDistanceBetweenDirections(
    directions: np.ndarray, considerMirrors: bool
) -> float:
    """
    Returns the minimum angular distance between each pair of directions having
    distinct indices on the ``directions`` array.

    Parameters
    ----------
    directions : np.ndarray
        Unit direction vectors with shape ``(n, 3)``.
    considerMirrors : bool, optional
        If True, antipodal directions are considered equivalent, so the
        angular distance is computed from the absolute dot product.
        Default is False.

    Returns
    -------
    float
        Minimum angular distance, in radians, between directions at distinct
        positions in the input array. Returns ``np.inf`` for a single
        direction.
    """
    nDirections = len(directions)
    if nDirections == 1:
        return np.inf

    cosines = directions @ directions.T

    if considerMirrors:
        np.abs(cosines, out=cosines)

    np.fill_diagonal(cosines, -np.inf)  # avoid distance from a direction to itself

    maxCosine = np.max(cosines)
    maxCosine = np.clip(maxCosine, -1.0, 1.0)

    return np.arccos(maxCosine)
