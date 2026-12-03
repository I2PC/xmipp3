"""Generate and deduplicate cone reference orientations."""

from __future__ import annotations

import math

import numpy as np

from .euler import EulerAngles, euler_zyz_to_matrix
from .symmetry import symmetry_adjusted_directions


# Implementation by Oier Lauzirika Zarrabeitia, copied with permission
# from Factorem (https://github.com/oierlauzi/factorem).
# Docstring added by Andrés Contreras.
def sample_projection_directions(n: int) -> np.ndarray:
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


def generate_reference_orientations(
    n: int,
) -> tuple[EulerAngles, np.ndarray]:
    """Generate reference orientations over the hemisphere with z >= 0.

    Viewing directions follow the Fibonacci sampling used by
    ``sample_projection_directions``. Each reference has zero psi,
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

    spherical = sample_projection_directions(n)
    angles = EulerAngles(
        rot=spherical[:, 0],
        tilt=spherical[:, 1],
        psi=np.zeros(n),
    )
    return angles, euler_zyz_to_matrix(angles)


def deduplicate_with_symmetry(
    directions: np.ndarray,
    symmetries: np.ndarray,
    angular_distance_threshold: float,
    batch_size: int,
    consider_mirrors: bool,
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
    angular_distance_threshold : float
        Threshold in radians under which two references are considered to be equivalent.
    batch_size : int
        Batch size for processing the references when computing pairwise distances.
        The full distance matrix has shape ``(m, n, n)`` when accounting for symmetries,
        so batching can be used to reduce the memory cost of this function.
    consider_mirrors : bool
        If True, antipodal (or sufficiently close to antipodal) viewing directions
        are considered equivalent.

    Returns
    -------
    np.ndarray
        Boolean mask of shape ``(n,)`` indicating which directions should be kept.
    """
    # Convert angular distance to a cosine value
    cosine_threshold = np.cos(angular_distance_threshold)
    n_references = len(directions)

    available = np.ones(n_references, dtype=bool)

    symmetric_references = symmetry_adjusted_directions(directions, symmetries)

    for i in range(n_references):
        # An eliminated reference must not eliminate other references
        if not available[i]:
            continue

        reference_sym = symmetric_references[i]  # (m, 3)

        # Only compare with later references to avoid self-comparison
        # and ensure first reference wins
        for start in range(i + 1, n_references, batch_size):
            end = min(start + batch_size, n_references)

            candidates = directions[start:end]

            # reference_sym: (m, 3)
            # candidates:    (batch, 3)
            # cosines:       (m, batch)
            cosines = reference_sym @ candidates.T

            if consider_mirrors:
                np.abs(cosines, out=cosines)

            # Minimum angular distance over all equivalent orientations corresponds to
            # maximum cosine similarity
            max_cosines = np.max(cosines, axis=0)

            eliminate = max_cosines > cosine_threshold

            # Bitwise AND to ensure eliminated references stay eliminated
            available[start:end] &= ~eliminate

    return available


def min_distance_between_directions(
    directions: np.ndarray, consider_mirrors: bool
) -> float:
    """
    Returns the minimum angular distance between each pair of directions having
    distinct indices on the ``directions`` array.

    Parameters
    ----------
    directions : np.ndarray
        Unit direction vectors with shape ``(n, 3)``.
    consider_mirrors : bool, optional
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
    n_directions = len(directions)
    if n_directions == 1:
        return np.inf

    cosines = directions @ directions.T

    if consider_mirrors:
        np.abs(cosines, out=cosines)

    np.fill_diagonal(cosines, -np.inf)  # avoid distance from a direction to itself

    max_cosine = np.max(cosines)
    max_cosine = np.clip(max_cosine, -1.0, 1.0)

    return np.arccos(max_cosine)
