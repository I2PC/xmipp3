"""Align particle images in-plane to their assigned reference orientations."""

from __future__ import annotations

import numpy as np

from .cone_grouping import Assignments


def _nearest_orthogonal(matrix: np.ndarray) -> np.ndarray:
    u, _, vh = np.linalg.svd(matrix)
    return u @ vh


# Implementation by Oier Lauzirika Zarrabeitia (https://github.com/oierlauzi/factorem)
def compute_in_plane_alignment_matrix(
    reference_matrix_3d: np.ndarray,
    rotation_matrices_3d: np.ndarray,
) -> np.ndarray:
    """
    Compute the in-plane transformations aligning orientations to references.

    Orientation matrices follow the convention that they transform global
    coordinates into the coordinate system of the corresponding projection.
    Therefore, for a particle orientation ``E`` and reference orientation
    ``E_ref``, the relative coordinate transformation is

    ``E_ref @ E.T``.

    If both orientations have exactly the same viewing direction, the upper
    left 2x2 block of this matrix is the corresponding in-plane orthogonal
    transformation. For particles grouped only approximately with a reference,
    that block need not be exactly orthogonal, so it is projected onto the
    nearest orthogonal matrix.

    The resulting 2D transformation may have determinant -1 when the particle
    and reference viewing directions are antipodal.

    Parameters
    ----------
    reference_matrix_3d : np.ndarray
        Reference orientation matrix or batch of matrices with shape
        ``(..., 3, 3)``.
    rotation_matrices_3d : np.ndarray
        Particle orientation matrix or broadcast-compatible batch of matrices
        with shape ``(..., 3, 3)``.

    Returns
    -------
    np.ndarray
        In-plane orthogonal alignment matrices with shape ``(..., 2, 2)``.
    """
    delta_matrices_3d = reference_matrix_3d @ rotation_matrices_3d.swapaxes(-2, -1)

    return _nearest_orthogonal(delta_matrices_3d[..., :2, :2])


def align_to_references(
    particle_matrices_3d: np.ndarray,
    particle_shifts_2d: np.ndarray,
    reference_matrices_3d: np.ndarray,
    group_indices: np.ndarray,
    symmetries: np.ndarray,
    symmetry_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute the in-plane alignment of particles to their assigned references.

    For each particle ``i``, ``group_indices[i]`` identifies the reference
    orientation to which it was assigned, while ``symmetry_indices[i]``
    identifies the symmetry operation selected during grouping.

    Symmetry operations act on Xmipp orientation matrices by right
    multiplication,

    ``E_equiv = E @ S``,

    so the corresponding viewing direction transforms as ``d_equiv = d @ S``.
    The symmetry-equivalent particle orientation is first constructed and then
    aligned in-plane to the selected reference.

    A symmetry array containing a single element is assumed to represent the
    trivial C1 group and therefore to contain the identity matrix; in that
    case the matrix multiplication is skipped.

    All returned angles are in radians.

    Parameters
    ----------
    particle_matrices_3d : np.ndarray
        Particle orientation matrices with shape ``(n_particles, 3, 3)``.
    particle_shifts_2d : np.ndarray
        Shifts encoding the translation part of the alignment matrix, shape
        ``(n_particles, 2)`` where ``particle_shifts_2d[:, 0]`` corresponds
        to shifts in X and ``particle_shifts_2d[:, 1]`` corresponds to shifts
        in Y.
    reference_matrices_3d : np.ndarray
        Reference orientation matrices with shape ``(n_references, 3, 3)``.
    group_indices : np.ndarray
        Integer array of shape ``(n_particles,)`` containing the selected
        reference index for each particle.
    symmetries : np.ndarray
        Symmetry rotation matrices with shape ``(n_symmetries, 3, 3)``.
        The identity must be included.
    symmetry_indices : np.ndarray
        Integer array of shape ``(n_particles,)`` containing the symmetry
        operation selected for each particle during grouping.

    Returns
    -------
    psi : np.ndarray
        Xmipp in-plane alignment angles, in radians, with shape
        ``(n_particles,)``.
    flip : np.ndarray
        Boolean array of shape ``(n_particles,)`` indicating whether the
        corresponding in-plane transformation includes a reflection.
    aligned_shifts : np.ndarray
        Translation component of the new 2D affine alignment, with shape
        ``(n_particles, 2)``. If ``Q`` is the new in-plane alignment and
        ``s`` is the original centering shift, the returned shift is
        ``Q @ s``, so that the final transform is ``Q @ (x + s)``.
    """
    if len(symmetries) > 1:
        particle_matrices_3d = particle_matrices_3d @ symmetries[symmetry_indices]

    alignment_2d = compute_in_plane_alignment_matrix(
        reference_matrix_3d=reference_matrices_3d[group_indices],
        rotation_matrices_3d=particle_matrices_3d,
    )

    aligned_shifts = (alignment_2d @ particle_shifts_2d[..., None])[..., 0]
    psi, flip = matrix_to_xmipp_psi_radians_flip(alignment_2d)

    return psi, flip, aligned_shifts


def align_assignments(
    particle_matrices_3d: np.ndarray,
    particle_shifts_2d: np.ndarray,
    reference_matrices_3d: np.ndarray,
    assignments: Assignments,
    symmetries: np.ndarray,
    batch_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Align each assignment from its original particle, in bounded batches.

    Returns psi in radians, boolean flips, and transformed shifts, all in
    assignment order. Repeated particles are aligned independently to each
    selected reference; an existing assignment's alignment is never reused.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    n_assignments = len(assignments.particle_indices)
    psi = np.empty(n_assignments, dtype=float)
    flip = np.empty(n_assignments, dtype=bool)
    shifts = np.empty((n_assignments, 2), dtype=float)

    for start in range(0, n_assignments, batch_size):
        end = min(start + batch_size, n_assignments)
        particles = assignments.particle_indices[start:end]
        psi[start:end], flip[start:end], shifts[start:end] = align_to_references(
            particle_matrices_3d=particle_matrices_3d[particles],
            particle_shifts_2d=particle_shifts_2d[particles],
            reference_matrices_3d=reference_matrices_3d,
            group_indices=assignments.group_indices[start:end],
            symmetries=symmetries,
            symmetry_indices=assignments.symmetry_indices[start:end],
        )

    return psi, flip, shifts


def matrix_to_xmipp_psi_radians_flip(
    matrix_batch: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert a batch of 2D orthogonal matrices to XMIPP parameters.

    Parameters
    ----------
    matrix_batch : np.ndarray
        Batch of 2D orthogonal transformation matrices with shape (..., 2, 2).

    Returns
    -------
    psi : np.ndarray
        In-plane rotation angles in radians with shape (...).
    flip : np.ndarray
        Boolean array indicating whether a reflection/flip was applied with shape (...).
    """
    flip = np.linalg.det(matrix_batch) < 0.0
    sign = np.where(flip, -1.0, 1.0)

    cosines = sign * matrix_batch[..., 0, 0]
    sines = sign * matrix_batch[..., 0, 1]

    psi = np.arctan2(sines, cosines)

    return psi, flip
