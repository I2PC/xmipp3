"""Align particle images in-plane to their assigned reference orientations."""

from __future__ import annotations

import numpy as np

from .cone_grouping import Assignments


def nearestOrthogonal(matrix: np.ndarray) -> np.ndarray:
    u, _, vh = np.linalg.svd(matrix)
    return u @ vh


# Implementation by Oier Lauzirika Zarrabeitia (https://github.com/oierlauzi/factorem)
def computeInPlaneAlignmentMatrix(
    referenceMatrix3d: np.ndarray,
    rotationMatrices3d: np.ndarray,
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
    referenceMatrix3d : np.ndarray
        Reference orientation matrix or batch of matrices with shape
        ``(..., 3, 3)``.
    rotationMatrices3d : np.ndarray
        Particle orientation matrix or broadcast-compatible batch of matrices
        with shape ``(..., 3, 3)``.

    Returns
    -------
    np.ndarray
        In-plane orthogonal alignment matrices with shape ``(..., 2, 2)``.
    """
    deltaMatrices3d = referenceMatrix3d @ rotationMatrices3d.swapaxes(-2, -1)

    return nearestOrthogonal(deltaMatrices3d[..., :2, :2])


def alignToReferences(
    particleMatrices3d: np.ndarray,
    particleShifts2d: np.ndarray,
    referenceMatrices3d: np.ndarray,
    groupIndices: np.ndarray,
    symmetries: np.ndarray,
    symmetryIndices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute the in-plane alignment of particles to their assigned references.

    For each particle ``i``, ``groupIndices[i]`` identifies the reference
    orientation to which it was assigned, while ``symmetryIndices[i]``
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
    particleMatrices3d : np.ndarray
        Particle orientation matrices with shape ``(nParticles, 3, 3)``.
    particleShifts2d : np.ndarray
        Shifts encoding the translation part of the alignment matrix, shape
        ``(nParticles, 2)`` where ``particleShifts2d[:, 0]`` corresponds
        to shifts in X and ``particleShifts2d[:, 1]`` corresponds to shifts
        in Y.
    referenceMatrices3d : np.ndarray
        Reference orientation matrices with shape ``(nReferences, 3, 3)``.
    groupIndices : np.ndarray
        Integer array of shape ``(nParticles,)`` containing the selected
        reference index for each particle.
    symmetries : np.ndarray
        Symmetry rotation matrices with shape ``(nSymmetries, 3, 3)``.
        The identity must be included.
    symmetryIndices : np.ndarray
        Integer array of shape ``(nParticles,)`` containing the symmetry
        operation selected for each particle during grouping.

    Returns
    -------
    psi : np.ndarray
        Xmipp in-plane alignment angles, in radians, with shape
        ``(nParticles,)``.
    flip : np.ndarray
        Boolean array of shape ``(nParticles,)`` indicating whether the
        corresponding in-plane transformation includes a reflection.
    alignedShifts : np.ndarray
        Translation component of the new 2D affine alignment, with shape
        ``(nParticles, 2)``. If ``Q`` is the new in-plane alignment and
        ``s`` is the original centering shift, the returned shift is
        ``Q @ s``, so that the final transform is ``Q @ (x + s)``.
    """
    if len(symmetries) > 1:
        particleMatrices3d = particleMatrices3d @ symmetries[symmetryIndices]

    alignment2d = computeInPlaneAlignmentMatrix(
        referenceMatrix3d=referenceMatrices3d[groupIndices],
        rotationMatrices3d=particleMatrices3d,
    )

    alignedShifts = (alignment2d @ particleShifts2d[..., None])[..., 0]
    psi, flip = matrixToXmippPsiRadiansFlip(alignment2d)

    return psi, flip, alignedShifts


def alignAssignments(
    particleMatrices3d: np.ndarray,
    particleShifts2d: np.ndarray,
    referenceMatrices3d: np.ndarray,
    assignments: Assignments,
    symmetries: np.ndarray,
    batchSize: int = 1024,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Align each assignment from its original particle, in bounded batches.

    Returns psi in radians, boolean flips, and transformed shifts, all in
    assignment order. Repeated particles are aligned independently to each
    selected reference; an existing assignment's alignment is never reused.
    """
    if batchSize <= 0:
        raise ValueError("batch_size must be positive")

    nAssignments = len(assignments.particleIndices)
    psi = np.empty(nAssignments, dtype=float)
    flip = np.empty(nAssignments, dtype=bool)
    shifts = np.empty((nAssignments, 2), dtype=float)

    for start in range(0, nAssignments, batchSize):
        end = min(start + batchSize, nAssignments)
        particles = assignments.particleIndices[start:end]
        psi[start:end], flip[start:end], shifts[start:end] = alignToReferences(
            particleMatrices3d=particleMatrices3d[particles],
            particleShifts2d=particleShifts2d[particles],
            referenceMatrices3d=referenceMatrices3d,
            groupIndices=assignments.groupIndices[start:end],
            symmetries=symmetries,
            symmetryIndices=assignments.symmetryIndices[start:end],
        )

    return psi, flip, shifts


def matrixToXmippPsiRadiansFlip(
    matrixBatch: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert a batch of 2D orthogonal matrices to XMIPP parameters.

    Parameters
    ----------
    matrixBatch : np.ndarray
        Batch of 2D orthogonal transformation matrices with shape (..., 2, 2).

    Returns
    -------
    psi : np.ndarray
        In-plane rotation angles in radians with shape (...).
    flip : np.ndarray
        Boolean array indicating whether a reflection/flip was applied with shape (...).
    """
    flip = np.linalg.det(matrixBatch) < 0.0
    sign = np.where(flip, -1.0, 1.0)

    cosines = sign * matrixBatch[..., 0, 0]
    sines = sign * matrixBatch[..., 0, 1]

    psi = np.arctan2(sines, cosines)

    return psi, flip
