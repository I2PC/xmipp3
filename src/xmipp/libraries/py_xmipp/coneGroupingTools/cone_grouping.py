"""Assign particle viewing directions to cone references."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from .symmetry import symmetryAdjustedDirections


@dataclass
class Assignments:
    """
    Particle-to-reference assignments and their matching information.

    All attributes have shape ``(m,)``, where ``m`` is the number of
    assignments. Entry ``a`` describes one particle-reference pair.
    Each pair appears at most once, using its best symmetry match.

    Nearest-reference grouping produces one assignment per particle.
    Threshold grouping can produce several; with complete coverage,
    ``m >= nParticles``.

    Attributes
    ----------
    particleIndices : np.ndarray
        Zero-based positional indices into the input particle arrays.
        These are not metadata identifiers such as ``itemId``.
    groupIndices : np.ndarray
        Zero-based indices into the reference arrays.
    symmetryIndices : np.ndarray
        Zero-based indices into the symmetry array. For each assignment,
        the selected operation acts on the particle as ``E @ S``.
    angularDistances : np.ndarray
        Minimum angular distances in radians, accounting for symmetry
        and, when enabled, antipodal equivalence.
    fallback : np.ndarray
        Boolean flags identifying assignments made to the nearest
        reference because none satisfied the threshold. Always false
        in nearest-reference mode.
    """

    particleIndices: np.ndarray
    groupIndices: np.ndarray
    symmetryIndices: np.ndarray
    angularDistances: np.ndarray
    fallback: np.ndarray


def bestReferenceMatches(
    directions: np.ndarray,
    referencesSym: np.ndarray,
    considerMirrors: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Find the best symmetry match for each direction-reference pair.

    Parameters
    ----------
    directions : np.ndarray
        Unit directions for one batch, shape ``(batch, 3)``.
    referencesSym : np.ndarray
        Symmetry-adjusted references, shape ``(nReferences, nSymmetries, 3)``.
    considerMirrors : bool
        Whether antipodal directions are treated as equivalent.

    Returns
    -------
    bestCosines : np.ndarray
        Maximum matching cosines, shape ``(batch, nReferences)``.
    symmetryIndices : np.ndarray
        Selected symmetry indices with the same shape. Exact ties
        select the first symmetry in the supplied order.
    """
    # cosines is shape (batch, nReferences, nSymmetries)
    cosines = np.tensordot(directions, referencesSym, axes=([1], [2]))

    if not np.isfinite(cosines).all():
        raise ValueError("Matching cosines must be finite")

    if considerMirrors:
        np.abs(cosines, out=cosines)

    symmetryIndices = np.argmax(cosines, axis=2)
    bestCosines = np.take_along_axis(cosines, symmetryIndices[..., None], axis=2)[
        ..., 0
    ]

    return bestCosines, symmetryIndices


def minimumCoveringCosine(
    directions: np.ndarray,
    referencesSym: np.ndarray,
    *,
    considerMirrors: bool,
    batchSize: int,
) -> float:
    """Return the largest cosine cutoff that covers every direction."""
    worstNearestCosine = float("+inf")
    for _, _, bestCosines, _ in iterReferenceMatches(
        directions, referencesSym, considerMirrors, batchSize
    ):
        batchWorst = bestCosines.max(axis=1).min()
        worstNearestCosine = min(worstNearestCosine, batchWorst)

    return worstNearestCosine


def _validateThresholdOptions(
    mode: str, angularRadius: float | None, unassignedPolicy: str, considerMirrors: bool
) -> None:
    if mode == "threshold":
        maxRadius = np.pi / 2 if considerMirrors else np.pi
        if (
            angularRadius is None
            or not np.isfinite(angularRadius)
            or not 0 <= angularRadius <= maxRadius
        ):
            raise ValueError(
                f"angular_radius must be finite and between 0 and {maxRadius} radians"
            )
    elif angularRadius is not None or unassignedPolicy != "error":
        raise ValueError("Radius and fallback options require threshold mode")


def groupProjectionDirections(
    directions: np.ndarray,
    references: np.ndarray,
    symmetries: np.ndarray,
    considerMirrors: bool = True,
    batchSize: int = 1024,
    *,
    mode: str = "nearest",
    angularRadius: float | None = None,
    unassignedPolicy: str = "error",
) -> Assignments:
    """
    Assign directions to references under volume symmetry.

    Parameters
    ----------
    directions : np.ndarray
        Unit particle directions, shape ``(nParticles, 3)``.
    references : np.ndarray
        Unit reference directions, shape ``(nReferences, 3)``.
    symmetries : np.ndarray
        Volume symmetry matrices, shape ``(nSymmetries, 3, 3)``.
        The identity must be included.
    considerMirrors : bool, optional
        Treat antipodal directions as equivalent.
    batchSize : int, optional
        Positive number of particles processed per batch.
    mode : {"nearest", "threshold", "min-threshold"}, optional
        Select the nearest reference or all references within the radius.
        Min-threshold uses the smallest radius that covers every direction.
    angularRadius : float or None, optional
        Inclusive angular radius in radians, required only in threshold
        mode. Range: [0, pi/2] with antipodal equivalence, otherwise [0, pi].
        Membership allows a small tolerance in cosine space for round-off.
    unassignedPolicy : {"error", "nearest"}, optional
        In threshold mode, fail if any particle is uncovered or assign
        uncovered particles to their nearest reference. Nondefault values
        are rejected outside threshold mode.

    Returns
    -------
    Assignments
        Flat assignments ordered by particle and then reference index.
        Each pair uses its best symmetry; exact ties select the first
        symmetry. Nearest-reference ties select the first reference.
        Indices are zero-based and angular distances are in radians.

    Raises
    ------
    ValueError
        For invalid options, nonfinite matching cosines, or uncovered
        particles when ``unassignedPolicy="error"``. Coverage failures
        report the uncovered count and percentage and suggest a covering radius.
    """
    if mode not in ("nearest", "threshold", "min-threshold"):
        raise ValueError("mode must be 'nearest', 'threshold' or 'min-threshold'")
    if batchSize <= 0:
        raise ValueError("batch_size must be positive")
    if len(references) == 0 or len(symmetries) == 0:
        raise ValueError("At least one reference and one symmetry are required")
    if len(directions) == 0:
        raise ValueError("At least one particle is required")
    if unassignedPolicy not in ("error", "nearest"):
        raise ValueError("unassigned_policy must be 'error' or 'nearest'")
    _validateThresholdOptions(mode, angularRadius, unassignedPolicy, considerMirrors)

    referencesSym = symmetryAdjustedDirections(references, symmetries)
    if mode == "nearest":
        return groupToNearest(directions, referencesSym, considerMirrors, batchSize)

    if mode == "min-threshold":
        cosineThreshold = minimumCoveringCosine(
            directions,
            referencesSym,
            considerMirrors=considerMirrors,
            batchSize=batchSize,
        )
        angularRadius = np.arccos(np.clip(cosineThreshold, -1.0, 1.0))
    else:
        # Allow round-off in the computed dot products at a fixed boundary.
        roundoff = 8 * np.finfo(np.float64).eps
        cosineThreshold = np.cos(angularRadius) - roundoff

    return groupWithThreshold(
        directions,
        referencesSym,
        considerMirrors,
        batchSize,
        cosineThreshold=cosineThreshold,
        angularRadius=angularRadius,
        unassignedPolicy=unassignedPolicy,
    )


def iterReferenceMatches(
    directions: np.ndarray,
    referencesSym: np.ndarray,
    considerMirrors: bool,
    batchSize: int,
) -> Iterator[tuple[int, int, np.ndarray, np.ndarray]]:
    """
    Iterate over directions in batches, returning for each reference the best matching
    symmetry.
    """
    for start in range(0, len(directions), batchSize):
        end = min(start + batchSize, len(directions))
        bestCosines, bestSymmetries = bestReferenceMatches(
            directions[start:end], referencesSym, considerMirrors
        )
        yield start, end, bestCosines, bestSymmetries


# The nearest and threshold grouping approaches are based on Oier
# Lauzirika Zarrabeitia's work in Factorem
# (https://github.com/oierlauzi/factorem)
def groupToNearest(
    directions: np.ndarray,
    referencesSym: np.ndarray,
    considerMirrors: bool = True,
    batchSize: int = 1024,
) -> Assignments:
    """
    Assign each direction to its closest reference direction, taking underlying
    group symmetries into account.
    """
    nParticles = len(directions)

    groupIndices = np.empty(nParticles, dtype=np.intp)
    symmetryIndices = np.empty(nParticles, dtype=np.intp)
    nearestDistances = np.empty(nParticles, dtype=float)

    for start, end, bestCosines, bestSymmetries in iterReferenceMatches(
        directions, referencesSym, considerMirrors, batchSize
    ):
        rows = np.arange(end - start)

        selectedGroups = np.argmax(bestCosines, axis=1)

        groupIndices[start:end] = selectedGroups
        symmetryIndices[start:end] = bestSymmetries[rows, selectedGroups]
        nearestDistances[start:end] = np.arccos(
            np.clip(bestCosines[rows, selectedGroups], -1.0, 1.0)
        )

    return Assignments(
        particleIndices=np.arange(nParticles),
        groupIndices=groupIndices,
        symmetryIndices=symmetryIndices,
        angularDistances=nearestDistances,
        fallback=np.zeros(nParticles, dtype=bool),
    )


def groupWithThreshold(
    directions: np.ndarray,
    referencesSym: np.ndarray,
    considerMirrors: bool = True,
    batchSize: int = 1024,
    *,
    cosineThreshold: float,
    angularRadius: float,
    unassignedPolicy: str = "error",
) -> Assignments:
    """
    Group each direction with every reference that meets the cosine cutoff.

    The angular radius is used only in the coverage error message.
    """
    nParticles = len(directions)
    chunks: list[Assignments] = []
    nearestDistances = np.empty(nParticles, dtype=float)
    uncovered = np.empty(nParticles, dtype=bool)

    for start, end, bestCosines, bestSymmetries in iterReferenceMatches(
        directions, referencesSym, considerMirrors, batchSize
    ):
        rows = np.arange(end - start)
        angles = np.arccos(np.clip(bestCosines, -1.0, 1.0))

        # Save nearest distances for reporting later in case of uncovered particles
        nearestGroups = np.argmax(bestCosines, axis=1)
        nearestDistances[start:end] = angles[rows, nearestGroups]

        membership = bestCosines >= cosineThreshold
        missing = ~membership.any(axis=1)
        uncovered[start:end] = missing
        if unassignedPolicy == "nearest":
            membership[rows[missing], nearestGroups[missing]] = True

        particleRows, groups = np.nonzero(membership)
        distances = angles[particleRows, groups]
        fallback = missing[particleRows]

        chunks.append(
            Assignments(
                particleIndices=particleRows + start,
                groupIndices=groups,
                symmetryIndices=bestSymmetries[particleRows, groups],
                angularDistances=distances,
                fallback=fallback,
            )
        )

    if uncovered.any() and unassignedPolicy == "error":
        missingIndices = np.flatnonzero(uncovered)
        # Round upwards so copying the reported radius does not under-cover.
        coveringRadius = np.ceil(np.rad2deg(nearestDistances.max()))

        raise ValueError(
            f"{len(missingIndices)}/{nParticles} particles "
            f"({100 * len(missingIndices) / nParticles:.2f}%) have no reference "
            f"within the specified radius of {np.rad2deg(angularRadius):.4f} deg. "
            f"A radius of at least {coveringRadius} covers this dataset "
            "with these references."
        )

    return Assignments(
        particleIndices=np.concatenate([c.particleIndices for c in chunks]),
        groupIndices=np.concatenate([c.groupIndices for c in chunks]),
        symmetryIndices=np.concatenate([c.symmetryIndices for c in chunks]),
        angularDistances=np.concatenate([c.angularDistances for c in chunks]),
        fallback=np.concatenate([c.fallback for c in chunks]),
    )
