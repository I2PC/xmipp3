"""Assign particle viewing directions to cone references."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from .symmetry import symmetry_adjusted_directions


@dataclass
class Assignments:
    """
    Particle-to-reference assignments and their matching information.

    All attributes have shape ``(m,)``, where ``m`` is the number of
    assignments. Entry ``a`` describes one particle-reference pair.
    Each pair appears at most once, using its best symmetry match.

    Nearest-reference grouping produces one assignment per particle.
    Threshold grouping can produce several; with complete coverage,
    ``m >= n_particles``.

    Attributes
    ----------
    particle_indices : np.ndarray
        Zero-based positional indices into the input particle arrays.
        These are not metadata identifiers such as ``itemId``.
    group_indices : np.ndarray
        Zero-based indices into the reference arrays.
    symmetry_indices : np.ndarray
        Zero-based indices into the symmetry array. For each assignment,
        the selected operation acts on the particle as ``E @ S``.
    angular_distances : np.ndarray
        Minimum angular distances in radians, accounting for symmetry
        and, when enabled, antipodal equivalence.
    fallback : np.ndarray
        Boolean flags identifying assignments made to the nearest
        reference because none satisfied the threshold. Always false
        in nearest-reference mode.
    """

    particle_indices: np.ndarray
    group_indices: np.ndarray
    symmetry_indices: np.ndarray
    angular_distances: np.ndarray
    fallback: np.ndarray


def _best_reference_matches(
    directions: np.ndarray,
    references_sym: np.ndarray,
    consider_mirrors: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Find the best symmetry match for each direction-reference pair.

    Parameters
    ----------
    directions : np.ndarray
        Unit directions for one batch, shape ``(batch, 3)``.
    references_sym : np.ndarray
        Symmetry-adjusted references, shape ``(n_references, n_symmetries, 3)``.
    consider_mirrors : bool
        Whether antipodal directions are treated as equivalent.

    Returns
    -------
    best_cosines : np.ndarray
        Maximum matching cosines, shape ``(batch, n_references)``.
    symmetry_indices : np.ndarray
        Selected symmetry indices with the same shape. Exact ties
        select the first symmetry in the supplied order.
    """
    # cosines is shape (batch, n_references, n_symmetries)
    cosines = np.tensordot(directions, references_sym, axes=([1], [2]))

    if not np.isfinite(cosines).all():
        raise ValueError("Matching cosines must be finite")

    if consider_mirrors:
        np.abs(cosines, out=cosines)

    symmetry_indices = np.argmax(cosines, axis=2)
    best_cosines = np.take_along_axis(cosines, symmetry_indices[..., None], axis=2)[
        ..., 0
    ]

    return best_cosines, symmetry_indices


def _minimum_covering_cosine(
    directions: np.ndarray,
    references_sym: np.ndarray,
    *,
    consider_mirrors: bool,
    batch_size: int,
) -> float:
    """Return the largest cosine cutoff that covers every direction."""
    worst_nearest_cosine = float("+inf")
    for _, _, best_cosines, _ in _iter_reference_matches(
        directions, references_sym, consider_mirrors, batch_size
    ):
        batch_worst = best_cosines.max(axis=1).min()
        worst_nearest_cosine = min(worst_nearest_cosine, batch_worst)

    return worst_nearest_cosine


def group_projection_directions(
    directions: np.ndarray,
    references: np.ndarray,
    symmetries: np.ndarray,
    consider_mirrors: bool = True,
    batch_size: int = 1024,
    *,
    mode: str = "nearest",
    angular_radius: float | None = None,
    unassigned_policy: str = "error",
) -> Assignments:
    """
    Assign directions to references under volume symmetry.

    Parameters
    ----------
    directions : np.ndarray
        Unit particle directions, shape ``(n_particles, 3)``.
    references : np.ndarray
        Unit reference directions, shape ``(n_references, 3)``.
    symmetries : np.ndarray
        Volume symmetry matrices, shape ``(n_symmetries, 3, 3)``.
        The identity must be included.
    consider_mirrors : bool, optional
        Treat antipodal directions as equivalent.
    batch_size : int, optional
        Positive number of particles processed per batch.
    mode : {"nearest", "threshold", "min-threshold"}, optional
        Select the nearest reference or all references within the radius.
        Min-threshold uses the smallest radius that covers every direction.
    angular_radius : float or None, optional
        Inclusive angular radius in radians, required only in threshold
        mode. Range: [0, pi/2] with antipodal equivalence, otherwise [0, pi].
        Membership allows a small tolerance in cosine space for round-off.
    unassigned_policy : {"error", "nearest"}, optional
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
        particles when ``unassigned_policy="error"``. Coverage failures
        report the uncovered count and percentage and suggest a covering radius.
    """
    if mode not in ("nearest", "threshold", "min-threshold"):
        raise ValueError("mode must be 'nearest', 'threshold' or 'min-threshold'")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if len(references) == 0 or len(symmetries) == 0:
        raise ValueError("At least one reference and one symmetry are required")
    if len(directions) == 0:
        raise ValueError("At least one particle is required")
    if unassigned_policy not in ("error", "nearest"):
        raise ValueError("unassigned_policy must be 'error' or 'nearest'")
    if mode == "threshold":
        max_radius = np.pi / 2 if consider_mirrors else np.pi
        if (
            angular_radius is None
            or not np.isfinite(angular_radius)
            or not 0 <= angular_radius <= max_radius
        ):
            raise ValueError(
                f"angular_radius must be finite and between 0 and {max_radius} radians"
            )
    elif angular_radius is not None or unassigned_policy != "error":
        raise ValueError("Radius and fallback options require threshold mode")

    references_sym = symmetry_adjusted_directions(references, symmetries)
    if mode == "nearest":
        return _group_to_nearest(
            directions, references_sym, consider_mirrors, batch_size
        )

    if mode == "min-threshold":
        cosine_threshold = _minimum_covering_cosine(
            directions,
            references_sym,
            consider_mirrors=consider_mirrors,
            batch_size=batch_size,
        )
        angular_radius = np.arccos(np.clip(cosine_threshold, -1.0, 1.0))
    else:
        # Allow round-off in the computed dot products at a fixed boundary.
        roundoff = 8 * np.finfo(np.float64).eps
        cosine_threshold = np.cos(angular_radius) - roundoff

    return _group_with_threshold(
        directions,
        references_sym,
        consider_mirrors,
        batch_size,
        cosine_threshold=cosine_threshold,
        angular_radius=angular_radius,
        unassigned_policy=unassigned_policy,
    )


def _iter_reference_matches(
    directions: np.ndarray,
    references_sym: np.ndarray,
    consider_mirrors: bool,
    batch_size: int,
) -> Iterator[tuple[int, int, np.ndarray, np.ndarray]]:
    """
    Iterate over directions in batches, returning for each reference the best matching
    symmetry.
    """
    for start in range(0, len(directions), batch_size):
        end = min(start + batch_size, len(directions))
        best_cosines, best_symmetries = _best_reference_matches(
            directions[start:end], references_sym, consider_mirrors
        )
        yield start, end, best_cosines, best_symmetries


# The nearest and threshold grouping approaches are based on Oier
# Lauzirika Zarrabeitia's work in Factorem
# (https://github.com/oierlauzi/factorem)
def _group_to_nearest(
    directions: np.ndarray,
    references_sym: np.ndarray,
    consider_mirrors: bool = True,
    batch_size: int = 1024,
) -> Assignments:
    """
    Assign each direction to its closest reference direction, taking underlying
    group symmetries into account.
    """
    n_particles = len(directions)

    group_indices = np.empty(n_particles, dtype=np.intp)
    symmetry_indices = np.empty(n_particles, dtype=np.intp)
    nearest_distances = np.empty(n_particles, dtype=float)

    for start, end, best_cosines, best_symmetries in _iter_reference_matches(
        directions, references_sym, consider_mirrors, batch_size
    ):
        rows = np.arange(end - start)

        selected_groups = np.argmax(best_cosines, axis=1)

        group_indices[start:end] = selected_groups
        symmetry_indices[start:end] = best_symmetries[rows, selected_groups]
        nearest_distances[start:end] = np.arccos(
            np.clip(best_cosines[rows, selected_groups], -1.0, 1.0)
        )

    return Assignments(
        particle_indices=np.arange(n_particles),
        group_indices=group_indices,
        symmetry_indices=symmetry_indices,
        angular_distances=nearest_distances,
        fallback=np.zeros(n_particles, dtype=bool),
    )


def _group_with_threshold(
    directions: np.ndarray,
    references_sym: np.ndarray,
    consider_mirrors: bool = True,
    batch_size: int = 1024,
    *,
    cosine_threshold: float,
    angular_radius: float,
    unassigned_policy: str = "error",
) -> Assignments:
    """
    Group each direction with every reference that meets the cosine cutoff.

    The angular radius is used only in the coverage error message.
    """
    n_particles = len(directions)
    chunks: list[Assignments] = []
    nearest_distances = np.empty(n_particles, dtype=float)
    uncovered = np.empty(n_particles, dtype=bool)

    for start, end, best_cosines, best_symmetries in _iter_reference_matches(
        directions, references_sym, consider_mirrors, batch_size
    ):
        rows = np.arange(end - start)
        angles = np.arccos(np.clip(best_cosines, -1.0, 1.0))

        # Save nearest distances for reporting later in case of uncovered particles
        nearest_groups = np.argmax(best_cosines, axis=1)
        nearest_distances[start:end] = angles[rows, nearest_groups]

        membership = best_cosines >= cosine_threshold
        missing = ~membership.any(axis=1)
        uncovered[start:end] = missing
        if unassigned_policy == "nearest":
            membership[rows[missing], nearest_groups[missing]] = True

        particle_rows, groups = np.nonzero(membership)
        distances = angles[particle_rows, groups]
        fallback = missing[particle_rows]

        chunks.append(
            Assignments(
                particle_indices=particle_rows + start,
                group_indices=groups,
                symmetry_indices=best_symmetries[particle_rows, groups],
                angular_distances=distances,
                fallback=fallback,
            )
        )

    if uncovered.any() and unassigned_policy == "error":
        missing_indices = np.flatnonzero(uncovered)
        # Round upwards so copying the reported radius does not under-cover.
        covering_radius = np.ceil(np.rad2deg(nearest_distances.max()))

        raise ValueError(
            f"{len(missing_indices)}/{n_particles} particles "
            f"({100 * len(missing_indices) / n_particles:.2f}%) have no reference "
            f"within the specified radius of {np.rad2deg(angular_radius):.4f} deg. "
            f"A radius of at least {covering_radius} covers this dataset "
            "with these references."
        )

    return Assignments(
        particle_indices=np.concatenate([c.particle_indices for c in chunks]),
        group_indices=np.concatenate([c.group_indices for c in chunks]),
        symmetry_indices=np.concatenate([c.symmetry_indices for c in chunks]),
        angular_distances=np.concatenate([c.angular_distances for c in chunks]),
        fallback=np.concatenate([c.fallback for c in chunks]),
    )
