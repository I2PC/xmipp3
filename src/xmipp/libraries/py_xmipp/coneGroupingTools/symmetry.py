"""Generate proper rotations in the Xmipp symmetry coordinate conventions."""

from __future__ import annotations

import re

import numpy as np

SUPPORTED_SYMMETRIES = "Cn and Dn (n >= 1), T, O, I, and I1–I4"
_GOLDEN_RATIO = (1 + np.sqrt(5)) / 2
_SHORT = 1 / np.hypot(1, _GOLDEN_RATIO)
_LONG = _GOLDEN_RATIO * _SHORT
_X = (1, 0, 0)
_Z = (0, 0, 1)


def generateCnMatrices(n: int) -> np.ndarray:
    """Return the cyclic rotations about Z."""
    angles = np.arange(n) * (2 * np.pi / n)
    cosine, sine = np.cos(angles), np.sin(angles)
    rotations = np.zeros((n, 3, 3))
    rotations[:, 0, 0] = rotations[:, 1, 1] = cosine
    rotations[:, 1, 0] = sine
    rotations[:, 0, 1] = -sine
    rotations[:, 2, 2] = 1
    return rotations


def generateDnMatrices(n: int) -> np.ndarray:
    """Extend the cyclic group with a half-turn about X."""
    cyclic = generateCnMatrices(n)
    halfTurn = np.diag([1, -1, -1])
    return np.concatenate([cyclic, halfTurn @ cyclic])


def rotation(axis: tuple[float, float, float], fold: int) -> np.ndarray:
    """Build a single rotation by 2π/fold using Rodrigues' formula."""
    axisVector = np.asarray(axis, dtype=np.float64)
    axisVector /= np.linalg.norm(axisVector)
    x, y, z = axisVector
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    angle = 2 * np.pi / fold
    cosine, sine = np.cos(angle), np.sin(angle)
    return (
        cosine * np.eye(3)
        + sine * cross
        + (1 - cosine) * np.outer(axisVector, axisVector)
    )


def generateGroup(size: int, first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Expand products of the two generators in discovery order."""
    rotations = np.empty((size, 3, 3))
    rotations[0] = np.eye(3)
    count = 1
    for i in range(size):
        if i == count:
            raise RuntimeError(
                f"Symmetry generators produced {count} rotations, expected {size}."
            )
        for generator in (first, second):
            candidate = rotations[i] @ generator
            # Merge round-off copies of the same rotation.
            differences = np.max(np.abs(rotations[:count] - candidate), axis=(1, 2))
            if np.any(differences <= 1e-10):
                continue
            if count == size:
                raise RuntimeError(
                    f"Symmetry generators produced more than {size} rotations."
                )
            rotations[count] = candidate
            count += 1
    return rotations


# Axes follow XmippCore's fillSymmetryClass definitions. Use their analytic
# coordinates so products close without the error from rounded axis literals.
def generateTMatrices() -> np.ndarray:
    return generateGroup(12, rotation(_Z, 3), rotation((0, np.sqrt(2), 1), 2))


def generateOMatrices() -> np.ndarray:
    return generateGroup(24, rotation((1, 1, 1), 3), rotation(_Z, 4))


def generateI1Matrices() -> np.ndarray:
    return generateGroup(60, rotation(_X, 2), rotation((_LONG, 0, -_SHORT), 5))


def generateI2Matrices() -> np.ndarray:
    return generateGroup(60, rotation(_Z, 2), rotation((_SHORT, 0, _LONG), 5))


def generateI3Matrices() -> np.ndarray:
    return generateGroup(60, rotation((-_SHORT, 0, _LONG), 2), rotation(_Z, 5))


def generateI4Matrices() -> np.ndarray:
    return generateGroup(60, rotation((_SHORT, 0, _LONG), 2), rotation((2, 0, 1), 5))


_POLYHEDRAL_GENERATORS = {
    "T": generateTMatrices,
    "O": generateOMatrices,
    "I": generateI2Matrices,
    "I1": generateI1Matrices,
    "I2": generateI2Matrices,
    "I3": generateI3Matrices,
    "I4": generateI4Matrices,
}


def parseSymmetryGroupString(sym: str | None) -> tuple[str, int | None]:
    """Return the normalized group and its order for cyclic or dihedral groups."""
    symbol = "C1" if sym is None else sym.strip().upper()
    if symbol in _POLYHEDRAL_GENERATORS:
        return symbol, None

    match = re.fullmatch(r"([CD])(\d+)", symbol, flags=re.ASCII)
    if match and (order := int(match[2])) > 0:
        return match[1], order

    raise ValueError(
        f"Unsupported symmetry group {sym!r}. Supported groups are {SUPPORTED_SYMMETRIES}."
    )


def generateSymmetries(sym: str | None) -> np.ndarray:
    """Return the right-hand rotations for E @ S, with identity first."""
    group, order = parseSymmetryGroupString(sym)
    if order is None:
        return _POLYHEDRAL_GENERATORS[group]()
    if group == "C":
        return generateCnMatrices(order)
    return generateDnMatrices(order)


def symmetryAdjustedDirections(
    directions: np.ndarray,
    symmetries: np.ndarray,
) -> np.ndarray:
    """Return ``r @ S.T`` with shape ``(nDirections, nSymmetries, 3)``.

    Comparing a query direction ``d`` with ``r @ S.T`` is equivalent to
    comparing the symmetry-equivalent direction ``d @ S`` with ``r``.
    """
    return np.tensordot(directions, symmetries, axes=([1], [2]))
