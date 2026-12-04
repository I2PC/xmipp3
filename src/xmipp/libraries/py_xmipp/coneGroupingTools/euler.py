"""Convert Xmipp ZYZ Euler angles to orientation matrices."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class EulerAngles:
    """
    Euler angles in radians, stored in equally shaped arrays.

    Attributes
    ----------
    rot : np.ndarray
        Rotation about the initial Z axis.
    tilt : np.ndarray
        Rotation about the intermediate Y axis.
    psi : np.ndarray
        In-plane rotation about the final Z axis.
    """

    rot: np.ndarray
    tilt: np.ndarray
    psi: np.ndarray

    def __getitem__(self, index) -> EulerAngles:
        """Apply the same selection to all three angle arrays."""
        return EulerAngles(
            rot=self.rot[index],
            tilt=self.tilt[index],
            psi=self.psi[index],
        )


# Adapted from Oier Lauzirika Zarrabeitia's implementation in Factorem
# (https://github.com/oierlauzi/factorem) to accept an EulerAngles object.
def euler_zyz_to_matrix(
    angles: EulerAngles, out: np.ndarray | None = None
) -> np.ndarray:
    """
    Convert ZYZ Euler angles to rotation matrices. Input angles are given in
    radians and may have any broadcast-compatible shapes.

    The returned matrix ``E`` follows the Xmipp orientation convention.
    It maps coordinates from the global reference frame to the projection
    reference frame. The viewing direction is

    ``E[..., 2, :] = (sin(tilt) cos(rot),
                    sin(tilt) sin(rot),
                    cos(tilt))``.

    Equivalent orientations under a volume symmetry ``S`` are represented by
    right multiplication, ``E @ S``.

    Parameters
    ----------
    angles : EulerAngles
        Euler angles in radians.
    out : np.ndarray, optional
        Array in which to store the resulting matrices. It must have
        shape ``broadcast_shape + (3, 3)`` and the same dtype as ``rot``.

    Returns
    -------
    np.ndarray
        Rotation matrices with shape ``broadcast_shape + (3, 3)``.

    Notes
    -----
    With the convention used by this implementation, the projection direction is
    given by the third row of the rotation matrix. This can be extracted by
    doing ``euler_zyz_to_matrix(...)[..., 2, :]``.
    """
    rot = angles.rot
    tilt = angles.tilt
    psi = angles.psi

    # Create the output
    batch_shape = np.broadcast_shapes(rot.shape, tilt.shape, psi.shape)
    result_shape = batch_shape + (3, 3)
    dtype = angles.rot.dtype

    if out is None:
        out = np.empty(result_shape, dtype=dtype)
    elif out.shape != result_shape or out.dtype != dtype:
        raise RuntimeError("Invalid output array was provided")

    ai = rot
    aj = tilt
    ak = psi

    # Obtain sin and cos of the angles
    ci = np.cos(ai)
    si = np.sin(ai)
    cj = np.cos(aj)
    sj = np.sin(aj)
    ck = np.cos(ak)
    sk = np.sin(ak)

    # Obtain the combinations
    cc = cj * ci
    cs = cj * si
    sc = sj * ci
    ss = sj * si

    # Build the matrix
    out[..., 0, 0] = ck * cc - sk * si
    out[..., 0, 1] = ck * cs + sk * ci
    out[..., 0, 2] = -ck * sj
    out[..., 1, 0] = -sk * cc - ck * si
    out[..., 1, 1] = -sk * cs + ck * ci
    out[..., 1, 2] = sk * sj
    out[..., 2, 0] = sc
    out[..., 2, 1] = ss
    out[..., 2, 2] = cj

    return out
