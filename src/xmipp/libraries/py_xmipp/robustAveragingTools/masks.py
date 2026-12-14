
import numpy as np


def createCircularMask(imageShape: tuple[int, int], radius: float) -> np.ndarray:
    """Create a circular mask centered in the image.

    Parameters
    ----------
    imageShape : Tuple[int, int]
        Shape of the image as (height, width).
    radius : float
        Radius of the circle in pixels.

    Returns
    -------
    np.ndarray
        Boolean array of shape (height, width) where True values fall
        within or on the circle boundary.
    """
    h, w = imageShape
    center = (w // 2, h // 2)
    y, x = np.ogrid[:h, :w]
    dist = (x - center[0]) ** 2 + (y - center[1]) ** 2
    return dist <= radius**2


### ===================
### Fourier space masks
### ===================


def cutoffToPixels(
    cutoff: float,
    imageShape: tuple[int, int],
    unit: str = "pixels",
    pixelSize: float | None = None,
) -> float:
    """Convert a frequency cutoff to pixels (radius in frequency space).

    Parameters
    ----------
    cutoff : float
        Cutoff value expressed in ``unit``.
    imageShape : tuple[int, int]
        Spatial shape of the image as (height, width).
    unit : {"pixels", "normalized", "cycles_per_unit", "distance"}, optional
        Unit in which ``cutoff`` is expressed.

        - ``"pixels"`` — radius in frequency-space pixels; no conversion
          needed (default).
        - ``"normalized"`` — fraction of the Nyquist radius, in
          ``[0, 1]``. The Nyquist radius is taken as ``min(h, w) / 2``.
        - ``"cycles_per_unit"`` — spatial frequency in cycles per the
          same unit as ``pixelSize`` (e.g. cycles/mm). Requires
          ``pixelSize``.
        - ``"distance"`` — real-space resolution in the same unit as
          ``pixelSize`` (e.g. Å, nm, mm). The cutoff is converted to
          the equivalent spatial frequency ``1 / cutoff`` before
          mapping to pixels. Requires ``pixelSize``.

    pixelSize : float or None, optional
        Physical size of one pixel in real-space units (e.g. Å/pixel,
        mm/pixel). Required when ``unit`` is ``"cycles_per_unit"`` or
        ``"distance"``; ignored otherwise.

    Returns
    -------
    float
        Equivalent cutoff radius in frequency-space pixels.

    Raises
    ------
    ValueError
        If ``unit`` is unrecognised, if ``pixelSize`` is not provided
        when required, or if ``cutoff <= 0`` when ``unit="distance"``.
    """
    h, w = imageShape

    if unit == "pixels":
        return cutoff

    if unit == "normalized":
        nyquistPx = min(h, w) / 2.0
        return cutoff * nyquistPx

    if unit in ("cycles_per_unit", "distance"):
        if pixelSize is None:
            raise ValueError(f"pixel_size must be provided when unit='{unit}'.")
        if unit == "distance":
            if cutoff <= 0:
                raise ValueError(
                    f"cutoff must be positive when unit='distance', got {cutoff}."
                )
            # Convert real-space resolution to spatial frequency (cycles/unit)
            cutoff = 1.0 / cutoff

        # cutoff is now in cycles/unit; map to frequency-space pixels
        fNyquist = 1.0 / (2.0 * pixelSize)  # cycles/unit at Nyquist
        nyquistPx = min(h, w) / 2.0  # Nyquist radius in pixels
        return (cutoff / fNyquist) * nyquistPx

    raise ValueError(
        f"Unknown unit '{unit}'. Expected 'pixels', 'normalized', "
        "'cycles_per_unit', or 'distance'."
    )


def createLowpassRfftMask(
    imageShape: tuple[int, int],
    cutoff: float,
    unit: str = "pixels",
    pixelSize: float | None = None,
) -> np.ndarray:
    """Create a low-pass filter mask for use with ``np.fft.rfft2`` output.

    Passes frequencies whose distance from DC is less than or equal to
    ``cutoff`` and suppresses everything above it. The mask accounts for
    the non-redundant (right-half) frequency layout produced by
    ``rfft2``, whose output shape is ``(h, w // 2 + 1)``.

    Parameters
    ----------
    imageShape : tuple[int, int]
        Spatial shape of the *original* image as (height, width), i.e.
        the shape **before** calling ``rfft2``.
    cutoff : float
        Cut-off frequency (or resolution). Frequencies closer to DC
        than this value are kept; all others are zeroed out. Interpreted
        according to ``unit``.
    unit : {"pixels", "normalized", "cycles_per_unit", "distance"}, optional
        Unit for ``cutoff`` (default ``"pixels"``). See
        :func:`cutoffToPixels` for details.
    pixelSize : float or None, optional
        Physical size of one pixel in real-space units. Required when
        ``unit`` is ``"cycles_per_unit"`` or ``"distance"``; ignored
        otherwise.

    Returns
    -------
    np.ndarray
        Boolean array of shape ``(h, w // 2 + 1)`` aligned with the
        ``rfft2`` output.

    Examples
    --------
    Keep the lowest 20 % of the frequency radius:

    >>> mask = createLowpassRfftMask(img.shape, cutoff=0.2, unit="normalized")

    Keep frequencies corresponding to features larger than 3 Å
    (pixel size 1.5 Å/pixel):

    >>> mask = createLowpassRfftMask(
    ...     img.shape, cutoff=3.0, unit="distance", pixelSize=1.5
    ... )
    """
    h, w = imageShape
    rfftW = w // 2 + 1
    cutoffPx = cutoffToPixels(cutoff, imageShape, unit, pixelSize)

    rowFreq = np.fft.ifftshift(np.arange(h) - h // 2)
    colFreq = np.arange(rfftW)

    r2 = rowFreq[:, np.newaxis] ** 2 + colFreq[np.newaxis, :] ** 2
    return r2 <= cutoffPx**2
