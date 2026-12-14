import math
from collections.abc import Callable

import torch

WeightFunction = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
TAGARE_CONSTANT: float = 1.0e-5


@torch.no_grad()
def tagareWeightPrecomputed(
    imagesFlat: torch.Tensor,
    imageNorms: torch.Tensor,
    imageNormSq: torch.Tensor,
    reference: torch.Tensor,
    beta: float,
    eps: float = 1.0e-6,
) -> torch.Tensor:
    """
    Compute Tagare weights using precomputed image norms.

    This specialized version is intended for repeated comparisons between a
    fixed image batch and changing references.

    Parameters
    ----------
    imagesFlat : torch.Tensor
        Flattened image batch with shape ``(n_images, n_pixels)``.
    imageNorms : torch.Tensor
        Euclidean norm of each flattened image, with shape ``(n_images,)``.
    imageNormSq : torch.Tensor
        Squared Euclidean norm of each image, with shape ``(n_images,)``.
    reference : torch.Tensor
        Current reference image.
    beta : float
        Scaling factor applied to the squared orthogonal residual.
    eps : float, optional
        Numerical-stability threshold used when normalizing vectors.

    Returns
    -------
    torch.Tensor
        One Tagare weight per image, with shape ``(n_images,)``.
    """
    referenceFlat = reference.reshape(-1)
    referenceNorm = torch.linalg.vector_norm(referenceFlat)

    denominator = imageNorms.clamp_min(eps) * referenceNorm.clamp_min(eps)

    cosineSim = torch.mv(imagesFlat, referenceFlat)
    cosineSim = cosineSim.div_(denominator).abs_()

    orthNormSq = imageNormSq * (1.0 - cosineSim.square()).clamp_min_(0.0)

    return orthNormSq.mul_(-beta).exp_().mul_(cosineSim)


def calculateBetaAuto(
    imgs: torch.Tensor,
    mult: float = 1.0,
) -> float:
    """
    Automatically determine the Tagare exponential scaling parameter.

    Parameters
    ----------
    imgs : torch.Tensor
        Input image batch of shape ``(n, h, w)``.
    mult : float, optional
        Multiplier applied to the automatically calculated value.

    Returns
    -------
    float
        Automatically calculated beta value.
    """
    meanVariance = imgs.var(dim=(1, 2)).mean().item()
    if math.isclose(meanVariance, 0.0, abs_tol=1e-10):
        raise ValueError("All particle images are approximately constant.")
    return mult * TAGARE_CONSTANT / meanVariance


def smoothRedescendingWeightsModulus(
    images: torch.Tensor,
    reference: torch.Tensor,
    std: torch.Tensor | float,
    delta: float,
) -> torch.Tensor:
    """
    Computes smooth redescending M-estimator weights using a Gaussian-like influence metric.
    Applies ``.abs()`` to the differences between the images and the reference in
    order to work properly with complex residuals.

    Parameters
    ----------
    images : torch.Tensor
        Images tensor of shape (n, h, w).
    reference : torch.Tensor
        Reference template tensor of shape (h, w).
    std : torch.Tensor | float
        Standard deviation scale factor.
    delta : float
        Tuning parameter governing the rejection scale threshold of outlier features.

    Returns
    -------
    torch.Tensor
        Tensor of shape (n, h, w) containing the smooth redescending weights.
    """
    # In-place abs not supported for complex tensors
    absResiduals = torch.abs((images - reference) / std)
    varianceScale = delta**2

    # The weight for a residual r is w(r) = exp(- r^2 / delta**2 )
    squareResiduals = absResiduals.square_()
    return squareResiduals.neg_().div_(varianceScale).exp_()


def smoothRedescendingWeightsNorm(
    images: torch.Tensor,
    reference: torch.Tensor,
    std: torch.Tensor | float,
    delta: float,
) -> torch.Tensor:
    """
    Compute one redescending weight per image from the mean squared
    standardized residual.
    """
    residuals = (images - reference) / std

    dims = tuple(range(1, residuals.ndim))
    meanSquaredResidual = (
        residuals.abs()
        .square()
        .mean(
            dim=dims,
            keepdim=True,
        )
    )

    return torch.exp(-meanSquaredResidual / delta**2)
