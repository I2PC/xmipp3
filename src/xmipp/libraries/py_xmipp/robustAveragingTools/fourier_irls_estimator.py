from typing import Literal

import torch
from xmippPyModules.robustAveragingTools.irls_estimator import IRLSMEstimator
from xmippPyModules.robustAveragingTools.results import EstimatorResult

WeightApproach = Literal["per-image", "per-coefficient"]


class JointIRLSFourier:
    """
    Fourier estimator using one IRLS solver on the Fourier representation of
    the images. It can operate on the modulus of the complex residual coefficient
    by coefficient (which gives one scalar weight for each Fourier coefficient),
    or on the norm of the full complex residual (which gives one scalar weight
    per image).
    """

    def __init__(
        self,
        irlsSolver: IRLSMEstimator,
        eps: float = 1.0e-8,
        weightApproach: WeightApproach = "per-coefficient",
        mask: torch.Tensor | None = None,
    ) -> None:
        self.solver = irlsSolver
        self.eps = eps
        self.weightApproach = weightApproach
        self.mask = mask

    @property
    def maxIter(self) -> int:
        return self.solver.maxIter

    def getSafeVariance(
        self,
        fourierImages: torch.Tensor,
        imageVariance: torch.Tensor | None = None,
        imageStd: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Calculates the variance of the modulus of the Fourier space images.
        Returns the variance and the standard deviation, min-clamped to protect
        against division by zero.
        """
        if imageVariance is None:
            correction = 1 if fourierImages.shape[0] > 1 else 0
            imageVariance = torch.var(fourierImages.abs(), dim=0, correction=correction)
        if imageStd is None:
            imageStd = imageVariance.sqrt()

        imageVariance = torch.clamp_min(imageVariance, self.eps)
        imageStd = torch.clamp_min(imageStd, self.eps)

        return imageVariance, imageStd

    def getMaskedData(
        self,
        *,
        fourierImages: torch.Tensor,
        imageVariance: torch.Tensor,
        imageStd: torch.Tensor,
        ctf: torch.Tensor | None,
        reference: torch.Tensor | None,
        priorMean: torch.Tensor | None,
        priorVariance: torch.Tensor | float | None,
        mask: torch.Tensor | None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | float | None,
    ]:
        if mask is None:
            return (
                fourierImages,
                imageVariance,
                imageStd,
                ctf,
                reference,
                priorMean,
                priorVariance,
            )

        fourierImages = fourierImages[:, mask]

        if reference is not None:
            reference = reference[mask]

        if priorMean is not None:
            priorMean = priorMean[mask]

        if isinstance(priorVariance, torch.Tensor) and priorVariance.numel() > 1:
            priorVariance = priorVariance[mask]

        if ctf is not None:
            ctf = ctf[:, mask]

        if imageVariance.ndim > 0:
            imageVariance = imageVariance[mask]

        if imageStd.ndim > 0:
            imageStd = imageStd[mask]

        return (
            fourierImages,
            imageVariance,
            imageStd,
            ctf,
            reference,
            priorMean,
            priorVariance,
        )

    @torch.inference_mode()
    def solve(
        self,
        images: torch.Tensor,
        *,
        imageVariance: torch.Tensor | None = None,
        imageStd: torch.Tensor | None = None,
        ctf: torch.Tensor | None = None,
        reference: torch.Tensor | None = None,
        priorMean: torch.Tensor | None = None,
        priorVariance: torch.Tensor | float | None = None,
        maxIterOverride: int | None = None,
        fourierTransformImages: bool = True,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Executes the low-level IRLS optimization in Fourier space.

        Parameters
        ----------
        images : torch.Tensor
            Tensor of shape ``(n_images, *imageShape)`` containing images in real
            space (if ``fourierTransformImages=True``) or Fourier space.
        imageVariance : torch.Tensor, optional
            Variance of the Fourier transform modulus of input images.
            Can be a tensor matching ``imageShape`` (per-coefficient variance) or a
            scalar (global image variance).
            Defaults to the sample variance per coefficient, or zero before
            clamping when there is only one image.
        imageStd : torch.Tensor, optional
            Standard deviation of the Fourier transform modulus. Pre-calculated square
            root of ``imageVariance`` to avoid redundant computation.
        ctf : torch.Tensor, optional
            CTF of the input images matching or broadcastable to Fourier images.
            If None, images are assumed to be CTF-corrected.
        reference : torch.Tensor, optional
            Initial reference in the same domain as ``images``.
            Defaults to the average of the Fourier images.
        priorMean : torch.Tensor, optional
            Prior mean in the same domain as ``images``.
            Cannot be provided without also providing a value for ``priorVariance``.
            If not provided, no regularization will be applied.
        priorVariance : torch.Tensor or float, optional
            Prior variance for the estimator. This effectively controls the strength
            of the regularization imposed by the prior mean. A higher value of the
            prior variance means a *weaker* regularization.
            Cannot be provided without also providing a value for ``priorMean``.
            If not provided, no regularization will be applied.
        maxIterOverride : int, optional
            Maximum number of IRLS iterations to be performed by the estimator.
            Overrides the estimator's default ``maxIter`` for this run.
        mask : torch.Tensor, optional
            Fourier-space boolean mask to apply to the images before the estimation.
            Only valid when ``weightApproach="per-image"``.

        Returns
        -------
        estimate : torch.Tensor
            Fourier-space estimated robust average tensor.
        weights : torch.Tensor
            Particle weights from final iteration.

        Raises
        ------
        ValueError
            If a ``mask`` is provided when ``weightApproach == "per-coefficient"``.

        Notes
        -----
        The distance function used by ``self.solver`` (which is of type
        ``IRLSMEstimator``) needs to operate correctly with complex tensors.
        """
        mask = self.mask if mask is None else mask

        if self.weightApproach == "per-coefficient" and mask is not None:
            raise ValueError(
                "Cannot provide a mask with per-coefficient Fourier estimators"
            )

        # Make sure all inputs are set to Fourier space
        fourierImages = images
        if fourierTransformImages:
            fourierImages = torch.fft.rfft2(images)
            if priorMean is not None:
                priorMean = torch.fft.rfft2(priorMean)
            if reference is not None:
                reference = torch.fft.rfft2(reference)

        # Keep the full variance for reconstruction with a prior.
        imageVariance, imageStd = self.getSafeVariance(
            fourierImages, imageVariance, imageStd
        )

        (
            fourierImagesMasked,
            imageVarianceMasked,
            imageStdMasked,
            ctfMasked,
            referenceMasked,
            priorMeanMasked,
            priorVarianceMasked,
        ) = self.getMaskedData(
            fourierImages=fourierImages,
            imageVariance=imageVariance,
            imageStd=imageStd,
            ctf=ctf,
            reference=reference,
            priorMean=priorMean,
            priorVariance=priorVariance,
            mask=mask,
        )

        # Use the IRLS solver to perform the estimation
        estimate, weights = self.solver.solve(
            images=fourierImagesMasked,
            imageVariance=imageVarianceMasked,
            imageStd=imageStdMasked,
            ctf=ctfMasked,
            reference=referenceMasked,
            priorMean=priorMeanMasked,
            priorVariance=priorVarianceMasked,
            maxIterOverride=maxIterOverride,
        )

        if mask is not None:
            # Aggregate and reshape weights to make averaging possible
            # NOTE: there are other possibilities that could be considered here for
            # local weights, although masking will mostly be used with global weights
            weightSpatialDims = tuple(range(1, weights.ndim))
            targetWeightShape = (images.shape[0],) + (1,) * (images.ndim - 1)
            weights = weights.mean(dim=weightSpatialDims).view(targetWeightShape)

            # Re-calculate estimate with unmasked images
            estimate = IRLSMEstimator.calculateUpdate(
                images=fourierImages,
                weights=weights,
                ctf=ctf,
                priorMean=priorMean,
                priorVariance=priorVariance,
                imageVariance=imageVariance,
                eps=self.eps,
            )

        return estimate, weights

    @torch.inference_mode()
    def fit(
        self,
        images: torch.Tensor,
        *,
        imageVariance: torch.Tensor | None = None,
        imageStd: torch.Tensor | None = None,
        ctf: torch.Tensor | None = None,
        reference: torch.Tensor | None = None,
        priorMean: torch.Tensor | None = None,
        priorVariance: torch.Tensor | float | None = None,
        maxIterOverride: int | None = None,
        fourierTransformImages: bool = True,
        mask: torch.Tensor | None = None,
        realShape: tuple[int, int] | None = None,
    ) -> EstimatorResult:
        """
        Executes Fourier-domain IRLS optimization and returns a real-space EstimatorResult.

        Parameters
        ----------
        images : torch.Tensor
            Input images tensor.
        imageVariance : torch.Tensor, optional
            See ``JointIRLSFourier.solve()``.
        imageStd : torch.Tensor, optional
            See ``JointIRLSFourier.solve()``.
        ctf : torch.Tensor, optional
            See ``JointIRLSFourier.solve()``.
        reference : torch.Tensor, optional
            See ``JointIRLSFourier.solve()``.
        priorMean : torch.Tensor, optional
            See ``JointIRLSFourier.solve()``.
        priorVariance : torch.Tensor or float, optional
            See ``JointIRLSFourier.solve()``.
        maxIterOverride : int, optional
            See ``JointIRLSFourier.solve()``.
        fourierTransformImages : bool, default=True
            See ``JointIRLSFourier.solve()``.
        mask : torch.Tensor, optional
            See ``JointIRLSFourier.solve()``.

        Returns
        -------
        EstimatorResult
            Dataclass containing:
            - ``estimate``: Real-space reconstructed estimate of shape ``imageShape``.
            - ``weights``: Aggregated weight tensor with shape ``(n_images, 1, ..., 1)``.
        """
        # Save real spatial shape if available to prevent odd dimension truncation in irfft2
        if realShape is None and fourierTransformImages:
            realShape = (images.shape[-2], images.shape[-1])

        fourierEstimate, weights = self.solve(
            images=images,
            imageVariance=imageVariance,
            imageStd=imageStd,
            ctf=ctf,
            reference=reference,
            priorMean=priorMean,
            priorVariance=priorVariance,
            maxIterOverride=maxIterOverride,
            fourierTransformImages=fourierTransformImages,
            mask=mask,
        )

        # Aggregate and reshape weights to (n_images, 1, ..., 1) convention
        # The shape of weights might not match images due to masking
        weightSpatialDims = tuple(range(1, weights.ndim))
        aggWeights = weights.mean(dim=weightSpatialDims, keepdim=True)
        targetWeightShape = (images.shape[0],) + (1,) * (images.ndim - 1)
        aggWeights = aggWeights.view(targetWeightShape)

        return EstimatorResult(
            estimate=torch.fft.irfft2(fourierEstimate, s=realShape),
            weights=aggWeights,
        )
