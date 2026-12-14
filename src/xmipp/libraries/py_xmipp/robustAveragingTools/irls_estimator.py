import torch
from xmippPyModules.robustAveragingTools.results import EstimatorResult
from xmippPyModules.robustAveragingTools.weights import WeightFunction


class IRLSMEstimator:
    """Iteratively reweighted least-squares solver for robust estimation."""

    def __init__(
        self,
        weightFunction: WeightFunction,
        maxIter: int,
        tol: float,
        eps: float = 1.0e-8,
    ) -> None:
        self.weightFunction = weightFunction
        self.maxIter = maxIter
        self.tol = tol
        self.eps = eps

        self.nIts = None
        self.converged = False

    @torch.inference_mode()
    def validatePrior(
        self, priorMean: torch.Tensor | None, priorVariance: torch.Tensor | None
    ) -> None:
        if (priorMean is None) != (priorVariance is None):
            raise ValueError(
                "prior_mean and prior_variance must be provided together, "
                f"got type(prior_mean) = {type(priorMean)!r}, "
                f"type(prior_variance) = {type(priorVariance)!r}"
            )

    @torch.inference_mode()
    def getSafeVariance(
        self,
        images: torch.Tensor,
        imageVariance: torch.Tensor | None,
        imageStd: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Calculates per-pixel image variance and standard deviation, clamping them
        to protect against division by zero
        """
        if imageVariance is None:
            correction = 1 if images.shape[0] > 1 else 0
            imageVariance = torch.var(images, dim=0, correction=correction)
        if imageStd is None:
            imageStd = imageVariance.sqrt()

        imageVariance = torch.clamp_min(imageVariance, self.eps)
        imageStd = torch.clamp_min(imageStd, self.eps)

        return imageVariance, imageStd

    @classmethod
    @torch.inference_mode()
    def calculateUpdate(
        cls,
        images: torch.Tensor,
        weights: torch.Tensor,
        *,
        ctf: torch.Tensor | None = None,
        priorMean: torch.Tensor | None = None,
        priorVariance: torch.Tensor | None = None,
        imageVariance: torch.Tensor | None = None,
        eps: float = 1.0e-8,
    ) -> torch.Tensor:
        # New estimate calculation:
        # x_new = (s1 / imageVariance + priorMean / priorVariance) /
        #         (s2 / imageVariance + 1 / priorVariance)
        if ctf is None:
            s1 = torch.sum(weights * images, dim=0)
            s2 = torch.sum(weights, dim=0)
        else:
            s1 = torch.sum(weights * ctf * images, dim=0)
            s2 = torch.sum(weights * ctf.square(), dim=0)

        if priorMean is None or priorVariance is None:
            # s2 will only be used in this calculation, can modify in-place
            return s1 / (s2.clamp_min_(eps))

        # Assume image variance and prior variance are safe to divide by,
        # since the ``fit`` method ensures it
        reciprocalPriorVariance = 1.0 / priorVariance
        numerator = s1 / imageVariance + priorMean * reciprocalPriorVariance
        denominator = s2 / imageVariance + reciprocalPriorVariance

        return numerator / denominator.clamp_min_(eps)

    @torch.inference_mode()
    def fitOneIteration(
        self,
        images: torch.Tensor,
        imageVariance: torch.Tensor,
        imageStd: torch.Tensor,
        reference: torch.Tensor,
        ctf: torch.Tensor | None = None,
        priorMean: torch.Tensor | None = None,
        priorVariance: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Performs a single iteration of the Reweighted Least Squares update"""
        weights = self.weightFunction(images, reference, imageStd)

        if weights.ndim == 1:
            # Reshape weights to shape (batch, 1, ..., 1) to broadcast over image batch
            weights = weights.reshape(weights.shape[0], *((1,) * (images.ndim - 1)))

        update = IRLSMEstimator.calculateUpdate(
            images=images,
            weights=weights,
            ctf=ctf,
            priorMean=priorMean,
            priorVariance=priorVariance,
            imageVariance=imageVariance,
            eps=self.eps,
        )

        return update, weights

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
        priorVariance: torch.Tensor | None = None,
        maxIterOverride: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Executes the low-level Iteratively Reweighted Least Squares (IRLS) optimization.

        This method operates domain-agnostically on raw tensors (real or complex).

        Parameters
        ----------
        images : torch.Tensor
            Tensor of shape ``(n_images, *imageShape)`` containing the images to
            be averaged using the robust IRLS procedure, batched along the first
            dimension. These can be real-space or Fourier-space images, provided
            ``self.weightFunction`` handles complex values.
        imageVariance : torch.Tensor, optional
            Variance of the input images. Can be a tensor matching ``imageShape``
            (per-pixel variance) or a scalar (global image variance).
            Defaults to sample variance along dimension 0, or zero before
            clamping when there is only one image.
        imageStd : torch.Tensor, optional
            Standard deviation of the input images. Pre-calculated square root
            of ``imageVariance`` to avoid redundant computation.
        ctf : torch.Tensor, optional
            Contrast Transfer Function of the input images matching or broadcastable
            to ``images.shape``. If None, images are assumed to be CTF-corrected.
        reference : torch.Tensor, optional
            Initial reference for robust averaging. Should match ``imageShape``.
            Defaults to the average of all images, i.e. ``images.mean(dim=0)``.
        priorMean : torch.Tensor, optional
            Prior mean for the estimator. This will bias the produced estimation
            towards the prior mean, serving as a type of regularization (e.g. the
            prior mean might be a tensor of zeros, keeping the values of the
            reconstructed averages closer to zero).
            Its shape should match the shape of one image.
            Cannot be provided without also providing a value for ``priorVariance``.
            If not provided, no regularization will be applied.
        priorVariance : torch.Tensor, optional
            Prior variance for the estimator. This effectively controls the strength
            of the regularization imposed by the prior mean. A higher value of the
            prior variance means a *weaker* regularization.
            Cannot be provided without also providing a value for ``priorMean``.
            If not provided, no regularization will be applied.
        maxIterOverride : int, optional
            Maximum number of IRLS iterations to be performed by the estimator.
            Overrides the estimator's default ``maxIter`` for this run.

        Returns
        -------
        reference : torch.Tensor
            The estimated robust average in the same domain and shape as an input image.
        weights : torch.Tensor
            Element-wise particle weights from the final iteration, matching
            ``images.shape``. Returns a tensor of ones if ``maxIter == 0``.

        Raises
        ------
        ValueError
            If ``maxIter`` is negative.
        """
        maxIter = self.maxIter if maxIterOverride is None else maxIterOverride

        if maxIter < 0:
            raise ValueError(f"`max_iter` must be non-negative, got {maxIter}.")

        self.validatePrior(priorMean, priorVariance)

        # Calculate default initial reference if not provided
        if reference is None:
            reference = images.mean(dim=0)

        weightShape = (images.shape[0],) + (1,) * (images.ndim - 1)
        weights = torch.ones(size=weightShape, dtype=images.dtype, device=images.device)

        # Handle 0-iteration shortcut (unweighted baseline)
        if maxIter == 0:
            self.converged = True
            return reference, weights

        # Get safe variances and std
        imageVariance, imageStd = self.getSafeVariance(images, imageVariance, imageStd)
        if priorVariance is not None:
            if isinstance(priorVariance, torch.Tensor):
                priorVariance = torch.clamp_min(priorVariance, self.eps)
            else:
                priorVariance = max(priorVariance, self.eps)

        # Main iterations loop
        for _ in range(maxIter):
            nextReference, weights = self.fitOneIteration(
                images,
                imageVariance=imageVariance,
                imageStd=imageStd,
                reference=reference,
                ctf=ctf,
                priorMean=priorMean,
                priorVariance=priorVariance,
            )

            # Convergence check with norm-zero protection
            refNorm = torch.linalg.norm(reference)
            diffNorm = torch.linalg.norm(nextReference - reference)
            relativeDifference = diffNorm / (refNorm + self.eps)

            # Update reference before possibly breaking out of the loop
            reference = nextReference

            if relativeDifference < self.tol:
                self.converged = True
                break

        return reference, weights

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
        priorVariance: torch.Tensor | None = None,
        maxIterOverride: int | None = None,
    ) -> EstimatorResult:
        """
        Executes the IRLS optimization and returns a standardized EstimatorResult.

        Input images must be in real space to maintain the ``EstimatorResult``
        invariant that ``estimate`` is a real-space image.

        Parameters
        ----------
        images : torch.Tensor
            Tensor of shape ``(n_images, *imageShape)`` containing real-space images.
        imageVariance : torch.Tensor, optional
            Variance of the input images. See ``IRLSMEstimator.solve()``.
        imageStd : torch.Tensor, optional
            Standard deviation of the input images. See ``IRLSMEstimator.solve()``.
        ctf : torch.Tensor, optional
            Contrast Transfer Function. See ``IRLSMEstimator.solve()``.
        reference : torch.Tensor, optional
            Initial real-space reference. See ``IRLSMEstimator.solve()``.
        priorMean : torch.Tensor, optional
            Prior mean tensor. See ``IRLSMEstimator.solve()``.
        priorVariance : torch.Tensor, optional
            Prior variance tensor. See ``IRLSMEstimator.solve()``.
        maxIterOverride : int, optional
            Overrides default ``maxIter``. See ``IRLSMEstimator.solve()``.

        Returns
        -------
        EstimatorResult
            Dataclass containing:
            - ``estimate``: Real-space robust average tensor of shape ``imageShape``.
            - ``weights``: Aggregated weight scalar per image, formatted as shape
              ``(n_images, 1, ..., 1)``.
        """
        estimate, weights = self.solve(
            images=images,
            imageVariance=imageVariance,
            imageStd=imageStd,
            ctf=ctf,
            reference=reference,
            priorMean=priorMean,
            priorVariance=priorVariance,
            maxIterOverride=maxIterOverride,
        )

        # Aggregate and reshape weights to (n_images, 1, 1) convention
        spatialDims = tuple(range(1, images.ndim))  # first dim is batch
        aggWeights = weights.mean(dim=spatialDims, keepdim=True)

        return EstimatorResult(estimate=estimate, weights=aggWeights)
