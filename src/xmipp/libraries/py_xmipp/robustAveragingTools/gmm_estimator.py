from collections.abc import Callable

import torch
from xmippPyModules.robustAveragingTools.results import EstimatorResult
from xmippPyModules.robustAveragingTools.torch_gaussian_mixture import (
    TorchGaussianMixture,
)
from xmippPyModules.robustAveragingTools.utils import weightedAverage

MIN_ELEMENTS_FOR_GMM = 50
DEFAULT_BAD_WEIGHT = 0.05
DEFAULT_BAD_QUANTILE = 0.95

DistanceFunction = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


class _UnusableGMM(Exception):
    """Fall back to uniform weights after an unusable GMM iteration."""

    def __init__(self, reason: str, distances: torch.Tensor) -> None:
        super().__init__(reason)
        self.distances = distances


class RecursiveGMMEstimator:
    """Recursive robust averaging estimator based on GMM responsibilities."""

    def __init__(
        self,
        distanceFunction: DistanceFunction,
        maxIter: int = 1,
        tol: float = 1.0e-4,
        initialBadMeanQuantile: float | None = None,
        initialBadWeight: float | None = None,
        randomState: int | None = None,
        gmmMaxIter: int = 20,
        gmmTol: float = 1.0e-4,
        checkDegenerateModel: bool = True,
        minComponentSeparation: float = 0.05,
        minGoodComponentWeight: float = 0.30,
    ) -> None:
        self.model = TorchGaussianMixture(
            n_components=2,
            max_iter=gmmMaxIter,
            tol=gmmTol,
            random_state=randomState,
            warm_start=True,
        )

        self.distanceFunction = distanceFunction
        self.maxIter = maxIter
        self.tol = tol

        if initialBadMeanQuantile is not None and not (
            0.5 < initialBadMeanQuantile < 1.0
        ):
            raise ValueError(
                "initial_bad_mean_quantile must be strictly between 0.5 and 1.0"
            )
        if initialBadWeight is not None and not (0.0 < initialBadWeight < 1.0):
            raise ValueError("initial_bad_weight must be strictly between 0.0 and 1.0")
        self.initialBadMeanQuantile = initialBadMeanQuantile
        self.initialBadWeight = initialBadWeight

        self.checkDegenerateModel = checkDegenerateModel
        self.minComponentSeparation = minComponentSeparation
        self.minGoodComponentWeight = minGoodComponentWeight

        self.gmmMaxIter = gmmMaxIter
        self.gmmTol = gmmTol

        self.nIts = None
        self.converged = False

    def newModel(self) -> TorchGaussianMixture:
        """
        Creates a new GaussianMixture model. Useful to reset the object's state.
        """
        model = TorchGaussianMixture(
            n_components=2,
            max_iter=self.gmmMaxIter,
            tol=self.gmmTol,
            random_state=self.model.random_state,
            warm_start=True,
        )

        return model

    def initializeModelParams(self, distances: torch.Tensor) -> None:
        """
        Initializes self.model's component weight and mean parameters:
        - Good (lower distance) class: weight 0.8, mean equal to the 0.2 quantile of distances.
        - Bad (higher distance) class: weight 0.2, mean equal to the 0.8 quantile of distances.
        """
        badWeight = (
            DEFAULT_BAD_WEIGHT
            if self.initialBadWeight is None
            else self.initialBadWeight
        )

        componentWeights = torch.tensor(
            [1.0 - badWeight, badWeight],
            dtype=distances.dtype,
            device=distances.device,
        )

        badQuantile = (
            DEFAULT_BAD_QUANTILE
            if self.initialBadMeanQuantile is None
            else self.initialBadMeanQuantile
        )
        quantilesForMeans = torch.tensor(
            [0.5, badQuantile], dtype=distances.dtype, device=distances.device
        )
        componentMeans = torch.quantile(distances, quantilesForMeans, dim=None)

        self.model.means_init = componentMeans.reshape(2, 1)
        self.model.weights_init = componentWeights

    def preprocessDistances(self, distances: torch.Tensor) -> torch.Tensor:
        """
        Validate and standardize the distances used for GMM fitting.
        """
        if distances.numel() < MIN_ELEMENTS_FOR_GMM:
            raise _UnusableGMM("too_few_distances", distances)

        spread = torch.std(distances, dim=None, correction=0)
        distRange = distances.max() - distances.min()
        if not torch.isfinite(spread) or distRange < 1.0e-8:
            raise _UnusableGMM("constant_distances", distances)

        std = distances.std().clamp_min(1.0e-8)
        return (distances - distances.mean()) / std

    def getGoodComponentIdx(self) -> torch.Tensor:
        """
        Returns the index of the component of the GMM model with a lower mean.
        """
        return torch.argmin(self.model.means_.mean(dim=1), dim=0)

    def getModelMeans(self) -> tuple[float, float]:
        """
        Returns the GMM model's two scalar means
        """
        return self.model.means_[0, 0].item(), self.model.means_[1, 0].item()

    def getModelVariances(self) -> tuple[float, float]:
        """
        Returns the GMM model's two scalar variances
        """
        return self.model.covariances_[0].item(), self.model.covariances_[1].item()

    def getModelComponentWeights(self) -> tuple[float, float]:
        """
        Returns the GMM model's weight for each of its components. The order
        they are returned in matches the internal model's order, which does
        not necessarily mean the 'good' component is the first one. To identify
        the good coomponent use ``self.getGoodComponentIdx()`
        """
        return self.model.weights_[0].item(), self.model.weights_[1].item()

    def responsibilityWeights(
        self, model: TorchGaussianMixture, distances: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return raw responsibilities and peak-anchored weights for the good component."""
        goodComponent = self.getGoodComponentIdx()
        raw = model.predict_proba(distances)[:, goodComponent]
        order = torch.argsort(distances.reshape(-1))
        sortedRaw = raw[order]

        peakIdx = int(sortedRaw.argmax())
        sortedPeak = sortedRaw.clone()
        sortedPeak[:peakIdx] = sortedRaw[peakIdx]
        sortedPeak[peakIdx:] = sortedRaw[peakIdx:].cummin(dim=0).values

        peak = torch.empty_like(raw)
        peak[order] = sortedPeak

        return raw, peak

    def degeneracyChecks(self) -> tuple[bool, bool]:
        """
        Checks whether the two components of a GMM model are degenerate, i.e,
        their means are too close to represent two distinct groups OR the component
        corresponding to 'good' images has too little weight.

        Parameters
        ----------
        model : TorchGaussianMixture
            One-dimensional GMM model with two components already fit to some data
        minComponentSeparation : float
            Threshold used to check for degeneracy. The model will be considered
            degenerate if
            ``abs(mean_2 - mean_1) / sqrt(variance_1 + variance_2)
            < minComponentSeparation``.
        min_component_weight : float
            Minimum weight for the 'good' GMM component. If k is the index of the
            component with a lower mean, the model will be considered degenerate if
            ``model.weights_[k] < min_component_weight``.

        Returns
        -------
        degenerateSeparation : bool
            True if the model fails the separation check, False otherwise
        degenerateWeight : bool
            True if the model fails the minimum weight check, False otherwise
        """
        mean1, mean2 = self.getModelMeans()
        variance1, variance2 = self.getModelVariances()

        distanceBetweenMeansSq = (mean2 - mean1) ** 2
        normalizedSeparationSq = distanceBetweenMeansSq / (variance1 + variance2)
        degenerateSeparation = bool(
            normalizedSeparationSq < self.minComponentSeparation**2
        )

        goodComponentWeight = self.getModelComponentWeights()[
            self.getGoodComponentIdx()
        ]
        degenerateWeight = goodComponentWeight < self.minGoodComponentWeight

        return degenerateSeparation, degenerateWeight

    def fitOneIteration(
        self,
        images: torch.Tensor,
        reference: torch.Tensor,
        initializeParams: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
        """
        Performs one iteration of the GMM estimation procedure:
        1. Calculate distances from each image to the reference.
        2. Fit GMM to the distance distribution
        3. Calculate image weights as probabilities given by the GMM.
        4. Update reference as the new weighted average.
        """
        distances = self.distanceFunction(images, reference)
        preprocessedDistances = self.preprocessDistances(distances)

        # Prepare distances for the TorchGaussianMixture model
        if preprocessedDistances.ndim == 1:
            preprocessedDistances = preprocessedDistances[:, None]

        if initializeParams:
            self.initializeModelParams(preprocessedDistances)

        self.model.fit(preprocessedDistances)

        parameters = (self.model.means_, self.model.covariances_, self.model.weights_)
        finiteParameters = all(torch.isfinite(p).all() for p in parameters)
        validCovariances = torch.all(self.model.covariances_ > 0)
        validWeights = torch.all(self.model.weights_ > 0)
        if not (finiteParameters and validCovariances and validWeights):
            raise _UnusableGMM("invalid_gmm", distances)

        rawResponsibilities, weights = self.responsibilityWeights(
            self.model, preprocessedDistances
        )

        if not all(
            torch.isfinite(w).all() and bool(((w >= 0) & (w <= 1)).all())
            for w in (rawResponsibilities, weights)
        ):
            raise RuntimeError("Got invalid responsibilities from GMM")

        # Reject a collapsed correction before it can corrupt the next reference.
        if weights.mean() < 1.0e-4 or (
            weights.sum() < 0.05 * rawResponsibilities.sum()
        ):
            raise _UnusableGMM("collapsed_weights", distances)

        # Reshape weights to allow broadcasting over images
        weightShape = (images.shape[0],) + (1,) * (images.ndim - 1)
        weights = weights.view(weightShape)

        # The weight sum has been checked; do not add a fixed epsilon to it.
        nextReference = weightedAverage(images, weights, eps=0.0)
        if not torch.isfinite(nextReference).all():
            raise _UnusableGMM("invalid_reference", distances)
        relChange = torch.linalg.norm(nextReference - reference) / (
            torch.linalg.norm(reference) + 1.0e-8
        )

        return distances, weights, nextReference, bool(relChange < self.tol)

    @torch.inference_mode()
    def fit(
        self,
        images: torch.Tensor,
        reference: torch.Tensor | None = None,
    ) -> EstimatorResult:
        """Fit a robust average by iteratively reweighting images with a GMM.

        Parameters
        ----------
        images : torch.Tensor
            Images of shape ``(n_images, *imageShape)``.
        reference : torch.Tensor, optional
            Initial reference with the shape of one image. Defaults to the image mean.

        Returns
        -------
        EstimatorResult
            The estimate, final weights, and last iteration's unprocessed distances.
            With zero iterations, returns the initial reference, unit weights,
            and zero distances.
        """
        # Reset the GMM to avoid carrying over state from previous fit() calls
        self.model = self.newModel()

        # Get initial reference
        reference = (
            images.mean(dim=0) if reference is None else reference.to(images.device)
        )

        # Convention: if no iterations are performed, weights are all one and distances are all zero
        weights = torch.ones(
            size=(images.shape[0],) + (1,) * (images.ndim - 1),
            dtype=images.dtype,
            device=images.device,
        )
        distances = torch.zeros_like(weights)
        self.converged = False
        self.nIts = 0

        # Fitting might fail because of constant distances or non-finite values
        try:
            for i in range(self.maxIter):
                self.nIts = i + 1
                distances, weights, reference, converged = self.fitOneIteration(
                    images,
                    reference,
                    initializeParams=(i == 0),
                )

                if converged:
                    self.converged = True
                    break

            if self.nIts and self.checkDegenerateModel and any(self.degeneracyChecks()):
                raise _UnusableGMM("degenerate_components", distances)
        except _UnusableGMM as exc:
            distances = exc.distances
            weights = torch.ones_like(weights)
            reference = images.mean(dim=0)
            self.converged = False

        return EstimatorResult(
            estimate=reference,
            weights=weights.view(-1, 1, 1),
            gmmDistances=distances,
        )
