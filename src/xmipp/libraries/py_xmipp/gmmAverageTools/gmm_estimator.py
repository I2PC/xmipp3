from math import isfinite
from typing import Literal, Optional, Tuple

import torch

from xmippPyModules.gmmAverageTools.distances import DistanceFunction
from xmippPyModules.gmmAverageTools.utils import weighted_average
from xmippPyModules.gmmAverageTools.torch_gaussian_mixture import TorchGaussianMixture
from xmippPyModules.gmmAverageTools.results import EstimatorResult, GMMDiagnostics

MIN_ELEMENTS_FOR_GMM = 50
DegenerateDistanceAction = Literal["fallback", "error"]
DegeneracyCheckTiming = Literal["each-iteration", "final"]
GMMWeightMode = Literal["peak", "raw"]
DEFAULT_BAD_WEIGHT = 0.05
DEFAULT_BAD_QUANTILE = 0.95


class _UnusableGMM(Exception):
    """An unusable mixture: return the conventional mean without another iteration."""

    def __init__(
        self,
        reason,
        distances,
        raw=None,
        cummin=None,
        peak=None,
        model_valid=False,
        degeneracy=(None, None),
    ):
        super().__init__(reason)
        self.reason = reason
        self.distances = distances
        self.raw = raw
        self.cummin = cummin
        self.peak = peak
        self.model_valid = model_valid
        self.degeneracy = degeneracy


class RecursiveGMMEstimator:
    """Recursive robust averaging estimator based on GMM responsibilities."""

    def __init__(
        self,
        distance_function: DistanceFunction,
        max_iter: int = 1,
        tol: float = 1.0e-4,
        standardize_distances: bool = True,
        initialize_params: bool = True,
        initial_bad_mean_quantile: Optional[float] = None,
        initial_bad_weight: Optional[float] = None,
        random_state: Optional[int] = None,
        gmm_max_iter: int = 20,
        gmm_tol: float = 1.0e-4,
        check_degenerate_model: bool = True,
        min_component_separation: float = 0.05,
        min_good_component_weight: float = 0.30,
        min_particles: int = MIN_ELEMENTS_FOR_GMM,
        degenerate_distance_action: DegenerateDistanceAction = "fallback",
        initial_good_mean_quantile: Optional[float] = None,
        degeneracy_check_timing: DegeneracyCheckTiming = "each-iteration",
        weight_mode: GMMWeightMode = "peak",
        reference_weight_epsilon: float = 0.0,
    ):
        if not isinstance(min_particles, int) or min_particles < 0:
            raise ValueError("Minimum GMM particle count must be a nonnegative integer")
        if not isfinite(min_component_separation) or min_component_separation < 0:
            raise ValueError("Minimum GMM component separation must be finite and nonnegative")
        if not 0 <= min_good_component_weight <= 1:
            raise ValueError("Minimum good GMM component weight must be between 0 and 1")
        if degenerate_distance_action not in ("fallback", "error"):
            raise ValueError("Degenerate distance action must be 'fallback' or 'error'")
        if degeneracy_check_timing not in ("each-iteration", "final"):
            raise ValueError("Degeneracy check timing must be 'each-iteration' or 'final'")
        if weight_mode not in ("peak", "raw"):
            raise ValueError("GMM weight mode must be 'peak' or 'raw'")
        if not isfinite(reference_weight_epsilon) or reference_weight_epsilon < 0:
            raise ValueError("GMM reference weight epsilon must be finite and nonnegative")

        self.model = TorchGaussianMixture(
            n_components=2,
            max_iter=gmm_max_iter,
            tol=gmm_tol,
            random_state=random_state,
            warm_start=True,
        )

        self.distance_function = distance_function
        self.max_iter = max_iter
        self.tol = tol
        self.standardize_distances = standardize_distances

        self.initialize_params = initialize_params
        if initial_bad_mean_quantile is not None and not(0.5 < initial_bad_mean_quantile < 1.0):
            raise ValueError("initial_bad_mean_quantile must be strictly between 0.5 and 1.0")
        bad_quantile = (
            DEFAULT_BAD_QUANTILE if initial_bad_mean_quantile is None else initial_bad_mean_quantile
        )
        if initial_good_mean_quantile is not None and not (
            0.0 <= initial_good_mean_quantile < bad_quantile
        ):
            raise ValueError(
                "initial_good_mean_quantile must be a nonnegative distance quantile "
                "below the bad mean quantile"
            )
        if initial_bad_weight is not None and not(0.0 < initial_bad_weight < 1.0):
            raise ValueError("initial_bad_weight must be strictly between 0.0 and 1.0")
        self.initial_bad_mean_quantile = initial_bad_mean_quantile
        self.initial_good_mean_quantile = initial_good_mean_quantile
        self.initial_bad_weight = initial_bad_weight

        self.check_degenerate_model = check_degenerate_model
        self.degeneracy_check_timing = degeneracy_check_timing
        self.weight_mode = weight_mode
        self.reference_weight_epsilon = reference_weight_epsilon
        self.min_particles = min_particles
        self.degenerate_distance_action = degenerate_distance_action
        self.min_component_separation = min_component_separation
        self.min_good_component_weight = min_good_component_weight

        self.gmm_max_iter = gmm_max_iter
        self.gmm_tol = gmm_tol

        self.n_its = None
        self.converged = False

    def _new_model(self) -> TorchGaussianMixture:
        """
        Creates a new GaussianMixture model. Useful to reset the object's state.
        """
        model = TorchGaussianMixture(
            n_components=2,
            max_iter=self.gmm_max_iter,
            tol=self.gmm_tol,
            random_state=self.model.random_state,
            warm_start=True,
        )

        return model

    def _initialize_model_params(self, distances: torch.Tensor) -> None:
        """Set component weights and initialize means from distance quantiles."""
        bad_weight = DEFAULT_BAD_WEIGHT if self.initial_bad_weight is None else self.initial_bad_weight

        component_weights = torch.tensor(
            [1.0 - bad_weight, bad_weight],
            dtype=distances.dtype,
            device=distances.device,
        )

        bad_quantile = DEFAULT_BAD_QUANTILE if self.initial_bad_mean_quantile is None else self.initial_bad_mean_quantile
        good_quantile = (
            0.5 if self.initial_good_mean_quantile is None else self.initial_good_mean_quantile
        )
        quantiles_for_means = torch.tensor(
            [good_quantile, bad_quantile], dtype=distances.dtype, device=distances.device
        )
        component_means = torch.quantile(distances.reshape(-1), quantiles_for_means)

        self.model.means_init = component_means.reshape(2, 1)
        self.model.weights_init = component_weights

    def _preprocess_distances(
        self, distances: torch.Tensor, clip_distances: bool = False
    ) -> Tuple[torch.Tensor, float, float]:
        """
        Optionally clips the minimum distances to the 0.005 quantile, and/or standardizes
        them to zero mean and standard deviation of one.
        """
        if distances.numel() < self.min_particles:
            raise _UnusableGMM("too_few_distances", distances)

        raw_distances = distances
        if clip_distances:
            distance_clip_min = torch.quantile(distances, 0.005)
            distances = distances.clip(min=distance_clip_min)

        spread = distances.std(unbiased=False)
        dist_range = distances.max() - distances.min()
        if not torch.isfinite(spread) or dist_range < 1.0e-8:
            if self.degenerate_distance_action == "error":
                raise ValueError(
                    "Cannot fit GMM: particle distances have nonfinite spread or "
                    "a range below 1e-8."
                )
            raise _UnusableGMM("constant_distances", raw_distances)

        if not self.standardize_distances:
            return distances, 0.0, 1.0

        std = distances.std().clamp_min(1.0e-8)
        mean = distances.mean()

        return (distances - mean) / std, mean.item(), std.item()

    def _get_good_component_idx(self):
        """
        Returns the index of the component of the GMM model with a lower mean.
        """
        return torch.argmin(self.model.means_.mean(dim=1))

    def _get_model_means(self) -> Tuple[float, float]:
        """
        Returns the GMM model's two scalar means
        """
        return self.model.means_[0, 0].item(), self.model.means_[1, 0].item()

    def _get_model_variances(self) -> Tuple[float, float]:
        """
        Returns the GMM model's two scalar variances
        """
        return self.model.covariances_[0].item(), self.model.covariances_[1].item()

    def _get_model_component_weights(self) -> Tuple[float, float]:
        """
        Returns the GMM model's weight for each of its components. The order
        they are returned in matches the internal model's order, which does
        not necessarily mean the 'good' component is the first one. To identify
        the good coomponent use ``self._get_good_component_idx()`
        """
        return self.model.weights_[0].item(), self.model.weights_[1].item()

    def _responsibility_weights(
        self, model: TorchGaussianMixture, distances: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Calculate posterior probabilities of belonging to the good GMM component.

        Enforce non-increasing weights with increasing distance using a
        cumulative minimum.
        """
        good_component = self._get_good_component_idx()
        raw = model.predict_proba(distances)[:, good_component]
        order = torch.argsort(distances.reshape(-1))
        sorted_raw = raw[order]

        sorted_cummin = sorted_raw.cummin(dim=0).values
        peak_idx = int(sorted_raw.argmax())
        sorted_peak = sorted_raw.clone()
        sorted_peak[:peak_idx] = sorted_raw[peak_idx]
        sorted_peak[peak_idx:] = sorted_raw[peak_idx:].cummin(dim=0).values

        cummin = torch.empty_like(raw)
        peak = torch.empty_like(raw)
        cummin[order] = sorted_cummin
        peak[order] = sorted_peak

        return raw, cummin, peak

    def _degeneracy_checks(self) -> Tuple[bool, bool]:
        """
        Checks whether the two components of a GMM model are degenerate, i.e,
        their means are too close to represent two distinct groups OR the component
        corresponding to 'good' images has too little weight.

        Parameters
        ----------
        model : TorchGaussianMixture
            One-dimensional GMM model with two components already fit to some data
        min_component_separation : float
            Threshold used to check for degeneracy. The model will be considered
            degenerate if
            ``abs(mean_2 - mean_1) / sqrt(variance_1 + variance_2) < min_component_separation``.
        min_component_weight : float
            Minimum weight for the 'good' GMM component. If k is the index of the
            component with a lower mean, the model will be considered degenerate if
            ``model.weights_[k] < min_component_weight``.

        Returns
        -------
        degenerate_separation : bool
            True if the model fails the separation check, False otherwise
        degenerate_weight : bool
            True if the model fails the minimum weight check, False otherwise
        """
        mean1, mean2 = self._get_model_means()
        variance1, variance2 = self._get_model_variances()

        distance_between_means_sq = (mean2 - mean1) ** 2
        normalized_separation_sq = distance_between_means_sq / (variance1 + variance2)
        degenerate_separation = bool(
            normalized_separation_sq < self.min_component_separation**2
        )

        good_component_weight = self._get_model_component_weights()[
            self._get_good_component_idx()
        ]
        degenerate_weight = good_component_weight < self.min_good_component_weight

        return degenerate_separation, degenerate_weight

    def _fit_one_iteration(
        self,
        images: torch.Tensor,
        reference: torch.Tensor,
        initialize_params: bool = False,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        bool,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """
        Performs one iteration of the GMM estimation procedure:
        1. Calculate distances from each image to the reference.
        2. Fit GMM to the distance distribution
        3. Calculate image weights as probabilities given by the GMM.
        4. Update reference as the new weighted average.
        """
        distances = self.distance_function(images, reference)
        std_distances, _, _ = self._preprocess_distances(distances)

        # Prepare distances for the TorchGaussianMixture model
        if std_distances.ndim == 1:
            std_distances = std_distances[:, None]

        if initialize_params:
            self._initialize_model_params(std_distances)

        self.model.fit(std_distances)

        parameters = (self.model.means_, self.model.covariances_, self.model.weights_)
        finite_parameters = all(torch.isfinite(p).all() for p in parameters)
        valid_covariances = torch.all(self.model.covariances_ > 0)
        valid_weights = torch.all(self.model.weights_ > 0)
        if not (finite_parameters and valid_covariances and valid_weights):
            raise _UnusableGMM("invalid_gmm", distances)

        raw_responsibilities, cummin_weights, peak_weights = (
            self._responsibility_weights(self.model, std_distances)
        )
        weights = peak_weights if self.weight_mode == "peak" else raw_responsibilities

        if not all(
            torch.isfinite(w).all() and bool(((w >= 0) & (w <= 1)).all())
            for w in (raw_responsibilities, cummin_weights, peak_weights)
        ):
            raise RuntimeError("Got invalid responsibilities from GMM")

        degeneracy = (None, None)
        if self.check_degenerate_model and self.degeneracy_check_timing == "each-iteration":
            degeneracy = self._degeneracy_checks()
            if any(degeneracy):
                raise _UnusableGMM(
                    "degenerate_components",
                    distances,
                    raw_responsibilities,
                    cummin_weights,
                    peak_weights,
                    model_valid=True,
                    degeneracy=degeneracy,
                )

        # Reject a collapsed correction before it can corrupt the next reference.
        if weights.mean() < 1.0e-4 or (
            weights.sum() < 0.05 * raw_responsibilities.sum()
        ):
            raise _UnusableGMM(
                "collapsed_weights",
                distances,
                raw_responsibilities,
                cummin_weights,
                peak_weights,
                model_valid=True,
                degeneracy=degeneracy,
            )

        # Reshape weights to allow broadcasting over images
        weight_shape = (images.shape[0],) + (1,) * (images.ndim - 1)
        weights = weights.view(weight_shape)

        next_reference = weighted_average(images, weights, eps=self.reference_weight_epsilon)
        if not torch.isfinite(next_reference).all():
            raise _UnusableGMM(
                "invalid_reference",
                distances,
                raw_responsibilities,
                cummin_weights,
                peak_weights,
                model_valid=True,
                degeneracy=degeneracy,
            )
        rel_change = torch.linalg.norm(next_reference - reference) / (
            torch.linalg.norm(reference) + 1.0e-8
        )

        return (
            distances,
            weights,
            next_reference,
            bool(rel_change < self.tol),
            raw_responsibilities,
            cummin_weights,
            peak_weights,
        )

    @torch.inference_mode()
    def fit(
        self,
        images: torch.Tensor,
        reference: Optional[torch.Tensor] = None,
    ) -> EstimatorResult:
        """
        Coordinates the whole GMM robust estimation process:
        1. Calculate initial reference (if not provided)
        2. Calculate distances from each image to the reference
        3. Fit a 2-component GMM to the distance distribution
        4. Use GMM model to assign weights to each image
        5. Calculate new reference as the weighted average of the images.
        6. If the change in the reference is small enough or the number
        of iterations exceeds ``self.max_iter``, stop. Otherwise go back
        to step 2, using the newly calculated reference.

        Parameters
        ----------
        images : torch.Tensor
            Tensor of shape ``(n_images, *image_shape)`` containing the images to
            be averaged using the robust IRLS procedure, batched along the first
            dimension of the ``images`` tensor.
        reference : Optional[torch.Tensor], optional
            Initial reference for the robust averaging (e.g. the average of
            all the images). Should match the shape of one image.
            If not provided, it will the default to the average of the
            input images (i.e. ``reference = images.mean(dim=0)``).

        Returns
        -------
        torch.Tensor
            The robust average produced by the estimator on its final iteration.
        torch.Tensor or None
            The weights each particle received on the last iteration of the
            estimation process. The robust average output is the average
            of the input images weighted by these weights. Will only be None
            if the maximum number of iterations is set to zero.
            Will only be None if the maximum number of iterations is set to zero.
        torch.Tensor or None
            The distance from each particle to the reference that each particle
            got on the estimator's last iteration. These are the distances that
            the GMM was fit to in order to calculate the final image weights.
            They are not the distances from each image to the output estimate,
            but to the previous reference, which was used as input to the last
            iteration.
            Will only be None if the maximum number of iterations is set to zero.
        """
        # Reset the GMM to avoid carrying over state from previous fit() calls
        self.model = self._new_model()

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
        diagnostic_weights = None
        raw_responsibilities = None
        cummin_weights = None
        peak_weights = None
        model_valid = False
        fallback_reason = "no_iterations" if self.max_iter == 0 else None
        decided_degenerate = None
        degenerate_separation = None
        degenerate_weight = None
        self.converged = False
        self.n_its = 0

        for i in range(self.max_iter):
            self.n_its = i + 1

            model_valid = False
            try:
                (
                    distances,
                    weights,
                    next_reference,
                    converged,
                    raw_responsibilities,
                    cummin_weights,
                    peak_weights,
                ) = self._fit_one_iteration(
                    images,
                    reference,
                    initialize_params=self.initialize_params and i == 0,
                )
            except _UnusableGMM as exc:
                distances = exc.distances
                diagnostic_weights = exc.peak if self.weight_mode == "peak" else exc.raw
                raw_responsibilities = exc.raw
                cummin_weights = exc.cummin
                peak_weights = exc.peak
                model_valid = exc.model_valid
                degenerate_separation, degenerate_weight = exc.degeneracy
                fallback_reason = exc.reason
                decided_degenerate = True
                weights = torch.ones_like(weights)
                reference = images.mean(dim=0)
                break

            model_valid = True
            diagnostic_weights = weights
            if self.check_degenerate_model and self.degeneracy_check_timing == "each-iteration":
                degenerate_separation, degenerate_weight = False, False
                decided_degenerate = False
            reference = next_reference
            if converged:
                self.converged = True
                break

        if (
            self.check_degenerate_model
            and self.degeneracy_check_timing == "final"
            and model_valid
            and fallback_reason is None
        ):
            degenerate_separation, degenerate_weight = self._degeneracy_checks()
            decided_degenerate = degenerate_separation or degenerate_weight
            if decided_degenerate:
                fallback_reason = "degenerate_components"
                weights = torch.ones_like(weights)
                reference = images.mean(dim=0)
                self.converged = False

        # Missing parameters/weight arrays indicate that this iteration did not
        # produce a valid fitted model. Do not report a stale warm-started model.
        missing = (float("nan"), float("nan"))
        diagnostics = GMMDiagnostics(
            distances=distances,
            standardized_distances=self.standardize_distances,
            means=self._get_model_means() if model_valid else missing,
            variances=self._get_model_variances() if model_valid else missing,
            component_weights=(
                self._get_model_component_weights() if model_valid else missing
            ),
            weights=diagnostic_weights,
            cummin_weights=cummin_weights,
            raw_responsibilities=raw_responsibilities,
            peak_weights=peak_weights,
            decided_degenerate=decided_degenerate,
            decided_too_close=degenerate_separation,
            decided_too_small=degenerate_weight,
            fallback_reason=fallback_reason,
            gmm_converged=self.model.converged_ if model_valid else None,
            gmm_n_iter=self.model.n_iter_ if model_valid else None,
        )
        return EstimatorResult(
            estimate=reference,
            weights=weights.view(-1, 1, 1),
            gmm_diagnostics=diagnostics,
        )
