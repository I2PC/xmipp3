from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
from xmippPyModules.robustAveragingTools.fourier_irls_estimator import JointIRLSFourier
from xmippPyModules.robustAveragingTools.irls_estimator import IRLSMEstimator
from xmippPyModules.robustAveragingTools.results import EstimatorResult


class ImageData(NamedTuple):
    images: torch.Tensor
    variance: torch.Tensor
    std: torch.Tensor


class ADMMData(NamedTuple):
    real: ImageData
    fourier: ImageData
    ctf: torch.Tensor | None = None


@dataclass
class ADMMState:
    referenceReal: torch.Tensor
    referenceFourier: torch.Tensor
    dualVars: torch.Tensor
    mu: float


class ADMMIterationResult(NamedTuple):
    nextReal: torch.Tensor
    nextFourier: torch.Tensor
    weightsReal: torch.Tensor
    weightsFourier: torch.Tensor
    nextRealTransformed: torch.Tensor


class ADMMEstimator:
    """ADMM estimator coupling real-space and Fourier-space IRLS updates."""

    def __init__(
        self,
        irlsReal: IRLSMEstimator,
        irlsFourier: JointIRLSFourier,
        maxIter: int,
        initialMu: float,
        fourierMultiplier: float,
        atol: float = 1.0e-4,
        rtol: float = 1.0e-4,
        eps: float = 1.0e-8,
    ) -> None:
        self.irlsReal = irlsReal
        self.irlsFourier = irlsFourier
        self.maxIter = maxIter
        self.atol = atol
        self.rtol = rtol
        self.initialMu = initialMu
        self.fourierMultiplier = fourierMultiplier
        self.eps = eps

        self.converged = False
        self.nIts = None

    def realUpdate(
        self,
        *,
        data: ADMMData,
        state: ADMMState,
        realIrlsMaxIter: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Solves the real-space subproblem with IRLS"""
        # Pass signal shape from real reference to preserve odd dimensions
        realShape = state.referenceReal.shape[-2:]
        priorMean = torch.fft.irfft2(
            state.referenceFourier + state.dualVars / state.mu,
            s=realShape,
            norm="ortho",
        )
        return self.irlsReal.solve(
            images=data.real.images,
            imageVariance=data.real.variance,
            imageStd=data.real.std,
            reference=state.referenceReal,
            priorMean=priorMean,
            priorVariance=1.0 / state.mu,
            maxIterOverride=realIrlsMaxIter,
        )

    def fourierUpdate(
        self,
        *,
        data: ADMMData,
        state: ADMMState,
        nextRealTransformed: torch.Tensor,
        fourierIrlsMaxIter: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Solves the Fourier-space subproblem with the joint IRLS approach"""
        priorMean = nextRealTransformed - state.dualVars / state.mu
        priorVariance = self.fourierMultiplier * (1.0 / state.mu)

        return self.irlsFourier.solve(
            images=data.fourier.images,
            imageVariance=data.fourier.variance,
            imageStd=data.fourier.std,
            ctf=data.ctf,
            reference=state.referenceFourier,
            priorMean=priorMean,
            priorVariance=priorVariance,
            maxIterOverride=fourierIrlsMaxIter,
            fourierTransformImages=False,
        )

    def fitOneIteration(
        self,
        *,
        data: ADMMData,
        state: ADMMState,
        realIrlsMaxIter: int | None = None,
        fourierIrlsMaxIter: int | None = None,
    ) -> ADMMIterationResult:
        # Real update
        nextReal, realUpdateWeights = self.realUpdate(
            data=data,
            state=state,
            realIrlsMaxIter=realIrlsMaxIter,
        )

        # Fourier space update
        nextRealTransformed = torch.fft.rfft2(nextReal, norm="ortho")
        nextFourier, fourierUpdateWeights = self.fourierUpdate(
            data=data,
            state=state,
            nextRealTransformed=nextRealTransformed,
            fourierIrlsMaxIter=fourierIrlsMaxIter,
        )

        return ADMMIterationResult(
            nextReal=nextReal,
            nextFourier=nextFourier,
            weightsReal=realUpdateWeights,
            weightsFourier=fourierUpdateWeights,
            nextRealTransformed=nextRealTransformed,
        )

    def fit(
        self,
        images: torch.Tensor,
        *,
        reference: torch.Tensor | None = None,
        imagesFourier: torch.Tensor | None = None,
        initialReferenceReal: torch.Tensor | None = None,
        initialReferenceFourier: torch.Tensor | None = None,
        imageVarianceReal: torch.Tensor | None = None,
        imageStdReal: torch.Tensor | None = None,
        imageVarianceFourier: torch.Tensor | None = None,
        imageStdFourier: torch.Tensor | None = None,
        ctf: torch.Tensor | None = None,
    ) -> EstimatorResult:
        data = self.prepareData(
            images=images,
            imagesFourier=imagesFourier,
            imageVarianceReal=imageVarianceReal,
            imageStdReal=imageStdReal,
            imageVarianceFourier=imageVarianceFourier,
            imageStdFourier=imageStdFourier,
            ctf=ctf,
        )

        state = self.initializeState(
            data=data,
            reference=reference,
            initialReferenceReal=initialReferenceReal,
            initialReferenceFourier=initialReferenceFourier,
        )

        results = None
        self.converged = False
        for i in range(self.maxIter):
            results = self.fitOneIteration(
                data=data,
                state=state,
                realIrlsMaxIter=min(5 + i, self.irlsReal.maxIter),
                fourierIrlsMaxIter=min(5 + i, self.irlsFourier.maxIter),
            )

            # Update dual variables
            primalResidual = results.nextFourier - results.nextRealTransformed
            state.dualVars += state.mu * primalResidual

            # Convergence check only every five iterations to save time
            if i % 5 != 4:
                state.referenceReal = results.nextReal
                state.referenceFourier = results.nextFourier
                continue

            # Calculate residual norms for convergence check before updating references
            primalNorm, dualNorm, epsPrimal, epsDual = self.residuals(
                state=state,
                results=results,
                primalResidual=primalResidual,
            )

            state.referenceReal = results.nextReal
            state.referenceFourier = results.nextFourier

            if primalNorm < epsPrimal and dualNorm < epsDual:
                self.converged = True
                break

            state.mu = self.muUpdate(state.mu, primalNorm, dualNorm)

        # NOTE: final estimate calculation and weight aggregation could be changed
        # for something better

        # Return mean of real and fourier references as final reference
        realShape = state.referenceReal.shape[-2:]
        fourierRefToReal = torch.fft.irfft2(
            state.referenceFourier, s=realShape, norm="ortho"
        )
        estimate = 0.5 * (state.referenceReal + fourierRefToReal)

        # Aggregate real and fourier weights into per-image scores
        if results is None:
            weightShape = (images.shape[0],) + (1,) * (images.ndim - 1)
            aggWeights = torch.ones(
                size=weightShape, dtype=images.dtype, device=images.device
            )
        else:
            spatialDims = tuple(range(1, images.ndim))  # first dim is batch
            aggWeightsReal = results.weightsReal.mean(dim=spatialDims, keepdim=True)
            aggWeightsFourier = results.weightsFourier.mean(
                dim=spatialDims, keepdim=True
            )
            aggWeights = 0.5 * (aggWeightsReal + aggWeightsFourier)

        return EstimatorResult(
            estimate=estimate,
            weights=aggWeights,
        )

    def muUpdate(self, mu: float, primalNorm: float, dualNorm: float) -> float:
        if primalNorm > 10 * dualNorm:
            return 2.0 * mu
        if dualNorm > 10 * primalNorm:
            return 0.5 * mu
        return mu

    def residuals(
        self,
        *,
        state: ADMMState,
        results: ADMMIterationResult,
        primalResidual: torch.Tensor,
    ) -> tuple[float, float, np.float64, np.float64]:
        nextReal = results.nextReal
        nextRealTransformed = results.nextRealTransformed
        nextFourier = results.nextFourier

        p = nextFourier.numel()  # number of restrictions
        n = nextReal.numel()  # number of primal variables
        primalNorm = torch.linalg.norm(primalResidual).item()
        dualNorm = (
            state.mu * torch.linalg.norm(nextFourier - state.referenceFourier).item()
        )

        epsPrimal = np.sqrt(p) * self.atol + self.rtol * max(
            torch.linalg.norm(nextRealTransformed).item(),
            torch.linalg.norm(nextFourier).item(),
        )
        epsDual = (
            np.sqrt(n) * self.atol
            + self.rtol * torch.linalg.norm(state.dualVars).item()
        )

        return primalNorm, dualNorm, epsPrimal, epsDual

    def prepareData(
        self,
        images: torch.Tensor,
        imagesFourier: torch.Tensor | None = None,
        imageVarianceReal: torch.Tensor | None = None,
        imageStdReal: torch.Tensor | None = None,
        imageVarianceFourier: torch.Tensor | None = None,
        imageStdFourier: torch.Tensor | None = None,
        ctf: torch.Tensor | None = None,
    ) -> ADMMData:
        """Prepare real- and Fourier-space image data for ADMM estimation."""
        if imagesFourier is None:
            imagesFourier = torch.fft.rfft2(images, norm="ortho")

        imageVarianceReal, imageStdReal = self.irlsReal.getSafeVariance(
            images,
            imageVarianceReal,
            imageStdReal,
        )

        imageVarianceFourier, imageStdFourier = self.irlsFourier.getSafeVariance(
            imagesFourier,
            imageVarianceFourier,
            imageStdFourier,
        )

        return ADMMData(
            real=ImageData(
                images=images,
                variance=imageVarianceReal,
                std=imageStdReal,
            ),
            fourier=ImageData(
                images=imagesFourier,
                variance=imageVarianceFourier,
                std=imageStdFourier,
            ),
            ctf=ctf,
        )

    def initializeState(
        self,
        data: ADMMData,
        reference: torch.Tensor | None = None,
        initialReferenceReal: torch.Tensor | None = None,
        initialReferenceFourier: torch.Tensor | None = None,
    ) -> ADMMState:
        """Initialize references, dual variables, and penalty parameter."""
        givenGeneralReference = reference is not None
        givenSpecificReferences = (
            initialReferenceReal is not None or initialReferenceFourier is not None
        )
        if givenGeneralReference and givenSpecificReferences:
            raise ValueError(
                "Cannot provide both a general ``reference`` and space-specific references for ADMM"
            )

        if reference is not None:
            initialReferenceReal = reference
            initialReferenceFourier = torch.fft.rfft2(reference, norm="ortho")

        if initialReferenceReal is None:
            initialReferenceReal = data.real.images.mean(dim=0)

        if initialReferenceFourier is None:
            initialReferenceFourier = data.fourier.images.mean(dim=0)

        return ADMMState(
            referenceReal=initialReferenceReal,
            referenceFourier=initialReferenceFourier,
            dualVars=torch.zeros_like(initialReferenceFourier),
            mu=self.initialMu,
        )
