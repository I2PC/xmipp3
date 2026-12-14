#!/usr/bin/env python3
from __future__ import annotations

import argparse
import warnings
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any, Literal, TypeAlias, cast, get_args

import mrcfile
import numpy as np
import pandas as pd
import starfile
import torch
from xmippPyModules.robustAveragingTools.admm_estimator import ADMMEstimator
from xmippPyModules.robustAveragingTools.data import (
    MDL_ITEM_ID_COLUMN,
    MDL_REF_COLUMN,
    readImages,
)
from xmippPyModules.robustAveragingTools.fourier_irls_estimator import (
    JointIRLSFourier,
    WeightApproach,
)

# Import estimator types
from xmippPyModules.robustAveragingTools.gmm_estimator import RecursiveGMMEstimator
from xmippPyModules.robustAveragingTools.irls_estimator import IRLSMEstimator

# Utilities: masks, weighted averages
from xmippPyModules.robustAveragingTools.masks import (
    createCircularMask,
    createLowpassRfftMask,
)
from xmippPyModules.robustAveragingTools.utils import weightedAverage

# Import weight and distance functions
from xmippPyModules.robustAveragingTools.weights import (
    calculateBetaAuto,
    smoothRedescendingWeightsModulus,
    smoothRedescendingWeightsNorm,
    tagareWeightPrecomputed,
)

Estimator: TypeAlias = (
    RecursiveGMMEstimator | ADMMEstimator | JointIRLSFourier | IRLSMEstimator
)
EstimatorType = Literal["irls", "fourier_irls", "admm"]
ESTIMATOR_TYPES: tuple[str, ...] = get_args(EstimatorType)

UNASSIGNED_GROUP_VALUE = -1

DEFAULT_SMOOTH_DELTA: dict[WeightApproach, float] = {
    "per-image": 1.5,
    "per-coefficient": 1.5,
}

DEFAULT_MAX_ITERATIONS: dict[EstimatorType, int] = {
    "irls": 50,
    "fourier_irls": 50,
    "admm": 30,
}

DEFAULT_LOWPASS_MASK_CUTOFF = 0.25

ROBUST_WEIGHT_COL = "wRobust"
STD_ROBUST_WEIGHT_COL = "wRobustStd"
GMM_WEIGHT_COL = "wRobustGmm"
MAX_ABS_PIXEL = 1e6

DEFAULT_OUTLIER_PROPORTION_FOR_AVERAGES = 0.1

AVERAGE_STACK_OUTPUTS = (
    ("outCorrectedAvgs", "unmaskedCorrectedAverage"),
    ("outOriginalAvgs", "unmaskedOriginalAverage"),
    ("outLowWeightAvgs", "unmaskedLowWeightAverage"),
    ("outHighWeightAvgs", "unmaskedHighWeightAverage"),
)


@dataclass
class IOConfig:
    inputXmd: Path
    outStar: Path | None = None
    outCorrectedAvgs: Path | None = None
    outOriginalAvgs: Path | None = None
    outLowWeightAvgs: Path | None = None
    outHighWeightAvgs: Path | None = None
    outlierProportionForAvgs: float = DEFAULT_OUTLIER_PROPORTION_FOR_AVERAGES
    groupByColumn: str = MDL_REF_COLUMN
    overwrite: bool = False


@dataclass
class GMMConfig:
    externalMaxIter: int
    internalMaxIter: int
    initialBadWeight: float
    initialBadQuantile: float
    checkDegenerate: bool
    minComponentSeparation: float
    minGoodComponentWeight: float


@dataclass
class EstimatorConfig:
    estimatorType: EstimatorType
    maxIter: int
    tolerance: float
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class PipelineConfig:
    device: str
    io: IOConfig
    estimator: EstimatorConfig
    gmm: GMMConfig | None = None


@dataclass(frozen=True)
class FourierOptions:
    weightApproach: WeightApproach
    delta: float
    lowpassMaskCutoff: float | None


def resolveFourierOptions(
    *,
    weightApproach: WeightApproach,
    delta: float | None,
    lowpassMask: bool,
    lowpassMaskCutoff: float | None,
) -> FourierOptions:
    if delta is None:
        delta = DEFAULT_SMOOTH_DELTA[weightApproach]

    if not lowpassMask:
        lowpassMaskCutoff = None
    elif lowpassMaskCutoff is None:
        lowpassMaskCutoff = DEFAULT_LOWPASS_MASK_CUTOFF

    return FourierOptions(
        weightApproach=weightApproach,
        delta=delta,
        lowpassMaskCutoff=lowpassMaskCutoff,
    )


@dataclass
class ClassProcessingResults:
    """
    Object containing the results of processing a class that will be used later
    in the pipeline.

    Attributes
    ----------
    unmaskedCorrectedAverage : np.ndarray
        The robust weighted average produced by the estimator.
    unmaskedOriginalAverage : np.ndarray
        The conventional unweighted class average.
    robustWeights : np.ndarray
        Array of shape ``(n,)`` containing the weight (or aggregated per-image score)
        each image received in the robust estimation.
        For GMM estimators, this will contain the pre-GMM weights.
    gmmWeights : np.ndarray, optional
        Array of shape ``(n,)`` containing the weight each image received after
        GMM reweighting. Set to None for non-GMM estimators. Default is None.
    unmaskedLowWeightAverage, unmaskedHighWeightAverage : np.ndarray, optional
        The (unweighted) averages of the 10 percent of images with lowest
        and highest weights, respectively.
        These can be None if said subsets are not well-defined (e.g., because the
        estimator produced constant weights), or if they have not been requested.
    """

    unmaskedCorrectedAverage: np.ndarray
    unmaskedOriginalAverage: np.ndarray
    robustWeights: np.ndarray
    gmmWeights: np.ndarray | None = None
    unmaskedLowWeightAverage: np.ndarray | None = None
    unmaskedHighWeightAverage: np.ndarray | None = None


def buildArgumentParser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Robust averaging for 2D classes",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--device",
        type=str,
        choices=["cpu", "cuda"],
        default="cpu",
        help="Compute device for PyTorch",
    )

    # Input/Output parameters
    ioGroup = parser.add_argument_group("Input/Output parameters")
    ioGroup.add_argument(
        "--input-xmd",
        dest="inputXmd",
        metavar="INPUT_XMD",
        required=True,
        type=Path,
        help=(
            "Path to the .xmd file containing paths to the images and the "
            "classification info."
        ),
    )
    ioGroup.add_argument(
        "--out-star",
        dest="outStar",
        metavar="OUT_STAR",
        type=Path,
        help="Path to the output .star file",
    )
    ioGroup.add_argument(
        "--out-corrected-avgs",
        dest="outCorrectedAvgs",
        metavar="OUT_CORRECTED_AVGS",
        type=Path,
        help="Path to output .mrcs file for corrected class averages",
    )
    ioGroup.add_argument(
        "--out-original-avgs",
        dest="outOriginalAvgs",
        metavar="OUT_ORIGINAL_AVGS",
        type=Path,
        help="Path to output .mrcs file for original class averages",
    )
    ioGroup.add_argument(
        "--out-low-weight-avgs",
        dest="outLowWeightAvgs",
        metavar="OUT_LOW_WEIGHT_AVGS",
        type=Path,
        help="Path to output .mrcs file for the average of the images with lowest weights in each class",
    )
    ioGroup.add_argument(
        "--out-high-weight-avgs",
        dest="outHighWeightAvgs",
        metavar="OUT_HIGH_WEIGHT_AVGS",
        type=Path,
        help="Path to output .mrcs file for the average of the images with highest weights in each class",
    )
    ioGroup.add_argument(
        "--outlier-proportion-for-avgs",
        dest="outlierProportionForAvgs",
        metavar="OUTLIER_PROPORTION_FOR_AVGS",
        type=float,
        default=DEFAULT_OUTLIER_PROPORTION_FOR_AVERAGES,
        help="Proportion of images to use to calculate averages of images with lowest or highest weights",
    )
    ioGroup.add_argument(
        "--group-by-column",
        dest="groupByColumn",
        metavar="GROUP_BY_COLUMN",
        type=str,
        default=MDL_REF_COLUMN,
        help=f"Column by which images are grouped (default: '{MDL_REF_COLUMN}')",
    )
    ioGroup.add_argument(
        "--overwrite",
        action=argparse.BooleanOptionalAction,
        help="Overwrite image stacks and star files if they already exist on the requested paths.",
        default=False,
    )

    # Shared estimator hyperparameters
    estimatorGroup = parser.add_argument_group("Shared estimator options")
    estimatorGroup.add_argument(
        "--estimator-tolerance",
        dest="estimatorTolerance",
        metavar="ESTIMATOR_TOLERANCE",
        type=float,
        default=1.0e-4,
        help=(
            "Tolerance convergence threshold for the estimator. Iterative methods "
            "will stop when the relative change to the reference is below this "
            "threshold (or when they reach the specified maximum number of iterations)."
        ),
    )
    estimatorGroup.add_argument(
        "--estimator-max-iter",
        dest="estimatorMaxIter",
        metavar="ESTIMATOR_MAX_ITER",
        type=int,
        help=(
            "Maximum number of iterations for the estimator. For GMM estimators, "
            "this means the number of iterations for the most external GMM layer."
        ),
    )

    # GMM options
    gmmGroup = parser.add_argument_group("GMM reweighting options")
    gmmGroup.add_argument(
        "--gmm",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Apply GMM reweighting after the main estimator",
    )

    gmmGroup.add_argument(
        "--gmm-external-max-iter",
        dest="gmmExternalMaxIter",
        metavar="GMM_EXTERNAL_MAX_ITER",
        type=int,
        default=15,
    )
    gmmGroup.add_argument(
        "--gmm-internal-max-iter",
        dest="gmmInternalMaxIter",
        metavar="GMM_INTERNAL_MAX_ITER",
        type=int,
        default=25,
        help=(
            "Number of iterations used to fit the internal GMM model on each "
            "external iteration."
        ),
    )
    gmmGroup.add_argument(
        "--gmm-initial-bad-weight",
        dest="gmmInitialBadWeight",
        metavar="GMM_INITIAL_BAD_WEIGHT",
        type=float,
        help="Initial weight for the GMM component with a lower mean.",
    )
    gmmGroup.add_argument(
        "--gmm-initial-bad-quantile",
        dest="gmmInitialBadQuantile",
        metavar="GMM_INITIAL_BAD_QUANTILE",
        type=float,
        help=(
            "Quantile (between 0 and 0.5) used to initialize the mean of the GMM "
            "component with a lower mean weight. This is a quantile for the weights, "
            "so the estimator will internally flip it to a value between 0.5 and 1."
        ),
    )
    gmmGroup.add_argument(
        "--gmm-check-degenerate",
        dest="gmmCheckDegenerate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Check the final GMM fit for degeneracy after convergence or when the "
            "outer iteration limit is reached."
        ),
    )
    gmmGroup.add_argument(
        "--gmm-min-component-sep",
        dest="gmmMinComponentSep",
        metavar="GMM_MIN_COMPONENT_SEP",
        type=float,
        default=0.5,
        help="Minimum relative separation between the two GMM components.",
    )
    gmmGroup.add_argument(
        "--gmm-min-good-weight",
        dest="gmmMinGoodWeight",
        metavar="GMM_MIN_GOOD_WEIGHT",
        type=float,
        default=0.4,
        help="Minimum weight for the good (lower distance) component of the GMM model.",
    )

    # Subparsers for algorithm-specific hyperparameters
    subparsers = parser.add_subparsers(
        dest="estimatorType",
        required=True,
        help=f"Choice of estimation procedure. Options are {ESTIMATOR_TYPES}.",
    )

    # IRLS options
    subparsers.add_parser("irls", help="Standard IRLS procedure")

    # ADMM options
    admmParser = subparsers.add_parser("admm", help="ADMM optimization procedure")
    admmParser.add_argument(
        "--initial-mu",
        dest="initialMu",
        metavar="INITIAL_MU",
        type=float,
        default=1.0,
    )
    admmParser.add_argument(
        "--fourier-multiplier",
        dest="fourierMultiplier",
        metavar="FOURIER_MULTIPLIER",
        type=float,
        default=1.0,
    )
    admmParser.add_argument(
        "--internal-max-iter",
        dest="internalMaxIter",
        metavar="INTERNAL_MAX_ITER",
        type=int,
        default=15,
        help="Maximum number of iterations for the real-space and Fourier-space sub-estimators",
    )
    admmParser.add_argument(
        "--fourier-delta",
        dest="fourierDelta",
        metavar="FOURIER_DELTA",
        type=float,
        help="Delta scale parameter for the Fourier estimator",
    )
    admmParser.add_argument(
        "--fourier-weight-approach",
        dest="fourierWeightApproach",
        type=str,
        choices=get_args(WeightApproach),
        default="per-coefficient",
        help="Weight approach for the Fourier estimator",
    )
    admmParser.add_argument(
        "--fourier-lowpass-mask",
        dest="fourierLowpassMask",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use a lowpass mask in the Fourier estimator",
    )
    admmParser.add_argument(
        "--fourier-lowpass-mask-cutoff",
        dest="fourierLowpassMaskCutoff",
        metavar="FOURIER_LOWPASS_MASK_CUTOFF",
        type=float,
        help=(
            "Normalized lowpass mask cutoff frequency. Only used if "
            "'--fourier-lowpass-mask' is also passed as an argument "
            f"(default is {DEFAULT_LOWPASS_MASK_CUTOFF})."
        ),
    )

    # Fourier IRLS options
    fourierIrlsParser = subparsers.add_parser(
        "fourier_irls", help="IRLS procedure on Fourier coefficients"
    )
    fourierIrlsParser.add_argument(
        "--delta",
        type=float,
        help=(
            "Delta scale parameter for redescending weights (defaults based "
            "on --weight-approach)"
        ),
    )
    fourierIrlsParser.add_argument(
        "--weight-approach",
        dest="weightApproach",
        type=str,
        choices=get_args(WeightApproach),
        default="per-coefficient",
    )
    fourierIrlsParser.add_argument(
        "--lowpass-mask",
        dest="lowpassMask",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use lowpass mask",
    )
    fourierIrlsParser.add_argument(
        "--lowpass-mask-cutoff",
        dest="lowpassMaskCutoff",
        metavar="LOWPASS_MASK_CUTOFF",
        type=float,
        help=(
            "Normalized lowpass mask cutoff frequency. Only used if '--lowpass-mask' "
            f"is also passed as an argument (default is {DEFAULT_LOWPASS_MASK_CUTOFF})."
        ),
    )

    return parser


def parsePipelineConfig(args: argparse.Namespace) -> PipelineConfig:
    ioCfg = IOConfig(
        inputXmd=args.inputXmd,
        outStar=args.outStar,
        outCorrectedAvgs=args.outCorrectedAvgs,
        outOriginalAvgs=args.outOriginalAvgs,
        outLowWeightAvgs=args.outLowWeightAvgs,
        outHighWeightAvgs=args.outHighWeightAvgs,
        outlierProportionForAvgs=args.outlierProportionForAvgs,
        groupByColumn=args.groupByColumn,
        overwrite=args.overwrite,
    )

    if args.estimatorType == "fourier_irls":
        methodParams = {
            "fourier_options": resolveFourierOptions(
                weightApproach=args.weightApproach,
                delta=args.delta,
                lowpassMask=args.lowpassMask,
                lowpassMaskCutoff=args.lowpassMaskCutoff,
            )
        }
    elif args.estimatorType == "admm":
        methodParams = {
            "initial_mu": args.initialMu,
            "fourier_multiplier": args.fourierMultiplier,
            "internal_max_iter": args.internalMaxIter,
            "fourier_options": resolveFourierOptions(
                weightApproach=args.fourierWeightApproach,
                delta=args.fourierDelta,
                lowpassMask=args.fourierLowpassMask,
                lowpassMaskCutoff=args.fourierLowpassMaskCutoff,
            ),
        }
    else:
        methodParams = {}

    # Resolve dynamic default for maxIter
    maxIter = args.estimatorMaxIter
    if maxIter is None:
        maxIter = DEFAULT_MAX_ITERATIONS.get(args.estimatorType, 50)

    estimatorCfg = EstimatorConfig(
        estimatorType=args.estimatorType,
        maxIter=maxIter,
        tolerance=args.estimatorTolerance,
        params=methodParams,
    )

    gmmCfg = None
    if args.gmm:
        gmmCfg = GMMConfig(
            externalMaxIter=args.gmmExternalMaxIter,
            internalMaxIter=args.gmmInternalMaxIter,
            initialBadWeight=args.gmmInitialBadWeight,
            # GMM works with distances internally, so the quantile has to be flipped
            initialBadQuantile=(
                None
                if args.gmmInitialBadQuantile is None
                else 1.0 - args.gmmInitialBadQuantile
            ),
            checkDegenerate=args.gmmCheckDegenerate,
            minComponentSeparation=args.gmmMinComponentSep,
            minGoodComponentWeight=args.gmmMinGoodWeight,
        )

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        warnings.warn(
            "Requested CUDA compute device but CUDA is unavailable. Using CPU instead."
        )
        device = "cpu"

    return PipelineConfig(device=device, io=ioCfg, estimator=estimatorCfg, gmm=gmmCfg)


def validateItemIds(data: pd.DataFrame, name: str) -> None:
    """Validate that metadata contains unique, nonmissing particle IDs."""
    if MDL_ITEM_ID_COLUMN not in data.columns:
        raise ValueError(f"{name} metadata does not contain '{MDL_ITEM_ID_COLUMN}'.")

    if data[MDL_ITEM_ID_COLUMN].isna().any():
        raise ValueError(f"{name} metadata contains missing particle identifiers.")

    if data[MDL_ITEM_ID_COLUMN].duplicated().any():
        raise ValueError(
            f"{name} metadata contains duplicated '{MDL_ITEM_ID_COLUMN}' values."
        )


def validateAssignments(data: pd.DataFrame, groupByColumn: str) -> pd.Series:
    """Validate particle assignments and return the group IDs as integers."""
    keys = [MDL_ITEM_ID_COLUMN, groupByColumn]

    missingColumns = [key for key in keys if key not in data.columns]
    if missingColumns:
        raise ValueError(
            f"Input metadata is missing required columns: {missingColumns}."
        )

    if data[keys].isna().any().any():
        raise ValueError("Input metadata contains missing particle or group IDs.")

    # Normalize group values for validation, without modifying the input.
    pairs = data[keys].copy()
    pairs[groupByColumn] = pd.to_numeric(
        pairs[groupByColumn],
        errors="raise",
    )
    groups = pairs[groupByColumn].to_numpy()

    if (
        not np.isfinite(groups).all()
        or (groups < 0).any()
        or (groups != np.floor(groups)).any()
    ):
        raise ValueError("Group identifiers must be finite, nonnegative integers.")

    if pairs.duplicated().any():
        raise ValueError(
            "Input metadata contains repeated particle assignments "
            "within the same group."
        )

    return pairs[groupByColumn].astype(np.int64)


def initializeIrls(
    config: EstimatorConfig, unmaskedImages: torch.Tensor, maskedImages: torch.Tensor
) -> IRLSMEstimator:
    # Calculate the automatic scaling parameter for the distance or weight functions.
    autoBeta = calculateBetaAuto(imgs=unmaskedImages, mult=1.0)

    # Calculate norms and flatten images for precomputed versions of
    # distance or weight functions
    maskedImagesFlat = maskedImages.flatten(1)
    imageNormSq = maskedImagesFlat.square().sum(dim=1)
    imageNorms = imageNormSq.sqrt()

    def tagareWeightFunction(
        unusedImages: torch.Tensor,
        reference: torch.Tensor,
        unusedStd: torch.Tensor,
    ):
        return tagareWeightPrecomputed(
            imagesFlat=maskedImagesFlat,
            imageNorms=imageNorms,
            imageNormSq=imageNormSq,
            reference=reference,
            beta=autoBeta,
        )

    return IRLSMEstimator(
        weightFunction=tagareWeightFunction,
        maxIter=config.maxIter,
        tol=config.tolerance,
    )


def buildFourierIrls(
    options: FourierOptions,
    *,
    imageShape: torch.Size,
    device: torch.device,
    maxIter: int,
    tolerance: float,
) -> JointIRLSFourier:
    if options.weightApproach == "per-coefficient":
        weightFunction = partial(smoothRedescendingWeightsModulus, delta=options.delta)
    else:
        weightFunction = partial(smoothRedescendingWeightsNorm, delta=options.delta)

    mask = None
    if options.lowpassMaskCutoff is not None:
        maskNp = createLowpassRfftMask(
            imageShape=imageShape,
            cutoff=options.lowpassMaskCutoff,
            unit="normalized",
        )
        mask = torch.as_tensor(maskNp, device=device)

    solver = IRLSMEstimator(
        weightFunction=weightFunction,
        maxIter=maxIter,
        tol=tolerance,
    )
    return JointIRLSFourier(
        irlsSolver=solver,
        weightApproach=options.weightApproach,
        mask=mask,
    )


def initializeFourierIrls(
    config: EstimatorConfig, unmaskedImages: torch.Tensor, maskedImages: torch.Tensor
) -> JointIRLSFourier:
    return buildFourierIrls(
        options=config.params["fourier_options"],
        imageShape=unmaskedImages.shape[1:],
        device=unmaskedImages.device,
        maxIter=config.maxIter,
        tolerance=config.tolerance,
    )


def initializeAdmm(
    config: EstimatorConfig, unmaskedImages: torch.Tensor, maskedImages: torch.Tensor
) -> ADMMEstimator:
    params = config.params

    realIrlsConfig = cast(
        EstimatorConfig, replace(config, maxIter=params["internal_max_iter"])
    )
    realIrls = initializeIrls(realIrlsConfig, unmaskedImages, maskedImages)
    fourierIrls = buildFourierIrls(
        options=params["fourier_options"],
        imageShape=unmaskedImages.shape[1:],
        device=unmaskedImages.device,
        maxIter=params["internal_max_iter"],
        tolerance=config.tolerance,
    )

    return ADMMEstimator(
        irlsReal=realIrls,
        irlsFourier=fourierIrls,
        maxIter=config.maxIter,
        initialMu=params["initial_mu"],
        fourierMultiplier=params["fourier_multiplier"],
    )


ESTIMATOR_INITIALIZERS = {
    "irls": initializeIrls,
    "fourier_irls": initializeFourierIrls,
    "admm": initializeAdmm,
}


def initializeEstimator(
    pipelineConfig: PipelineConfig,
    unmaskedImages: torch.Tensor,
    maskedImages: torch.Tensor,
):
    gmmConfig = pipelineConfig.gmm
    estimatorConfig = pipelineConfig.estimator
    estimatorType = estimatorConfig.estimatorType

    estimator = ESTIMATOR_INITIALIZERS[estimatorType](
        estimatorConfig, unmaskedImages, maskedImages
    )

    if gmmConfig is None:
        return estimator

    def distanceFunction(images, reference):
        weights = estimator.fit(images, reference=reference).weights
        # Weights are aggregated per-image and have shape (n, 1, ..., 1)
        return -weights.reshape(-1)

    return RecursiveGMMEstimator(
        distanceFunction=distanceFunction,
        maxIter=gmmConfig.externalMaxIter,
        tol=estimatorConfig.tolerance,
        initialBadMeanQuantile=gmmConfig.initialBadQuantile,
        initialBadWeight=gmmConfig.initialBadWeight,
        gmmMaxIter=gmmConfig.internalMaxIter,
        checkDegenerateModel=gmmConfig.checkDegenerate,
        minComponentSeparation=gmmConfig.minComponentSeparation,
        minGoodComponentWeight=gmmConfig.minGoodComponentWeight,
    )


def validImageMask(images: torch.Tensor) -> np.ndarray:
    """Reject nonfinite pixels and absolute values above MAX_ABS_PIXEL."""
    return (images.abs() <= MAX_ABS_PIXEL).flatten(1).all(dim=1).numpy()


def processClass(
    images: torch.Tensor,
    pipelineConfig: PipelineConfig,
) -> ClassProcessingResults:
    """Estimate averages and weights for the valid images in one class."""
    maskNp = createCircularMask(
        imageShape=tuple(images.shape[1:]),
        radius=images.shape[1] // 2,
    )
    maskTensor = torch.from_numpy(maskNp).to(
        device=images.device,
        dtype=images.dtype,
    )
    maskedImages = images * maskTensor

    estimator = initializeEstimator(
        pipelineConfig, unmaskedImages=images, maskedImages=maskedImages
    )
    reference = maskedImages.mean(dim=0)

    result = estimator.fit(images=maskedImages, reference=reference)
    fitWeightsNp = result.weights.detach().cpu().numpy().reshape(-1)

    gmmDistances = result.gmmDistances
    if gmmDistances is None:
        robustWeightsNp = fitWeightsNp
        gmmWeightsNp = None
    else:
        robustWeightsNp = -gmmDistances.detach().cpu().numpy().reshape(-1)
        gmmWeightsNp = fitWeightsNp

    io = pipelineConfig.io

    unmaskedCorrectedAverage = (
        weightedAverage(images, result.weights).detach().cpu().numpy()
    )
    unmaskedOriginalAverage = images.mean(dim=0).detach().cpu().numpy()

    weights = fitWeightsNp

    highWeightAverage = None
    if io.outHighWeightAvgs:
        outlierProportion = io.outlierProportionForAvgs
        topWeight = np.quantile(weights, 1.0 - outlierProportion)
        highMask = weights >= topWeight

        if highMask.any():
            highWeightAverage = images[highMask].mean(dim=0).detach().cpu().numpy()

    lowWeightAverage = None
    if io.outLowWeightAvgs:
        outlierProportion = io.outlierProportionForAvgs
        bottomWeight = np.quantile(weights, outlierProportion)
        lowMask = weights <= bottomWeight

        if lowMask.any():
            lowWeightAverage = images[lowMask].mean(dim=0).detach().cpu().numpy()

    return ClassProcessingResults(
        unmaskedCorrectedAverage=unmaskedCorrectedAverage,
        unmaskedOriginalAverage=unmaskedOriginalAverage,
        unmaskedLowWeightAverage=lowWeightAverage,
        unmaskedHighWeightAverage=highWeightAverage,
        robustWeights=robustWeightsNp,
        gmmWeights=gmmWeightsNp,
    )


def writeWeightsToDataframe(
    writeMetadata: pd.DataFrame,
    robustWeightsNp: np.ndarray,
    gmmWeightsNp: np.ndarray | None,
    rowIndex: pd.Index,
    groupByValue: int,
    epsStd: float = 1.0e-6,
) -> None:
    """
    Store each particle's group and all weights from its best assignment.
    The input ``writeMetadata`` should be indexed by ``MDL_ITEM_ID_COLUMN``.
    """
    std = robustWeightsNp.std()
    standardizedWeights = (
        (robustWeightsNp - robustWeightsNp.mean()) / std
        if std > epsStd
        else np.zeros_like(robustWeightsNp)
    )

    weightsByColumn = {
        ROBUST_WEIGHT_COL: robustWeightsNp,
        STD_ROBUST_WEIGHT_COL: standardizedWeights,
    }
    if gmmWeightsNp is not None:
        weightsByColumn[GMM_WEIGHT_COL] = gmmWeightsNp

    for column, values in weightsByColumn.items():
        if not np.isfinite(values).all():
            raise ValueError(
                f"Group {groupByValue} produced nonfinite {column} values."
            )

        writeMetadata.loc[rowIndex, column] = values


def allocateAverageStacks(
    ioConfig: IOConfig,
    inputMetadataDf: pd.DataFrame,
    nClasses: int,
) -> dict[str, tuple[Path, np.ndarray]]:
    stackPath = Path(
        str(inputMetadataDf["image"].to_numpy()[0]).split("@", maxsplit=1)[1]
    )

    with mrcfile.open(stackPath, header_only=True) as mrc:
        nx = mrc.header.nx
        ny = mrc.header.ny

    averageStacks: dict[str, tuple[Path, np.ndarray]] = {}
    averageStacksShape = (nClasses, ny, nx)

    for pathField, resultField in AVERAGE_STACK_OUTPUTS:
        path = getattr(ioConfig, pathField)
        if path:
            averageStacks[resultField] = (
                path,
                np.empty(averageStacksShape, dtype=np.float32),
            )

    return averageStacks


def getWeightColumns(pipelineConfig: PipelineConfig):
    baseWeightCols = [ROBUST_WEIGHT_COL, STD_ROBUST_WEIGHT_COL]
    if pipelineConfig.gmm is None:
        return baseWeightCols
    return baseWeightCols + [GMM_WEIGHT_COL]


def storeClassAverages(
    averageStacks: dict[str, tuple[Path, np.ndarray]],
    index: int,
    classResults: ClassProcessingResults | None,
) -> None:
    for resultField, (_, stack) in averageStacks.items():
        average = None if classResults is None else getattr(classResults, resultField)
        stack[index] = 0.0 if average is None else average


def processClasses(
    groups: Iterable[tuple[int, pd.DataFrame]],
    pipelineConfig: PipelineConfig,
    averageStacks: dict[str, tuple[Path, np.ndarray]],
    outMd: pd.DataFrame | None,
    weightColumns: list[str],
) -> tuple[set[Any], dict[int, int]]:
    """Fill averages and optional weights, returning excluded IDs and per-class counts."""
    excludedIds = set()
    excludedByClass = {}
    for index, (classValue, classData) in enumerate(groups):
        images = readImages(data=classData)
        valid = validImageMask(images)
        excludedRows = classData.loc[~valid]
        if not excludedRows.empty:
            excludedIds.update(excludedRows[MDL_ITEM_ID_COLUMN])
            excludedByClass[classValue] = len(excludedRows)
            if outMd is not None:
                outMd.loc[excludedRows.index, weightColumns] = 0.0

        if not valid.any():
            # Preserve the class-to-stack index for consumers of standalone output.
            storeClassAverages(averageStacks, index, None)
            continue

        classResults = processClass(
            images[valid].to(pipelineConfig.device), pipelineConfig
        )

        storeClassAverages(averageStacks, index, classResults)

        if outMd is not None:
            writeWeightsToDataframe(
                groupByValue=classValue,
                writeMetadata=outMd,
                rowIndex=classData.index[valid],
                robustWeightsNp=classResults.robustWeights,
                gmmWeightsNp=classResults.gmmWeights,
            )

    return excludedIds, excludedByClass


def main() -> None:
    parser = buildArgumentParser()
    args = parser.parse_args()
    pipelineConfig = parsePipelineConfig(args)

    inputMetadataDf = pd.DataFrame(starfile.read(pipelineConfig.io.inputXmd))

    groupByColumn = pipelineConfig.io.groupByColumn
    inputMetadataDf[groupByColumn] = validateAssignments(inputMetadataDf, groupByColumn)
    groups = inputMetadataDf.groupby(groupByColumn, sort=True)

    weightColumns = getWeightColumns(pipelineConfig)
    outMd = None
    if pipelineConfig.io.outStar is not None:
        outMd = inputMetadataDf[[MDL_ITEM_ID_COLUMN, groupByColumn]].copy()
        for column in weightColumns:
            outMd[column] = np.nan

    averageStacks = allocateAverageStacks(
        ioConfig=pipelineConfig.io,
        inputMetadataDf=inputMetadataDf,
        nClasses=groups.ngroups,
    )

    excludedIds, excludedByClass = processClasses(
        groups, pipelineConfig, averageStacks, outMd, weightColumns
    )

    if excludedIds:
        classes = ", ".join(
            f"{classId} ({count})" for classId, count in excludedByClass.items()
        )
        warnings.warn(
            f"Excluded {len(excludedIds)} particle image(s) with NaN, infinite, or "
            f"extreme pixel values. Classes: {classes}.",
            stacklevel=1,
        )

    for path, stack in averageStacks.values():
        mrcfile.write(name=path, data=stack, overwrite=pipelineConfig.io.overwrite)

    if outMd is not None:
        if outMd[weightColumns].isna().any().any():
            raise RuntimeError("Some particles were not assigned weights.")

        outputGroups = outMd[groupByColumn]
        if outputGroups.isna().any() or (outputGroups < 0).any():
            raise RuntimeError("Some particles were not assigned a valid group.")

        outMd[groupByColumn] = outputGroups.astype(np.int64)

        starfile.write(
            data=outMd, filename=args.outStar, overwrite=pipelineConfig.io.overwrite
        )


if __name__ == "__main__":
    main()
