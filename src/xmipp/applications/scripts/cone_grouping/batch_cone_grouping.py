#!/usr/bin/env python3
"""/***************************************************************************
*
* Authors:     Andres Contreras Santos
*
* CNB-CSIC
*
* This program is free software; you can redistribute it and/or modify
* it under the terms of the GNU General Public License as published by
* the Free Software Foundation; either version 2 of the License, or
* (at your option) any later version.
*
* This program is distributed in the hope that it will be useful,
* but WITHOUT ANY WARRANTY; without even the implied warranty of
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
* GNU General Public License for more details.
*
* You should have received a copy of the GNU General Public License
* along with this program; if not, write to the Free Software
* Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA
* 02111-1307  USA
*
*  All comments concerning this program package may be sent to the
*  e-mail address 'xmipp@cnb.csic.es'
***************************************************************************/
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import starfile
from xmippPyModules.coneGroupingTools.alignment import alignAssignments
from xmippPyModules.coneGroupingTools.cone_grouping import (
    Assignments,
    groupProjectionDirections,
)
from xmippPyModules.coneGroupingTools.euler import EulerAngles, eulerZyzToMatrix
from xmippPyModules.coneGroupingTools.references import (
    deduplicateWithSymmetry,
    generateReferenceOrientations,
    minDistanceBetweenDirections,
)
from xmippPyModules.coneGroupingTools.symmetry import (
    SUPPORTED_SYMMETRIES,
    generateSymmetries,
)

# Xmipp STAR labels without the leading underscore used in the file.
ANGLE_ROT_COL = "angleRot"
ANGLE_TILT_COL = "angleTilt"
ANGLE_PSI_COL = "anglePsi"
FLIP_COL = "flip"
SHIFT_X_COL = "shiftX"
SHIFT_Y_COL = "shiftY"
CONE_GROUP_COL = "cone_group"
ANGULAR_DISTANCE_COL = "angular_distance_deg"
ASSIGNMENT_FALLBACK_COL = "assignment_fallback"
PARTICLE_COUNT_COL = "n_particles"


def getProjectionAlignment(data: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Convert Xmipp projection rows to orientation matrices and centering shifts.

    The input angles are in degrees. An omitted flip column means no input
    reflections. The input DataFrame is preserved for building the output.
    """
    columns = [ANGLE_ROT_COL, ANGLE_TILT_COL, ANGLE_PSI_COL, SHIFT_X_COL, SHIFT_Y_COL]
    missing = [column for column in columns if column not in data.columns]
    if missing:
        raise ValueError(f"Missing projection alignment columns: {', '.join(missing)}")
    if data.empty:
        raise ValueError("Particle metadata contains no particles")

    geometry = (
        data[columns]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=float, copy=True, na_value=np.nan)
    )
    invalidColumns = ~np.isfinite(geometry).all(axis=0)
    if invalidColumns.any():
        invalid = [column for column, bad in zip(columns, invalidColumns) if bad]
        raise ValueError(
            f"Expected finite numeric values in columns: {', '.join(invalid)}"
        )

    rot, tilt, psi = np.deg2rad(geometry[:, :3]).T
    shifts = geometry[:, 3:]
    if FLIP_COL in data.columns:
        flips = data[FLIP_COL]
        if not flips.isin([False, True]).all():
            raise ValueError(f"Column {FLIP_COL} must contain only booleans or 0/1")
        flipped = flips.to_numpy(dtype=bool)
        # Match Scipion's conversion of flipped Xmipp projection geometry.
        tilt[flipped] += np.pi
        psi[flipped] *= -1
        shifts[flipped, 0] *= -1

    return eulerZyzToMatrix(EulerAngles(rot=rot, tilt=tilt, psi=psi)), shifts


def prepareAssignmentColumns(data: pd.DataFrame, groupColumn: str) -> pd.DataFrame:
    """Validate output names and preserve any previous default grouping."""
    diagnostics = {ANGULAR_DISTANCE_COL, ASSIGNMENT_FALLBACK_COL}
    generatedColumns = diagnostics | {ANGLE_PSI_COL, FLIP_COL, SHIFT_X_COL, SHIFT_Y_COL}
    if groupColumn in generatedColumns:
        raise ValueError(f"Group output column {groupColumn!r} is reserved")
    if collisions := diagnostics.intersection(data.columns):
        raise ValueError(
            "Input metadata already has diagnostic columns: "
            f"{', '.join(sorted(collisions))}"
        )
    if groupColumn not in data.columns:
        return data

    # If the grouping column is already present, accept only the default name
    if groupColumn != CONE_GROUP_COL:
        raise ValueError(
            f"Group output column {groupColumn!r} already exists in input metadata"
        )

    # And add an "input_" prefix to the input group column
    prefix = f"input_{CONE_GROUP_COL}"
    previousGroupColumn = prefix
    suffix = 2
    while previousGroupColumn in data.columns:
        previousGroupColumn = f"{prefix}_{suffix}"
        suffix += 1
    return data.rename(columns={CONE_GROUP_COL: previousGroupColumn})


def buildAssignmentMetadata(
    data: pd.DataFrame,
    assignments: Assignments,
    alignmentPsi: np.ndarray,
    flip: np.ndarray,
    alignedShifts: np.ndarray,
    groupColumn: str,
) -> pd.DataFrame:
    """
    Build one metadata row per assignment.

    Alignment arrays must follow the same order as ``assignments``.
    ``assignments.particleIndices`` selects positional rows from
    ``data``, whose order remains the original input particle order.
    Input rows are copied before modification.
    Output group identifiers are one-based.
    """
    result = data.iloc[assignments.particleIndices].copy().reset_index(drop=True)
    result[ANGULAR_DISTANCE_COL] = np.rad2deg(assignments.angularDistances)
    result[ASSIGNMENT_FALLBACK_COL] = assignments.fallback.astype(np.int8)

    result[groupColumn] = assignments.groupIndices.astype(np.int64) + 1
    result[ANGLE_PSI_COL] = np.rad2deg(alignmentPsi)
    result[FLIP_COL] = flip.astype(np.int8)
    result[SHIFT_X_COL] = alignedShifts[:, 0]
    result[SHIFT_Y_COL] = alignedShifts[:, 1]

    return result


def buildReferenceMetadata(
    angles: EulerAngles,
    assignments: Assignments,
) -> pd.DataFrame:
    """Build reference metadata, including zero counts for empty groups.

    Output angles are in degrees and group identifiers are one-based.
    Counts describe memberships, so their sum equals the number of
    assignments rather than necessarily the number of input particles.
    """
    nReferences = len(angles.rot)

    return pd.DataFrame(
        {
            CONE_GROUP_COL: np.arange(1, nReferences + 1),
            ANGLE_ROT_COL: np.rad2deg(angles.rot),
            ANGLE_TILT_COL: np.rad2deg(angles.tilt),
            ANGLE_PSI_COL: np.rad2deg(angles.psi),
            PARTICLE_COUNT_COL: np.bincount(
                assignments.groupIndices, minlength=nReferences
            ),
        }
    )


def buildArgumentParser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        "--input-xmd",
        required=True,
        type=Path,
        help=(
            "XMD with a single particle table. Required columns are "
            f"{ANGLE_ROT_COL}, {ANGLE_TILT_COL}, {ANGLE_PSI_COL} (degrees), "
            f"{SHIFT_X_COL}, and {SHIFT_Y_COL}. {FLIP_COL} is optional."
        ),
    )
    parser.add_argument(
        "--out-star",
        required=True,
        type=Path,
        help=(
            "New STAR file with one row per particle-to-cone assignment. "
            f"{ANGLE_PSI_COL}, {FLIP_COL}, {SHIFT_X_COL}, and {SHIFT_Y_COL} "
            f"describe the new 2D alignment. {ANGLE_ROT_COL} and {ANGLE_TILT_COL} "
            "retain their input values."
        ),
    )
    parser.add_argument(
        "--out-group-column",
        type=str,
        default=CONE_GROUP_COL,
        help=(
            "Output column for group IDs. Must be unused, except that existing "
            f"{CONE_GROUP_COL} values are preserved under input_{CONE_GROUP_COL} "
            "or a numbered variant when using the default name."
        ),
    )
    parser.add_argument(
        "--out-reference-md",
        type=Path,
        help="New STAR file with the generated references.",
    )
    parser.add_argument(
        "--n-groups",
        type=int,
        default=100,
        help="Number of classes to group projection directions in",
    )
    parser.add_argument(
        "--grouping-batch-size",
        type=int,
        default=1024,
        help="Batch size used to process the viewing directions when grouping",
    )
    parser.add_argument(
        "--symmetry-group",
        type=str,
        default="c1",
        help=f"Symmetry group of the volume. Supported groups: {SUPPORTED_SYMMETRIES}.",
    )
    parser.add_argument(
        "--deduplicate-references",
        action="store_true",
        default=False,
        help=(
            "Eliminate redundant reference viewing directions, taking the object's "
            "symmetry into account. Two directions will be considered redundant when "
            "their angular distance when considering symmetries falls below half the "
            "minimum angular distance between all pairs of original references when "
            "not considering symmetries.\n"
            "Enabling this option means that the final number of groups may be lower "
            "than the specified number of groups (selected through --n-groups)."
        ),
    )

    parser.add_argument(
        "--grouping-mode",
        choices=("nearest", "threshold", "min-threshold"),
        default="nearest",
        help=(
            "Assign to the nearest reference or to all references within a radius. "
            "'min-threshold' mode calculates the minimum angular radius necessary to "
            "leave no unassigned particles."
        ),
    )
    parser.add_argument(
        "--angular-radius-deg",
        type=float,
        help=(
            "Inclusive angular radius in degrees, required in threshold mode (0 to 90). "
            "Membership allows for round-off at the cutoff."
        ),
    )
    parser.add_argument(
        "--unassigned-policy",
        choices=("error", "nearest"),
        default="error",
        help="Threshold mode: fail on uncovered particles or use a marked nearest fallback",
    )

    return parser


def _validateGroupingArguments(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> None:
    if args.n_groups <= 0:
        parser.error("--n-groups must be positive")
    if args.grouping_batch_size <= 0:
        parser.error("--grouping-batch-size must be positive")

    if args.grouping_mode == "threshold":
        radius = args.angular_radius_deg
        if radius is None:
            parser.error("--angular-radius-deg is required in threshold mode")
        if not math.isfinite(radius) or not 0 <= radius <= 90:
            parser.error("--angular-radius-deg must be finite and between 0 and 90")
    elif args.angular_radius_deg is not None or args.unassigned_policy != "error":
        parser.error(
            "--angular-radius-deg and --unassigned-policy nearest require threshold mode"
        )


def _validateOutputPaths(
    parser: argparse.ArgumentParser, outStar: Path, outReferenceMd: Path | None
) -> None:
    if outReferenceMd is not None and outStar.resolve() == outReferenceMd.resolve():
        parser.error("--out-star and --out-reference-md must use different paths")
    for path in (outStar, outReferenceMd):
        if path is None:
            continue
        if path.exists():
            parser.error(f"Output path already exists: {path}")
        if not path.parent.is_dir():
            parser.error(f"Output directory does not exist: {path.parent}")


def main():
    parser = buildArgumentParser()
    args = parser.parse_args()
    _validateGroupingArguments(parser, args)
    _validateOutputPaths(parser, args.out_star, args.out_reference_md)

    try:
        symmetries = generateSymmetries(sym=args.symmetry_group)
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))

    try:
        data = starfile.read(args.input_xmd)
        if not isinstance(data, pd.DataFrame):
            raise ValueError("Expected a single particle metadata table in one XMD data block")
        data = prepareAssignmentColumns(data, args.out_group_column)
        particleMatrices, shifts = getProjectionAlignment(data)
    except (OSError, ValueError) as exc:
        parser.error(f"{args.input_xmd}: {exc}")

    referenceAngles, referenceMatrices = generateReferenceOrientations(n=args.n_groups)
    referenceDirections = referenceMatrices[:, 2, :]

    if args.deduplicate_references:
        threshold = 0.5 * minDistanceBetweenDirections(
            referenceDirections, considerMirrors=True
        )
        keepMask = deduplicateWithSymmetry(
            directions=referenceDirections,
            symmetries=symmetries,
            angularDistanceThreshold=threshold,
            batchSize=args.grouping_batch_size,
            considerMirrors=True,
        )
        referenceAngles = referenceAngles[keepMask]
        referenceMatrices = referenceMatrices[keepMask]
        referenceDirections = referenceMatrices[:, 2, :]

    particleDirections = particleMatrices[..., 2, :]

    try:
        assignments = groupProjectionDirections(
            directions=particleDirections,
            references=referenceDirections,
            symmetries=symmetries,
            considerMirrors=True,
            batchSize=args.grouping_batch_size,
            mode=args.grouping_mode,
            angularRadius=(
                None
                if args.angular_radius_deg is None
                else np.deg2rad(args.angular_radius_deg)
            ),
            unassignedPolicy=args.unassigned_policy,
        )
    except ValueError as exc:
        parser.error(str(exc))
    del particleDirections, referenceDirections

    print(
        f"Maximum distance from particle to reference: {assignments.angularDistances.max()}"
    )
    print(
        f"Mean distance from particle to reference: {assignments.angularDistances.mean()}"
    )

    alignmentPsi, flip, alignedShifts = alignAssignments(
        particleMatrices3d=particleMatrices,
        particleShifts2d=shifts,
        referenceMatrices3d=referenceMatrices,
        assignments=assignments,
        symmetries=symmetries,
        batchSize=args.grouping_batch_size,
    )
    del symmetries
    del particleMatrices, referenceMatrices

    outputData = buildAssignmentMetadata(
        data=data,
        assignments=assignments,
        alignmentPsi=alignmentPsi,
        flip=flip,
        alignedShifts=alignedShifts,
        groupColumn=args.out_group_column,
    )
    try:
        starfile.write(data=outputData, filename=args.out_star)
        if args.out_reference_md is not None:
            referenceMd = buildReferenceMetadata(
                angles=referenceAngles,
                assignments=assignments,
            )
            starfile.write(data=referenceMd, filename=args.out_reference_md)
    except OSError as exc:
        parser.error(str(exc))

    fallbackCount = int(assignments.fallback.sum())
    if fallbackCount:
        print(
            f"WARNING: nearest-reference fallback used for {fallbackCount}/{len(data)} "
            f"particles; see {ASSIGNMENT_FALLBACK_COL} in the output.",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
