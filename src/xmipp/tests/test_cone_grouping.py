import importlib.util
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "applications/scripts/cone_grouping/batch_cone_grouping.py"
)


def quarterTurns():
    import numpy as np

    quarter = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    return np.stack([np.eye(3), quarter, np.diag([-1, -1, 1]), quarter.T])


class ConeGroupingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if importlib.util.find_spec("numpy") is None:
            raise unittest.SkipTest("Cone grouping tests require NumPy")

    def testNearestResolvesSymmetryMirrorsAndTies(self):
        import numpy as np
        from xmippPyModules.coneGroupingTools.cone_grouping import (
            groupProjectionDirections,
        )

        x, y, z = np.eye(3)
        directions = np.array([y, -x, z])
        references = np.array([x, x, z])
        symmetries = quarterTurns()

        for considerMirrors, expectedSymmetries in (
            (False, [1, 2, 0]),
            (True, [1, 0, 0]),
        ):
            with self.subTest(considerMirrors=considerMirrors):
                result = groupProjectionDirections(
                    directions,
                    references,
                    symmetries,
                    considerMirrors=considerMirrors,
                    batchSize=2,
                )
                np.testing.assert_array_equal(result.particleIndices, [0, 1, 2])
                np.testing.assert_array_equal(result.groupIndices, [0, 0, 2])
                np.testing.assert_array_equal(
                    result.symmetryIndices, expectedSymmetries
                )
                np.testing.assert_allclose(result.angularDistances, 0, atol=1e-12)
                self.assertFalse(result.fallback.any())

    def testThresholdPreservesOverlapAndFlagsOnlyUncoveredParticles(self):
        import numpy as np
        from xmippPyModules.coneGroupingTools.cone_grouping import (
            groupProjectionDirections,
        )

        x, y, z = np.eye(3)
        args = (
            np.array([(x + y) / np.sqrt(2), -x, z]),
            np.array([x, y]),
            np.eye(3)[None, ...],
        )
        options = dict(mode="threshold", angularRadius=np.deg2rad(50), batchSize=2)

        with self.assertRaisesRegex(ValueError, "1/3 particles.*90"):
            groupProjectionDirections(*args, **options)

        result = groupProjectionDirections(*args, **options, unassignedPolicy="nearest")
        np.testing.assert_array_equal(result.particleIndices, [0, 0, 1, 2])
        np.testing.assert_array_equal(result.groupIndices, [0, 1, 0, 0])
        np.testing.assert_allclose(np.rad2deg(result.angularDistances), [45, 45, 0, 90])
        np.testing.assert_array_equal(result.fallback, [False, False, False, True])

    def testFixedThresholdIncludesTheAngularBoundary(self):
        import numpy as np
        from xmippPyModules.coneGroupingTools.cone_grouping import (
            groupProjectionDirections,
        )

        azimuths = np.deg2rad([15.8999, 15.9, 15.9001])
        directions = np.column_stack(
            [np.cos(azimuths), np.sin(azimuths), np.zeros_like(azimuths)]
        )
        result = groupProjectionDirections(
            directions,
            np.eye(3)[:1],
            np.eye(3)[None],
            mode="threshold",
            angularRadius=np.deg2rad(15.9),
            unassignedPolicy="nearest",
        )

        np.testing.assert_array_equal(result.particleIndices, [0, 1, 2])
        np.testing.assert_array_equal(result.fallback, [False, False, True])

    def testZeroThresholdCoversIdenticalGeneratedDirections(self):
        import numpy as np
        from xmippPyModules.coneGroupingTools.cone_grouping import (
            groupProjectionDirections,
        )
        from xmippPyModules.coneGroupingTools.references import (
            generateReferenceOrientations,
        )

        _, matrices = generateReferenceOrientations(100)
        directions = matrices[:, 2, :]
        result = groupProjectionDirections(
            directions, directions, np.eye(3)[None], mode="threshold", angularRadius=0
        )

        np.testing.assert_array_equal(result.particleIndices, np.arange(100))
        np.testing.assert_array_equal(result.groupIndices, np.arange(100))
        self.assertFalse(result.fallback.any())

    def testMinThresholdUsesTheMinimumCoveringCutoffAcrossBatches(self):
        import numpy as np
        from xmippPyModules.coneGroupingTools.cone_grouping import (
            groupProjectionDirections,
        )

        # The first particle needs a 45-degree radius and belongs to both cones.
        cutoff = np.sqrt(0.5)
        justOutside = np.nextafter(cutoff, 0)
        directions = np.array(
            [
                [cutoff, cutoff, 0],
                [justOutside, np.sqrt(1 - justOutside**2), 0],
                [1, 0, 0],
            ]
        )
        result = groupProjectionDirections(
            directions,
            np.eye(3)[:2],
            np.eye(3)[None],
            mode="min-threshold",
            batchSize=1,
        )

        np.testing.assert_array_equal(result.particleIndices, [0, 0, 1, 2])
        np.testing.assert_array_equal(result.groupIndices, [0, 1, 1, 0])
        self.assertAlmostEqual(np.rad2deg(result.angularDistances.max()), 45.0)
        self.assertFalse(result.fallback.any())

    def testDeduplicationUsesSymmetryAndOnlyKeptReferences(self):
        import numpy as np
        from xmippPyModules.coneGroupingTools.references import (
            deduplicateWithSymmetry,
        )

        # With C2 these directions lie at 0, 5 and 10 degrees in the same sector.
        # The discarded middle direction must leave the final direction alone.
        azimuths = np.deg2rad([0, 185, 190])
        directions = np.column_stack(
            [np.cos(azimuths), np.sin(azimuths), np.zeros_like(azimuths)]
        )
        keep = deduplicateWithSymmetry(
            directions,
            quarterTurns()[::2],
            angularDistanceThreshold=np.deg2rad(7),
            batchSize=1,
            considerMirrors=False,
        )
        np.testing.assert_array_equal(keep, [True, False, True])

    def testAlignmentTransformsEachAssignmentFromTheOriginalParticle(self):
        import numpy as np
        from xmippPyModules.coneGroupingTools.alignment import alignAssignments
        from xmippPyModules.coneGroupingTools.cone_grouping import Assignments
        from xmippPyModules.coneGroupingTools.euler import (
            EulerAngles,
            eulerZyzToMatrix,
        )

        particleMatrices = eulerZyzToMatrix(
            EulerAngles(
                rot=np.zeros(3),
                tilt=np.deg2rad([0, 180, 0]),
                psi=np.deg2rad([90, 0, 90]),
            )
        )
        referenceMatrices = eulerZyzToMatrix(
            EulerAngles(np.zeros(2), np.zeros(2), np.array([0, np.pi / 2]))
        )
        assignments = Assignments(
            particleIndices=np.array([0, 0, 1, 2]),
            groupIndices=np.array([0, 1, 0, 0]),
            symmetryIndices=np.array([0, 0, 0, 1]),
            angularDistances=np.zeros(4),
            fallback=np.zeros(4, dtype=bool),
        )

        psi, flip, shifts = alignAssignments(
            particleMatrices,
            np.tile([2.0, 3.0], (3, 1)),
            referenceMatrices,
            assignments,
            quarterTurns(),
            batchSize=3,
        )
        np.testing.assert_allclose(np.rad2deg(psi), [-90, 0, 0, 0], atol=1e-12)
        np.testing.assert_array_equal(flip, [False, False, True, False])
        np.testing.assert_allclose(shifts, [[-3, 2], [2, 3], [-2, 3], [2, 3]])


class XmippConeSymmetryTest(unittest.TestCase):
    def testSymmetriesAreIdentityFirstClosedRotationGroups(self):
        import numpy as np
        from xmippPyModules.coneGroupingTools.symmetry import generateSymmetries

        groups = {
            None: 1,
            " c4 ": 4,
            "D1": 2,
            "D3": 6,
            "T": 12,
            "O": 24,
            "I": 60,
            "I1": 60,
            "I2": 60,
            "I3": 60,
            "I4": 60,
        }
        identity = np.eye(3)
        for symbol, count in groups.items():
            with self.subTest(symbol=symbol):
                matrices = generateSymmetries(symbol)
                self.assertEqual(matrices.shape, (count, 3, 3))
                np.testing.assert_array_equal(matrices[0], identity)
                np.testing.assert_allclose(
                    matrices @ matrices.transpose(0, 2, 1),
                    np.broadcast_to(identity, matrices.shape),
                    atol=1e-12,
                    rtol=0,
                )
                np.testing.assert_allclose(
                    np.linalg.det(matrices), 1, atol=1e-12, rtol=0
                )
                for rotation in matrices:
                    products = rotation @ matrices
                    distances = np.max(
                        np.abs(products[:, None] - matrices[None, :]), axis=(2, 3)
                    )
                    self.assertTrue((distances.min(axis=1) < 1e-12).all())

        np.testing.assert_array_equal(generateSymmetries("I"), generateSymmetries("I2"))
        np.testing.assert_allclose(
            generateSymmetries("D1")[1], np.diag([1, -1, -1]), atol=1e-6
        )

    def testPolyhedralGroupsMatchXmippCoordinateConventions(self):
        if importlib.util.find_spec("xmippLib") is None:
            self.skipTest("Convention comparison requires the Xmipp Python binding")
        import numpy as np
        import xmippLib
        from xmippPyModules.coneGroupingTools.symmetry import generateSymmetries

        with tempfile.TemporaryDirectory() as tmpdir:
            tetrahedral = Path(tmpdir) / "tetrahedral.sym"
            tetrahedral.write_text(
                "rot_axis 3 0 0 1\nrot_axis 2 0 0.816496580927726 0.577350269189626\n"
            )
            for symbol in ("T", "O", "I1", "I2", "I3", "I4"):
                with self.subTest(symbol=symbol):
                    definition = str(tetrahedral) if symbol == "T" else symbol
                    expected = np.asarray(
                        xmippLib.SymList().getSymmetryMatrices(definition)
                    )
                    rotations = generateSymmetries(symbol)
                    self.assertEqual(rotations.shape, expected.shape)
                    distances = np.max(
                        np.abs(rotations[:, None] - expected[None, :]), axis=(2, 3)
                    )
                    np.testing.assert_array_less(distances.min(axis=0), 1e-6)
                    np.testing.assert_array_less(distances.min(axis=1), 1e-6)

    def testTetrahedralMatchRecoversTheReferenceOrientation(self):
        import numpy as np
        from xmippPyModules.coneGroupingTools.alignment import alignAssignments
        from xmippPyModules.coneGroupingTools.cone_grouping import (
            groupProjectionDirections,
        )
        from xmippPyModules.coneGroupingTools.euler import (
            EulerAngles,
            eulerZyzToMatrix,
        )
        from xmippPyModules.coneGroupingTools.symmetry import generateSymmetries

        reference = eulerZyzToMatrix(EulerAngles(*np.deg2rad([31, 43, -17])))
        # In Xmipp's convention T has a threefold axis along Z.
        sine = np.sqrt(3) / 2
        threefold = np.array([[-0.5, -sine, 0], [sine, -0.5, 0], [0, 0, 1]])
        particle = reference @ threefold.T
        symmetries = generateSymmetries("T")
        result = groupProjectionDirections(
            particle[None, 2, :],
            reference[None, 2, :],
            symmetries,
            considerMirrors=False,
        )
        selected = symmetries[result.symmetryIndices[0]]
        np.testing.assert_allclose(selected, threefold, atol=1e-6)
        np.testing.assert_allclose(particle @ selected, reference, atol=1e-6)

        shifts = np.array([[2.0, 3.0]])
        psi, flip, alignedShifts = alignAssignments(
            particle[None], shifts, reference[None], result, symmetries
        )
        np.testing.assert_allclose(psi, 0, atol=1e-6)
        self.assertFalse(flip.any())
        np.testing.assert_allclose(alignedShifts, shifts, atol=1e-6)

    def testVectorizedEulerConversionMatchesXmipp(self):
        if importlib.util.find_spec("xmippLib") is None:
            self.skipTest("Euler comparison requires the Xmipp Python binding")
        import numpy as np
        import xmippLib
        from xmippPyModules.coneGroupingTools.euler import (
            EulerAngles,
            eulerZyzToMatrix,
        )

        degrees = np.array([[31, 43, -17], [-73, 0, 32], [21, 180, 110]])
        expected = np.stack([xmippLib.Euler_angles2matrix(*row) for row in degrees])
        actual = eulerZyzToMatrix(EulerAngles(*np.deg2rad(degrees).T))
        np.testing.assert_allclose(actual, expected, atol=1e-12)


class ConeGroupingScriptTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        missing = [
            name
            for name in ("numpy", "pandas", "starfile")
            if importlib.util.find_spec(name) is None
        ]
        if missing:
            raise unittest.SkipTest(f"Cone grouping CLI requires {', '.join(missing)}")

    def testCliNormalizesInputFlipsBeforeAlignment(self):
        import numpy as np
        import pandas as pd
        import starfile

        with tempfile.TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "particles.xmd"
            grouped = Path(tmpdir) / "grouped.star"
            # The first two rows encode the same projection geometry.
            starfile.write(
                pd.DataFrame(
                    {
                        "angleRot": [0, 0, 0],
                        "angleTilt": [90, 270, 90],
                        "anglePsi": [30, -30, 30],
                        "shiftX": [2, -2, 2],
                        "shiftY": [3, 3, 3],
                        "flip": [True, False, False],
                    }
                ),
                source,
            )
            process = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--input-xmd",
                    str(source),
                    "--out-star",
                    str(grouped),
                    "--n-groups",
                    "1",
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(process.returncode, 0, process.stderr)
            assigned = starfile.read(grouped)

        self.assertEqual(assigned["angleTilt"].tolist(), [90, 270, 90])
        self.assertEqual(assigned["flip"].tolist(), [1, 1, 0])
        np.testing.assert_allclose(assigned["anglePsi"], [30, 30, -30])
        np.testing.assert_allclose(assigned["angular_distance_deg"], 0, atol=1e-6)
        expectedShift = [np.sqrt(3) - 1.5, 1 + 1.5 * np.sqrt(3)]
        np.testing.assert_allclose(
            assigned[["shiftX", "shiftY"]],
            np.broadcast_to(expectedShift, (3, 2)),
            atol=1e-6,
        )

    def testCliRejectsInvalidProjectionAlignment(self):
        import pandas as pd
        import starfile

        particle = {
            "angleRot": 0,
            "angleTilt": 90,
            "anglePsi": 30,
            "shiftX": 2,
            "shiftY": 3,
        }
        cases = (
            (
                {key: value for key, value in particle.items() if key != "angleTilt"},
                "Missing projection alignment columns: angleTilt",
            ),
            (
                {**particle, "shiftX": "bad"},
                "Expected finite numeric values in columns: shiftX",
            ),
            (
                {**particle, "anglePsi": float("inf")},
                "Expected finite numeric values in columns: anglePsi",
            ),
            ({**particle, "flip": 2}, "Column flip must contain only booleans or 0/1"),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            for index, (row, error) in enumerate(cases):
                with self.subTest(error=error):
                    source = Path(tmpdir) / f"particles-{index}.xmd"
                    grouped = Path(tmpdir) / "grouped.star"
                    starfile.write(pd.DataFrame([row]), source)
                    process = subprocess.run(
                        [
                            sys.executable,
                            str(SCRIPT),
                            "--input-xmd",
                            str(source),
                            "--out-star",
                            str(grouped),
                        ],
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                    self.assertEqual(process.returncode, 2, process.stderr)
                    self.assertIn(error, process.stderr)
                    self.assertFalse(grouped.exists())

    def testCliValidatesGroupOutputColumn(self):
        import pandas as pd
        import starfile

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "particles.xmd"
            starfile.write(
                pd.DataFrame(
                    {
                        "itemId": [70],
                        "angleRot": [0],
                        "angleTilt": [90],
                        "anglePsi": [30],
                        "shiftX": [2],
                        "shiftY": [3],
                        "cone_group": [42],
                    }
                ),
                source,
            )
            for name, error in (
                ("itemId", "already exists in input metadata"),
                ("anglePsi", "is reserved"),
                ("assignment_fallback", "is reserved"),
                ("my_group", None),
            ):
                with self.subTest(name=name):
                    grouped = root / f"{name}.star"
                    references = root / f"{name}-references.star"
                    process = subprocess.run(
                        [
                            sys.executable,
                            str(SCRIPT),
                            "--input-xmd",
                            str(source),
                            "--out-star",
                            str(grouped),
                            "--out-reference-md",
                            str(references),
                            "--out-group-column",
                            name,
                            "--n-groups",
                            "1",
                        ],
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                    if error is None:
                        self.assertEqual(process.returncode, 0, process.stderr)
                        assigned = starfile.read(grouped)
                        self.assertEqual(assigned[name].tolist(), [1])
                        self.assertEqual(assigned["cone_group"].tolist(), [42])
                    else:
                        self.assertEqual(process.returncode, 2, process.stderr)
                        self.assertIn(
                            f"Group output column {name!r} {error}", process.stderr
                        )
                        self.assertFalse(grouped.exists())
                        self.assertFalse(references.exists())

    def testCliPreservesParticleIdsAndCountsOverlappingMemberships(self):
        import numpy as np
        import pandas as pd
        import starfile

        with tempfile.TemporaryDirectory() as tmpdir:
            directory = Path(tmpdir)
            source = directory / "particles.xmd"
            grouped = directory / "grouped.star"
            references = directory / "references.star"
            # With three references, the 45-degree particle matches the
            # equatorial and polar cones. The middle cone stays empty.
            starfile.write(
                pd.DataFrame(
                    {
                        "itemId": [70, 3],
                        "image": ["2@particles.mrcs", "1@particles.mrcs"],
                        "cone_group": [17, 29],
                        "input_cone_group": [100, 200],
                        "angleRot": [0, 0],
                        "angleTilt": [45, 90],
                        "anglePsi": [0, 90],
                        "shiftX": [0, 2],
                        "shiftY": [0, 3],
                    }
                ),
                source,
            )

            process = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--input-xmd",
                    str(source),
                    "--out-star",
                    str(grouped),
                    "--out-reference-md",
                    str(references),
                    "--n-groups",
                    "3",
                    "--grouping-batch-size",
                    "1",
                    "--grouping-mode",
                    "threshold",
                    "--angular-radius-deg",
                    "50",
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(process.returncode, 0, process.stderr)
            assigned = starfile.read(grouped)
            cones = starfile.read(references)

        self.assertEqual(assigned["itemId"].tolist(), [70, 70, 3])
        self.assertEqual(
            assigned["image"].tolist(),
            ["2@particles.mrcs", "2@particles.mrcs", "1@particles.mrcs"],
        )
        self.assertEqual(assigned["cone_group"].tolist(), [1, 3, 1])
        self.assertEqual(assigned["input_cone_group"].tolist(), [100, 100, 200])
        self.assertEqual(assigned["input_cone_group_2"].tolist(), [17, 17, 29])
        self.assertEqual(assigned["assignment_fallback"].tolist(), [0, 0, 0])
        np.testing.assert_allclose(assigned["angular_distance_deg"], [45, 45, 0])
        np.testing.assert_allclose(
            assigned.loc[2, ["anglePsi", "flip", "shiftX", "shiftY"]].to_numpy(
                dtype=float
            ),
            [-90, 0, -3, 2],
        )
        self.assertEqual(cones["cone_group"].tolist(), [1, 2, 3])
        self.assertEqual(cones["n_particles"].tolist(), [2, 0, 1])


class XmippConeGeometryTest(unittest.TestCase):
    def testNativeGeometryAppliesConeRotationShiftAndFlip(self):
        program = shutil.which("xmipp_transform_geometry")
        if program is None or importlib.util.find_spec("mrcfile") is None:
            self.skipTest(
                "Cone geometry test requires xmipp_transform_geometry and mrcfile"
            )

        import mrcfile
        import numpy as np
        from xmippPyModules.coneGroupingTools.alignment import alignAssignments
        from xmippPyModules.coneGroupingTools.cone_grouping import (
            groupProjectionDirections,
        )
        from xmippPyModules.coneGroupingTools.euler import (
            EulerAngles,
            eulerZyzToMatrix,
        )

        particles = eulerZyzToMatrix(
            EulerAngles(np.zeros(2), np.deg2rad([0, 180]), np.deg2rad([90, 0]))
        )
        reference = np.eye(3)[None, ...]
        assignments = groupProjectionDirections(
            particles[:, 2, :], reference[:, 2, :], reference
        )
        psi, flip, shifts = alignAssignments(
            particles, np.tile([2.0, 3.0], (2, 1)), reference, assignments, reference
        )
        marker = np.zeros((9, 9), dtype=np.float32)
        marker[4, 5] = 2
        marker[3, 3] = 7
        expected = np.zeros((2, 9, 9), dtype=np.float32)
        expected[:, 7, 1] = 2
        expected[0, 5, 2] = 7
        expected[1, 6, 3] = 7

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            images = root / "input.mrcs"
            metadata = root / "grouped.xmd"
            output = root / "aligned.mrcs"
            mrcfile.write(images, np.stack([marker, marker]))
            rows = [
                f"{index}@{images} {angle} {int(mirror)} {sx} {sy}"
                for index, (angle, mirror, (sx, sy)) in enumerate(
                    zip(np.rad2deg(psi), flip, shifts), start=1
                )
            ]
            metadata.write_text(
                "# XMIPP_STAR_1 *\ndata_particles\nloop_\n"
                " _image\n _anglePsi\n _flip\n _shiftX\n _shiftY\n"
                + "\n".join(rows)
                + "\n"
            )
            process = subprocess.run(
                [
                    program,
                    "-i",
                    str(metadata),
                    "-o",
                    str(output),
                    "--apply_transform",
                    "--interp",
                    "linear",
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(process.returncode, 0, process.stderr)
            with mrcfile.open(output) as aligned:
                np.testing.assert_allclose(aligned.data, expected, atol=1e-6)
