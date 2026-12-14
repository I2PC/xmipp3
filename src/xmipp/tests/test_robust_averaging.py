import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "applications/scripts/robust_averaging/batch_robust_averaging.py"
)


def requireDependencies(*modules):
    missing = [name for name in modules if importlib.util.find_spec(name) is None]
    if missing:
        raise unittest.SkipTest(f"Missing robust averaging test dependencies: {', '.join(missing)}")


class RobustAveragingScriptTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        requireDependencies("mrcfile", "numpy", "pandas", "starfile", "torch")

    def runCli(self, *args):
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "--device", "cpu", *args],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return result

    def testReadImagesPreservesOrderAcrossStacks(self):
        import mrcfile
        import numpy as np
        import pandas as pd
        from xmippPyModules.robustAveragingTools.data import readImages

        image = np.arange(15, dtype=np.float32).reshape(3, 5)
        with tempfile.TemporaryDirectory() as tmpdir:
            stack = Path(tmpdir) / "particles.mrcs"
            single = Path(tmpdir) / "single@particle.mrc"
            mrcfile.write(stack, np.stack([image, 2 * image]))
            mrcfile.write(single, 3 * image)
            data = pd.DataFrame(
                {"image": [f"2@{stack}", f"1@{single}", f"1@{stack}", f"2@{stack}"]},
                index=[8, 1, 6, 0],
            )
            particles = readImages(data)

        np.testing.assert_array_equal(
            particles.numpy(), np.stack([2 * image, 3 * image, image, 2 * image])
        )

    def testReadImagesRejectsIndicesOutsideTheStack(self):
        import mrcfile
        import numpy as np
        import pandas as pd
        from xmippPyModules.robustAveragingTools.data import readImages

        with tempfile.TemporaryDirectory() as tmpdir:
            stack = Path(tmpdir) / "particle.mrc"
            mrcfile.write(stack, np.ones((3, 5), dtype=np.float32))
            for index, message in ((0, "1-based index"), (2, "exceeds")):
                with self.subTest(index=index):
                    data = pd.DataFrame({"image": [f"{index}@{stack}"]})
                    with self.assertRaisesRegex(ValueError, message):
                        readImages(data)

    def testCliExcludesBadImagesAndKeepsClassOrder(self):
        import mrcfile
        import numpy as np
        import pandas as pd
        import starfile

        clean = np.eye(5, dtype=np.float32)
        images = np.stack([clean, clean, clean, clean])
        images[1, 0, 0] = np.nan
        images[2, 0, 0] = -1e20
        images[3, 0, 0] = np.inf
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            stack, metadata = root / "particles.mrcs", root / "particles.xmd"
            weights, average = root / "weights.star", root / "average.mrcs"
            mrcfile.write(stack, images)
            starfile.write(pd.DataFrame({
                "image": [f"{index}@{stack}" for index in range(1, 5)],
                "ref": [9, 9, 2, 9],
                "itemId": [41, 73, 12, 19],
            }), metadata)
            result = self.runCli(
                "--input-xmd", str(metadata), "--out-star", str(weights),
                "--out-original-avgs", str(average), "--no-gmm", "irls",
            )
            self.assertIn("Excluded 3 particle image(s)", result.stderr)
            self.assertIn("Classes: 2 (1), 9 (2)", result.stderr)
            self.assertCountEqual(root.iterdir(), [stack, metadata, weights, average])
            output = starfile.read(weights).set_index("itemId")
            np.testing.assert_array_equal(output.loc[[12, 73, 19], ["wRobust", "wRobustStd"]], 0)
            with mrcfile.open(average) as mrc:
                np.testing.assert_array_equal(mrc.data, np.stack([np.zeros_like(clean), clean]))

    def testCliAdmmAcceptsASingleParticleClass(self):
        import mrcfile
        import numpy as np
        import pandas as pd
        import starfile

        image = np.zeros((5, 5), dtype=np.float32)
        image[2, 2] = 1
        with tempfile.TemporaryDirectory() as tmpdir:
            stack = Path(tmpdir) / "particle.mrcs"
            metadata = Path(tmpdir) / "particle.xmd"
            weights = Path(tmpdir) / "weights.star"
            average = Path(tmpdir) / "average.mrcs"
            mrcfile.write(stack, image[None])
            starfile.write(
                pd.DataFrame({"ref": [92], "itemId": [73], "image": [f"1@{stack}"]}),
                metadata,
            )

            self.runCli(
                "--input-xmd",
                str(metadata),
                "--out-star",
                str(weights),
                "--out-corrected-avgs",
                str(average),
                "admm",
            )

            weight = starfile.read(weights)["wRobust"].iloc[0]
            self.assertTrue(np.isfinite(weight))
            self.assertGreater(weight, 0)
            with mrcfile.open(average) as mrc:
                np.testing.assert_allclose(
                    mrc.data.squeeze(), image, rtol=1e-5, atol=1e-6
                )

    def testCliWritesCorrectedAveragesInClassOrder(self):
        import mrcfile
        import numpy as np
        import pandas as pd
        import starfile

        class2 = np.array([[4, 1, 2], [1, 3, 1], [2, 1, 4]], dtype=np.float32)
        class9 = np.array([[1, 2, 3], [2, 4, 2], [3, 2, 1]], dtype=np.float32)
        # Positive multiples within each class have equal Tagare weights.
        images = np.stack([class9, 3 * class2, 5 * class9, class2])

        with tempfile.TemporaryDirectory() as tmpdir:
            stack = Path(tmpdir) / "particles.mrcs"
            metadata = Path(tmpdir) / "particles.xmd"
            output = Path(tmpdir) / "averages.mrcs"
            mrcfile.write(stack, images)
            starfile.write(
                pd.DataFrame(
                    {
                        "image": [f"{index}@{stack}" for index in (3, 4, 1, 2)],
                        "itemId": [103, 104, 101, 102],
                        "ref": [9, 2, 9, 2],
                    }
                ),
                metadata,
            )

            self.runCli(
                "--input-xmd", str(metadata), "--out-corrected-avgs", str(output), "irls"
            )
            with mrcfile.open(output) as averages:
                np.testing.assert_allclose(
                    averages.data,
                    np.stack([2 * class2, 3 * class9]),
                    rtol=1e-5,
                    atol=1e-6,
                )

    def testCliWritesWeightsForEachClassMembership(self):
        import mrcfile
        import numpy as np
        import pandas as pd
        import starfile

        sharedImage = np.zeros((5, 5), dtype=np.float32)
        sharedImage[2, 2] = 1.0
        otherImage = np.zeros_like(sharedImage)
        otherImage[2, 3] = 1.0
        memberships = [(42, 9), (43, 2), (44, 9), (42, 2), (45, 9)]

        with tempfile.TemporaryDirectory() as tmpdir:
            stack = Path(tmpdir) / "particles.mrcs"
            metadata = Path(tmpdir) / "particles.xmd"
            output = Path(tmpdir) / "weights.star"
            mrcfile.write(stack, np.stack([sharedImage, otherImage]))
            starfile.write(
                pd.DataFrame(
                    {
                        "image": [f"{index}@{stack}" for index in (1, 1, 2, 1, 2)],
                        "itemId": [itemId for itemId, _ in memberships],
                        "ref": [classId for _, classId in memberships],
                    }
                ),
                metadata,
            )

            self.runCli("--input-xmd", str(metadata), "--out-star", str(output), "irls")
            weights = starfile.read(output)

        self.assertCountEqual(
            weights.columns, ["itemId", "ref", "wRobust", "wRobustStd"]
        )
        weights = weights.set_index(["itemId", "ref"])
        self.assertCountEqual(weights.index.to_list(), memberships)
        self.assertTrue(np.isfinite(weights.to_numpy()).all())
        self.assertGreater(
            weights.loc[(42, 2), "wRobust"], weights.loc[(42, 9), "wRobust"]
        )

    def testCliLowpassMaskPreservesIdenticalParticles(self):
        import mrcfile
        import numpy as np
        import pandas as pd
        import starfile

        image = np.arange(35, dtype=np.float32).reshape(5, 7)
        methods = (
            ("fourier_irls", "--weight-approach", "--lowpass-mask"),
            ("admm", "--fourier-weight-approach", "--fourier-lowpass-mask"),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            stack = Path(tmpdir) / "particles.mrcs"
            metadata = Path(tmpdir) / "particles.xmd"
            mrcfile.write(stack, np.stack([image, image]))
            starfile.write(
                pd.DataFrame(
                    {
                        "image": [f"1@{stack}", f"2@{stack}"],
                        "itemId": [1, 2],
                        "ref": [1, 1],
                    }
                ),
                metadata,
            )

            for method, weightFlag, maskFlag in methods:
                with self.subTest(method=method):
                    output = Path(tmpdir) / f"{method}.mrcs"
                    self.runCli(
                        "--input-xmd", str(metadata),
                        "--out-corrected-avgs", str(output),
                        "--estimator-max-iter", "2",
                        method, weightFlag, "per-image", maskFlag,
                    )
                    with mrcfile.open(output) as averages:
                        np.testing.assert_allclose(
                            averages.data.reshape(image.shape), image, rtol=1e-5, atol=1e-6
                        )

    def testCliGmmWeightsReproduceTheUnmaskedCorrectedAverage(self):
        import mrcfile
        import numpy as np
        import pandas as pd
        import starfile

        indices = np.arange(80)
        outliers = indices % 5 == 0
        images = np.zeros((len(indices), 5, 5), dtype=np.float32)
        images[:, 2, 2] = 1.0
        images[:, 2, 3] = np.linspace(-0.03, 0.03, len(indices))
        images[outliers, 2, 3] += 3.0 * (-1.0) ** (indices[outliers] // 5)
        # Signal outside the circular fitting mask still belongs in the average.
        images[:, 0, 0] = 0.25 + 2.0 * outliers
        itemIds = 1000 + indices
        order = np.random.default_rng(0).permutation(indices)

        with tempfile.TemporaryDirectory() as tmpdir:
            stack = Path(tmpdir) / "particles.mrcs"
            metadata = Path(tmpdir) / "particles.xmd"
            outputMetadata = Path(tmpdir) / "weights.star"
            outputAverage = Path(tmpdir) / "corrected.mrcs"
            mrcfile.write(stack, images)
            starfile.write(
                pd.DataFrame(
                    {
                        "image": [f"{index + 1}@{stack}" for index in order],
                        "itemId": itemIds[order],
                        "ref": 2,
                    }
                ),
                metadata,
            )

            self.runCli(
                "--input-xmd", str(metadata),
                "--out-star", str(outputMetadata),
                "--out-corrected-avgs", str(outputAverage),
                "--gmm", "--gmm-initial-bad-weight", "0.2",
                "--gmm-initial-bad-quantile", "0.1",
                "irls",
            )

            results = starfile.read(outputMetadata).set_index("itemId").loc[itemIds]
            weights = results["wRobustGmm"].to_numpy()
            self.assertLess(weights[outliers].mean(), weights[~outliers].mean())
            expected = np.average(images, axis=0, weights=weights)
            with mrcfile.open(outputAverage) as averages:
                np.testing.assert_allclose(
                    averages.data.reshape(expected.shape), expected, rtol=1e-5, atol=1e-6
                )

    def testMetadataKeepsAllWeightsForEachGmmMembership(self):
        import numpy as np
        import pandas as pd

        with patch.object(sys, "path", [str(SCRIPT.parent), *sys.path]):
            from batch_robust_averaging import writeWeightsToDataframe

        output = pd.DataFrame(
            {
                "itemId": [42, 17, 17, 42],
                "ref": [9, 2, 9, 2],
                "wRobust": np.nan,
                "wRobustStd": np.nan,
                "wRobustGmm": np.nan,
            }
        )
        writeWeightsToDataframe(
            output,
            robustWeightsNp=np.array([0.90, 0.20]),
            gmmWeightsNp=np.array([0.25, 0.75]),
            rowIndex=pd.Index([3, 1]),
            groupByColumn="ref",
            groupByValue=2,
        )
        writeWeightsToDataframe(
            output,
            robustWeightsNp=np.array([0.95, 0.35]),
            gmmWeightsNp=np.array([0.20, 0.85]),
            rowIndex=pd.Index([2, 0]),
            groupByColumn="ref",
            groupByValue=9,
        )
        expected = pd.DataFrame(
            {
                "itemId": [42, 17, 17, 42],
                "ref": [9, 2, 9, 2],
                "wRobust": [0.35, 0.20, 0.95, 0.90],
                "wRobustStd": [-1.0, -1.0, 1.0, 1.0],
                "wRobustGmm": [0.85, 0.75, 0.20, 0.25],
            }
        )
        pd.testing.assert_frame_equal(output, expected, check_dtype=False)


class RecursiveGmmTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        requireDependencies("torch")

    @staticmethod
    def distanceFromReference(images, reference):
        return (images - reference).flatten(1).norm(dim=1)

    def testSeparatedOutliersGetLowerWeightsAndLessInfluence(self):
        import torch
        from xmippPyModules.robustAveragingTools.gmm_estimator import RecursiveGMMEstimator

        clean = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        # Interleave outliers so their weights must be returned in input order.
        outliers = torch.arange(80) % 5 == 0
        offsets = torch.linspace(-0.2, 0.2, 80) + 8 * outliers
        images = clean + offsets[:, None, None]
        estimator = RecursiveGMMEstimator(
            distanceFunction=self.distanceFromReference,
            initialBadMeanQuantile=0.9,
            initialBadWeight=0.2,
            maxIter=5,
            randomState=0,
        )

        result = estimator.fit(images)

        weights = result.weights.flatten()
        self.assertLess(weights[outliers].max().item(), weights[~outliers].min().item())
        correctedError = (result.estimate - clean).norm().item()
        ordinaryError = (images.mean(dim=0) - clean).norm().item()
        self.assertLess(correctedError, ordinaryError)

    def testDegeneracyIsCheckedOnlyOnTheFinalIteration(self):
        import torch
        from xmippPyModules.robustAveragingTools.gmm_estimator import RecursiveGMMEstimator

        distances = torch.linspace(0.0, 1.0, 80)
        distances[::5] += 8.0
        images = distances[:, None, None]
        for tol, expectedIterations in ((0.0, 3), (float("inf"), 1)):
            with self.subTest(tol=tol):
                estimator = RecursiveGMMEstimator(
                    distanceFunction=lambda images, reference: distances,
                    maxIter=3,
                    tol=tol,
                    randomState=0,
                )
                with patch.object(
                    estimator, "degeneracyChecks", return_value=(True, False)
                ) as check:
                    result = estimator.fit(images)

                check.assert_called_once_with()
                self.assertEqual(estimator.nIts, expectedIterations)
                self.assertFalse(estimator.converged)
                torch.testing.assert_close(result.estimate, images.mean(dim=0))
                torch.testing.assert_close(result.weights, torch.ones_like(images))
                torch.testing.assert_close(result.gmmDistances, distances)

    def testConstantDistancesFallBackToTheOrdinaryMean(self):
        import torch
        from xmippPyModules.robustAveragingTools.gmm_estimator import RecursiveGMMEstimator

        reference = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        # Both offsets are equally far from the initial reference, but the mean shifts.
        offsets = torch.tensor([1.0] * 48 + [-1.0] * 16)
        images = reference + offsets[:, None, None]
        estimator = RecursiveGMMEstimator(distanceFunction=self.distanceFromReference)

        result = estimator.fit(images, reference=reference)

        torch.testing.assert_close(result.estimate, reference + 0.5)
        torch.testing.assert_close(result.weights.flatten(), torch.ones(len(images)))


class IrlsSolverTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        requireDependencies("numpy", "torch")

    def testIrlsRecoversTheWeightedLeastSquaresEstimateWithCtf(self):
        import torch
        from xmippPyModules.robustAveragingTools.irls_estimator import IRLSMEstimator

        images = torch.tensor(
            [
                [[7.0, 8.0], [9.0, 10.0]],
                [[1.0, -1.0], [-3.0, 7.0]],
                [[30.0, 20.0], [10.0, 40.0]],
            ]
        )
        ctf = torch.tensor([1.0, -2.0, 0.0])[:, None, None]

        def fixedWeights(unusedImages, unusedReference, unusedStd):
            return torch.tensor([1.0, 0.5, 0.25])

        solver = IRLSMEstimator(weightFunction=fixedWeights, maxIter=2, tol=1e-6)
        result = solver.fit(images, ctf=ctf)

        # The normal equation is 3 * estimate = first image - second image.
        # The third image has zero CTF and contributes no information.
        torch.testing.assert_close(result.estimate, torch.tensor([[2.0, 3.0], [4.0, 1.0]]))

    def testFourierMaskLimitsWeightingAndPreservesFullBandwidth(self):
        import torch
        from xmippPyModules.robustAveragingTools.fourier_irls_estimator import JointIRLSFourier
        from xmippPyModules.robustAveragingTools.irls_estimator import IRLSMEstimator
        from xmippPyModules.robustAveragingTools.masks import createLowpassRfftMask

        phase = torch.arange(7, dtype=torch.float64) * (2 * torch.pi / 7)
        low = phase.cos().repeat(3, 1)
        high = (3 * phase).sin().repeat(3, 1)
        images = torch.stack([low + 3 * high, 2 * low + high])
        mask = torch.from_numpy(createLowpassRfftMask(low.shape, cutoff=1.0))

        def spectralWeights(spectra, reference, unusedStd):
            residualNorm = (spectra - reference).flatten(1).norm(dim=1)
            relativeResidual = residualNorm / reference.norm()
            return 1 / (1 + relativeResidual.square())

        irls = IRLSMEstimator(weightFunction=spectralWeights, maxIter=1, tol=1e-6)
        solver = JointIRLSFourier(irls, weightApproach="per-image", mask=mask)
        result = solver.fit(images, reference=low)

        # In the retained band the relative residuals are 0 and 1, yielding
        # weights of 1 and 1/2. Apply those weights to both frequency components.
        torch.testing.assert_close(result.estimate, (4 * low + 7 * high) / 3)

    def testFourierSingleParticleReproducesTheImageWithUnitWeight(self):
        from functools import partial

        import torch
        from xmippPyModules.robustAveragingTools.fourier_irls_estimator import JointIRLSFourier
        from xmippPyModules.robustAveragingTools.irls_estimator import IRLSMEstimator
        from xmippPyModules.robustAveragingTools.weights import (
            smoothRedescendingWeightsModulus,
        )

        image = torch.arange(15.0).reshape(3, 5)
        irls = IRLSMEstimator(
            weightFunction=partial(smoothRedescendingWeightsModulus, delta=1.5),
            maxIter=5,
            tol=1e-6,
        )
        result = JointIRLSFourier(irls).fit(image[None])

        torch.testing.assert_close(result.estimate, image)
        torch.testing.assert_close(result.weights.flatten(), torch.ones(1))

    def testMaskedFourierPriorUsesInferredFullSpectrumVariance(self):
        import torch
        from xmippPyModules.robustAveragingTools.fourier_irls_estimator import JointIRLSFourier
        from xmippPyModules.robustAveragingTools.irls_estimator import IRLSMEstimator
        from xmippPyModules.robustAveragingTools.masks import createLowpassRfftMask

        impulse = torch.zeros((3, 5), dtype=torch.float64)
        impulse[0, 0] = 1.0
        images = torch.stack([impulse, 3 * impulse])
        mask = torch.from_numpy(createLowpassRfftMask(impulse.shape, cutoff=1.0))

        def unitWeights(spectra, unusedReference, unusedStd):
            return spectra.real.new_ones(len(spectra))

        irls = IRLSMEstimator(weightFunction=unitWeights, maxIter=2, tol=1e-6)
        solver = JointIRLSFourier(irls, weightApproach="per-image", mask=mask)
        result = solver.fit(images, priorMean=6 * impulse, priorVariance=1.0)

        # Each Fourier coefficient has sample variance 2. The two observations
        # together have precision 1, so their mean and the prior have equal influence.
        torch.testing.assert_close(result.estimate, 4 * impulse)


class AdmmSolverTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        requireDependencies("torch")

    def testAdmmRecoversTheCommonWeightedMean(self):
        import torch
        from xmippPyModules.robustAveragingTools.admm_estimator import ADMMEstimator
        from xmippPyModules.robustAveragingTools.fourier_irls_estimator import JointIRLSFourier
        from xmippPyModules.robustAveragingTools.irls_estimator import IRLSMEstimator

        first = torch.arange(15, dtype=torch.float64).reshape(3, 5)
        second = first.flip(-1) + 5
        images = torch.stack([first, second])

        def fixedWeights(observations, unusedReference, unusedStd):
            return observations.real.new_tensor([1.0, 0.5])

        realSolver = IRLSMEstimator(fixedWeights, maxIter=5, tol=1e-9)
        fourierSolver = JointIRLSFourier(
            IRLSMEstimator(fixedWeights, maxIter=5, tol=1e-9),
            weightApproach="per-image",
        )
        solver = ADMMEstimator(
            realSolver,
            fourierSolver,
            maxIter=100,
            initialMu=1.0,
            fourierMultiplier=1.0,
            atol=1e-9,
            rtol=1e-9,
        )
        result = solver.fit(
            images,
            reference=torch.zeros_like(first),
            imageVarianceReal=first.new_tensor(1.0),
            imageVarianceFourier=first.new_tensor(2.0),
        )

        torch.testing.assert_close(result.estimate, (2 * first + second) / 3)
