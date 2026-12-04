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


def require_dependencies(*modules):
    missing = [name for name in modules if importlib.util.find_spec(name) is None]
    if missing:
        raise unittest.SkipTest(f"Missing robust averaging test dependencies: {', '.join(missing)}")


class RobustAveragingScriptTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        require_dependencies("mrcfile", "numpy", "pandas", "starfile", "torch")

    def run_cli(self, *args):
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "--device", "cpu", *args],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return result

    def test_read_images_preserves_order_across_stacks(self):
        import mrcfile
        import numpy as np
        import pandas as pd
        from xmippPyModules.robustAveragingTools.data import read_images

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
            particles = read_images(data)

        np.testing.assert_array_equal(
            particles.numpy(), np.stack([2 * image, 3 * image, image, 2 * image])
        )

    def test_read_images_rejects_indices_outside_the_stack(self):
        import mrcfile
        import numpy as np
        import pandas as pd
        from xmippPyModules.robustAveragingTools.data import read_images

        with tempfile.TemporaryDirectory() as tmpdir:
            stack = Path(tmpdir) / "particle.mrc"
            mrcfile.write(stack, np.ones((3, 5), dtype=np.float32))
            for index, message in ((0, "1-based index"), (2, "exceeds")):
                with self.subTest(index=index):
                    data = pd.DataFrame({"image": [f"{index}@{stack}"]})
                    with self.assertRaisesRegex(ValueError, message):
                        read_images(data)

    def test_cli_excludes_bad_images_and_keeps_class_order(self):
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
            result = self.run_cli(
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

    def test_cli_admm_accepts_a_single_particle_class(self):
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

            self.run_cli(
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

    def test_cli_writes_corrected_averages_in_class_order(self):
        import mrcfile
        import numpy as np
        import pandas as pd
        import starfile

        class_2 = np.array([[4, 1, 2], [1, 3, 1], [2, 1, 4]], dtype=np.float32)
        class_9 = np.array([[1, 2, 3], [2, 4, 2], [3, 2, 1]], dtype=np.float32)
        # Positive multiples within each class have equal Tagare weights.
        images = np.stack([class_9, 3 * class_2, 5 * class_9, class_2])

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

            self.run_cli(
                "--input-xmd", str(metadata), "--out-corrected-avgs", str(output), "irls"
            )
            with mrcfile.open(output) as averages:
                np.testing.assert_allclose(
                    averages.data,
                    np.stack([2 * class_2, 3 * class_9]),
                    rtol=1e-5,
                    atol=1e-6,
                )

    def test_cli_writes_weights_for_each_class_membership(self):
        import mrcfile
        import numpy as np
        import pandas as pd
        import starfile

        shared_image = np.zeros((5, 5), dtype=np.float32)
        shared_image[2, 2] = 1.0
        other_image = np.zeros_like(shared_image)
        other_image[2, 3] = 1.0
        memberships = [(42, 9), (43, 2), (44, 9), (42, 2), (45, 9)]

        with tempfile.TemporaryDirectory() as tmpdir:
            stack = Path(tmpdir) / "particles.mrcs"
            metadata = Path(tmpdir) / "particles.xmd"
            output = Path(tmpdir) / "weights.star"
            mrcfile.write(stack, np.stack([shared_image, other_image]))
            starfile.write(
                pd.DataFrame(
                    {
                        "image": [f"{index}@{stack}" for index in (1, 1, 2, 1, 2)],
                        "itemId": [item_id for item_id, _ in memberships],
                        "ref": [class_id for _, class_id in memberships],
                    }
                ),
                metadata,
            )

            self.run_cli("--input-xmd", str(metadata), "--out-star", str(output), "irls")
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

    def test_cli_lowpass_mask_preserves_identical_particles(self):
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

            for method, weight_flag, mask_flag in methods:
                with self.subTest(method=method):
                    output = Path(tmpdir) / f"{method}.mrcs"
                    self.run_cli(
                        "--input-xmd", str(metadata),
                        "--out-corrected-avgs", str(output),
                        "--estimator-max-iter", "2",
                        method, weight_flag, "per-image", mask_flag,
                    )
                    with mrcfile.open(output) as averages:
                        np.testing.assert_allclose(
                            averages.data.reshape(image.shape), image, rtol=1e-5, atol=1e-6
                        )

    def test_cli_gmm_weights_reproduce_the_unmasked_corrected_average(self):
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
        item_ids = 1000 + indices
        order = np.random.default_rng(0).permutation(indices)

        with tempfile.TemporaryDirectory() as tmpdir:
            stack = Path(tmpdir) / "particles.mrcs"
            metadata = Path(tmpdir) / "particles.xmd"
            output_metadata = Path(tmpdir) / "weights.star"
            output_average = Path(tmpdir) / "corrected.mrcs"
            mrcfile.write(stack, images)
            starfile.write(
                pd.DataFrame(
                    {
                        "image": [f"{index + 1}@{stack}" for index in order],
                        "itemId": item_ids[order],
                        "ref": 2,
                    }
                ),
                metadata,
            )

            self.run_cli(
                "--input-xmd", str(metadata),
                "--out-star", str(output_metadata),
                "--out-corrected-avgs", str(output_average),
                "--gmm", "--gmm-initial-bad-weight", "0.2",
                "--gmm-initial-bad-quantile", "0.1",
                "irls",
            )

            results = starfile.read(output_metadata).set_index("itemId").loc[item_ids]
            weights = results["wRobustGmm"].to_numpy()
            self.assertLess(weights[outliers].mean(), weights[~outliers].mean())
            expected = np.average(images, axis=0, weights=weights)
            with mrcfile.open(output_average) as averages:
                np.testing.assert_allclose(
                    averages.data.reshape(expected.shape), expected, rtol=1e-5, atol=1e-6
                )

    def test_metadata_keeps_all_weights_for_each_gmm_membership(self):
        import numpy as np
        import pandas as pd

        with patch.object(sys, "path", [str(SCRIPT.parent), *sys.path]):
            from batch_robust_averaging import write_weights_to_dataframe

        output = pd.DataFrame(
            {
                "itemId": [42, 17, 17, 42],
                "ref": [9, 2, 9, 2],
                "wRobust": np.nan,
                "wRobustStd": np.nan,
                "wRobustGmm": np.nan,
            }
        )
        write_weights_to_dataframe(
            output,
            robust_weights_np=np.array([0.90, 0.20]),
            gmm_weights_np=np.array([0.25, 0.75]),
            row_index=pd.Index([3, 1]),
            group_by_column="ref",
            group_by_value=2,
        )
        write_weights_to_dataframe(
            output,
            robust_weights_np=np.array([0.95, 0.35]),
            gmm_weights_np=np.array([0.20, 0.85]),
            row_index=pd.Index([2, 0]),
            group_by_column="ref",
            group_by_value=9,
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
        require_dependencies("torch")

    @staticmethod
    def distance_from_reference(images, reference):
        return (images - reference).flatten(1).norm(dim=1)

    def test_separated_outliers_get_lower_weights_and_less_influence(self):
        import torch
        from xmippPyModules.robustAveragingTools.gmm_estimator import RecursiveGMMEstimator

        clean = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        # Interleave outliers so their weights must be returned in input order.
        outliers = torch.arange(80) % 5 == 0
        offsets = torch.linspace(-0.2, 0.2, 80) + 8 * outliers
        images = clean + offsets[:, None, None]
        estimator = RecursiveGMMEstimator(
            distance_function=self.distance_from_reference,
            initial_bad_mean_quantile=0.9,
            initial_bad_weight=0.2,
            max_iter=5,
            random_state=0,
        )

        result = estimator.fit(images)

        weights = result.weights.flatten()
        self.assertLess(weights[outliers].max().item(), weights[~outliers].min().item())
        corrected_error = (result.estimate - clean).norm().item()
        ordinary_error = (images.mean(dim=0) - clean).norm().item()
        self.assertLess(corrected_error, ordinary_error)

    def test_degeneracy_is_checked_only_on_the_final_iteration(self):
        import torch
        from xmippPyModules.robustAveragingTools.gmm_estimator import RecursiveGMMEstimator

        distances = torch.linspace(0.0, 1.0, 80)
        distances[::5] += 8.0
        images = distances[:, None, None]
        for tol, expected_iterations in ((0.0, 3), (float("inf"), 1)):
            with self.subTest(tol=tol):
                estimator = RecursiveGMMEstimator(
                    distance_function=lambda images, reference: distances,
                    max_iter=3,
                    tol=tol,
                    random_state=0,
                )
                with patch.object(
                    estimator, "_degeneracy_checks", return_value=(True, False)
                ) as check:
                    result = estimator.fit(images)

                check.assert_called_once_with()
                self.assertEqual(estimator.n_its, expected_iterations)
                self.assertFalse(estimator.converged)
                torch.testing.assert_close(result.estimate, images.mean(dim=0))
                torch.testing.assert_close(result.weights, torch.ones_like(images))
                torch.testing.assert_close(result.gmm_distances, distances)

    def test_constant_distances_fall_back_to_the_ordinary_mean(self):
        import torch
        from xmippPyModules.robustAveragingTools.gmm_estimator import RecursiveGMMEstimator

        reference = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        # Both offsets are equally far from the initial reference, but the mean shifts.
        offsets = torch.tensor([1.0] * 48 + [-1.0] * 16)
        images = reference + offsets[:, None, None]
        estimator = RecursiveGMMEstimator(distance_function=self.distance_from_reference)

        result = estimator.fit(images, reference=reference)

        torch.testing.assert_close(result.estimate, reference + 0.5)
        torch.testing.assert_close(result.weights.flatten(), torch.ones(len(images)))


class IrlsSolverTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        require_dependencies("numpy", "torch")

    def test_irls_recovers_the_weighted_least_squares_estimate_with_ctf(self):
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

        def fixed_weights(_images, _reference, _std):
            return torch.tensor([1.0, 0.5, 0.25])

        solver = IRLSMEstimator(weight_function=fixed_weights, max_iter=2, tol=1e-6)
        result = solver.fit(images, ctf=ctf)

        # The normal equation is 3 * estimate = first image - second image.
        # The third image has zero CTF and contributes no information.
        torch.testing.assert_close(result.estimate, torch.tensor([[2.0, 3.0], [4.0, 1.0]]))

    def test_fourier_mask_limits_weighting_and_preserves_full_bandwidth(self):
        import torch
        from xmippPyModules.robustAveragingTools.fourier_irls_estimator import JointIRLSFourier
        from xmippPyModules.robustAveragingTools.irls_estimator import IRLSMEstimator
        from xmippPyModules.robustAveragingTools.masks import create_lowpass_rfft_mask

        phase = torch.arange(7, dtype=torch.float64) * (2 * torch.pi / 7)
        low = phase.cos().repeat(3, 1)
        high = (3 * phase).sin().repeat(3, 1)
        images = torch.stack([low + 3 * high, 2 * low + high])
        mask = torch.from_numpy(create_lowpass_rfft_mask(low.shape, cutoff=1.0))

        def spectral_weights(spectra, reference, _std):
            residual_norm = (spectra - reference).flatten(1).norm(dim=1)
            relative_residual = residual_norm / reference.norm()
            return 1 / (1 + relative_residual.square())

        irls = IRLSMEstimator(weight_function=spectral_weights, max_iter=1, tol=1e-6)
        solver = JointIRLSFourier(irls, weight_approach="per-image", mask=mask)
        result = solver.fit(images, reference=low)

        # In the retained band the relative residuals are 0 and 1, yielding
        # weights of 1 and 1/2. Apply those weights to both frequency components.
        torch.testing.assert_close(result.estimate, (4 * low + 7 * high) / 3)

    def test_fourier_single_particle_reproduces_the_image_with_unit_weight(self):
        from functools import partial

        import torch
        from xmippPyModules.robustAveragingTools.fourier_irls_estimator import JointIRLSFourier
        from xmippPyModules.robustAveragingTools.irls_estimator import IRLSMEstimator
        from xmippPyModules.robustAveragingTools.weights import smooth_redescending_weights_modulus

        image = torch.arange(15.0).reshape(3, 5)
        irls = IRLSMEstimator(
            weight_function=partial(smooth_redescending_weights_modulus, delta=1.5),
            max_iter=5,
            tol=1e-6,
        )
        result = JointIRLSFourier(irls).fit(image[None])

        torch.testing.assert_close(result.estimate, image)
        torch.testing.assert_close(result.weights.flatten(), torch.ones(1))

    def test_masked_fourier_prior_uses_inferred_full_spectrum_variance(self):
        import torch
        from xmippPyModules.robustAveragingTools.fourier_irls_estimator import JointIRLSFourier
        from xmippPyModules.robustAveragingTools.irls_estimator import IRLSMEstimator
        from xmippPyModules.robustAveragingTools.masks import create_lowpass_rfft_mask

        impulse = torch.zeros((3, 5), dtype=torch.float64)
        impulse[0, 0] = 1.0
        images = torch.stack([impulse, 3 * impulse])
        mask = torch.from_numpy(create_lowpass_rfft_mask(impulse.shape, cutoff=1.0))

        def unit_weights(spectra, _reference, _std):
            return spectra.real.new_ones(len(spectra))

        irls = IRLSMEstimator(weight_function=unit_weights, max_iter=2, tol=1e-6)
        solver = JointIRLSFourier(irls, weight_approach="per-image", mask=mask)
        result = solver.fit(images, prior_mean=6 * impulse, prior_variance=1.0)

        # Each Fourier coefficient has sample variance 2. The two observations
        # together have precision 1, so their mean and the prior have equal influence.
        torch.testing.assert_close(result.estimate, 4 * impulse)


class AdmmSolverTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        require_dependencies("torch")

    def test_admm_recovers_the_common_weighted_mean(self):
        import torch
        from xmippPyModules.robustAveragingTools.admm_estimator import ADMMEstimator
        from xmippPyModules.robustAveragingTools.fourier_irls_estimator import JointIRLSFourier
        from xmippPyModules.robustAveragingTools.irls_estimator import IRLSMEstimator

        first = torch.arange(15, dtype=torch.float64).reshape(3, 5)
        second = first.flip(-1) + 5
        images = torch.stack([first, second])

        def fixed_weights(observations, _reference, _std):
            return observations.real.new_tensor([1.0, 0.5])

        real_solver = IRLSMEstimator(fixed_weights, max_iter=5, tol=1e-9)
        fourier_solver = JointIRLSFourier(
            IRLSMEstimator(fixed_weights, max_iter=5, tol=1e-9),
            weight_approach="per-image",
        )
        solver = ADMMEstimator(
            real_solver,
            fourier_solver,
            max_iter=100,
            initial_mu=1.0,
            fourier_multiplier=1.0,
            atol=1e-9,
            rtol=1e-9,
        )
        result = solver.fit(
            images,
            reference=torch.zeros_like(first),
            image_variance_real=first.new_tensor(1.0),
            image_variance_fourier=first.new_tensor(2.0),
        )

        torch.testing.assert_close(result.estimate, (2 * first + second) / 3)
