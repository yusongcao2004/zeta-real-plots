from contextlib import redirect_stderr
from io import StringIO
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

import generate_zeta_plots as plots


SCRIPT = Path(plots.__file__).resolve()
MAIN_PNG = "zeta-main-s-1.02-to-10.png"
ZOOM_PNG = "zeta-zoom-s-1.1-to-5.png"


class CommandLineTests(unittest.TestCase):
    def run_cli(self, directory, *arguments):
        return subprocess.run(
            [sys.executable, "-B", str(SCRIPT), *arguments], cwd=directory,
            capture_output=True, env={**os.environ, "PYTHONIOENCODING": "ascii:strict"},
        )

    def test_empty_output_argument(self):
        with TemporaryDirectory() as directory:
            result = self.run_cli(directory, "--output-dir", "")
            self.assertEqual(result.returncode, 2)
            self.assertFalse(list(Path(directory).iterdir()))

    def test_file_as_output_directory(self):
        with TemporaryDirectory() as directory:
            occupied = Path(directory) / "occupied"
            occupied.write_bytes(b"keep")
            result = self.run_cli(directory, "--output-dir", occupied)
            self.assertEqual(result.returncode, 1)
            self.assertIn(b"occupied", result.stderr)
            self.assertNotIn(b"Traceback", result.stderr)
            self.assertEqual(occupied.read_bytes(), b"keep")

    def test_conflict_on_second_file_preserves_first(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / MAIN_PNG).write_bytes(b"previous output")
            (root / ZOOM_PNG).mkdir()
            result = self.run_cli(root, "--output-dir", ".")
            self.assertEqual(result.returncode, 1)
            self.assertIn(ZOOM_PNG.encode(), result.stderr)
            self.assertNotIn(b"Traceback", result.stderr)
            self.assertEqual((root / MAIN_PNG).read_bytes(), b"previous output")
            self.assertEqual({p.name for p in root.iterdir()}, {MAIN_PNG, ZOOM_PNG})

    def test_interrupted_save_preserves_previous_images(self):
        def partial_save(image, path, *args, **kwargs):
            path.write_bytes(b"incomplete")
            if path.name == ZOOM_PNG:
                raise OSError("simulated write failure")

        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in (MAIN_PNG, ZOOM_PNG):
                (root / name).write_bytes(b"previous")
            with patch.object(sys, "argv", ["plot", "--output-dir", directory]), \
                    patch.object(plots, "make_grid", lambda a, b: np.array([a, b])), \
                    patch.object(Image.Image, "save", partial_save), \
                    redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit) as failure:
                plots.main()
            self.assertEqual(failure.exception.code, 1)
            self.assertIn("simulated write failure", errors.getvalue())
            self.assertEqual({p.name: p.read_bytes() for p in root.iterdir()},
                             {MAIN_PNG: b"previous", ZOOM_PNG: b"previous"})

    def test_second_replace_failure_restores_previous_output(self):
        replace = Path.replace

        def fail_on_zoom(path, target):
            if target.name == ZOOM_PNG:
                raise PermissionError("cannot replace zoom")
            return replace(path, target)

        for had_main in (False, True):
            with self.subTest(had_main=had_main), TemporaryDirectory() as directory:
                root = Path(directory)
                expected = {ZOOM_PNG: b"old zoom"}
                if had_main:
                    expected[MAIN_PNG] = b"old main"
                for name, data in expected.items():
                    (root / name).write_bytes(data)
                with patch.object(sys, "argv", ["plot", "--output-dir", directory]), \
                        patch.object(plots, "make_grid", lambda a, b: np.array([a, b])), \
                        patch.object(Path, "replace", fail_on_zoom), \
                        redirect_stderr(StringIO()), self.assertRaises(SystemExit) as failure:
                    plots.main()
                self.assertEqual(failure.exception.code, 1)
                self.assertEqual({p.name: p.read_bytes() for p in root.iterdir()}, expected)

    def test_plots_in_non_ascii_directory_with_ascii_console(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "plots with spaces & [图]"
            result = self.run_cli(root, "--output-dir", output.name)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual({p.name for p in output.iterdir()}, {MAIN_PNG, ZOOM_PNG})
            for name, title in (
                (MAIN_PNG, "The zeta function and its real derivative"),
                (ZOOM_PNG, "A closer look at the zeta function"),
            ):
                with Image.open(output / name) as image:
                    self.assertEqual(image.info["Title"], title)
                    self.assertEqual(image.size, (3600, 2400))
                    image.verify()

    @unittest.skipUnless(os.name == "posix", "requires POSIX symlink support")
    def test_rerun_replaces_symlink_without_writing_through_it(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "separate-file"
            target.write_bytes(b"keep")
            link = root / MAIN_PNG
            link.symlink_to(target)
            result = self.run_cli(root, "--output-dir", ".")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(target.read_bytes(), b"keep")
            self.assertFalse(link.is_symlink())
            with Image.open(link) as image:
                image.verify()


class SamplingTests(unittest.TestCase):
    def test_rounding_keeps_grid_between_adjacent_bounds(self):
        start = 2.81
        end = math.nextafter(start, math.inf)
        self.assertEqual(plots.make_grid(start, end).tolist(), [start, end])

    def test_sample_immediately_above_the_pole(self):
        x = math.nextafter(1.0, math.inf)
        zeta, derivative = plots.evaluate([x])
        # At this distance the bounded corrections round to one unit and zero.
        self.assertEqual(zeta[0], float(2**52 + 1))
        self.assertEqual(derivative[0], -float(2**104))

    def test_evaluation_preserves_working_precision(self):
        with plots.mp.workdps(23):
            plots.evaluate([2.0])
            self.assertEqual(plots.mp.mp.dps, 23)

    def test_evaluation_rejects_points_outside_the_domain(self):
        for samples in ([0.0], [-1.0], [1.0], [math.nan], [math.inf], [2+1j], [[2.0]]):
            with self.subTest(samples=samples), self.assertRaises(ValueError):
                plots.evaluate(samples)

    def test_symlog_extreme_ratio(self):
        self.assertAlmostEqual(plots.symlog_transform(-1e308, 0.01), -311.0)

    def test_symlog_requires_positive_finite_threshold(self):
        for threshold in (0.0, -1.0, math.nan, math.inf):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                plots.symlog_transform(1.0, threshold)


class RealZetaTests(unittest.TestCase):
    def test_fractional_ticks_keep_their_values(self):
        self.assertEqual(plots.format_tick(1000.25), "1000.25")
        self.assertEqual(plots.format_tick(0.00012345), "0.00012345")
        self.assertEqual(plots.format_tick(-2500), "-2 500")

    def test_linear_scale_across_large_finite_limits(self):
        for value, expected in ((-1e308, 0), (0, 0.5), (1e308, 1)):
            self.assertEqual(plots.linear_transform(value, -1e308, 1e308), expected)

    def test_reference_values(self):
        xs = plots.make_grid(1.02, 2.0, linear_count=4, geometric_count=4)
        zeta, derivative = plots.evaluate(xs)
        self.assertAlmostEqual(zeta[0], 50.5786700410156, places=12)
        self.assertAlmostEqual(zeta[-1], math.pi**2 / 6, places=14)
        self.assertAlmostEqual(derivative[-1], -0.9375482543158438, places=14)

    def test_panel_labels_follow_new_bounds(self):
        xs = plots.make_grid(2.0, 3.0, linear_count=3, geometric_count=3)
        _, derivative = plots.evaluate(xs)
        draw = ImageDraw.Draw(Image.new("RGB", (1800, 900)))
        with patch.object(plots, "draw_label_box", wraps=plots.draw_label_box) as label:
            plots.draw_panel(
                draw, panel_box=(0, 0, 1800, 900), panel_title="zeta'(s)",
                panel_caption="First derivative", xs=xs, ys=derivative,
                curve_color=plots.DERIV_COLOR, xlim=(0.96, 3), ylim=(-1, 0.1),
                xticks=[1, 2, 3], yticks=[-1, 0], horizontal_asymptote=0,
                horizontal_label="y = 0", function_name="zeta'",
            )
        captions = [call.args[2] for call in label.call_args_list]
        self.assertIn("zeta'(2) ~= -0.93754825", captions)
        self.assertIn("zeta'(3) ~= -0.19812624", captions)

    def test_grid_stays_to_the_right_of_the_pole(self):
        for start, end in [(1, 2), (0.9, 2), (3, 2), (2, math.inf)]:
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                plots.make_grid(start, end)

    def test_render_rejects_empty_samples(self):
        empty = np.array([])
        with self.assertRaisesRegex(ValueError, "at least two"):
            plots.render(
                output_dir=Path("."), view="main", title="", scale_caption="",
                xs=empty, zeta_values=empty, derivative_values=empty,
                xlim=(1, 3), xticks=[], zeta_ylim=(0, 2), zeta_yticks=[],
                derivative_ylim=(-1, 0), derivative_yticks=[],
            )

    def test_panel_rejects_invalid_coordinates(self):
        draw = ImageDraw.Draw(Image.new("RGB", (1800, 900)))
        options = dict(
            panel_box=(0, 0, 1800, 900), panel_title="zeta(s)", panel_caption="",
            curve_color=plots.ZETA_COLOR, xlim=(1, 4), ylim=(0, 2), xticks=[], yticks=[],
            xs=np.array([2., 3., 4.]), ys=np.ones(3), horizontal_asymptote=1,
            horizontal_label="y = 1", function_name="zeta",
        )
        for change in (
            dict(xs=np.array([2., 8., 4.])), dict(xs=np.array([2., np.nan, 4.])),
            dict(xs=np.array([1., 2., 3.])), dict(xs=np.array([[2.], [3.]]), ys=np.ones((2, 1))),
            dict(ylim=(1, 1)), dict(ylim=(0, math.inf)),
            dict(xlim=(2, 4)), dict(horizontal_asymptote=3),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                plots.draw_panel(draw, **{**options, **change})

    def test_zoom_derivative_scale(self):
        for y, expected in [(0, 0), (-0.005, -0.5), (-0.01, -1), (-0.1, -2)]:
            with self.subTest(y=y):
                self.assertAlmostEqual(plots.symlog_transform(y, 0.01), expected)
