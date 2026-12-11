import contextlib
import io
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

CRATE = Path(__file__).resolve().parents[2]
SCRIPTS = CRATE / "scripts"
_SCRIPTS_ENTRY = str(SCRIPTS)
_TESTS_ENTRY = str(SCRIPTS / "tests")
sys.path.insert(0, _SCRIPTS_ENTRY)
sys.path.insert(0, _TESTS_ENTRY)
from import_helpers import load_module

derivation = load_module("frontend_rule_derivation", SCRIPTS / "frontend_rule_derivation.py")

_PATH_ENTRIES_ADDED = (_TESTS_ENTRY, _SCRIPTS_ENTRY)
_MODULE_NAMES_ADDED = ("frontend_rule_derivation", "import_helpers")


def tearDownModule():
    # Remove exactly what this module added, as the neighbouring test modules do.
    for entry in _PATH_ENTRIES_ADDED:
        if entry in sys.path:
            sys.path.remove(entry)
    for name in _MODULE_NAMES_ADDED:
        sys.modules.pop(name, None)


class FrontendRuleDerivationTests(unittest.TestCase):
    def setUp(self):
        self._directory = tempfile.TemporaryDirectory()
        self.addCleanup(self._directory.cleanup)

    def _write(self, name, array):
        path = Path(self._directory.name) / name
        np.save(path, array)
        return str(path)

    def _run(self, candidate, reference, baseline, *options):
        paths = [
            self._write("candidate.npy", candidate),
            self._write("reference.npy", reference),
            self._write("baseline.npy", baseline),
        ]
        output = io.StringIO()
        errors = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            exit_code = derivation.main(paths + list(options))
        return exit_code, output.getvalue(), errors.getvalue()

    def test_a_constant_padding_offset_is_reported_band_by_band(self):
        # Two bands, four frames: frames 0 and 1 hold audio and match the
        # reference exactly in the candidate; frames 2 and 3 are padding and
        # carry one constant offset per arm. Every figure below is arithmetic
        # on those bytes.
        delta = 2.0**-20
        half = 2.0**-21
        reference = np.array([[0.5, -0.25, -1.0, -1.0], [0.25, 0.75, -1.0, -1.0]])
        candidate = reference.copy()
        candidate[:, 2:] += delta
        baseline = reference.copy()
        baseline[:, :2] += 3.0 * delta
        baseline[:, 2:] += half

        exit_code, output, _ = self._run(
            candidate, reference, baseline, "--padding-first-frame", "2"
        )

        self.assertEqual(exit_code, 0)
        # The all-frame per-band errors: only the padding frames differ, so the
        # numerator is sqrt(2) * offset and the denominator is the band's
        # reference norm plus the 1e-8 epsilon.
        candidate_errors = [
            math.sqrt(2.0) * delta / (math.sqrt(sum(value * value for value in band)) + 1e-8)
            for band in reference
        ]
        baseline_numerator = math.sqrt(2.0 * (3.0 * delta) ** 2 + 2.0 * half**2)
        baseline_errors = [
            baseline_numerator / (math.sqrt(sum(value * value for value in band)) + 1e-8)
            for band in reference
        ]
        candidate_p50 = (candidate_errors[0] + candidate_errors[1]) / 2.0
        baseline_p50 = (baseline_errors[0] + baseline_errors[1]) / 2.0
        self.assertIn(f"candidate: P50 {candidate_p50:.6e}", output)
        self.assertIn(f"baseline: P50 {baseline_p50:.6e}", output)

        # The padded region's offset is one value per arm.
        self.assertIn(
            f"candidate: offset min {delta:.6e}  max {delta:.6e}", output
        )
        self.assertIn(f"baseline: offset min {half:.6e}  max {half:.6e}", output)

        # The candidate's content error is zero, so the median band's squared
        # error is all padding (share 1.0); the baseline's share is the padding
        # frames' squared error over the content frames' plus it.
        self.assertIn("median band 0 padding share of squared error 1.000000", output)
        baseline_share = (2.0 * half**2) / (2.0 * (3.0 * delta) ** 2 + 2.0 * half**2)
        self.assertIn(f"{baseline_share:.6f}", output)

        # The floor error removed: the content numerator keeps only the arms'
        # content error, the denominator is the full-frame norm.
        self.assertIn(
            f"candidate: floor offset {delta:.6e}  P50 0.000000e+00", output
        )
        baseline_floor_removed = [
            math.sqrt(2.0) * 3.0 * delta
            / (math.sqrt(sum(value * value for value in band)) + 1e-8)
            for band in reference
        ]
        baseline_floor_removed_p50 = sum(baseline_floor_removed) / 2.0
        self.assertIn(
            f"baseline: floor offset {half:.6e}  P50 {baseline_floor_removed_p50:.6e}",
            output,
        )

        # The class table over the content frames: one value above 0.5, two in
        # 0 to 0.5 and one in -0.5 to 0; the candidate's content error is zero
        # and the baseline's is 3 * delta everywhere.
        rows = {
            name: next(line for line in output.splitlines() if line.strip().startswith(name))
            for name in ("above 0.5", "0 to 0.5", "-0.5 to 0")
        }
        for name, share in (("above 0.5", "25.0%"), ("0 to 0.5", "50.0%"), ("-0.5 to 0", "25.0%")):
            self.assertIn(share, rows[name])
            self.assertEqual(rows[name].count("0.000000e+00"), 2)
            self.assertEqual(rows[name].count(f"{3.0 * delta:.6e}"), 2)
        self.assertIn("reference values: lowest -1.000000e+00  highest 7.500000e-01", output)
        self.assertIn("rule verdict: PASS", output)

    def test_the_rule_refuses_by_the_ratio_alone(self):
        # One band, one frame: the errors are the offsets over the reference
        # norm plus the epsilon, so the candidate sits at three times the
        # baseline with the candidate's P50 under the absolute cap.
        delta = 2.0**-20
        reference = np.array([[1.0]])
        candidate = np.array([[1.0 + 3.0 * delta]])
        baseline = np.array([[1.0 + delta]])

        exit_code, output, _ = self._run(candidate, reference, baseline)

        self.assertEqual(exit_code, 0)
        candidate_p50 = 3.0 * delta / (1.0 + 1e-8)
        baseline_p50 = delta / (1.0 + 1e-8)
        self.assertIn(f"candidate P50 {candidate_p50:.6e} vs baseline P50 {baseline_p50:.6e}: ratio 3.000000", output)
        self.assertIn("ratio condition (candidate P50 at most 2.5 x baseline P50): fail", output)
        self.assertIn("candidate P50 cap condition (candidate P50 at most 1e-05): pass", output)
        self.assertIn("rule verdict: FAIL", output)

    def test_the_rule_refuses_by_the_cap_alone(self):
        # The candidate sits at twice the baseline (inside the ratio line) and
        # above the absolute cap: 1.2e-5 against 1e-5.
        reference = np.array([[1.0]])
        candidate = np.array([[1.0 + 1.2e-5]])
        baseline = np.array([[1.0 + 6e-6]])

        exit_code, output, _ = self._run(candidate, reference, baseline)

        self.assertEqual(exit_code, 0)
        self.assertIn("ratio 2.000000", output)
        self.assertIn("ratio condition (candidate P50 at most 2.5 x baseline P50): pass", output)
        self.assertIn("candidate P50 cap condition (candidate P50 at most 1e-05): fail", output)
        self.assertIn("rule verdict: FAIL", output)

    def test_a_non_matrix_layout_is_refused(self):
        reference = np.zeros((2, 4))
        candidate = np.zeros((2, 4))
        baseline = np.zeros((2, 4))

        # The (bands, frames) and (1, bands, frames) layouts are the accepted
        # pair; a leading axis above one is not.
        exit_code, output, _ = self._run(
            candidate[None, :, :], reference, baseline[None, :, :]
        )
        self.assertEqual(exit_code, 0)
        self.assertIn("bands 2 x frames 4", output)

        exit_code, _, errors = self._run(
            np.stack([candidate, candidate]), reference, baseline
        )
        self.assertEqual(exit_code, 2)
        self.assertIn(
            "expected a (1, bands, frames) or (bands, frames) array", errors
        )

        exit_code, _, errors = self._run(candidate.reshape(8), reference, baseline)
        self.assertEqual(exit_code, 2)
        self.assertIn(
            "expected a (1, bands, frames) or (bands, frames) array", errors
        )

        exit_code, _, errors = self._run(candidate, reference[:, :3], baseline)
        self.assertEqual(exit_code, 2)
        self.assertIn("must share one shape", errors)

    def test_a_padding_frame_outside_the_frame_axis_is_refused(self):
        reference = np.zeros((2, 4))
        candidate = np.zeros((2, 4))
        baseline = np.zeros((2, 4))

        exit_code, _, errors = self._run(
            candidate, reference, baseline, "--padding-first-frame", "4"
        )
        self.assertEqual(exit_code, 2)
        self.assertIn("--padding-first-frame 4 must fall inside the frame axis", errors)


if __name__ == "__main__":
    unittest.main()
