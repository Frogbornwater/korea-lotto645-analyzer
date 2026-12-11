import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.v10_randomness_diagnostics import (
    binomial_probability_order_pvalues,
    chi_square_sf,
    holm_adjust,
    load_draws,
    regularized_gamma_q,
    structural_null_moments,
    run_diagnostics,
)


class V10RandomnessDiagnosticsTests(unittest.TestCase):
    def _write_csv(self, path: Path, rows):
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["draw_no", "date", "n1", "n2", "n3", "n4", "n5", "n6", "bonus"])
            for draw_no, main, bonus in rows:
                writer.writerow([draw_no, "", *main, bonus])

    def test_loads_and_sorts_main_numbers(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "draws.csv"
            self._write_csv(path, [
                (1, [6, 5, 4, 3, 2, 1], 7),
                (2, [12, 11, 10, 9, 8, 7], 13),
            ])
            matrix, rows = load_draws([path])
            self.assertEqual(matrix.tolist(), [[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]])
            self.assertEqual(rows[-1]["draw_no"], 2)

    def test_rejects_duplicate_number_within_draw(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "draws.csv"
            self._write_csv(path, [(1, [1, 2, 3, 4, 5, 5], 6)])
            with self.assertRaises(ValueError):
                load_draws([path])

    def test_rejects_gap_in_draw_sequence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "draws.csv"
            self._write_csv(path, [
                (1, [1, 2, 3, 4, 5, 6], 7),
                (3, [7, 8, 9, 10, 11, 12], 13),
            ])
            with self.assertRaises(ValueError):
                load_draws([path])

    def test_holm_adjustment(self):
        adjusted = holm_adjust([0.04, 0.001, 0.02, 0.5])
        self.assertAlmostEqual(adjusted[1], 0.004)
        self.assertAlmostEqual(adjusted[2], 0.06)
        self.assertAlmostEqual(adjusted[0], 0.08)
        self.assertAlmostEqual(adjusted[3], 0.5)

    def test_exact_binomial_pvalues_are_bounded(self):
        values = binomial_probability_order_pvalues(30, 0.2)
        self.assertEqual(values.shape, (31,))
        self.assertTrue(np.all(values >= 0.0))
        self.assertTrue(np.all(values <= 1.0))
        self.assertGreater(values[0], 0.0)
        self.assertGreater(values[30], 0.0)

    def test_gamma_and_chi_square_reference_values(self):
        self.assertAlmostEqual(regularized_gamma_q(1.0, 1.0), np.exp(-1.0), places=11)
        self.assertAlmostEqual(chi_square_sf(0.0, 4), 1.0, places=12)
        self.assertAlmostEqual(chi_square_sf(3.841458820694124, 1), 0.05, places=7)

    def test_structural_null_is_reproducible(self):
        first = structural_null_moments(2000, 1234)
        second = structural_null_moments(2000, 1234)
        self.assertEqual(first, second)
        self.assertEqual(set(first), {"sum", "odd_count", "low_1_22_count", "consecutive_pairs", "range"})
        self.assertTrue(all(sd > 0 for _, sd in first.values()))


    def test_full_diagnostic_pipeline_returns_three_window_families(self):
        rng = np.random.default_rng(42)
        draws = np.asarray([
            np.sort(rng.choice(np.arange(1, 46), size=6, replace=False))
            for _ in range(500)
        ], dtype=np.int16)
        report = run_diagnostics(
            draws,
            [{"path": "synthetic-test", "sha256": "test", "rows": 500, "provenance": "unit_test"}],
            null_repetitions=1000,
            null_seed=99,
        )
        self.assertEqual(report["draw_count"], 500)
        self.assertIn("all_history", report["windows"])
        self.assertEqual(report["windows"]["all_history"]["pair_cooccurrence"]["pairs_tested"], 990)
        self.assertEqual(report["multiplicity_summary"]["pairwise_tests"], 990)
        self.assertEqual(len(report["windows"]["all_history"]["lag1_overlap"]["overlap_histogram_0_6"]), 7)


if __name__ == "__main__":
    unittest.main()
