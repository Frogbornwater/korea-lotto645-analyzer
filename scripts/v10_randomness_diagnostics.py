#!/usr/bin/env python3
"""V10 exploratory randomness diagnostics for manually supplied Lotto 6/45 data."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Iterable

import numpy as np

P_NUMBER = 6.0 / 45.0
P_PAIR = (6.0 * 5.0) / (45.0 * 44.0)
COLUMNS = ("draw_no", "n1", "n2", "n3", "n4", "n5", "n6", "bonus")
FEATURES = ("sum", "odd_count", "low_1_22_count", "consecutive_pairs", "range")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_draw_file(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{path}: missing CSV header")
        missing = [name for name in COLUMNS if name not in reader.fieldnames]
        if missing:
            raise ValueError(f"{path}: missing columns {missing}")
        for line_no, row in enumerate(reader, start=2):
            try:
                draw_no = int(row["draw_no"])
                main = sorted(int(row[f"n{i}"]) for i in range(1, 7))
                bonus = int(row["bonus"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_no}: invalid numeric field") from exc
            if len(set(main)) != 6 or any(v < 1 or v > 45 for v in main):
                raise ValueError(f"{path}:{line_no}: main numbers must be six unique values in 1..45")
            if bonus < 1 or bonus > 45 or bonus in main:
                raise ValueError(f"{path}:{line_no}: bonus must be in 1..45 and outside main numbers")
            records.append({"draw_no": draw_no, "main": main, "bonus": bonus})
    if not records:
        raise ValueError(f"{path}: no draw rows found")
    return records


def load_draws(paths: Iterable[Path]) -> tuple[np.ndarray, list[dict]]:
    by_draw = {}
    for path in paths:
        for record in read_draw_file(path):
            draw_no = record["draw_no"]
            if draw_no in by_draw:
                raise ValueError(f"duplicate draw number {draw_no} across input files")
            by_draw[draw_no] = record
    ordered = [by_draw[key] for key in sorted(by_draw)]
    actual = [row["draw_no"] for row in ordered]
    if actual != list(range(1, len(ordered) + 1)):
        raise ValueError("draw numbers must form a consecutive sequence beginning at 1")
    return np.asarray([row["main"] for row in ordered], dtype=np.int16), ordered


def holm_adjust(p_values: Iterable[float]) -> list[float]:
    values = [min(1.0, max(0.0, float(p))) for p in p_values]
    order = sorted(range(len(values)), key=values.__getitem__)
    adjusted = [1.0] * len(values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(values) - rank) * values[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def binomial_probability_order_pvalues(n: int, probability: float) -> np.ndarray:
    """Exact discrete two-sided binomial p-values by probability ordering."""
    pmf = np.empty(n + 1, dtype=np.float64)
    pmf[0] = math.exp(n * math.log1p(-probability))
    ratio = probability / (1.0 - probability)
    for k in range(n):
        pmf[k + 1] = pmf[k] * (n - k) / (k + 1) * ratio
    order = np.argsort(pmf, kind="mergesort")
    cumulative = np.cumsum(pmf[order], dtype=np.float64)
    result = np.empty(n + 1, dtype=np.float64)
    result[order] = np.minimum(1.0, cumulative)
    return result


def regularized_gamma_q(a: float, x: float) -> float:
    """Regularized upper incomplete gamma Q(a, x), Numerical Recipes form."""
    if a <= 0 or x < 0:
        raise ValueError("gamma arguments must satisfy a>0 and x>=0")
    if x == 0:
        return 1.0
    gln, eps, tiny = math.lgamma(a), 3.0e-14, 1.0e-300
    if x < a + 1.0:
        ap, term, total = a, 1.0 / a, 1.0 / a
        for _ in range(10000):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * eps:
                break
        p = total * math.exp(-x + a * math.log(x) - gln)
        return min(1.0, max(0.0, 1.0 - p))
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / max(b, tiny)
    h = d
    for i in range(1, 10000):
        an = -float(i) * (float(i) - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    q = math.exp(-x + a * math.log(x) - gln) * h
    return min(1.0, max(0.0, q))


def chi_square_sf(statistic: float, degrees_freedom: int) -> float:
    return regularized_gamma_q(degrees_freedom / 2.0, statistic / 2.0)


def normal_two_sided_p(z_value: float) -> float:
    return min(1.0, math.erfc(abs(z_value) / math.sqrt(2.0)))


def hypergeom_overlap_probabilities() -> list[float]:
    denominator = math.comb(45, 6)
    return [math.comb(6, k) * math.comb(39, 6 - k) / denominator for k in range(7)]


def structural_null_moments(repetitions: int, seed: int) -> dict[str, tuple[float, float]]:
    if repetitions < 1000:
        raise ValueError("null repetitions must be at least 1000")
    rng = np.random.default_rng(seed)
    uniforms = rng.random((repetitions, 45), dtype=np.float64)
    selected = np.argpartition(uniforms, kth=5, axis=1)[:, :6] + 1
    selected.sort(axis=1)
    values = {
        "sum": selected.sum(axis=1),
        "odd_count": (selected % 2).sum(axis=1),
        "low_1_22_count": (selected <= 22).sum(axis=1),
        "consecutive_pairs": (np.diff(selected, axis=1) == 1).sum(axis=1),
        "range": selected[:, -1] - selected[:, 0],
    }
    return {name: (float(v.mean()), float(v.std(ddof=1))) for name, v in values.items()}


def window_sizes(total: int) -> list[tuple[str, int]]:
    result = []
    for size in (500, 1000, total):
        actual = min(size, total)
        if actual not in [n for _, n in result]:
            result.append((f"last_{actual}" if actual != total else "all_history", actual))
    return result


def run_diagnostics(
    draws: np.ndarray,
    input_metadata: list[dict],
    null_repetitions: int = 50000,
    null_seed: int = 20261211,
) -> dict:
    if draws.ndim != 2 or draws.shape[1] != 6 or draws.shape[0] < 500:
        raise ValueError("diagnostics require at least 500 draws with six main numbers each")

    moments = structural_null_moments(null_repetitions, null_seed)
    windows = window_sizes(len(draws))
    report = {
        "version": "10.0.0-randomness-diagnostics",
        "status": "exploratory_randomness_screen_not_predictive_validation",
        "null_hypothesis": "independent draws; each draw is a uniform six-number subset of 1..45",
        "multiplicity": "Holm family-wise correction across all three windows within each test family",
        "input_metadata": input_metadata,
        "draw_count": int(len(draws)),
        "first_draw": 1,
        "latest_draw": int(len(draws)),
        "null_simulation": {"repetitions": null_repetitions, "seed": null_seed},
        "windows": {},
    }

    number_tests, pair_tests, temporal_tests, feature_tests = [], [], [], []

    for label, size in windows:
        window = draws[-size:, :]
        n = len(window)
        counts = np.bincount(window.ravel(), minlength=46)[1:46].astype(np.int64)
        expected = n * P_NUMBER
        pearson = float(np.square(counts - expected).sum() / expected)
        covariance_scale = (P_NUMBER - P_PAIR) / (P_NUMBER * (1.0 - P_NUMBER))
        global_frequency_p = chi_square_sf(pearson / covariance_scale, 44)

        number_lookup = binomial_probability_order_pvalues(n, P_NUMBER)
        for number, count in enumerate(counts, start=1):
            number_tests.append((label, number, int(count), float(number_lookup[int(count)])))

        pair_counts = Counter()
        for row in window:
            pair_counts.update(combinations((int(v) for v in row), 2))
        pair_lookup = binomial_probability_order_pvalues(n, P_PAIR)
        for a, b in combinations(range(1, 46), 2):
            pair_tests.append((label, a, b, int(pair_counts[(a, b)]), float(pair_lookup[int(pair_counts[(a, b)])])))

        overlaps = np.asarray([
            len(set(map(int, left)).intersection(map(int, right)))
            for left, right in zip(window[:-1], window[1:])
        ], dtype=np.int8)
        overlap_hist = np.bincount(overlaps, minlength=7)
        hypergeom = hypergeom_overlap_probabilities()
        observed_bins = np.asarray([overlap_hist[0], overlap_hist[1], overlap_hist[2], overlap_hist[3:].sum()], dtype=float)
        expected_bins = np.asarray([hypergeom[0], hypergeom[1], hypergeom[2], sum(hypergeom[3:])]) * (n - 1)
        temporal_stat = float((np.square(observed_bins - expected_bins) / expected_bins).sum())
        temporal_p = chi_square_sf(temporal_stat, 3)
        temporal_tests.append((label, temporal_p))

        sorted_window = np.sort(window, axis=1)
        observed = {
            "sum": float(window.sum(axis=1).mean()),
            "odd_count": float((window % 2).sum(axis=1).mean()),
            "low_1_22_count": float((window <= 22).sum(axis=1).mean()),
            "consecutive_pairs": float((np.diff(sorted_window, axis=1) == 1).sum(axis=1).mean()),
            "range": float((sorted_window[:, -1] - sorted_window[:, 0]).mean()),
        }
        local_features = {}
        for feature in FEATURES:
            null_mean, null_sd = moments[feature]
            z_value = (observed[feature] - null_mean) / (null_sd / math.sqrt(n))
            p_raw = normal_two_sided_p(z_value)
            local_features[feature] = {
                "observed_mean": observed[feature],
                "uniform_null_mean_mc": null_mean,
                "uniform_null_single_draw_sd_mc": null_sd,
                "z_approx": z_value,
                "p_raw_normal_approx": p_raw,
            }
            feature_tests.append((label, feature, p_raw))

        report["windows"][label] = {
            "draws": n,
            "draw_range": [len(draws) - n + 1, len(draws)],
            "number_frequency": {
                "expected_count_per_number": expected,
                "counts_1_to_45": [int(v) for v in counts],
                "pearson_statistic": pearson,
                "without_replacement_variance_scale": covariance_scale,
                "global_uniformity_p_approx": global_frequency_p,
            },
            "pair_cooccurrence": {"pairs_tested": 990, "expected_count_per_pair": n * P_PAIR},
            "lag1_overlap": {
                "adjacent_draw_pairs": n - 1,
                "overlap_histogram_0_6": [int(v) for v in overlap_hist],
                "bins": ["0", "1", "2", "3_or_more"],
                "expected_bin_counts": [float(v) for v in expected_bins],
                "pearson_statistic": temporal_stat,
                "degrees_freedom": 3,
                "p_raw_chi_square_approx": temporal_p,
            },
            "draw_structure": local_features,
        }

    adjusted = holm_adjust([row[3] for row in number_tests])
    by_window = {label: [] for label, _ in windows}
    for row, p_holm in zip(number_tests, adjusted):
        label, number, count, p_raw = row
        by_window[label].append({"number": number, "observed_count": count, "p_raw": p_raw, "p_holm": p_holm})
    for label, rows in by_window.items():
        target = report["windows"][label]["number_frequency"]
        target["number_level_tests"] = rows
        target["min_number_p_holm"] = min(item["p_holm"] for item in rows)

    adjusted = holm_adjust([row[4] for row in pair_tests])
    by_window = {label: [] for label, _ in windows}
    for row, p_holm in zip(pair_tests, adjusted):
        label, a, b, count, p_raw = row
        by_window[label].append({"pair": [a, b], "observed_count": count, "p_raw": p_raw, "p_holm": p_holm})
    for label, rows in by_window.items():
        rows.sort(key=lambda item: (item["p_holm"], item["p_raw"], item["pair"]))
        target = report["windows"][label]["pair_cooccurrence"]
        target["min_pair_p_holm"] = rows[0]["p_holm"]
        target["number_of_pairs_p_holm_below_0_05"] = sum(item["p_holm"] < 0.05 for item in rows)
        target["top_10_pairs_by_adjusted_p"] = rows[:10]

    adjusted = holm_adjust([p for _, p in temporal_tests])
    for (label, _), p_holm in zip(temporal_tests, adjusted):
        report["windows"][label]["lag1_overlap"]["p_holm_across_windows"] = p_holm

    adjusted = holm_adjust([row[2] for row in feature_tests])
    for (label, feature, _), p_holm in zip(feature_tests, adjusted):
        report["windows"][label]["draw_structure"][feature]["p_holm_across_windows"] = p_holm

    report["multiplicity_summary"] = {
        "number_level_tests": len(number_tests),
        "pairwise_tests": len(pair_tests),
        "lag1_overlap_tests": len(temporal_tests),
        "draw_structure_tests": len(feature_tests),
        "significant_number_tests_p_holm_lt_0_05": sum(p < 0.05 for p in holm_adjust([x[3] for x in number_tests])),
        "significant_pair_tests_p_holm_lt_0_05": sum(p < 0.05 for p in holm_adjust([x[4] for x in pair_tests])),
        "significant_lag1_tests_p_holm_lt_0_05": sum(p < 0.05 for p in holm_adjust([x[1] for x in temporal_tests])),
        "significant_structure_tests_p_holm_lt_0_05": sum(p < 0.05 for p in holm_adjust([x[2] for x in feature_tests])),
    }
    report["interpretation"] = (
        "Exploratory tests for departures from an iid uniform 6-of-45 null. A significant result "
        "requires independent confirmation and prequential predictive testing; it is not by itself "
        "evidence of a usable prediction edge. A non-significant result does not prove perfect randomness."
    )
    return report


def write_outputs(report: dict, output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "v10_randomness_diagnostics.json"
    md_path = output_dir / "v10_randomness_diagnostics.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# V10 randomness diagnostics", "",
        f"- Draws: {report['draw_count']} (1–{report['latest_draw']})",
        f"- Null simulations: {report['null_simulation']['repetitions']} (seed {report['null_simulation']['seed']})",
        "- Input provenance and SHA-256 are recorded in the JSON report.",
        "- This is exploratory and does not establish predictive advantage.", "",
        "| Window | Draws | Global frequency p | Min number Holm p | Min pair Holm p | Lag-1 overlap Holm p |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, item in report["windows"].items():
        f, pair, lag = item["number_frequency"], item["pair_cooccurrence"], item["lag1_overlap"]
        lines.append(
            f"| {label} | {item['draws']} | {f['global_uniformity_p_approx']:.6g} | "
            f"{f['min_number_p_holm']:.6g} | {pair['min_pair_p_holm']:.6g} | "
            f"{lag['p_holm_across_windows']:.6g} |"
        )
    lines.extend(["", "## Holm-corrected discoveries", ""])
    for key, value in report["multiplicity_summary"].items():
        if key.startswith("significant_"):
            lines.append(f"- {key}: {value}")
    lines.extend(["", report["interpretation"], ""])
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=Path("data/lotto645.csv"))
    parser.add_argument("--supplement", type=Path, action="append", default=[])
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/v10"))
    parser.add_argument("--null-repetitions", type=int, default=50000)
    parser.add_argument("--null-seed", type=int, default=20261211)
    args = parser.parse_args()
    paths = [args.history, *args.supplement]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise SystemExit(f"Missing input file(s): {', '.join(missing)}")
    draws, _ = load_draws(paths)
    metadata = [{
        "path": str(path),
        "sha256": sha256_file(path),
        "rows": len(read_draw_file(path)),
        "provenance": "repository_manual_history" if path == args.history else "user_supplied_manual_supplement",
    } for path in paths]
    report = run_diagnostics(draws, metadata, args.null_repetitions, args.null_seed)
    write_outputs(report, args.output_dir)
    print(json.dumps({
        "status": report["status"],
        "draw_count": report["draw_count"],
        "latest_draw": report["latest_draw"],
        "output_dir": str(args.output_dir),
        "multiplicity_summary": report["multiplicity_summary"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
