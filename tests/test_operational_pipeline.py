"""Tests for official ingestion, island aggregation, and promotion safeguards."""

from __future__ import annotations

import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import brotli


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from official_case_data import (  # noqa: E402
    _decode_payload,
    merge_case_snapshot,
    normalize_puerto_rico_daily_cases,
)
from puerto_rico_operational import (  # noqa: E402
    evaluate_promotion,
    finalized_cases,
    spatially_aggregate_daily_weather,
)


class OfficialCaseDataTests(unittest.TestCase):
    """Protect the rules that keep incomplete or revised labels auditable."""

    def test_brotli_encoded_official_payload_is_decoded(self) -> None:
        payload = b'[{"diagnosticDate":"2026-01-05"}]'
        encoded = brotli.compress(payload)

        self.assertEqual(_decode_payload(encoded, {"content-encoding": "br"}), payload)

    def test_pr_normalization_keeps_only_complete_monday_weeks(self) -> None:
        dates = pd.date_range("2026-01-05", periods=14, freq="D")
        records = [
            {
                "diagnosticDate": day.date().isoformat(),
                "totalCasesPcrCount": 2,
                "totalCasesIgMCount": 1,
            }
            for day in dates
        ]
        # A missing IgM value makes the second week incomplete even though all
        # dates and PCR values exist.
        records[-1]["totalCasesIgMCount"] = None
        weekly = normalize_puerto_rico_daily_cases(
            records, "file-1", "2026-02-01", "2026-02-02T00:00:00+00:00"
        )

        self.assertEqual(len(weekly), 1)
        self.assertEqual(weekly.loc[0, "week_start_date"], pd.Timestamp("2026-01-05"))
        self.assertEqual(int(weekly.loc[0, "total_cases"]), 21)

    def test_case_merge_records_a_revision_before_replacement(self) -> None:
        base = pd.DataFrame(
            {
                "geography": ["pr"],
                "week_start_date": [pd.Timestamp("2026-01-05")],
                "total_cases": [10],
                "pcr_cases": [7],
                "igm_cases": [3],
                "complete_week": [True],
                "source_file_id": ["old"],
                "source_publication_date": ["2026-02-01"],
                "retrieved_at_utc": ["2026-02-02T00:00:00+00:00"],
                "source_page": ["official"],
            }
        )
        revised = base.copy()
        revised["total_cases"] = 12
        revised["source_file_id"] = "new"
        with tempfile.TemporaryDirectory() as directory:
            current = Path(directory) / "current.csv"
            revisions = Path(directory) / "revisions.csv"
            merge_case_snapshot(base, current, revisions)
            changes = merge_case_snapshot(revised, current, revisions)

            self.assertEqual(changes.loc[0, "change_type"], "revision")
            self.assertEqual(int(changes.loc[0, "old_total_cases"]), 10)
            self.assertEqual(int(changes.loc[0, "new_total_cases"]), 12)
            self.assertEqual(int(pd.read_csv(current).loc[0, "total_cases"]), 12)


class PuertoRicoOperationalTests(unittest.TestCase):
    """Protect geographic coverage, label delay, and promotion policy."""

    def test_spatial_weather_uses_all_points_and_preserves_extremes(self) -> None:
        dates = pd.date_range("2026-01-01", periods=2, freq="D")
        frames = []
        for point in range(3):
            frames.append(
                pd.DataFrame(
                    {
                        "date": dates,
                        "temperature_2m_mean": [20 + point, 21 + point],
                        "temperature_2m_max": [25 + point, 26 + point],
                        "temperature_2m_min": [15 - point, 16 - point],
                        "precipitation_sum": [point, point + 1],
                        "relative_humidity_2m_mean": [70 + point, 71 + point],
                        "et0_fao_evapotranspiration": [1 + point, 2 + point],
                        "weather_source": f"point-{point}",
                        "weather_point": f"point-{point}",
                    }
                )
            )
        island = spatially_aggregate_daily_weather(frames, expected_points=3)

        self.assertEqual(int(island.loc[0, "point_count"]), 3)
        self.assertEqual(island.loc[0, "temperature_2m_mean"], 21)
        self.assertEqual(island.loc[0, "temperature_2m_max"], 27)
        self.assertEqual(island.loc[0, "temperature_2m_min"], 13)
        self.assertEqual(island.loc[0, "precipitation_sum"], 1)

        frames[-1].loc[1, "precipitation_sum"] = np.nan
        incomplete = spatially_aggregate_daily_weather(frames, expected_points=3)
        self.assertTrue(np.isnan(incomplete.loc[1, "temperature_2m_mean"]))

    def test_finalized_cases_exclude_four_week_reporting_buffer(self) -> None:
        starts = pd.date_range("2026-05-04", periods=8, freq="7D")
        cases = pd.DataFrame({"week_start_date": starts, "total_cases": 1})
        stable = finalized_cases(cases, date(2026, 7, 1), stabilization_weeks=4)

        self.assertEqual(stable["week_start_date"].max(), pd.Timestamp("2026-05-25"))

    def test_guarded_promotion_requires_new_labels_and_metric_non_regression(self) -> None:
        config = {
            "minimum_new_finalized_weeks": 13,
            "promotion_guardrails": {
                "precision_tolerance": 0.03,
                "recall_tolerance": 0.03,
                "pr_auc_tolerance": 0.02,
                "brier_tolerance": 0.02,
            },
        }
        champion = {
            "training_data_cutoff": "2025-01-06",
            "weather_only_metrics": {
                "precision": 0.40,
                "recall": 0.80,
                "pr_auc": 0.50,
                "brier": 0.20,
            },
        }
        candidate = {
            "training_data_cutoff": "2025-04-07",
            "weather_only_metrics": {
                "precision": 0.38,
                "recall": 0.78,
                "pr_auc": 0.49,
                "brier": 0.21,
            },
        }
        self.assertTrue(evaluate_promotion(candidate, champion, config).promote)

        candidate["weather_only_metrics"]["recall"] = 0.70
        decision = evaluate_promotion(candidate, champion, config)
        self.assertFalse(decision.promote)
        self.assertTrue(any("recall guardrail: fail" in reason for reason in decision.reasons))

    def test_bootstrap_candidate_promotes_without_a_champion(self) -> None:
        decision = evaluate_promotion(
            {"training_data_cutoff": "2026-01-01"},
            None,
            {"minimum_new_finalized_weeks": 13, "promotion_guardrails": {}},
        )
        self.assertTrue(decision.promote)


if __name__ == "__main__":
    unittest.main()
