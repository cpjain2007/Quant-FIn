import math
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from black_scholes_spot_distribution import (  # noqa: E402
    DEFAULT_VOLS,
    DistributionParameters,
    build_distribution_rows,
    lognormal_cdf,
    summarize_distributions,
    write_distribution_charts,
)


class BlackScholesSpotDistributionTests(unittest.TestCase):
    def test_bucket_probabilities_match_grid_mass(self) -> None:
        parameters = DistributionParameters()
        max_spot = 300.0
        step = 5.0

        rows = build_distribution_rows(parameters, DEFAULT_VOLS, max_spot, step)

        for volatility in DEFAULT_VOLS:
            label = f"vol_{int(volatility * 100)}"
            bucket_mass = sum(
                row[f"{label}_bucket_probability"] for row in rows
            )
            expected_mass = lognormal_cdf(max_spot + step / 2.0, parameters, volatility)
            self.assertTrue(math.isclose(bucket_mass, expected_mass, rel_tol=1e-12))

    def test_higher_volatility_has_wider_distribution(self) -> None:
        parameters = DistributionParameters()

        low_vol, high_vol = summarize_distributions(parameters)

        self.assertGreater(high_vol.standard_deviation, low_vol.standard_deviation)
        self.assertLess(high_vol.percentile_5, low_vol.percentile_5)
        self.assertGreater(high_vol.percentile_95, low_vol.percentile_95)
        self.assertTrue(
            math.isclose(
                low_vol.expected_spot,
                high_vol.expected_spot,
                rel_tol=1e-12,
            )
        )

    def test_default_distribution_contains_requested_vol_columns(self) -> None:
        rows = build_distribution_rows(DistributionParameters())

        self.assertIn("vol_20_pdf", rows[0])
        self.assertIn("vol_20_cdf", rows[0])
        self.assertIn("vol_20_bucket_probability", rows[0])
        self.assertIn("vol_40_pdf", rows[0])
        self.assertIn("vol_40_cdf", rows[0])
        self.assertIn("vol_40_bucket_probability", rows[0])

    def test_chart_writer_outputs_svg_graphs(self) -> None:
        rows = build_distribution_rows(DistributionParameters())

        with tempfile.TemporaryDirectory() as directory:
            paths = write_distribution_charts(Path(directory), rows)

            self.assertEqual(len(paths), 3)
            for path in paths:
                contents = path.read_text()
                self.assertTrue(path.name.endswith(".svg"))
                self.assertIn("<svg", contents)
                self.assertIn("20% volatility", contents)
                self.assertIn("40% volatility", contents)


if __name__ == "__main__":
    unittest.main()
