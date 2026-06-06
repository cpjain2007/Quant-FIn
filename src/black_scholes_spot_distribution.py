"""Build Black-Scholes terminal spot distributions.

The terminal spot under Black-Scholes is lognormally distributed:

    S_T = S_0 * exp((r - q - 0.5 * sigma^2) * T + sigma * sqrt(T) * Z)

where ``Z`` is a standard normal random variable.
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


DEFAULT_VOLS = (0.20, 0.40)
SQRT_TWO = math.sqrt(2.0)
SQRT_TWO_PI = math.sqrt(2.0 * math.pi)


@dataclass(frozen=True)
class DistributionParameters:
    """Inputs shared by the volatility scenarios."""

    spot: float = 100.0
    rate: float = 0.0
    dividend_yield: float = 0.0
    maturity: float = 1.0

    def validate(self) -> None:
        if self.spot <= 0.0:
            raise ValueError("spot must be positive")
        if self.maturity <= 0.0:
            raise ValueError("maturity must be positive")


@dataclass(frozen=True)
class DistributionSummary:
    """Summary statistics for one volatility scenario."""

    volatility: float
    expected_spot: float
    median_spot: float
    standard_deviation: float
    percentile_5: float
    percentile_50: float
    percentile_95: float
    grid_probability_mass: float


def standard_normal_pdf(value: float) -> float:
    return math.exp(-0.5 * value * value) / SQRT_TWO_PI


def standard_normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + math.erf(value / SQRT_TWO))


def _validate_volatility(volatility: float) -> None:
    if volatility <= 0.0:
        raise ValueError("volatility must be positive")


def _log_location(parameters: DistributionParameters, volatility: float) -> float:
    return math.log(parameters.spot) + (
        parameters.rate
        - parameters.dividend_yield
        - 0.5 * volatility * volatility
    ) * parameters.maturity


def _log_scale(parameters: DistributionParameters, volatility: float) -> float:
    return volatility * math.sqrt(parameters.maturity)


def lognormal_pdf(
    spot: float,
    parameters: DistributionParameters,
    volatility: float,
) -> float:
    """Probability density of the terminal spot."""

    parameters.validate()
    _validate_volatility(volatility)

    if spot <= 0.0:
        return 0.0

    log_scale = _log_scale(parameters, volatility)
    z_score = (math.log(spot) - _log_location(parameters, volatility)) / log_scale
    return standard_normal_pdf(z_score) / (spot * log_scale)


def lognormal_cdf(
    spot: float,
    parameters: DistributionParameters,
    volatility: float,
) -> float:
    """Cumulative probability for the terminal spot."""

    parameters.validate()
    _validate_volatility(volatility)

    if spot <= 0.0:
        return 0.0

    z_score = (
        math.log(spot) - _log_location(parameters, volatility)
    ) / _log_scale(parameters, volatility)
    return standard_normal_cdf(z_score)


def bucket_probability(
    center_spot: float,
    bucket_width: float,
    parameters: DistributionParameters,
    volatility: float,
) -> float:
    """Probability that terminal spot lands in the bucket around ``center_spot``."""

    if bucket_width <= 0.0:
        raise ValueError("bucket_width must be positive")

    lower = max(0.0, center_spot - bucket_width / 2.0)
    upper = center_spot + bucket_width / 2.0
    return lognormal_cdf(upper, parameters, volatility) - lognormal_cdf(
        lower,
        parameters,
        volatility,
    )


def spot_quantile(
    probability: float,
    parameters: DistributionParameters,
    volatility: float,
) -> float:
    """Compute a terminal spot quantile with a monotone binary search."""

    if not 0.0 < probability < 1.0:
        raise ValueError("probability must be between 0 and 1")

    parameters.validate()
    _validate_volatility(volatility)

    low = 0.0
    high = parameters.spot
    while lognormal_cdf(high, parameters, volatility) < probability:
        high *= 2.0

    for _ in range(120):
        mid = (low + high) / 2.0
        if lognormal_cdf(mid, parameters, volatility) < probability:
            low = mid
        else:
            high = mid

    return high


def volatility_label(volatility: float) -> str:
    """Return a stable CSV column label such as ``vol_20`` for 20% vol."""

    percentage = volatility * 100.0
    if percentage.is_integer():
        return f"vol_{int(percentage)}"
    return f"vol_{percentage:g}".replace(".", "_")


def spot_grid(max_spot: float, step: float) -> list[float]:
    if max_spot <= 0.0:
        raise ValueError("max_spot must be positive")
    if step <= 0.0:
        raise ValueError("step must be positive")

    count = int(math.floor(max_spot / step))
    return [round(index * step, 10) for index in range(count + 1)]


def build_distribution_rows(
    parameters: DistributionParameters,
    volatilities: Sequence[float] = DEFAULT_VOLS,
    max_spot: float = 300.0,
    step: float = 5.0,
) -> list[dict[str, float]]:
    """Build a spot grid with density, CDF, and bucket probabilities by vol."""

    parameters.validate()
    for volatility in volatilities:
        _validate_volatility(volatility)

    rows: list[dict[str, float]] = []
    for spot in spot_grid(max_spot, step):
        row: dict[str, float] = {"spot": spot}
        for volatility in volatilities:
            label = volatility_label(volatility)
            row[f"{label}_pdf"] = lognormal_pdf(spot, parameters, volatility)
            row[f"{label}_cdf"] = lognormal_cdf(spot, parameters, volatility)
            row[f"{label}_bucket_probability"] = bucket_probability(
                spot,
                step,
                parameters,
                volatility,
            )
        rows.append(row)
    return rows


def summarize_distribution(
    parameters: DistributionParameters,
    volatility: float,
    max_spot: float = 300.0,
    step: float = 5.0,
) -> DistributionSummary:
    parameters.validate()
    _validate_volatility(volatility)

    expected_spot = parameters.spot * math.exp(
        (parameters.rate - parameters.dividend_yield) * parameters.maturity
    )
    variance = expected_spot * expected_spot * (
        math.exp(volatility * volatility * parameters.maturity) - 1.0
    )
    median_spot = parameters.spot * math.exp(
        (
            parameters.rate
            - parameters.dividend_yield
            - 0.5 * volatility * volatility
        )
        * parameters.maturity
    )
    grid_probability_mass = lognormal_cdf(
        max_spot + step / 2.0,
        parameters,
        volatility,
    )

    return DistributionSummary(
        volatility=volatility,
        expected_spot=expected_spot,
        median_spot=median_spot,
        standard_deviation=math.sqrt(variance),
        percentile_5=spot_quantile(0.05, parameters, volatility),
        percentile_50=spot_quantile(0.50, parameters, volatility),
        percentile_95=spot_quantile(0.95, parameters, volatility),
        grid_probability_mass=grid_probability_mass,
    )


def summarize_distributions(
    parameters: DistributionParameters,
    volatilities: Sequence[float] = DEFAULT_VOLS,
    max_spot: float = 300.0,
    step: float = 5.0,
) -> list[DistributionSummary]:
    return [
        summarize_distribution(parameters, volatility, max_spot, step)
        for volatility in volatilities
    ]


def write_distribution_csv(
    path: Path,
    rows: Sequence[dict[str, float]],
    volatilities: Sequence[float] = DEFAULT_VOLS,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["spot"]
    for volatility in volatilities:
        label = volatility_label(volatility)
        fieldnames.extend(
            [
                f"{label}_pdf",
                f"{label}_cdf",
                f"{label}_bucket_probability",
            ]
        )

    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_summary_markdown(
    path: Path,
    parameters: DistributionParameters,
    summaries: Sequence[DistributionSummary],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Black-Scholes Spot Distribution Summary",
        "",
        "Inputs:",
        f"- Initial spot: {parameters.spot:g}",
        f"- Risk-free rate: {parameters.rate:.4%}",
        f"- Dividend yield: {parameters.dividend_yield:.4%}",
        f"- Maturity: {parameters.maturity:g} year(s)",
        "",
        "| Volatility | Expected spot | Median spot | Std dev | 5th pct | 50th pct | 95th pct | Grid mass |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for summary in summaries:
        lines.append(
            "| "
            f"{summary.volatility:.0%} | "
            f"{summary.expected_spot:.4f} | "
            f"{summary.median_spot:.4f} | "
            f"{summary.standard_deviation:.4f} | "
            f"{summary.percentile_5:.4f} | "
            f"{summary.percentile_50:.4f} | "
            f"{summary.percentile_95:.4f} | "
            f"{summary.grid_probability_mass:.6f} |"
        )

    path.write_text("\n".join(lines) + "\n")


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Black-Scholes terminal spot distributions.",
    )
    parser.add_argument("--spot", type=float, default=100.0)
    parser.add_argument("--rate", type=float, default=0.0)
    parser.add_argument("--dividend-yield", type=float, default=0.0)
    parser.add_argument("--maturity", type=float, default=1.0)
    parser.add_argument("--vols", type=float, nargs="+", default=list(DEFAULT_VOLS))
    parser.add_argument("--max-spot", type=float, default=300.0)
    parser.add_argument("--step", type=float, default=5.0)
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("data/black_scholes_spot_distribution.csv"),
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("data/black_scholes_spot_distribution_summary.md"),
    )
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    parameters = DistributionParameters(
        spot=args.spot,
        rate=args.rate,
        dividend_yield=args.dividend_yield,
        maturity=args.maturity,
    )
    volatilities = tuple(args.vols)

    rows = build_distribution_rows(
        parameters,
        volatilities,
        max_spot=args.max_spot,
        step=args.step,
    )
    summaries = summarize_distributions(
        parameters,
        volatilities,
        max_spot=args.max_spot,
        step=args.step,
    )

    write_distribution_csv(args.csv, rows, volatilities)
    write_summary_markdown(args.summary, parameters, summaries)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
