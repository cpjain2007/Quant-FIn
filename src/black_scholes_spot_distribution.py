"""Build Black-Scholes terminal spot distributions.

The terminal spot under Black-Scholes is lognormally distributed:

    S_T = S_0 * exp((r - q - 0.5 * sigma^2) * T + sigma * sqrt(T) * Z)

where ``Z`` is a standard normal random variable.
"""

from __future__ import annotations

import argparse
import csv
import html
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


DEFAULT_VOLS = (0.20, 0.40)
DEFAULT_CHARTS_DIR = Path("data/graphs")
CHART_COLORS = ("#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c")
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


def _format_axis_value(value: float) -> str:
    if abs(value) >= 100.0 or value == 0.0:
        return f"{value:.0f}"
    if abs(value) >= 1.0:
        return f"{value:.2f}".rstrip("0").rstrip(".")
    return f"{value:.4f}".rstrip("0").rstrip(".")


def _scale_value(
    value: float,
    domain_min: float,
    domain_max: float,
    range_min: float,
    range_max: float,
) -> float:
    if domain_max == domain_min:
        return (range_min + range_max) / 2.0
    return range_min + (value - domain_min) * (range_max - range_min) / (
        domain_max - domain_min
    )


def _polyline_points(points: Sequence[tuple[float, float]]) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in points)


def _write_svg_line_chart(
    path: Path,
    title: str,
    x_label: str,
    y_label: str,
    x_values: Sequence[float],
    series: Sequence[tuple[str, Sequence[float], str]],
    y_max: float | None = None,
) -> None:
    """Write a compact SVG line chart without requiring plotting dependencies."""

    if not x_values:
        raise ValueError("x_values cannot be empty")
    if not series:
        raise ValueError("series cannot be empty")

    width = 960
    height = 560
    margin_left = 84
    margin_right = 188
    margin_top = 72
    margin_bottom = 82
    plot_left = margin_left
    plot_right = width - margin_right
    plot_top = margin_top
    plot_bottom = height - margin_bottom

    x_min = min(x_values)
    x_max = max(x_values)
    computed_y_max = max(max(values) for _, values, _ in series)
    if y_max is None:
        y_max = computed_y_max * 1.05 if computed_y_max > 0.0 else 1.0
    y_min = 0.0

    chart_lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        "text { font-family: Arial, sans-serif; fill: #111827; }",
        ".title { font-size: 24px; font-weight: 700; }",
        ".axis-label { font-size: 14px; font-weight: 700; }",
        ".tick { font-size: 12px; fill: #4b5563; }",
        ".grid { stroke: #e5e7eb; stroke-width: 1; }",
        ".axis { stroke: #374151; stroke-width: 1.5; }",
        ".series { fill: none; stroke-width: 3; stroke-linejoin: round; stroke-linecap: round; }",
        ".legend { font-size: 14px; }",
        "</style>",
        '<rect width="100%" height="100%" fill="#ffffff" />',
        f'<text class="title" x="{width / 2:.0f}" y="34" text-anchor="middle">{html.escape(title)}</text>',
    ]

    for tick in range(6):
        y_value = y_min + (y_max - y_min) * tick / 5.0
        y = _scale_value(y_value, y_min, y_max, plot_bottom, plot_top)
        chart_lines.extend(
            [
                f'<line class="grid" x1="{plot_left}" y1="{y:.2f}" x2="{plot_right}" y2="{y:.2f}" />',
                f'<text class="tick" x="{plot_left - 12}" y="{y + 4:.2f}" text-anchor="end">{_format_axis_value(y_value)}</text>',
            ]
        )

    for tick in range(7):
        x_value = x_min + (x_max - x_min) * tick / 6.0
        x = _scale_value(x_value, x_min, x_max, plot_left, plot_right)
        chart_lines.extend(
            [
                f'<line class="grid" x1="{x:.2f}" y1="{plot_top}" x2="{x:.2f}" y2="{plot_bottom}" />',
                f'<text class="tick" x="{x:.2f}" y="{plot_bottom + 24}" text-anchor="middle">{_format_axis_value(x_value)}</text>',
            ]
        )

    chart_lines.extend(
        [
            f'<line class="axis" x1="{plot_left}" y1="{plot_bottom}" x2="{plot_right}" y2="{plot_bottom}" />',
            f'<line class="axis" x1="{plot_left}" y1="{plot_top}" x2="{plot_left}" y2="{plot_bottom}" />',
            f'<text class="axis-label" x="{(plot_left + plot_right) / 2:.0f}" y="{height - 24}" text-anchor="middle">{html.escape(x_label)}</text>',
            f'<text class="axis-label" transform="translate(24 {(plot_top + plot_bottom) / 2:.0f}) rotate(-90)" text-anchor="middle">{html.escape(y_label)}</text>',
        ]
    )

    for label, values, color in series:
        points = [
            (
                _scale_value(x_value, x_min, x_max, plot_left, plot_right),
                _scale_value(y_value, y_min, y_max, plot_bottom, plot_top),
            )
            for x_value, y_value in zip(x_values, values)
        ]
        chart_lines.append(
            f'<polyline class="series" points="{_polyline_points(points)}" stroke="{color}" />'
        )

    legend_x = plot_right + 32
    legend_y = plot_top + 12
    for index, (label, _, color) in enumerate(series):
        y = legend_y + index * 26
        chart_lines.extend(
            [
                f'<line x1="{legend_x}" y1="{y}" x2="{legend_x + 28}" y2="{y}" stroke="{color}" stroke-width="4" stroke-linecap="round" />',
                f'<text class="legend" x="{legend_x + 38}" y="{y + 5}">{html.escape(label)}</text>',
            ]
        )

    chart_lines.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(chart_lines) + "\n")


def write_distribution_charts(
    charts_dir: Path,
    rows: Sequence[dict[str, float]],
    volatilities: Sequence[float] = DEFAULT_VOLS,
) -> list[Path]:
    """Write SVG charts for density, CDF, and bucket probability."""

    x_values = [row["spot"] for row in rows]
    chart_specs = [
        (
            "black_scholes_spot_density.svg",
            "Black-Scholes Terminal Spot Density",
            "Terminal spot",
            "Probability density",
            "pdf",
            None,
        ),
        (
            "black_scholes_spot_cdf.svg",
            "Black-Scholes Terminal Spot CDF",
            "Terminal spot",
            "Cumulative probability",
            "cdf",
            1.0,
        ),
        (
            "black_scholes_spot_bucket_probability.svg",
            "Black-Scholes Terminal Spot Bucket Probability",
            "Terminal spot bucket center",
            "Bucket probability",
            "bucket_probability",
            None,
        ),
    ]

    paths: list[Path] = []
    for file_name, title, x_label, y_label, column_suffix, y_max in chart_specs:
        series = []
        for index, volatility in enumerate(volatilities):
            label = f"{volatility:.0%} volatility"
            column = f"{volatility_label(volatility)}_{column_suffix}"
            values = [row[column] for row in rows]
            color = CHART_COLORS[index % len(CHART_COLORS)]
            series.append((label, values, color))

        path = charts_dir / file_name
        _write_svg_line_chart(path, title, x_label, y_label, x_values, series, y_max)
        paths.append(path)

    return paths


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
    parser.add_argument(
        "--charts-dir",
        type=Path,
        default=DEFAULT_CHARTS_DIR,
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
    write_distribution_charts(args.charts_dir, rows, volatilities)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
