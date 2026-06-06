# Quant-FIn

Utilities and generated outputs for quantitative finance examples.

## Black-Scholes spot distribution

This repository includes a dependency-free Python builder for the terminal spot
distribution implied by Black-Scholes:

```text
S_T = S_0 * exp((r - q - 0.5 * sigma^2) * T + sigma * sqrt(T) * Z)
```

The default scenario uses:

- Initial spot: `100`
- Risk-free rate: `0%`
- Dividend yield: `0%`
- Maturity: `1` year
- Volatilities: `20%` and `40%`
- Spot grid: `0` to `300` in `5` point buckets

Generated outputs:

- `data/black_scholes_spot_distribution.csv`
- `data/black_scholes_spot_distribution_summary.md`
- `data/graphs/black_scholes_spot_density.svg`
- `data/graphs/black_scholes_spot_cdf.svg`
- `data/graphs/black_scholes_spot_bucket_probability.svg`

Rebuild the CSV distribution, summary, and graphs:

```bash
python3 src/black_scholes_spot_distribution.py
```

Run tests:

```bash
python3 -m unittest discover -s tests
```
