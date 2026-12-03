"""Reproduces the nine-test main table (each method run once) and the two floors.
Run: .venv/bin/python scripts/compare_reproduce.py
"""

import compare_common as c

EXPECTED = {"Multi-period, gap": 0.055, "Random rows": 0.060, "By stock": 0.061,
            "Random months": 0.062, "Rolling, no gap": 0.068, "Rolling, gap": 0.070,
            "Cutoff, no gap": 0.078, "Purged k-fold": 0.079, "Cutoff, gap": 0.079,
            "Expanding": 0.080, "By half-year": 0.081}


def main():
    est, actual = c.load()
    one = c.na.one_split(est)
    print(c.na.md(one))
    for name, v in EXPECTED.items():
        assert round(one.loc[name, "mean_abs_gap"], 3) == v, (name, one.loc[name, "mean_abs_gap"])
    loo, allm = c.floors(actual)
    print(f"\nfloor: other years' mean {loo.abs().mean():.3f}, long-run mean {allm.abs().mean():.3f}")
    assert round(loo.abs().mean(), 3) == 0.055 and round(allm.abs().mean(), 3) == 0.049
    print("All 11 methods and both floors match the main table.")


if __name__ == "__main__":
    main()
