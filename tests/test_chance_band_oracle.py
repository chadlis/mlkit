"""An independent probability calculation for the launcher's chance band."""

import math
from statistics import mean

import pytest
from scipy.stats import hypergeom

from mlkit.run import chance_band


@pytest.mark.parametrize(
    ("fraction", "dates"),
    [
        (0.5, [(10, 4, 5)]),
        (0.3, [(10, 4, 3), (7, 1, 3), (12, 9, 4)]),
        # The first cutoff is exactly seven even if binary floating point rounds up.
        (0.07, [(100, 40, 7), (80, 67, 6), (6, 0, 1)]),
    ],
)
def test_chance_band_matches_scipy_for_dates_with_positives(fraction, dates):
    rows, recall_means, recall_variances = [], [], []
    for date, (population, positives, selected) in enumerate(dates):
        rows.extend([(date, 1)] * positives)
        rows.extend([(date, 0)] * (population - positives))
        if positives:
            matches_mean, matches_variance = hypergeom.stats(population, positives, selected, moments="mv")
            recall_means.append(matches_mean / positives)
            recall_variances.append(matches_variance / positives**2)

    centre = mean(recall_means)
    half_width = 3 * math.sqrt(sum(recall_variances)) / len(recall_means)
    assert chance_band(rows, fraction) == pytest.approx((centre, centre - half_width, centre + half_width), abs=1e-12, rel=0)
