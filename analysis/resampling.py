"""Bootstrap multiplicities shared by the paired forecast comparisons."""

import numpy as np

DRAWS = 2000


def day_counts(length=28, include_original=False):
    """Draw circular calendar blocks, trimming the final one to a 365-day year."""
    rng = np.random.default_rng(53062026)
    starts = rng.integers(365, size=(DRAWS, (364 + length) // length))
    blocks = (starts[:, :, None] + np.arange(length)) % 365
    days = blocks.reshape(DRAWS, -1)[:, :365]
    counts = np.array([np.bincount(row, minlength=365) for row in days])
    return with_original(counts) if include_original else counts


def components(n, seed=814152, include_original=False):
    """Use a common draw for all observations in a connected group of stations."""
    counts = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=DRAWS)
    return with_original(counts) if include_original else counts


def with_original(counts):
    """Put the unresampled estimate in row zero."""
    return np.vstack((np.ones(counts.shape[1]), counts))
