"""Aggregate per-fold sigmoid probabilities before filtering or fusion."""
import numpy as np


def aggregate_folds(scores, aspect):
    if aspect == "CCO" and len(scores) != 5:
        raise ValueError("CCO requires exactly five folds")
    values = np.stack(scores)
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite fold predictions for {aspect}")
    if aspect == "CCO":
        # Trim independently for each RNA and GO term, including tied extrema.
        values.sort(axis=0)
        values = values[1:-1]
    return values.mean(axis=0)
