"""Numeric scoring and aggregation helpers."""

import math

import pandas as pd


def precision(tp, fp):
    return tp / (tp + fp) if (tp + fp) > 0 else 0.0



def recall(tp, fn):
    return tp / (tp + fn) if (tp + fn) > 0 else 0.0



def f1(p, r):
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0



def balanced_accuracy(tp, tn, fp, fn):
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0  # True Positive Rate
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0  # True Negative Rate
    return (sensitivity + specificity) / 2



def accuracy(tp, tn, fp, fn):
    return (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0



def _safe_div(num: float, den: float) -> float:
    return (num / den) if den else math.nan



def aggregate_error_rate(group: pd.DataFrame, prefix: str) -> float:
    S = group[f"S_{prefix}"].sum()
    D = group[f"D_{prefix}"].sum()
    I = group[f"I_{prefix}"].sum()
    _C = group[f"C_{prefix}"].sum()
    N = group[f"N_{prefix}"].sum()

    error_rate = _safe_div((S + D + I) * 100.0, N)

    return error_rate

