import numpy as np
import pandas as pd

def calculate_psi(reference, current, bins=10):
    reference = pd.Series(reference).replace([np.inf, -np.inf], np.nan).dropna()
    current = pd.Series(current).replace([np.inf, -np.inf], np.nan).dropna()
    if reference.empty or current.empty:
        return float("nan")
    unique_values = np.unique(reference)
    if len(unique_values) <= 2:
        categories = np.unique(np.concatenate([reference.to_numpy(), current.to_numpy()]))
        ref_counts = np.array([(reference == v).sum() for v in categories], dtype=float)
        cur_counts = np.array([(current == v).sum() for v in categories], dtype=float)
    else:
        edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
        if len(edges) < 3:
            return float("nan")
        edges[0], edges[-1] = -np.inf, np.inf
        ref_counts = np.histogram(reference, bins=edges)[0].astype(float)
        cur_counts = np.histogram(current, bins=edges)[0].astype(float)
    ref_pct = np.clip(ref_counts / ref_counts.sum(), 0.0001, None)
    cur_pct = np.clip(cur_counts / cur_counts.sum(), 0.0001, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
