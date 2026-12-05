"""Official BARAM 2026 evaluation metrics (D001) and diagnostic breakdowns."""
from __future__ import annotations

from typing import Dict, Iterable, Mapping

import numpy as np
import pandas as pd

from src.config import (
    CAPACITY_KWH,
    EVAL_MIN_RATIO,
    FICR_MAX_PRICE,
    FICR_TIER1_ERR,
    FICR_TIER1_PRICE,
    FICR_TIER2_ERR,
    FICR_TIER2_PRICE,
    TARGET_COLS,
)


def evaluate_group(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    capacity_kwh: float,
) -> Dict[str, float]:
    """Compute official Score, NMAE, FICR, and error-band diagnostics for one group.

    Official rule (D001):
    - Evaluate only timestamps where y_true is finite AND y_true >= 0.10 * capacity_kwh.
    - error_rate = |y_pred - y_true| / capacity_kwh
    - NMAE = mean(error_rate)
    - price = 4 if error_rate <= 0.06 else (3 if error_rate <= 0.08 else 0)
    - FICR = sum(y_true * price) / sum(y_true * 4)
    - Score = 0.5 * (1 - NMAE) + 0.5 * FICR
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}")

    valid_y = np.isfinite(yt)
    threshold = EVAL_MIN_RATIO * float(capacity_kwh)
    eval_mask = valid_y & (yt >= threshold)

    if np.any(~np.isfinite(yp[eval_mask])):
        raise ValueError("Non-finite prediction (NaN/Inf) found on evaluation timestamps!")

    n_valid = int(valid_y.sum())
    n_eval = int(eval_mask.sum())
    if n_eval == 0:
        return {
            "score": float("nan"),
            "nmae": float("nan"),
            "one_minus_nmae": float("nan"),
            "ficr": float("nan"),
            "pct_le_6": float("nan"),
            "pct_6_to_8": float("nan"),
            "pct_gt_8": float("nan"),
            "n_eval": 0,
            "n_valid": n_valid,
            "eval_ratio": 0.0,
        }

    yt_e = yt[eval_mask]
    yp_e = yp[eval_mask]
    err_rate = np.abs(yp_e - yt_e) / float(capacity_kwh)

    nmae = float(np.mean(err_rate))
    one_minus_nmae = 1.0 - nmae

    # Floating-point tolerance 1e-12 so exact 0.06 / 0.08 boundaries are inclusive
    tol = 1e-12
    le_6 = err_rate <= (FICR_TIER1_ERR + tol)
    le_8 = (err_rate > (FICR_TIER1_ERR + tol)) & (err_rate <= (FICR_TIER2_ERR + tol))
    prices = np.where(le_6, FICR_TIER1_PRICE, np.where(le_8, FICR_TIER2_PRICE, 0.0))

    denom = float(np.sum(yt_e * FICR_MAX_PRICE))
    ficr = float(np.sum(yt_e * prices) / denom) if denom > 0 else float("nan")
    score = 0.5 * one_minus_nmae + 0.5 * ficr

    return {
        "score": score,
        "nmae": nmae,
        "one_minus_nmae": one_minus_nmae,
        "ficr": ficr,
        "pct_le_6": float(np.mean(le_6)),
        "pct_6_to_8": float(np.mean(le_8)),
        "pct_gt_8": float(np.mean(~(le_6 | le_8))),
        "n_eval": n_eval,
        "n_valid": n_valid,
        "eval_ratio": n_eval / n_valid if n_valid > 0 else 0.0,
    }


def evaluate_all_groups(
    df_true: pd.DataFrame,
    df_pred: pd.DataFrame,
    groups: Iterable[str] = TARGET_COLS,
    capacities: Mapping[str, float] = CAPACITY_KWH,
) -> Dict[str, object]:
    """Compute per-group and 3-group simple-average official metrics (wide DataFrames)."""
    groups_list = list(groups)
    per_group: Dict[str, Dict[str, float]] = {}
    for g in groups_list:
        per_group[g] = evaluate_group(df_true[g].to_numpy(), df_pred[g].to_numpy(), capacities[g])

    overall = {
        k: float(np.nanmean([per_group[g][k] for g in groups_list]))
        for k in ["score", "nmae", "one_minus_nmae", "ficr", "pct_le_6", "pct_6_to_8", "pct_gt_8"]
    }
    overall["n_eval_total"] = int(sum(per_group[g]["n_eval"] for g in groups_list))
    return {"overall": overall, "per_group": per_group}


def evaluate_long(
    df: pd.DataFrame,
    true_col: str = "target_kwh",
    pred_col: str = "pred_kwh",
    group_col: str = "group_id",
    groups: Iterable[str] = TARGET_COLS,
    capacities: Mapping[str, float] = CAPACITY_KWH,
) -> Dict[str, object]:
    """Compute per-group and 3-group simple-average official metrics (long DataFrame)."""
    groups_list = list(groups)
    per_group: Dict[str, Dict[str, float]] = {}
    for g in groups_list:
        sub = df[df[group_col] == g]
        per_group[g] = evaluate_group(
            sub[true_col].to_numpy(), sub[pred_col].to_numpy(), capacities[g]
        )

    overall = {
        k: float(np.nanmean([per_group[g][k] for g in groups_list]))
        for k in ["score", "nmae", "one_minus_nmae", "ficr", "pct_le_6", "pct_6_to_8", "pct_gt_8"]
    }
    overall["n_eval_total"] = int(sum(per_group[g]["n_eval"] for g in groups_list))
    return {"overall": overall, "per_group": per_group}


def format_metrics_summary(result: Dict[str, object], title: str = "Evaluation") -> str:
    """Render a compact, readable summary table of official metrics."""
    ov = result["overall"]
    pg = result["per_group"]
    lines = [
        f"[{title}] Score={ov['score']:.4f} | 1-NMAE={ov['one_minus_nmae']:.4f} (NMAE={ov['nmae']:.4f}) "
        f"| FICR={ov['ficr']:.4f} | <=6%:{ov['pct_le_6']*100:.1f}% 6-8%:{ov['pct_6_to_8']*100:.1f}% >8%:{ov['pct_gt_8']*100:.1f}%"
    ]
    for g, m in pg.items():
        lines.append(
            f"  - {g}: Score={m['score']:.4f} | 1-NMAE={m['one_minus_nmae']:.4f} | FICR={m['ficr']:.4f} "
            f"| <=6%:{m['pct_le_6']*100:.1f}% (n_eval={m['n_eval']})"
        )
    return "\n".join(lines)
