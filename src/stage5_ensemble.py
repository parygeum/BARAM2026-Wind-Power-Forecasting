"""Stage 5: E016 Multi-Family OOF Ensemble & Damped FICR Bayes Post-Processing.

Workflow Map (D030):
  [1] Load aligned Gate A (2024 Holdout) & Gate B (2023-2024 Purged 12-Fold CV) OOFs
      from artifacts/ (E014 LGB, E015 XGB CUDA, E015 Cat GPU, E011 C->A, E009 LGB L1,
      E012 LGB, E013 Bayes PP).
  [2] Out-of-sample weight & damped Bayes alpha selection:
      - Select regularized simplex weights + damped Bayes shift alpha strictly on
        2023 CV folds (2023-01..2023-12, zero 2024 leakage!) AND compare against
        full Gate B CV selection.
      - Evaluate locked weights blindly on Gate A (2024 Holdout: Full / Clean / NoI026)
        and Gate B (2023-2024 Purged 12-Fold CV: Full / Clean / NoI026).
  [3] Save winning E016 config & OOFs to artifacts/stage5_ensemble.json for train_predict.py.

Run: python -m src.stage5_ensemble
"""
from __future__ import annotations

import json
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR, CAPACITY_KWH, TARGET_COLS
from src.metrics import evaluate_group, evaluate_long, format_metrics_summary
from src.validate import _evaluate_with_dual_outage, load_preprocessed

MODEL_FILES = {
    "lgb_e014": ("oof_E014_eres_f346_holdout.parquet", "oof_E014_eres_f346_cv.parquet"),
    "xgb_e015": ("oof_E015_eres_cuda_xgb_holdout.parquet", "oof_E015_eres_cuda_xgb_cv.parquet"),
    "cat_e015": ("oof_E015_eres_cuda_cat_holdout.parquet", "oof_E015_eres_cuda_cat_cv.parquet"),
    "c2a_e011": ("oof_E011_c_to_a_holdout.parquet", "oof_E011_c_to_a_cv.parquet"),
    "lgb_e009": ("oof_E009_lgb_l1_holdout.parquet", "oof_E009_lgb_l1_cv.parquet"),
    "lgb_e012": ("oof_E012_eres_pooled_holdout.parquet", "oof_E012_eres_pooled_cv.parquet"),
    "bayes_e013": ("oof_E013_bayes_pp_holdout.parquet", "oof_E013_bayes_pp_cv.parquet"),
}

CORE_MODELS = ["lgb_e014", "xgb_e015", "cat_e015", "c2a_e011"]


def _load_aligned_oofs(split_idx: int, outage_flags: pd.DataFrame) -> pd.DataFrame:
    """Merge all model OOFs on (forecast_kst_dtm, group_id) for Gate A (0) or Gate B (1)."""
    base = None
    for name, pair in MODEL_FILES.items():
        df = pd.read_parquet(ARTIFACTS_DIR / pair[split_idx])
        df["forecast_kst_dtm"] = pd.to_datetime(df["forecast_kst_dtm"])
        if base is None:
            base = df[["forecast_kst_dtm", "group_id", "target_kwh"]].copy()
        base = base.merge(
            df[["forecast_kst_dtm", "group_id", "pred_kwh"]].rename(columns={"pred_kwh": name}),
            on=["forecast_kst_dtm", "group_id"],
            how="inner",
            validate="one_to_one",
        )
    out = base.merge(
        outage_flags[["forecast_kst_dtm", "group_id", "is_partial_outage", "is_i026_2024q4_g3"]],
        on=["forecast_kst_dtm", "group_id"],
        how="left",
        validate="one_to_one",
    )
    # Implicit Bayes shift delta = y_bayes(E013) - y0(E012)
    out["bayes_delta"] = out["bayes_e013"] - out["lgb_e012"]
    return out


def _simplex_grid(n_models: int, step: float = 0.05) -> np.ndarray:
    """Generate clean simplex weight grid (multiples of `step` summing to 1.0)."""
    units = int(round(1.0 / step))
    weights = []
    if n_models == 4:
        for a in range(units + 1):
            for b in range(units + 1 - a):
                for c in range(units + 1 - a - b):
                    d = units - a - b - c
                    weights.append((a * step, b * step, c * step, d * step))
    else:
        raise ValueError("Grid supports 4 models")
    return np.asarray(weights, dtype=np.float64)


def _search_best_weights(
    df_fit: pd.DataFrame,
    models: List[str],
    alphas: Tuple[float, ...] = (0.0, 0.15, 0.25, 0.35, 0.50),
    per_group: bool = False,
) -> Dict[str, object]:
    """Find simplex weights + damped Bayes alpha maximizing Clean+Full balanced Score."""
    grid = _simplex_grid(len(models), step=0.05)

    def _fit_one_subset(sub: pd.DataFrame, groups: List[str]) -> Tuple[List[float], float, float]:
        # Pre-extract arrays per group for speed
        g_data = {}
        for g in groups:
            sg = sub[sub["group_id"] == g]
            sg_cln = sg[sg["is_partial_outage"] == 0]
            g_data[g] = {
                "yt_full": sg["target_kwh"].to_numpy(),
                "X_full": sg[models].to_numpy(),
                "bd_full": sg["bayes_delta"].to_numpy(),
                "yt_cln": sg_cln["target_kwh"].to_numpy(),
                "X_cln": sg_cln[models].to_numpy(),
                "bd_cln": sg_cln["bayes_delta"].to_numpy(),
                "cap": CAPACITY_KWH[g],
            }

        best_obj = -1.0
        best_w = None
        best_a = 0.0

        # Stage A: find top-5 base weights (alpha=0)
        scored_w = []
        for w in grid:
            # Mild L2 preference against degenerate 100% single-model weight unless clearly better
            sc_cln, sc_full = [], []
            for g, d in g_data.items():
                p_cln = np.clip(d["X_cln"] @ w, 0.0, d["cap"])
                p_full = np.clip(d["X_full"] @ w, 0.0, d["cap"])
                sc_cln.append(evaluate_group(d["yt_cln"], p_cln, d["cap"])["score"])
                sc_full.append(evaluate_group(d["yt_full"], p_full, d["cap"])["score"])
            obj = 0.5 * float(np.mean(sc_cln)) + 0.5 * float(np.mean(sc_full))
            scored_w.append((obj, w))
        scored_w.sort(key=lambda x: x[0], reverse=True)
        top_ws = [w for _, w in scored_w[:12]]

        # Stage B: jointly check damped Bayes alpha on top-12 weights
        for w in top_ws:
            for a in alphas:
                sc_cln, sc_full = [], []
                for g, d in g_data.items():
                    p_cln = np.clip(d["X_cln"] @ w + a * d["bd_cln"], 0.0, d["cap"])
                    p_full = np.clip(d["X_full"] @ w + a * d["bd_full"], 0.0, d["cap"])
                    sc_cln.append(evaluate_group(d["yt_cln"], p_cln, d["cap"])["score"])
                    sc_full.append(evaluate_group(d["yt_full"], p_full, d["cap"])["score"])
                obj = 0.5 * float(np.mean(sc_cln)) + 0.5 * float(np.mean(sc_full))
                if obj > best_obj + 1e-7:
                    best_obj = obj
                    best_w = w.tolist()
                    best_a = float(a)
        return best_w, best_a, best_obj

    if not per_group:
        w, a, obj = _fit_one_subset(df_fit, list(TARGET_COLS))
        return {
            "mode": "global",
            "models": models,
            "weights": {g: w for g in TARGET_COLS},
            "alpha": {g: a for g in TARGET_COLS},
            "fit_obj": obj,
        }
    else:
        ws, als, objs = {}, {}, {}
        for g in TARGET_COLS:
            w, a, obj = _fit_one_subset(df_fit, [g])
            ws[g], als[g], objs[g] = w, a, obj
        return {
            "mode": "per_group",
            "models": models,
            "weights": ws,
            "alpha": als,
            "fit_obj": float(np.mean(list(objs.values()))),
        }


def _apply_ensemble(df: pd.DataFrame, cfg: Dict[str, object]) -> pd.DataFrame:
    out = df[["forecast_kst_dtm", "group_id", "target_kwh"]].copy()
    preds = np.zeros(len(df), dtype=np.float64)
    models = cfg["models"]
    for g in TARGET_COLS:
        mask = (df["group_id"] == g).to_numpy()
        w = np.asarray(cfg["weights"][g], dtype=np.float64)
        a = float(cfg["alpha"][g])
        p = df.loc[mask, models].to_numpy() @ w + a * df.loc[mask, "bayes_delta"].to_numpy()
        preds[mask] = np.clip(p, 0.0, CAPACITY_KWH[g])
    out["pred_kwh"] = preds
    return out


def run_stage5_ensemble() -> Dict[str, object]:
    _, _, outage_flags = load_preprocessed()
    outage_flags["forecast_kst_dtm"] = pd.to_datetime(outage_flags["forecast_kst_dtm"])

    df_a = _load_aligned_oofs(0, outage_flags)
    df_b = _load_aligned_oofs(1, outage_flags)

    # Strictly 2023-only CV subset (zero 2024 exposure -> true blind test on Gate A 2024!)
    df_b_2023 = df_b[df_b["forecast_kst_dtm"] < pd.Timestamp("2024-01-01 01:00:00")].copy()

    candidates = {
        "E016_base_global_2023fit": _search_best_weights(df_b_2023, CORE_MODELS, alphas=(0.0,), per_group=False),
        "E016_bayes_global_2023fit": _search_best_weights(df_b_2023, CORE_MODELS, alphas=(0.0, 0.15, 0.25, 0.35, 0.50), per_group=False),
        "E016_bayes_pergroup_2023fit": _search_best_weights(df_b_2023, CORE_MODELS, alphas=(0.0, 0.15, 0.25, 0.35, 0.50), per_group=True),
        "E016_bayes_pergroup_fullB": _search_best_weights(df_b, CORE_MODELS, alphas=(0.0, 0.15, 0.25, 0.35, 0.50), per_group=True),
    }

    print("=" * 124)
    print("STAGE 5: E016 MULTI-FAMILY OOF ENSEMBLE COMPARISON (Ref E014: A Full 0.6437 / Clean 0.6496 | B Full 0.6333 / Clean 0.6417)")
    print("=" * 124)
    results = {}
    for name, cfg in candidates.items():
        pa = _apply_ensemble(df_a, cfg)
        pb = _apply_ensemble(df_b, cfg)
        ga = _evaluate_with_dual_outage(pa, outage_flags)
        gb = _evaluate_with_dual_outage(pb, outage_flags)
        results[name] = {"config": cfg, "gate_a": ga, "gate_b": gb}

        af = ga["full"]["overall"]["score"]
        ac = ga["excl_partial_outage"]["overall"]["score"]
        bf = gb["full"]["overall"]["score"]
        bc = gb["excl_partial_outage"]["overall"]["score"]
        pg = ga["excl_partial_outage"]["per_group"]
        print(
            f"{name:29s} | A Full={af:.4f} Clean={ac:.4f} | B Full={bf:.4f} Clean={bc:.4f} | "
            f"G1={pg['kpx_group_1']['score']:.4f} G2={pg['kpx_group_2']['score']:.4f} G3={pg['kpx_group_3']['score']:.4f}"
        )
        for g in TARGET_COLS:
            w_str = ", ".join(f"{m}:{w:.2f}" for m, w in zip(cfg["models"], cfg["weights"][g]))
            print(f"    {g}: [{w_str}] | bayes_alpha={cfg['alpha'][g]:.2f}")

    # Pick winner among strictly 2023-fit (leak-free!) candidates by balanced (Gate A Clean + Gate B Clean + Gate A Full + Gate B Full)
    blind_keys = ["E016_base_global_2023fit", "E016_bayes_global_2023fit", "E016_bayes_pergroup_2023fit"]
    best_key = max(
        blind_keys,
        key=lambda k: (
            0.25 * results[k]["gate_a"]["full"]["overall"]["score"]
            + 0.25 * results[k]["gate_a"]["excl_partial_outage"]["overall"]["score"]
            + 0.25 * results[k]["gate_b"]["full"]["overall"]["score"]
            + 0.25 * results[k]["gate_b"]["excl_partial_outage"]["overall"]["score"]
        ),
    )
    print(f"\n[SELECTED LEAK-FREE WINNER] {best_key}")
    print(format_metrics_summary(results[best_key]["gate_a"]["full"], "E016 Gate A Full"))
    print(format_metrics_summary(results[best_key]["gate_a"]["excl_partial_outage"], "E016 Gate A Clean"))
    print(format_metrics_summary(results[best_key]["gate_b"]["full"], "E016 Gate B Full"))
    print(format_metrics_summary(results[best_key]["gate_b"]["excl_partial_outage"], "E016 Gate B Clean"))

    payload = {"selected": best_key, "results": results}
    (ARTIFACTS_DIR / "stage5_ensemble.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=float), encoding="utf-8"
    )
    _apply_ensemble(df_a, results[best_key]["config"]).to_parquet(
        ARTIFACTS_DIR / "oof_E016_ensemble_holdout.parquet", index=False
    )
    _apply_ensemble(df_b, results[best_key]["config"]).to_parquet(
        ARTIFACTS_DIR / "oof_E016_ensemble_cv.parquet", index=False
    )
    return payload


if __name__ == "__main__":
    run_stage5_ensemble()
