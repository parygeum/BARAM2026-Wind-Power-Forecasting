"""Stage 3 Batch 1 Experiments (E007-ref, E007 GBDT, E008 truncation, E009 robust loss).

Locked preprocessing applied to every experiment (D024 + D025 + D026):
  - D024/D025: rows with is_full_outage == 1 OR is_partial_outage == 1 are removed from
    the TRAIN fold only. Validation folds are never filtered (Clean scores are reported
    by the harness via `excl_partial_outage`).
  - D026: grid-level vector wind speeds + turbine-nearest LDAPS (5/6/12) / GFS (5) grids,
    combined with the 16/9-grid means already in train_long.

Leakage guards:
  - All experiments run through `src.validate.run_dual_gate_experiment`.
  - No early stopping (fixed rounds) -> validation folds never touch training.
  - RF median imputer is fit inside each train fold only. GBDTs use native NaN handling
    (no statistics computed at all, so nothing can leak).
  - Base dataset is pure forecast-time information (no SCADA, no labels as features).

Run:  python -m src.stage3_experiments
"""
from __future__ import annotations

import argparse
import json
import time
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer

from src.config import (
    ARTIFACTS_DIR,
    CAPACITY_KWH,
    EVAL_MIN_RATIO,
    GFS_TRAIN_PATH,
    LDAPS_DROP_CONST_COLS,
    LDAPS_TRAIN_PATH,
    RANDOM_SEED,
    TARGET_COLS,
)
from src.validate import load_preprocessed, run_dual_gate_experiment

BASE_CACHE_PATH = ARTIFACTS_DIR / "train_stage3_base.parquet"
RESULT_JSON_PATH = ARTIFACTS_DIR / "stage3_batch1.json"
BEST_HOLDOUT_PATH = ARTIFACTS_DIR / "oof_stage3_batch1_best_holdout.parquet"
BEST_CV_PATH = ARTIFACTS_DIR / "oof_stage3_batch1_best_cv.parquet"

SEEDS: Tuple[int, ...] = (42, 2024, 2026)

CAL_COLS = [
    "month", "day", "hour", "dayofweek", "dayofyear", "is_weekend",
    "hour_sin", "hour_cos", "month_sin", "month_cos",
]
MEAN_VEC_WS_COLS = ["ldaps_ws10_mean", "gfs_ws10_mean", "gfs_ws80_mean", "gfs_ws100_mean"]
NEAR_VEC_WS_COLS = ["ldaps_ws10_near", "gfs_ws10_near", "gfs_ws80_near", "gfs_ws100_near"]
KEY_COLS = ["forecast_kst_dtm", "group_id"]
NON_FEATURE_COLS = {"forecast_kst_dtm", "group_id", "target_kwh", "capacity_factor", "capacity_kwh"}
RAW_META_COLS = {"forecast_kst_dtm", "data_available_kst_dtm", "grid_id", "latitude", "longitude"}


# ---------------------------------------------------------------------------
# 1. Unified base dataset (D024 + D025 + D026)
# ---------------------------------------------------------------------------

def _load_nearest_raw(path, prefix: str, grid_ids: Sequence[int]) -> pd.DataFrame:
    """Load raw weather rows for the nearest grids, add grid-level vector wind speeds."""
    raw = pd.read_csv(path, encoding="utf-8-sig")
    raw = raw[raw["grid_id"].isin(set(grid_ids))].copy()
    raw["forecast_kst_dtm"] = pd.to_datetime(raw["forecast_kst_dtm"])

    const_drop = set(LDAPS_DROP_CONST_COLS) if prefix == "ldaps" else set()
    vcols = [c for c in raw.columns if c not in RAW_META_COLS and c not in const_drop]

    # Vector wind speeds on the nearest grid itself (same formulas as preprocess.py)
    ws = pd.DataFrame(index=raw.index)
    ws[f"{prefix}_ws10_near"] = np.hypot(raw["heightAboveGround_10_10u"], raw["heightAboveGround_10_10v"])
    if prefix == "gfs":
        ws["gfs_ws80_near"] = np.hypot(raw["heightAboveGround_80_u"], raw["heightAboveGround_80_v"])
        ws["gfs_ws100_near"] = np.hypot(raw["heightAboveGround_100_100u"], raw["heightAboveGround_100_100v"])

    out = raw[["forecast_kst_dtm", "grid_id", *vcols]].rename(
        columns={c: f"{prefix}_{c}_near" for c in vcols}
    )
    out = pd.concat([out, ws], axis=1)
    dup = out.duplicated(subset=["forecast_kst_dtm", "grid_id"]).sum()
    if dup:
        raise ValueError(f"{prefix}: {dup} duplicated (forecast_kst_dtm, grid_id) rows in raw file")
    return out


def build_stage3_base(train_long: pd.DataFrame) -> pd.DataFrame:
    """Grid means + mean vector WS + calendar, joined with group-specific nearest-grid features."""
    grid_map = json.loads((ARTIFACTS_DIR / "grid_mapping.json").read_text(encoding="utf-8"))
    ldaps_ids = {g: int(grid_map["groups"][g]["ldaps_nearest_id"]) for g in TARGET_COLS}
    gfs_ids = {g: int(grid_map["groups"][g]["gfs_nearest_id"]) for g in TARGET_COLS}

    mean_cols = [
        c for c in train_long.columns
        if (c.startswith("ldaps_") or c.startswith("gfs_")) and c not in NON_FEATURE_COLS
    ]
    missing_ws = [c for c in MEAN_VEC_WS_COLS if c not in mean_cols]
    if missing_ws:
        raise KeyError(f"train_long is missing mean vector wind speeds: {missing_ws}")
    missing_cal = [c for c in CAL_COLS if c not in train_long.columns]
    if missing_cal:
        raise KeyError(f"train_long is missing calendar columns: {missing_cal}")

    keep = ["forecast_kst_dtm", "group_id", "target_kwh"]
    if "capacity_factor" in train_long.columns:
        keep.append("capacity_factor")
    base = train_long[[*keep, *CAL_COLS, *mean_cols]].copy()
    base["forecast_kst_dtm"] = pd.to_datetime(base["forecast_kst_dtm"])
    base["capacity_kwh"] = base["group_id"].map(CAPACITY_KWH).astype(np.float64)

    ldaps_near = _load_nearest_raw(LDAPS_TRAIN_PATH, "ldaps", list(ldaps_ids.values()))
    gfs_near = _load_nearest_raw(GFS_TRAIN_PATH, "gfs", list(gfs_ids.values()))

    parts = []
    for g in TARGET_COLS:
        sub = base[base["group_id"] == g]
        n_before = len(sub)
        sub = sub.merge(
            ldaps_near[ldaps_near["grid_id"] == ldaps_ids[g]].drop(columns=["grid_id"]),
            on="forecast_kst_dtm", how="left", validate="one_to_one",
        ).merge(
            gfs_near[gfs_near["grid_id"] == gfs_ids[g]].drop(columns=["grid_id"]),
            on="forecast_kst_dtm", how="left", validate="one_to_one",
        )
        assert len(sub) == n_before, f"Row count changed during nearest-grid merge for {g}"
        parts.append(sub)

    out = pd.concat(parts, ignore_index=True)
    out = out.sort_values(["group_id", "forecast_kst_dtm"], kind="mergesort").reset_index(drop=True)
    return out


def load_or_build_stage3_base(train_long: pd.DataFrame, rebuild: bool = False) -> pd.DataFrame:
    if BASE_CACHE_PATH.exists() and not rebuild:
        base = pd.read_parquet(BASE_CACHE_PATH)
        required = set(CAL_COLS) | set(MEAN_VEC_WS_COLS) | set(NEAR_VEC_WS_COLS) | {"target_kwh", "capacity_kwh"}
        if required.issubset(base.columns) and len(base) == len(train_long):
            base["forecast_kst_dtm"] = pd.to_datetime(base["forecast_kst_dtm"])
            print(f"[cache] loaded {BASE_CACHE_PATH.name}: {base.shape}")
            return base
        print("[cache] stale/incomplete cache -> rebuilding")
    base = build_stage3_base(train_long)
    base.to_parquet(BASE_CACHE_PATH, index=False)
    print(f"[cache] built {BASE_CACHE_PATH.name}: {base.shape}")
    return base


def get_stage3_feature_cols(base: pd.DataFrame) -> List[str]:
    """Calendar(10) + grid means (incl. mean vector WS) + nearest-grid raw + nearest vector WS."""
    mean_cols = [c for c in base.columns if c.endswith("_mean") or c.endswith("_lead_time_h")]
    mean_cols = [c for c in mean_cols if c.startswith("ldaps_") or c.startswith("gfs_")]
    near_cols = [c for c in base.columns if c.endswith("_near")]
    feats = CAL_COLS + mean_cols + near_cols
    assert not (set(feats) & NON_FEATURE_COLS), "Target/key column leaked into features!"
    assert len(feats) == len(set(feats)), "Duplicate feature columns"
    return feats


# ---------------------------------------------------------------------------
# 2. Shared fold utilities
# ---------------------------------------------------------------------------

def _filter_train_fold(
    train_df: pd.DataFrame,
    outage_flags: pd.DataFrame,
    truncate: bool = False,
) -> pd.DataFrame:
    """Train-fold-only filters: D024/D025 outage exclusion (+ optional E008 truncation)."""
    tr = train_df.merge(
        outage_flags[["forecast_kst_dtm", "group_id", "is_full_outage", "is_partial_outage"]],
        on=KEY_COLS, how="left", validate="one_to_one",
    )
    bad = (tr["is_full_outage"].fillna(0) == 1) | (tr["is_partial_outage"].fillna(0) == 1)
    tr = tr.loc[~bad & tr["target_kwh"].notna()].drop(columns=["is_full_outage", "is_partial_outage"])
    if truncate:
        cap = tr["group_id"].map(CAPACITY_KWH).astype(np.float64)
        tr = tr.loc[tr["target_kwh"] >= EVAL_MIN_RATIO * cap]
    return tr


GroupModelFn = Callable[[str, pd.DataFrame, np.ndarray, pd.DataFrame], np.ndarray]


def _make_fit_predict(
    feat_cols: List[str],
    outage_flags: pd.DataFrame,
    group_model_fn: GroupModelFn,
    truncate: bool = False,
) -> Callable[[pd.DataFrame, pd.DataFrame], np.ndarray]:
    """Wrap a per-group model into the harness signature (train_df, val_df) -> preds."""

    def fit_predict(train_df: pd.DataFrame, val_df: pd.DataFrame) -> np.ndarray:
        assert "target_kwh" not in val_df.columns, "Validation targets visible to model!"
        tr = _filter_train_fold(train_df, outage_flags, truncate=truncate)
        preds = np.zeros(len(val_df), dtype=np.float64)
        for g in TARGET_COLS:
            tr_g = tr[tr["group_id"] == g]
            va_mask = (val_df["group_id"] == g).to_numpy()
            if not va_mask.any():
                continue
            if len(tr_g) == 0:
                raise ValueError(f"Empty train fold for {g}")
            y_tr = tr_g["target_kwh"].to_numpy(dtype=np.float64)
            p = group_model_fn(g, tr_g[feat_cols], y_tr, val_df.loc[va_mask, feat_cols])
            preds[va_mask] = np.clip(p, 0.0, CAPACITY_KWH[g])
        return preds

    return fit_predict


# ---------------------------------------------------------------------------
# 3. Model definitions
# ---------------------------------------------------------------------------

def rf_group_model(g: str, X_tr: pd.DataFrame, y_tr: np.ndarray, X_va: pd.DataFrame) -> np.ndarray:
    """E002-identical RF; median imputer fit on the train fold only."""
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    Xt = imputer.fit_transform(X_tr)
    Xv = imputer.transform(X_va)
    model = RandomForestRegressor(
        n_estimators=120, max_depth=14, min_samples_leaf=8, max_features="sqrt",
        random_state=RANDOM_SEED, n_jobs=-1,
    )
    model.fit(Xt, y_tr)
    return model.predict(Xv)


def make_lgb_group_model(objective: str = "regression", huber_ratio: float | None = None) -> GroupModelFn:
    import lightgbm as lgb

    def _fn(g: str, X_tr: pd.DataFrame, y_tr: np.ndarray, X_va: pd.DataFrame) -> np.ndarray:
        is_g3 = g == "kpx_group_3"
        params = dict(
            objective=objective,
            n_estimators=600,
            learning_rate=0.03,
            num_leaves=15 if is_g3 else 31,
            min_child_samples=80 if is_g3 else 50,
            subsample=0.8,
            subsample_freq=1,  # required for LightGBM to actually apply bagging (subsample)
            colsample_bytree=0.8,
            reg_lambda=5.0,
            n_jobs=-1,
            verbose=-1,
        )
        if objective == "huber":
            params["alpha"] = float(huber_ratio) * CAPACITY_KWH[g]  # Huber delta in kWh
        preds = []
        for seed in SEEDS:
            model = lgb.LGBMRegressor(random_state=seed, **params)
            model.fit(X_tr, y_tr)
            preds.append(model.predict(X_va))
        return np.mean(preds, axis=0)

    return _fn


def cat_group_model(g: str, X_tr: pd.DataFrame, y_tr: np.ndarray, X_va: pd.DataFrame) -> np.ndarray:
    from catboost import CatBoostRegressor

    preds = []
    for seed in SEEDS:
        model = CatBoostRegressor(
            loss_function="RMSE", iterations=800, learning_rate=0.04, depth=6,
            l2_leaf_reg=5.0, random_seed=seed, verbose=0, thread_count=-1,
            allow_writing_files=False,
        )
        model.fit(X_tr, y_tr)
        preds.append(model.predict(X_va))
    return np.mean(preds, axis=0)


def xgb_group_model(g: str, X_tr: pd.DataFrame, y_tr: np.ndarray, X_va: pd.DataFrame) -> np.ndarray:
    from xgboost import XGBRegressor

    is_g3 = g == "kpx_group_3"
    preds = []
    for seed in SEEDS:
        model = XGBRegressor(
            objective="reg:squarederror", n_estimators=600, learning_rate=0.03,
            max_depth=5 if is_g3 else 6, min_child_weight=80 if is_g3 else 50,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0,
            tree_method="hist", n_jobs=-1, random_state=seed, missing=np.nan,
        )
        model.fit(X_tr, y_tr)
        preds.append(model.predict(X_va))
    return np.mean(preds, axis=0)


# ---------------------------------------------------------------------------
# 4. Reporting helpers
# ---------------------------------------------------------------------------

def _score(res: Dict[str, object], gate: str, view: str) -> float:
    return float(res[gate][view]["overall"]["score"])


def _group_score(res: Dict[str, object], gate: str, view: str, g: str) -> float:
    return float(res[gate][view]["per_group"][g]["score"])


def _print_table(results: Dict[str, Dict[str, object]], ref_key: str = "E007_ref_rf") -> None:
    ref_a = _score(results[ref_key], "gate_a", "excl_partial_outage") if ref_key in results else None
    print("\n" + "=" * 132)
    print("STAGE 3 BATCH 1 SUMMARY  (Clean = excl_partial_outage; delta vs E007_ref_rf on Gate A Clean)")
    print("=" * 132)
    hdr = (
        f"{'Experiment':18s} | {'A Full':7s} | {'A Clean':7s} | {'dA Cln':7s} | {'A NoI026':8s} | "
        f"{'B Full':7s} | {'B Clean':7s} | {'G1 A-Cln':8s} | {'G2 A-Cln':8s} | {'G3 A-Cln':8s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for k, r in results.items():
        a_clean = _score(r, "gate_a", "excl_partial_outage")
        d = f"{a_clean - ref_a:+.4f}" if ref_a is not None else "   -   "
        print(
            f"{k:18s} | {_score(r, 'gate_a', 'full'):.4f}  | {a_clean:.4f}  | {d} | "
            f"{_score(r, 'gate_a', 'excl_i026_2024q4_g3'):.4f}   | "
            f"{_score(r, 'gate_b', 'full'):.4f}  | {_score(r, 'gate_b', 'excl_partial_outage'):.4f}  | "
            + " | ".join(
                f"{_group_score(r, 'gate_a', 'excl_partial_outage', g):.4f}  " for g in TARGET_COLS
            )
        )


def _select_best(results: Dict[str, Dict[str, object]]) -> str:
    """Best = max Gate A Clean, tie-break Gate B Clean."""
    return max(
        results,
        key=lambda k: (
            _score(results[k], "gate_a", "excl_partial_outage"),
            _score(results[k], "gate_b", "excl_partial_outage"),
        ),
    )


# ---------------------------------------------------------------------------
# 5. Driver
# ---------------------------------------------------------------------------

ALL_EXP_KEYS: Tuple[str, ...] = (
    "E007_ref_rf", "E007_lgb", "E007_cat", "E007_xgb",
    "E008_lgb_trunc", "E009_lgb_l1", "E009_lgb_huber",
)
CLEAN = "excl_partial_outage"


def _oof_paths(key: str):
    return ARTIFACTS_DIR / f"oof_{key}_holdout.parquet", ARTIFACTS_DIR / f"oof_{key}_cv.parquet"


def _load_checkpoint() -> Dict[str, object]:
    if RESULT_JSON_PATH.exists():
        data = json.loads(RESULT_JSON_PATH.read_text(encoding="utf-8"))
        data.setdefault("meta", {})
        data.setdefault("experiments", {})
        return data
    return {"meta": {}, "experiments": {}}


def _save_checkpoint(data: Dict[str, object]) -> None:
    """Atomic write (tmp -> replace) so an interrupted run never corrupts the JSON."""
    tmp = RESULT_JSON_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    tmp.replace(RESULT_JSON_PATH)


def _e009_truncate_decision(experiments: Dict[str, object]) -> Tuple[bool, str]:
    """Drop truncation only if E008 is worse than E007_lgb on BOTH Clean gates."""
    e7, e8 = experiments.get("E007_lgb"), experiments.get("E008_lgb_trunc")
    if e7 is None or e8 is None:
        raise RuntimeError(
            "E009 requires completed E007_lgb and E008_lgb_trunc results "
            "(run them first or include them in --only)."
        )
    worse_both = (
        _score(e8, "gate_a", CLEAN) < _score(e7, "gate_a", CLEAN)
        and _score(e8, "gate_b", CLEAN) < _score(e7, "gate_b", CLEAN)
    )
    truncate = not worse_both
    return truncate, ("E008_lgb_trunc" if truncate else "E007_lgb")


def run_stage3_batch1(
    only: Sequence[str] | None = None,
    seeds: Sequence[int] = SEEDS,
    force: bool = False,
    rebuild_base: bool = False,
) -> Dict[str, object]:
    global SEEDS
    SEEDS = tuple(int(s) for s in seeds)

    selected = list(ALL_EXP_KEYS) if not only else list(only)
    unknown = [k for k in selected if k not in ALL_EXP_KEYS]
    if unknown:
        raise ValueError(f"Unknown experiment keys: {unknown}. Valid: {list(ALL_EXP_KEYS)}")
    selected = [k for k in ALL_EXP_KEYS if k in selected]  # enforce dependency order

    ckpt = _load_checkpoint()
    experiments: Dict[str, object] = ckpt["experiments"]
    todo = [k for k in selected if force or k not in experiments]
    for k in selected:
        if k not in todo:
            print(f"[skip] {k} already in {RESULT_JSON_PATH.name} (use --force to re-run)", flush=True)

    if todo:
        train_long, _, outage_flags = load_preprocessed()
        outage_flags = outage_flags.copy()
        outage_flags["forecast_kst_dtm"] = pd.to_datetime(outage_flags["forecast_kst_dtm"])
        base = load_or_build_stage3_base(train_long, rebuild=rebuild_base)
        feat_cols = get_stage3_feature_cols(base)
        print(f"[features] {len(feat_cols)} columns (calendar {len(CAL_COLS)}, "
              f"near {sum(c.endswith('_near') for c in feat_cols)}) | seeds={list(SEEDS)}", flush=True)
        ckpt["meta"].update({
            "preprocessing": ["D024", "D025", "D026"],
            "n_features": len(feat_cols),
            "feature_cols": feat_cols,
            "best_criterion": "max Gate A Clean (excl_partial_outage), tie-break Gate B Clean",
        })

    for key in todo:
        if key == "E007_ref_rf":
            model_fn, desc, truncate = rf_group_model, "RF(E002 params) + D024/D025/D026 base", False
        elif key == "E007_lgb":
            model_fn, desc, truncate = make_lgb_group_model("regression"), "LightGBM L2", False
        elif key == "E007_cat":
            model_fn, desc, truncate = cat_group_model, "CatBoost RMSE", False
        elif key == "E007_xgb":
            model_fn, desc, truncate = xgb_group_model, "XGBoost squarederror", False
        elif key == "E008_lgb_trunc":
            model_fn, desc, truncate = make_lgb_group_model("regression"), "LightGBM L2 + train y>=0.1C", True
        else:  # E009_*
            truncate, e009_base = _e009_truncate_decision(experiments)
            ckpt["meta"].update({"e009_base": e009_base, "e009_truncate": truncate})
            print(f"[E009] base = {e009_base} (truncate={truncate})", flush=True)
            if key == "E009_lgb_l1":
                model_fn, desc = make_lgb_group_model("regression_l1"), f"LightGBM L1 (base {e009_base})"
            else:
                model_fn = make_lgb_group_model("huber", huber_ratio=0.06)
                desc = f"LightGBM Huber delta=0.06C (base {e009_base})"

        print(f"\n[start] {key}: {desc} | seeds={list(SEEDS)}", flush=True)
        t0 = time.perf_counter()
        fp = _make_fit_predict(feat_cols, outage_flags, model_fn, truncate=truncate)
        res = run_dual_gate_experiment(base, outage_flags, fp, f"{key}: {desc}")
        elapsed = time.perf_counter() - t0

        hold_path, cv_path = _oof_paths(key)
        res["holdout_pred"].to_parquet(hold_path, index=False)
        res["cv_oof"].to_parquet(cv_path, index=False)
        experiments[key] = {
            "gate_a": res["gate_a"],
            "gate_b": res["gate_b"],
            "run_info": {
                "desc": desc,
                "seeds": list(SEEDS) if key != "E007_ref_rf" else [RANDOM_SEED],
                "train_truncate": truncate,
                "elapsed_sec": round(elapsed, 1),
                "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
        }
        _save_checkpoint(ckpt)
        print(f"[done] {key} in {elapsed:.1f}s | Gate A Clean = {_score(res, 'gate_a', CLEAN):.4f} | "
              f"Gate B Clean = {_score(res, 'gate_b', CLEAN):.4f} | saved checkpoint + OOF", flush=True)

    # Summary table + best experiment over everything checkpointed so far
    done = {k: experiments[k] for k in ALL_EXP_KEYS if k in experiments}
    if not done:
        print("[summary] no completed experiments.", flush=True)
        return ckpt
    _print_table(done)
    best_key = _select_best(done)
    hold_path, cv_path = _oof_paths(best_key)
    if hold_path.exists() and cv_path.exists():
        pd.read_parquet(hold_path).to_parquet(BEST_HOLDOUT_PATH, index=False)
        pd.read_parquet(cv_path).to_parquet(BEST_CV_PATH, index=False)
    else:
        print(f"[warn] OOF files for {best_key} not found; best OOF not refreshed", flush=True)
    ckpt["meta"]["best_experiment"] = best_key
    _save_checkpoint(ckpt)
    print(f"\n[BEST] {best_key}  Gate A Clean = {_score(done[best_key], 'gate_a', CLEAN):.4f}, "
          f"Gate B Clean = {_score(done[best_key], 'gate_b', CLEAN):.4f}", flush=True)
    print(f"[saved] {RESULT_JSON_PATH.name}, {BEST_HOLDOUT_PATH.name}, {BEST_CV_PATH.name}", flush=True)
    return ckpt


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 3 Batch 1 (E007-E009) with checkpoint/resume")
    p.add_argument("--only", nargs="+", choices=list(ALL_EXP_KEYS), default=None,
                   help="Run only these experiment keys (default: all)")
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS),
                   help="GBDT seeds to average (default: 42 2024 2026)")
    p.add_argument("--force", action="store_true",
                   help="Re-run experiments even if already present in the checkpoint JSON")
    p.add_argument("--rebuild-base", action="store_true",
                   help="Rebuild artifacts/train_stage3_base.parquet")
    return p.parse_args(argv)


if __name__ == "__main__":
    _args = _parse_args()
    run_stage3_batch1(only=_args.only, seeds=_args.seeds, force=_args.force, rebuild_base=_args.rebuild_base)
