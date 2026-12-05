"""Stage 2 Single-Change Preprocessing Decision Experiments (E003-E006).

All experiments use the exact E002 RF model & Dual-Gate harness (src/validate.py),
changing ONE preprocessing rule at a time to lock D3, D7, D4, and I015.
"""
from __future__ import annotations

import json
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer

from src.config import (
    ARTIFACTS_DIR,
    CAPACITY_KWH,
    GFS_TRAIN_PATH,
    LDAPS_DROP_CONST_COLS,
    LDAPS_TRAIN_PATH,
    RANDOM_SEED,
    TARGET_COLS,
)
from src.validate import (
    _get_baseline_rf_feature_cols,
    load_preprocessed,
    run_dual_gate_experiment,
)


def _rf_fit_predict(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feat_cols: List[str],
    outage_flags: pd.DataFrame | None = None,
    exclude_col: str | None = None,
    clip_rh_100: bool = False,
) -> np.ndarray:
    """Shared E002 RF runner with optional single-change preprocessing switch."""
    tr = train_df.copy()
    va = val_df.copy()

    if exclude_col is not None and outage_flags is not None:
        tr = tr.merge(
            outage_flags[["forecast_kst_dtm", "group_id", exclude_col]],
            on=["forecast_kst_dtm", "group_id"],
            how="left",
            validate="one_to_one",
        )
        tr = tr[tr[exclude_col] == 0].drop(columns=[exclude_col])

    if clip_rh_100:
        rh_col = "ldaps_heightAboveGround_2_r_mean"
        if rh_col in tr.columns:
            tr[rh_col] = tr[rh_col].clip(upper=100.0)
            va[rh_col] = va[rh_col].clip(upper=100.0)

    preds = np.zeros(len(va), dtype=np.float64)
    for g in TARGET_COLS:
        tr_g = tr[(tr["group_id"] == g) & tr["target_kwh"].notna()]
        va_mask = (va["group_id"] == g).to_numpy()
        va_g = va.loc[va_mask]

        imputer = SimpleImputer(strategy="median")
        X_tr = imputer.fit_transform(tr_g[feat_cols])
        X_va = imputer.transform(va_g[feat_cols])
        y_tr = tr_g["target_kwh"].to_numpy(dtype=np.float64)

        model = RandomForestRegressor(
            n_estimators=120,
            max_depth=14,
            min_samples_leaf=8,
            max_features="sqrt",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
        model.fit(X_tr, y_tr)
        preds[va_mask] = np.clip(model.predict(X_va), 0.0, CAPACITY_KWH[g])
    return preds


def _build_nearest_grid_train_long(train_long: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Build train_long variant using each group's nearest LDAPS & GFS grid (D4 test)."""
    grid_map = json.loads((ARTIFACTS_DIR / "grid_mapping.json").read_text(encoding="utf-8"))
    ldaps_ids = {grid_map["groups"][g]["ldaps_nearest_id"] for g in TARGET_COLS}
    gfs_ids = {grid_map["groups"][g]["gfs_nearest_id"] for g in TARGET_COLS}

    ldaps = pd.read_csv(LDAPS_TRAIN_PATH, encoding="utf-8-sig")
    ldaps = ldaps[ldaps["grid_id"].isin(ldaps_ids)].copy()
    ldaps["forecast_kst_dtm"] = pd.to_datetime(ldaps["forecast_kst_dtm"])
    meta = {"forecast_kst_dtm", "data_available_kst_dtm", "grid_id", "latitude", "longitude"}
    l_vcols = [c for c in ldaps.columns if c not in meta and c not in set(LDAPS_DROP_CONST_COLS)]
    ldaps = ldaps[["forecast_kst_dtm", "grid_id", *l_vcols]].rename(
        columns={c: f"ldaps_{c}_near" for c in l_vcols}
    )

    gfs = pd.read_csv(GFS_TRAIN_PATH, encoding="utf-8-sig")
    gfs = gfs[gfs["grid_id"].isin(gfs_ids)].copy()
    gfs["forecast_kst_dtm"] = pd.to_datetime(gfs["forecast_kst_dtm"])
    g_vcols = [c for c in gfs.columns if c not in meta]
    gfs = gfs[["forecast_kst_dtm", "grid_id", *g_vcols]].rename(
        columns={c: f"gfs_{c}_near" for c in g_vcols}
    )

    cal_cols = [
        "month", "day", "hour", "dayofweek", "is_weekend",
        "hour_sin", "hour_cos", "month_sin", "month_cos",
    ]
    base = train_long[["forecast_kst_dtm", "group_id", "target_kwh", "capacity_factor", *cal_cols]].copy()
    parts = []
    for g in TARGET_COLS:
        lid = grid_map["groups"][g]["ldaps_nearest_id"]
        gid = grid_map["groups"][g]["gfs_nearest_id"]
        sub = base[base["group_id"] == g].merge(
            ldaps[ldaps["grid_id"] == lid].drop(columns=["grid_id"]),
            on="forecast_kst_dtm",
            how="left",
            validate="one_to_one",
        ).merge(
            gfs[gfs["grid_id"] == gid].drop(columns=["grid_id"]),
            on="forecast_kst_dtm",
            how="left",
            validate="one_to_one",
        )
        parts.append(sub)
    near_df = pd.concat(parts, ignore_index=True)
    feat_cols = cal_cols + [c for c in near_df.columns if c.endswith("_near")]
    return near_df, feat_cols


def run_stage2_experiments() -> Dict[str, object]:
    train_long, _, outage_flags = load_preprocessed()
    base_feats = _get_baseline_rf_feature_cols(train_long)
    vec_ws_feats = base_feats + ["ldaps_ws10_mean", "gfs_ws10_mean", "gfs_ws80_mean", "gfs_ws100_mean"]

    results = {}

    # E003: Exclude full outage from train folds (D3)
    results["E003_excl_full_outage"] = run_dual_gate_experiment(
        train_long,
        outage_flags,
        lambda tr, va: _rf_fit_predict(tr, va, base_feats, outage_flags, exclude_col="is_full_outage"),
        "E003: Exclude Full Outage (D3)",
    )

    # E004: Exclude partial outage from train folds (D7)
    results["E004_excl_partial_outage"] = run_dual_gate_experiment(
        train_long,
        outage_flags,
        lambda tr, va: _rf_fit_predict(tr, va, base_feats, outage_flags, exclude_col="is_partial_outage"),
        "E004: Exclude Partial Outage (D7)",
    )

    # E005a: Add grid-level vector wind speeds (D4-vector)
    results["E005a_vector_ws"] = run_dual_gate_experiment(
        train_long,
        outage_flags,
        lambda tr, va: _rf_fit_predict(tr, va, vec_ws_feats),
        "E005a: Add Grid-Level Vector Wind Speeds (D4-vec)",
    )

    # E005b: Turbine-nearest LDAPS & GFS grid (D4-nearest)
    near_df, near_feats = _build_nearest_grid_train_long(train_long)
    results["E005b_nearest_grid"] = run_dual_gate_experiment(
        near_df,
        outage_flags,
        lambda tr, va: _rf_fit_predict(tr, va, near_feats),
        "E005b: Turbine-Nearest LDAPS/GFS Grid (D4-near)",
    )

    # E006: Clip LDAPS RH <= 100 (I015)
    results["E006_clip_rh100"] = run_dual_gate_experiment(
        train_long,
        outage_flags,
        lambda tr, va: _rf_fit_predict(tr, va, base_feats, clip_rh_100=True),
        "E006: Clip LDAPS RH <= 100% (I015)",
    )

    # Compact JSON summary
    summary = {
        k: {"gate_a": v["gate_a"], "gate_b": v["gate_b"]}
        for k, v in results.items()
    }
    (ARTIFACTS_DIR / "stage2_experiments.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Print compact comparison table vs E002
    base_json = json.loads((ARTIFACTS_DIR / "stage1_baselines.json").read_text(encoding="utf-8"))
    e2_a = base_json["E002"]["gate_a"]["full"]["overall"]["score"]
    e2_b = base_json["E002"]["gate_b"]["full"]["overall"]["score"]
    print("\n================ STAGE 2 SUMMARY vs E002 ================")
    print(f"{'Experiment':28s} | {'Gate A Full (delta)':20s} | {'Gate A NoI026':13s} | {'Gate B Full (delta)':20s} | {'G1 / G2 / G3 (Gate A)'}")
    for k, v in summary.items():
        ga = v["gate_a"]["full"]["overall"]["score"]
        ga_no = v["gate_a"]["excl_i026_2024q4_g3"]["overall"]["score"]
        gb = v["gate_b"]["full"]["overall"]["score"]
        pg = v["gate_a"]["full"]["per_group"]
        g_str = f"{pg['kpx_group_1']['score']:.4f} / {pg['kpx_group_2']['score']:.4f} / {pg['kpx_group_3']['score']:.4f}"
        print(f"{k:28s} | {ga:.4f} ({ga - e2_a:+.4f})     | {ga_no:.4f}        | {gb:.4f} ({gb - e2_b:+.4f})     | {g_str}")
    return summary


if __name__ == "__main__":
    run_stage2_experiments()
