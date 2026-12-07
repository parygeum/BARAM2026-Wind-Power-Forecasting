"""Cycle 5 E033: Multi-Family Native 19-Quantile Tree Distributions (RTX 5060 CUDA XGBoost 19Q & CatBoost Oblivious 19Q) on F5+F7+F9+MOS-v3.

=====================================================================================
WORKFLOW MAP  (D030: read this block first)
=====================================================================================
 1st-Place Insight Pillar ③: Build full calibrated predictive DISTRIBUTIONS (N x 19 quantiles:
 0.05, 0.10, ..., 0.95) across genuinely distinct tree inductive biases using Cross-Ridge F9
 + Vector/Probabilistic 117m SCADA MOS-v3:
   - E033_xgb_cuda_q19 : RTX 5060 CUDA XGBoost 3.4 native vector Multi-Quantile
                         (objective="reg:quantileerror", quantile_alpha=0.05..0.95, 1 GPU fit!)
   - E033_cat_obliv_q19: CatBoost Oblivious-Tree native MultiQuantile (symmetric trees!)

 Both models predict capacity-normalized E-res residual quantiles r_k = (y - base_kwh) / C_g,
 reconstruct q_k = clip(base_kwh + C_g * r_hat_k, 0, C_g) + Chernozhukov rearrangement,
 and save:
   1) Full 19-quantile distributions (raw & CQR-calibrated strictly inside outer train fold):
      runs/cycle5/oofs/dist_{key}_{holdout,cv}.parquet  (columns: key cols + q05..q95)
   2) Standalone expected-Score Bayes point OOFs (for single-family Dual-Gate benchmarking):
      runs/cycle5/oofs/oof_{key}_{holdout,cv}.parquet

 Leakage boundary:
   - F9 is forecast-only; MOS-v3, CQR deltas, N_g/S_g, and alpha_g are fit ONLY on outer train fold.
   - E033_xgb_cuda_q19 & E033_cat_obliv_q19 share C5Context.s1_cache when run together.

 Run:
   python -m src.cycle5_dist_trees --selftest
   python -m src.cycle5_dist_trees --smoke --only E033_xgb_cuda_q19
   python -m src.cycle5_dist_trees --only E033_xgb_cuda_q19,E033_cat_obliv_q19 --seeds 42,2024,2026
=====================================================================================
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb

from src.config import CAPACITY_KWH, EVAL_MIN_RATIO, ROOT_DIR, TARGET_COLS
from src.cycle2_quantile_pp import (
    ALPHA_SHRINK_GRID,
    HOURS_PER_YEAR,
    apply_cqr_deltas,
    bayes_optimal_from_quantiles,
    fit_cqr_deltas,
    make_quantile_levels,
    rearrange_and_clip,
)
from src.cycle4_cqr_cat import fit_predict_cat_multiquantile
from src.metrics import evaluate_group

CYCLE5_DIR = ROOT_DIR / "runs" / "cycle5"
METRICS_DIR = CYCLE5_DIR / "metrics"
OOFS_DIR = CYCLE5_DIR / "oofs"
RESULT_JSON_PATH = METRICS_DIR / "cycle5_experiments.json"
DEFAULT_SEEDS: Tuple[int, ...] = (42, 2024, 2026)
ALPHAS_19 = make_quantile_levels(19)
Q19_COLS = [f"q{int(round(a * 100)):02d}" for a in ALPHAS_19]


def fit_predict_xgb_cuda_multiquantile(
    fit_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    feats: List[str],
    alphas: np.ndarray,
    seeds: Sequence[int],
    n_estimators: int = 350,
    max_depth: int = 5,
    learning_rate: float = 0.04,
) -> Tuple[np.ndarray, str]:
    """Single-model RTX 5060 CUDA XGBoost 3.4 native vector Multi-Quantile on r = (y - base)/C."""
    from src.stage3_batch2 import _group_weights, _with_categoricals

    X_tr = _with_categoricals(fit_df, feats)
    X_va = _with_categoricals(pred_df, feats)

    y_tr = fit_df["target_kwh"].to_numpy(dtype=np.float64)
    gid_tr = fit_df["group_id"].to_numpy()
    cap_tr = np.array([CAPACITY_KWH[g] for g in gid_tr], dtype=np.float64)
    base_tr = fit_df["base_kwh"].to_numpy(dtype=np.float64)
    r_tr = ((y_tr - base_tr) / cap_tr).astype(np.float32)
    w_tr = _group_weights(gid_tr).astype(np.float32)

    gid_va = pred_df["group_id"].to_numpy()
    cap_va = np.array([CAPACITY_KWH[g] for g in gid_va], dtype=np.float64)
    base_va = pred_df["base_kwh"].to_numpy(dtype=np.float64)

    q_acc = np.zeros((len(pred_df), len(alphas)), dtype=np.float64)
    used_dev = "cuda"
    for seed in seeds:
        params = dict(
            objective="reg:quantileerror",
            quantile_alpha=np.asarray(alphas, dtype=np.float32),
            tree_method="hist",
            device=used_dev,
            enable_categorical=True,
            n_estimators=int(n_estimators),
            max_depth=int(max_depth),
            learning_rate=float(learning_rate),
            subsample=0.8,
            colsample_bytree=0.75,
            min_child_weight=30.0,
            reg_lambda=5.0,
            reg_alpha=1.0,
            max_bin=256,
            random_state=int(seed),
            n_jobs=-1,
        )
        try:
            model = xgb.XGBRegressor(**params)
            model.fit(X_tr, r_tr, sample_weight=w_tr)
        except xgb.core.XGBoostError as e:
            if used_dev == "cuda":
                print(f"[warn] XGB CUDA MQ failed ({e}); fallback CPU", flush=True)
                used_dev = "cpu"
                params["device"] = "cpu"
                model = xgb.XGBRegressor(**params)
                model.fit(X_tr, r_tr, sample_weight=w_tr)
            else:
                raise
        r_hat = np.asarray(model.predict(X_va), dtype=np.float64)
        q_acc += base_va[:, None] + cap_va[:, None] * r_hat
    q_acc /= float(len(seeds))
    return rearrange_and_clip(q_acc, cap_va), used_dev


def run_selftest() -> Dict[str, object]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(42)
    n = 500
    gids = rng.choice(TARGET_COLS, size=n)
    caps = np.array([CAPACITY_KWH[g] for g in gids], dtype=np.float64)
    x1 = rng.normal(size=n)
    base = np.clip(0.5 * caps + 2000.0 * x1, 0.0, caps)
    y = np.clip(base + rng.normal(0.0, 1500.0, size=n), 0.12 * caps, caps)
    df = pd.DataFrame({"group_id": gids, "x1": x1, "x2": rng.normal(size=n), "base_kwh": base, "target_kwh": y})

    q_xgb, dev = fit_predict_xgb_cuda_multiquantile(df, df, ["x1", "x2"], ALPHAS_19, seeds=[42], n_estimators=40, max_depth=4)
    assert q_xgb.shape == (n, 19) and np.isfinite(q_xgb).all()
    assert np.all(np.diff(q_xgb, axis=1) >= -1e-9)
    assert np.all(q_xgb >= -1e-9) and np.all(q_xgb <= caps[:, None] + 1e-9)
    dt = time.perf_counter() - t0
    print(f"[selftest] PASS in {dt:.2f}s | XGB MultiQuantile 19Q dev={dev} shape={q_xgb.shape}")
    return {"device": dev, "elapsed_sec": round(dt, 2)}


def make_fp_dist_tree(
    ctx,
    backend: str,
    seeds: Sequence[int],
    n_estimators: int = 350,
    inner_n_estimators: Optional[int] = None,
    max_depth: int = 5,
    cat_iters: int = 250,
    cat_depth: int = 5,
    dist_recorder: Optional[List[pd.DataFrame]] = None,
):
    """Fold fit_predict returning standalone Bayes point AND recording CQR-calibrated 19Q distributions."""
    from src.cycle5_ridge_mos import prepare_cycle5_fold
    from src.stage3_batch2 import _finalize, _outage_mask, inner_purged_month_blocks
    from src.stage3_experiments import _filter_train_fold

    alphas = ALPHAS_19
    mid_idx = int(np.argmin(np.abs(alphas - 0.5)))
    diag = ctx.diag.setdefault(f"dist_{backend}", [])
    in_n_est = int(inner_n_estimators) if inner_n_estimators is not None else max(150, int(n_estimators // 2))
    in_cat_iters = max(120, int(cat_iters * 2 // 3))

    def _fit_q(fit_rows, pred_rows, feats2, s_list, is_inner: bool = False):
        if backend == "xgb":
            q, dev = fit_predict_xgb_cuda_multiquantile(
                fit_rows, pred_rows, feats2, alphas, s_list,
                n_estimators=in_n_est if is_inner else n_estimators,
                max_depth=max_depth,
            )
            return q, dev
        q = fit_predict_cat_multiquantile(
            fit_rows, pred_rows, feats2, alphas, s_list,
            iterations=in_cat_iters if is_inner else cat_iters,
            depth=cat_depth,
        )
        return q, "cpu"

    def fit_predict(train_df: pd.DataFrame, val_df: pd.DataFrame) -> np.ndarray:
        t0 = time.perf_counter()
        fd = prepare_cycle5_fold(ctx, train_df, val_df, full_support=False)
        b = ctx.s4.bctx
        tr_all = fd.tr_all

        # 1) Inner 6-fold purged OOF 19Q matrix (1 seed for speed)
        q_in = np.full((len(tr_all), len(alphas)), np.nan, dtype=np.float64)
        for fit_m, val_m in inner_purged_month_blocks(tr_all["forecast_kst_dtm"]):
            fit_rows = _filter_train_fold(tr_all.loc[fit_m], b.outage_flags, truncate=True)
            pred_rows = tr_all.loc[val_m]
            q_in[val_m], _ = _fit_q(fit_rows, pred_rows, fd.feats2, seeds[:1], is_inner=True)
        assert np.isfinite(q_in).all()

        y_tr_all = tr_all["target_kwh"].to_numpy(dtype=np.float64)
        gid_tr_all = tr_all["group_id"].to_numpy()
        valid_tr = np.isfinite(y_tr_all) & ~_outage_mask(tr_all, b.outage_flags)

        # 2) CQR calibration on outer train fold
        deltas, cqr_diag = fit_cqr_deltas(y_tr_all, q_in, gid_tr_all, valid_tr, alphas)
        q_in_cal = apply_cqr_deltas(q_in, gid_tr_all, deltas)

        # 3) Annualized N_g, S_g + per-group shrinkage alpha_g on inner OOF
        ns_by_g: Dict[str, Tuple[float, float]] = {}
        alpha_by_g: Dict[str, float] = {}
        for g in TARGET_COLS:
            gm_all = gid_tr_all == g
            gm_val = valid_tr & gm_all
            cap = CAPACITY_KWH[g]
            n_hours = max(float(gm_val.sum()), 1.0)
            eval_m = gm_val & (y_tr_all >= EVAL_MIN_RATIO * cap)
            scale = HOURS_PER_YEAR / n_hours
            n_ann = max(float(eval_m.sum()) * scale, 1.0)
            s_ann = max(float(y_tr_all[eval_m].sum()) * scale, 1.0)
            ns_by_g[g] = (n_ann, s_ann)

            y_b_in = bayes_optimal_from_quantiles(q_in_cal[gm_val], alphas, cap, n_ann, s_ann)
            y_m_in = q_in_cal[gm_val, mid_idx]
            y_true_g = y_tr_all[gm_val]
            best_a, best_sc = 0.0, -1e9
            for a in ALPHA_SHRINK_GRID:
                sc = float(evaluate_group(y_true_g, np.clip((1.0 - a) * y_m_in + a * y_b_in, 0.0, cap), cap)["score"])
                if sc > best_sc + 1e-10:
                    best_sc, best_a = sc, float(a)
            alpha_by_g[g] = best_a

        # 4) Outer 19Q fit -> CQR -> record full calibrated distribution -> standalone Bayes point
        q_va_raw, dev = _fit_q(fd.tr, fd.va, fd.feats2, seeds, is_inner=False)
        gid_va = fd.va["group_id"].to_numpy()
        q_va_cal = apply_cqr_deltas(q_va_raw, gid_va, deltas)

        if dist_recorder is not None:
            d_df = fd.va[["forecast_kst_dtm", "group_id"]].copy()
            for k, qc in enumerate(Q19_COLS):
                d_df[qc] = q_va_cal[:, k].astype(np.float32)
            dist_recorder.append(d_df)

        out = np.zeros(len(fd.va), dtype=np.float64)
        for g in TARGET_COLS:
            gm = gid_va == g
            if not gm.any():
                continue
            cap = CAPACITY_KWH[g]
            n_ann, s_ann = ns_by_g[g]
            y_b = bayes_optimal_from_quantiles(q_va_cal[gm], alphas, cap, n_ann, s_ann)
            y_m = q_va_cal[gm, mid_idx]
            out[gm] = np.clip((1.0 - alpha_by_g[g]) * y_m + alpha_by_g[g] * y_b, 0.0, cap)

        rec = {
            "n_val": int(len(out)), "backend": backend, "device": dev, "n_q": len(alphas),
            "n_feats": len(fd.feats2), "alpha_by_g": alpha_by_g, "sec": round(time.perf_counter() - t0, 1),
            **cqr_diag,
        }
        diag.append(rec)
        print(
            f"[E033-{backend.upper()}-19Q] fold#{len(diag)} dev={dev} feats={len(fd.feats2)} "
            f"cov_err={cqr_diag['inner_cqr_mean_cov_err']:.4f} alpha_g={alpha_by_g} ({rec['sec']}s)",
            flush=True,
        )
        return _finalize(out, fd.va)

    return fit_predict


def _load_json(path) -> Dict[str, object]:
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        data.setdefault("meta", {})
        data.setdefault("experiments", {})
        return data
    return {"meta": {}, "experiments": {}}


def _save_result(key: str, rec: Dict[str, object], meta: Dict[str, object]) -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    data = _load_json(RESULT_JSON_PATH)
    data["experiments"][key] = rec
    data["meta"].setdefault("E033", {}).update(meta)
    tmp = RESULT_JSON_PATH.with_suffix(f".json.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    tmp.replace(RESULT_JSON_PATH)


def _save_dist_parquets(key: str, hold_df: pd.DataFrame, cv_df: pd.DataFrame, rec_list: List[pd.DataFrame]) -> None:
    """Split recorded fold distributions (fold 0 = Gate A holdout, folds 1..12 = Gate B CV) and save."""
    OOFS_DIR.mkdir(parents=True, exist_ok=True)
    assert len(rec_list) >= 2, f"Expected >=2 folds recorded, got {len(rec_list)}"
    dist_hold = rec_list[0].copy()
    dist_cv = pd.concat(rec_list[1:], ignore_index=True)

    for tag, d_df, ref_df in [("holdout", dist_hold, hold_df), ("cv", dist_cv, cv_df)]:
        d_df["forecast_kst_dtm"] = pd.to_datetime(d_df["forecast_kst_dtm"])
        r = ref_df[["forecast_kst_dtm", "group_id", "target_kwh"]].copy()
        r["forecast_kst_dtm"] = pd.to_datetime(r["forecast_kst_dtm"])
        merged = r.merge(d_df, on=["forecast_kst_dtm", "group_id"], how="left", validate="one_to_one")
        assert merged[Q19_COLS].notna().all().all(), f"{key} {tag} dist parquet has NaN quantiles!"
        merged.to_parquet(OOFS_DIR / f"dist_{key}_{tag}.parquet", index=False)
    print(f"[dist] Saved 19Q distributions -> runs/cycle5/oofs/dist_{key}_{{holdout,cv}}.parquet", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", type=str, default="E033_xgb_cuda_q19")
    ap.add_argument("--seeds", type=str, default="42,2024,2026")
    ap.add_argument("--n-estimators", type=int, default=350)
    ap.add_argument("--max-depth", type=int, default=5)
    ap.add_argument("--cat-iters", type=int, default=220)
    ap.add_argument("--cat-depth", type=int, default=5)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    st = run_selftest()
    if args.selftest:
        return

    from src.cycle5_ridge_mos import build_c5_context
    from src.stage3_batch2 import CLEAN, run_gate_a_only
    from src.validate import run_dual_gate_experiment

    seeds = tuple(int(s) for s in args.seeds.split(",") if s.strip())
    keys = [k.strip() for k in args.only.split(",") if k.strip()]
    ctx = build_c5_context(seeds[:1] if args.smoke else seeds, smoke=args.smoke)
    bctx = ctx.s4.bctx

    for key in keys:
        if not args.smoke and not args.force and key in _load_json(RESULT_JSON_PATH)["experiments"]:
            print(f"[skip] {key} already completed")
            continue
        ctx.diag.clear()
        rec_list: List[pd.DataFrame] = []
        if key == "E033_xgb_cuda_q19":
            fp = make_fp_dist_tree(
                ctx, backend="xgb",
                seeds=seeds[:1] if args.smoke else seeds,
                n_estimators=150 if args.smoke else args.n_estimators,
                max_depth=args.max_depth,
                dist_recorder=rec_list,
            )
        elif key == "E033_cat_obliv_q19":
            fp = make_fp_dist_tree(
                ctx, backend="cat",
                seeds=seeds[:1],
                cat_iters=100 if args.smoke else args.cat_iters,
                cat_depth=args.cat_depth,
                dist_recorder=rec_list,
            )
        else:
            raise ValueError(f"Unknown key {key}")

        t0 = time.perf_counter()
        if args.smoke:
            ga = run_gate_a_only(bctx.base, bctx.outage_flags, fp, f"{key} [SMOKE]")
            print(
                f"[SMOKE done] {key} in {time.perf_counter()-t0:.1f}s | "
                f"Gate A Full={ga['full']['overall']['score']:.4f} Clean={ga[CLEAN]['overall']['score']:.4f}"
            )
            continue

        res = run_dual_gate_experiment(bctx.base, bctx.outage_flags, fp, key)
        dt = time.perf_counter() - t0
        OOFS_DIR.mkdir(parents=True, exist_ok=True)
        res["holdout_pred"].to_parquet(OOFS_DIR / f"oof_{key}_holdout.parquet", index=False)
        res["cv_oof"].to_parquet(OOFS_DIR / f"oof_{key}_cv.parquet", index=False)
        _save_dist_parquets(key, res["holdout_pred"], res["cv_oof"], rec_list)
        rec = {
            "name": key,
            "gate_a": res["gate_a"],
            "gate_b": res["gate_b"],
            "elapsed_sec": round(dt, 1),
            "config": {"n_estimators": args.n_estimators, "cat_iters": args.cat_iters, "seeds": list(seeds)},
            "diag": dict(ctx.diag),
        }
        _save_result(key, rec, {"selftest": st, "last_key": key})
        print(
            f"[DONE] {key} ({dt:.1f}s) | Gate A Full={res['gate_a']['full']['overall']['score']:.4f} "
            f"Clean={res['gate_a'][CLEAN]['overall']['score']:.4f} | "
            f"Gate B Full={res['gate_b']['full']['overall']['score']:.4f} "
            f"Clean={res['gate_b'][CLEAN]['overall']['score']:.4f}"
        )


if __name__ == "__main__":
    main()
