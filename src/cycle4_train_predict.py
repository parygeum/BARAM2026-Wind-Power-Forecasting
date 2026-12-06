"""Cycle 4 Final 2025 Training / Prediction / Submission for E031_5family_exact_2023fit.

=====================================================================================
WORKFLOW MAP  (D030: read this block first)
=====================================================================================
 Locked Grand Super-Ensemble (runs/cycle4/metrics/cycle4_ensemble.json):
   Strict 2023-CV-selected Winner (zero 2024 data touched):
     E031_5family_exact_2023fit:
       y_final = clip(
           0.50 * E030_cat_mq9_cqr      (Oblivious-Tree CatBoost 9Q MultiQuantile + CQR Bayes PP)
         + 0.45 * E028_end2end_phys_nn  (Differentiable Physics End-to-End 24h Wind->Power NN, 0 trees!)
         + 0.05 * c3_E024_xgb_cuda_c3   (RTX 5060 CUDA XGBoost Full-Support Smooth-FICR + F5/F7 + S1v2),
         0, C_g
       )
   Gate A (2024 Blind): Clean 0.6716 (Full 0.6536, FICR 0.4626) | G1 0.6916 / G2 0.6847 / G3 0.6385
   Gate B (12-Fold CV): Clean 0.6669 (Full 0.6504, FICR 0.4588) | G1 0.6760 / G2 0.6857 / G3 0.6390

 [1] Build train (2022-2024) and test (2025, 26,280 rows) stage4 bases (D008/D022 leak guards).
 [2] Retrain all 3 orthogonal grand components on FULL 2022-2024:
       - E030_cat_mq9_cqr + c3_E024_xgb_cuda_c3 share C3Context & Stage-1 v2 cache!
       - E028_end2end_phys_nn (3 seeds 42/2024/2026, max_epochs 30, w_wind=0.15, alpha_low=0.25)
 [3] Blend with exact locked 2023-selected weights -> clip [0, C_g].
 [4] Save & run 6-point automated verification:
       runs/cycle4/submission/cycle4_submission.csv (utf-8-sig, 8,760 rows)
       runs/cycle4/submission/cycle4_submission_avail.csv (optional R2 Jan-2025 G3*0.80 candidate)
       runs/cycle4/submission/cycle4_test_pred_components.parquet
       runs/cycle4/submission/cycle4_submission_report.md (vs Cycle 3, Cycle 2, Cycle 1)
       runs/cycle4/metrics/cycle4_predict_run.json

 Run:
   python -m src.cycle4_train_predict --smoke
   python -m src.cycle4_train_predict
=====================================================================================
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from src.config import CAPACITY_KWH, ROOT_DIR, SAMPLE_SUBMISSION_PATH, TARGET_COLS
from src.cycle2_features import E017_ADOPTED_COLS, F5_RAW_WS, F5_STATELESS
from src.cycle2_quantile_pp import make_quantile_levels
from src.cycle3_multifamily import make_fp_xgb_sficr
from src.cycle3_stage1_features import (
    ALPHA_LOW_DEFAULT,
    build_c3_context,
    build_cycle3_base,
    load_f5_cache,
    load_or_build_f7_cache,
)
from src.cycle3_train_predict import _attach_f5_split
from src.cycle4_cqr_cat import make_fp_cqr_c4
from src.cycle4_phys_e2e import E028Config, make_fp_e028
from src.stage4_experiments import _build_stage4_context
from src.train_predict import build_test_stage4_base, make_submission

CYCLE4_DIR = ROOT_DIR / "runs" / "cycle4"
METRICS_DIR = CYCLE4_DIR / "metrics"
SUBMISSION_DIR = CYCLE4_DIR / "submission"
ENS_JSON_PATH = METRICS_DIR / "cycle4_ensemble.json"
RUN_JSON_PATH = METRICS_DIR / "cycle4_predict_run.json"
SUB_CSV_PATH = SUBMISSION_DIR / "cycle4_submission.csv"
SUB_AVAIL_CSV_PATH = SUBMISSION_DIR / "cycle4_submission_avail.csv"
SUB_SMOKE_CSV_PATH = SUBMISSION_DIR / "_smoke_cycle4_submission.csv"
COMP_PARQUET_PATH = SUBMISSION_DIR / "cycle4_test_pred_components.parquet"
REPORT_MD_PATH = SUBMISSION_DIR / "cycle4_submission_report.md"

C3_SUB_PATH = ROOT_DIR / "runs" / "cycle3" / "submission" / "cycle3_submission.csv"
C2_SUB_PATH = ROOT_DIR / "runs" / "cycle2" / "submission" / "cycle2_submission.csv"
C1_SUB_PATH = ROOT_DIR / "runs" / "cycle1" / "submission" / "final_submission.csv"

LOCKED_WEIGHTS: Dict[str, float] = {
    "E030_cat_mq9_cqr": 0.50,
    "E028_end2end_phys_nn": 0.45,
    "c3_E024_xgb_cuda_c3": 0.05,
}
DEFAULT_SEEDS: Tuple[int, ...] = (42, 2024, 2026)


def verify_cycle4_submission(
    sub_path: Path,
    train_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    run_info: Dict[str, object],
    report_path: Path,
) -> Dict[str, object]:
    sample = pd.read_csv(SAMPLE_SUBMISSION_PATH, encoding="utf-8-sig")
    sub = pd.read_csv(sub_path, encoding="utf-8-sig")

    checks: Dict[str, str] = {}
    assert len(sub) == 8760 and list(sub.columns) == list(sample.columns)
    checks["1_shape_cols"] = f"PASS (8760 x {len(sub.columns)})"
    assert (sub["forecast_id"].astype(str) == sample["forecast_id"].astype(str)).all()
    assert (sub["forecast_kst_dtm"].astype(str) == sample["forecast_kst_dtm"].astype(str)).all()
    checks["2_id_timestamp_match"] = "PASS (exact match)"
    vals = sub[TARGET_COLS].to_numpy(dtype=np.float64)
    assert np.isfinite(vals).all()
    checks["3_finite_no_nan"] = "PASS (0 NaN, 0 Inf)"
    for j, g in enumerate(TARGET_COLS):
        lo, hi = float(vals[:, j].min()), float(vals[:, j].max())
        assert lo >= -1e-9 and hi <= CAPACITY_KWH[g] + 1e-9
    checks["4_range_bounds"] = "PASS (all in [0, C_g])"

    c3_sub = pd.read_csv(C3_SUB_PATH, encoding="utf-8-sig") if C3_SUB_PATH.exists() else None
    c2_sub = pd.read_csv(C2_SUB_PATH, encoding="utf-8-sig") if C2_SUB_PATH.exists() else None
    c1_sub = pd.read_csv(C1_SUB_PATH, encoding="utf-8-sig") if C1_SUB_PATH.exists() else None
    cf_rows = []
    for j, g in enumerate(TARGET_COLS):
        cap = CAPACITY_KWH[g]
        cf4 = float(vals[:, j].mean() / cap)
        assert 0.15 <= cf4 <= 0.55, f"{g} CF {cf4:.4f} out of range"
        cf_tr = float(train_df.loc[train_df["group_id"] == g, "target_kwh"].dropna().mean() / cap)
        cf3 = float(c3_sub[g].mean() / cap) if c3_sub is not None else float("nan")
        cf2 = float(c2_sub[g].mean() / cap) if c2_sub is not None else float("nan")
        cf1 = float(c1_sub[g].mean() / cap) if c1_sub is not None else float("nan")
        corr3 = float(np.corrcoef(vals[:, j], c3_sub[g].to_numpy(dtype=np.float64))[0, 1]) if c3_sub is not None else float("nan")
        cf_rows.append({
            "group": g, "train_cf": round(cf_tr, 4), "c1_cf": round(cf1, 4),
            "c2_cf": round(cf2, 4), "c3_cf": round(cf3, 4), "c4_cf": round(cf4, 4),
            "diff_c4_c3": round(cf4 - cf3, 4), "corr_c4_c3": round(corr3, 4),
        })
    checks["5_cf_sanity"] = "PASS (all CF in [0.15, 0.55])"
    checks["6_report"] = f"PASS ({report_path})"

    dt = pd.to_datetime(sub["forecast_kst_dtm"]) - pd.Timedelta(seconds=1)
    month = dt.dt.strftime("%Y-%m")
    mon_c4 = sub.groupby(month)[TARGET_COLS].mean()
    lines = [
        "# Cycle 4 Final Submission Report (`E031_5family_exact_2023fit`)",
        "",
        f"- Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- Submission: `{sub_path}`",
        "- Formula: `0.50 * E030_cat_mq9_cqr + 0.45 * E028_end2end_phys_nn + 0.05 * c3_E024_xgb_cuda_c3`",
        f"- Seeds: `{run_info.get('seeds')}` | Smoke: `{run_info.get('smoke')}` | Elapsed: `{run_info.get('elapsed_sec')}s`",
        "",
        "## 1. 6-Point Integrity Verification",
        "",
    ] + [f"- **{k}**: {v}" for k, v in checks.items()]

    lines += ["", "## 2. Group Capacity Factor Across All 4 Cycles (2025 Test)", ""]
    lines.append("| Group | Train 22-24 | C1 (`E016`) | C2 (`E021`) | C3 (`E026`) | C4 (`E031`) | Δ(C4−C3) | Corr(C4, C3) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in cf_rows:
        lines.append(
            f"| {r['group']} | {r['train_cf']:.4f} | {r['c1_cf']:.4f} | {r['c2_cf']:.4f} | "
            f"{r['c3_cf']:.4f} | {r['c4_cf']:.4f} | {r['diff_c4_c3']:+.4f} | {r['corr_c4_c3']:.4f} |"
        )

    lines += ["", "## 3. Component Mean CF on 2025 Test", ""]
    lines.append("| Group | E030_cat_mq9_cqr (50%) | E028_end2end_phys_nn (45%) | c3_E024_xgb_cuda_c3 (5%) | E031_blend |")
    lines.append("|---|---:|---:|---:|---:|")
    for g in TARGET_COLS:
        cap = CAPACITY_KWH[g]
        cg = comp_df[comp_df["group_id"] == g]
        lines.append(
            f"| {g} | {cg['E030_cat_mq9_cqr'].mean()/cap:.4f} | {cg['E028_end2end_phys_nn'].mean()/cap:.4f} | "
            f"{cg['c3_E024_xgb_cuda_c3'].mean()/cap:.4f} | {cg['pred_kwh'].mean()/cap:.4f} |"
        )

    if c3_sub is not None:
        mon_c3 = c3_sub.groupby(month)[TARGET_COLS].mean()
        lines += ["", "## 4. Monthly Mean Generation [kWh] (2025 Test: Cycle 4 vs Cycle 3)", ""]
        lines.append("| Month | G1 C4 | G1 C3 | G2 C4 | G2 C3 | G3 C4 | G3 C3 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for m in mon_c4.index:
            lines.append(
                f"| {m} | {mon_c4.loc[m,'kpx_group_1']:.1f} | {mon_c3.loc[m,'kpx_group_1']:.1f} | "
                f"{mon_c4.loc[m,'kpx_group_2']:.1f} | {mon_c3.loc[m,'kpx_group_2']:.1f} | "
                f"{mon_c4.loc[m,'kpx_group_3']:.1f} | {mon_c3.loc[m,'kpx_group_3']:.1f} |"
            )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[verify] ALL 6 CHECKS PASS -> {report_path}", flush=True)
    return {"checks": checks, "cf": cf_rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds", type=str, default="42,2024,2026")
    args = ap.parse_args()

    t0 = time.perf_counter()
    seeds = tuple(int(s) for s in args.seeds.split(",") if s.strip())
    if args.smoke:
        seeds = seeds[:1]

    if ENS_JSON_PATH.exists():
        ens = json.loads(ENS_JSON_PATH.read_text(encoding="utf-8"))
        assert ens["winner"] == "E031_5family_exact_2023fit", f"Unexpected winner: {ens['winner']}"
        for k, w in LOCKED_WEIGHTS.items():
            assert abs(float(ens["winner_weights"][k]) - w) < 1e-6, f"Weight mismatch for {k}"

    s4_ctx = _build_stage4_context(seeds, rebuild_base=False)
    train_s4 = s4_ctx.bctx.base
    test_s4_full = build_test_stage4_base(train_s4)
    test_meta = test_s4_full[["forecast_id", "forecast_kst_dtm", "group_id"]].copy()
    test_s4 = test_s4_full.drop(columns=["forecast_id"])

    # --- 1) & 2) Shared C3Context (F5+F7 + Stage-1 v2 cache!) for E030 CatBoost + E024 CUDA XGB ---
    c3_ctx = build_c3_context(seeds, smoke=args.smoke)
    f5_cache = load_f5_cache()
    f7_cache, _ = load_or_build_f7_cache(rebuild=False)
    train_c3 = c3_ctx.s4.bctx.base
    test_c3 = build_cycle3_base(test_s4, split="test", f5_cache=f5_cache, f7_cache=f7_cache)

    t1 = time.perf_counter()
    fp30 = make_fp_cqr_c4(
        c3_ctx, backend="cat", alphas=make_quantile_levels(9),
        seeds=seeds[:1], iterations=100 if args.smoke else 350, depth=5,
    )
    p30 = fp30(train_c3, test_c3)
    dt30 = time.perf_counter() - t1
    print(f"[predict] E030_cat_mq9_cqr done in {dt30:.1f}s", flush=True)

    t2 = time.perf_counter()
    fp24 = make_fp_xgb_sficr(
        c3_ctx, seeds=seeds, lam=0.5,
        n_rounds=150 if args.smoke else 600,
        alpha_low=ALPHA_LOW_DEFAULT, use_c3=True,
    )
    p24 = fp24(train_c3, test_c3)
    dt24 = time.perf_counter() - t2
    print(f"[predict] c3_E024_xgb_cuda_c3 done in {dt24:.1f}s (reused Stage-1 v2 cache!)", flush=True)

    # --- 3) E028_end2end_phys_nn (Differentiable Physics End-to-End 24h Sequence NN, 0 trees!) ---
    t3 = time.perf_counter()
    s4_e28 = _build_stage4_context(seeds, rebuild_base=False)
    s4_e28.bctx.base = _attach_f5_split(s4_e28.bctx.base, f5_cache, "train")
    s4_e28.bctx.base_feats = list(dict.fromkeys(list(s4_e28.bctx.base_feats) + list(E017_ADOPTED_COLS)))
    test_e28 = _attach_f5_split(test_s4, f5_cache, "test")
    cfg28 = E028Config(
        seeds=seeds, max_epochs=6 if args.smoke else 30,
        w_wind=0.15, alpha_low=0.25, lam=0.5, use_c3=False,
    )
    fp28 = make_fp_e028(s4_e28, cfg28, use_physics=True, extra_cols=list(E017_ADOPTED_COLS))
    p28 = fp28(s4_e28.bctx.base, test_e28)
    dt28 = time.perf_counter() - t3
    print(f"[predict] E028_end2end_phys_nn done in {dt28:.1f}s", flush=True)

    # --- 4) Blend with exact locked 2023-selected weights ---
    caps = test_meta["group_id"].map(CAPACITY_KWH).to_numpy(dtype=np.float64)
    p_blend = np.clip(
        LOCKED_WEIGHTS["E030_cat_mq9_cqr"] * p30
        + LOCKED_WEIGHTS["E028_end2end_phys_nn"] * p28
        + LOCKED_WEIGHTS["c3_E024_xgb_cuda_c3"] * p24,
        0.0, caps,
    )

    comp = test_meta.copy()
    comp["E030_cat_mq9_cqr"] = p30
    comp["E028_end2end_phys_nn"] = p28
    comp["c3_E024_xgb_cuda_c3"] = p24
    comp["pred_kwh"] = p_blend

    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = SUB_SMOKE_CSV_PATH if args.smoke else SUB_CSV_PATH
    make_submission(comp, out_csv)

    if not args.smoke:
        comp.to_parquet(COMP_PARQUET_PATH, index=False)
        comp_avail = comp.copy()
        jan_g3 = (comp_avail["group_id"] == "kpx_group_3") & (pd.to_datetime(comp_avail["forecast_kst_dtm"]) <= "2025-02-01 00:00:00")
        comp_avail.loc[jan_g3, "pred_kwh"] = np.clip(comp_avail.loc[jan_g3, "pred_kwh"] * 0.80, 0.0, CAPACITY_KWH["kpx_group_3"])
        make_submission(comp_avail, SUB_AVAIL_CSV_PATH)

    elapsed = round(time.perf_counter() - t0, 1)
    run_info = {
        "winner": "E031_5family_exact_2023fit",
        "weights": LOCKED_WEIGHTS,
        "seeds": list(seeds),
        "smoke": args.smoke,
        "elapsed_sec": elapsed,
        "component_sec": {"E030": round(dt30, 1), "E024": round(dt24, 1), "E028": round(dt28, 1)},
    }
    rep_path = SUBMISSION_DIR / "_smoke_cycle4_report.md" if args.smoke else REPORT_MD_PATH
    ver = verify_cycle4_submission(out_csv, train_s4, comp, run_info, rep_path)
    run_info["verification"] = ver

    if not args.smoke:
        METRICS_DIR.mkdir(parents=True, exist_ok=True)
        tmp = RUN_JSON_PATH.with_suffix(f".json.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(run_info, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
        tmp.replace(RUN_JSON_PATH)
        print(f"[DONE] Cycle 4 submission complete ({elapsed}s) -> {out_csv}", flush=True)


if __name__ == "__main__":
    main()
