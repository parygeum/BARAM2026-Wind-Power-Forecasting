"""Cycle 2 Final 2025 Training / Prediction / Submission for E021_super_pure_2023fit (spec §4.5).

=====================================================================================
WORKFLOW MAP  (D030: read this block first)
=====================================================================================
 Locked Super-Ensemble (runs/cycle2/metrics/cycle2_ensemble.json):
   Winner (selected strictly on 2023 CV ONLY, blind-validated on 2024):
     E021_super_pure_2023fit:
       y_final = clip(0.50 * E019_smooth_ficr + 0.25 * E018_qpp_q9 + 0.25 * E020_resnet_sficr, 0, C_g)
     Gate A (2024 Blind): Clean 0.6667 (Full 0.6509) | FICR Clean 0.4528
     Gate B (12-Fold CV): Clean 0.6589 (Full 0.6439) | FICR Clean 0.4434

 [1] Build train (2022-2024) via stage4_experiments._build_stage4_context and
     test (2025, 26,280 rows) via train_predict.build_test_stage4_base (D008/D022 leak guards).
 [2] Retrain all 3 heterogeneous components on FULL 2022-2024 (D024/D025 outage exclusion +
     D028 y>=0.1C truncation + D022 nested 6-fold stage-1 wind + FoldPhysics + F3/F4/F6):
       - E019_smooth_ficr: LightGBM Direct Smooth-FICR (lam=0.5, 3 seeds 42/2024/2026)
       - E018_qpp_q9: 9-Quantile CQR + Sample-wise Expected Score Maximization (n_est=200, seed 42)
       - E020_resnet_sficr: PyTorch Tabular ResNet + Smooth-FICR (internal 2m epoch select, 3 seeds)
 [3] Blend with locked 2023-selected weights -> clip [0, C_g].
 [4] Save & run 6-point automated verification:
       runs/cycle2/submission/cycle2_submission.csv (utf-8-sig, 8,760 rows)
       runs/cycle2/submission/cycle2_submission_avail.csv (optional R2 C2-D1 Jan-2025 G3*0.80 candidate)
       runs/cycle2/submission/cycle2_test_pred_components.parquet
       runs/cycle2/submission/cycle2_submission_report.md (vs Cycle 1 final_submission.csv)
       runs/cycle2/metrics/cycle2_predict_run.json

 Run:
   python -m src.cycle2_train_predict --smoke
   python -m src.cycle2_train_predict
=====================================================================================
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

from src.config import CAPACITY_KWH, ROOT_DIR, SAMPLE_SUBMISSION_PATH, TARGET_COLS
from src.cycle2_neural import make_fp_e020
from src.cycle2_quantile_pp import make_fp_e018, make_quantile_levels
from src.smooth_ficr import SficrConfig, make_fp_e019
from src.stage4_experiments import _build_stage4_context
from src.train_predict import build_test_stage4_base, make_submission

CYCLE2_DIR = ROOT_DIR / "runs" / "cycle2"
METRICS_DIR = CYCLE2_DIR / "metrics"
SUBMISSION_DIR = CYCLE2_DIR / "submission"
ENS_JSON_PATH = METRICS_DIR / "cycle2_ensemble.json"
RUN_JSON_PATH = METRICS_DIR / "cycle2_predict_run.json"
SUB_CSV_PATH = SUBMISSION_DIR / "cycle2_submission.csv"
SUB_AVAIL_CSV_PATH = SUBMISSION_DIR / "cycle2_submission_avail.csv"
SUB_SMOKE_CSV_PATH = SUBMISSION_DIR / "_smoke_cycle2_submission.csv"
COMP_PARQUET_PATH = SUBMISSION_DIR / "cycle2_test_pred_components.parquet"
REPORT_MD_PATH = SUBMISSION_DIR / "cycle2_submission_report.md"
C1_SUB_PATH = ROOT_DIR / "runs" / "cycle1" / "submission" / "final_submission.csv"

LOCKED_WEIGHTS = {
    "E019_smooth_ficr": 0.50,
    "E018_qpp_q9": 0.25,
    "E020_resnet_sficr": 0.25,
}
DEFAULT_SEEDS = (42, 2024, 2026)


def verify_cycle2_submission(
    sub_path: Path,
    train_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    run_info: Dict[str, object],
    report_path: Path,
) -> Dict[str, object]:
    sample = pd.read_csv(SAMPLE_SUBMISSION_PATH, encoding="utf-8-sig")
    sub = pd.read_csv(sub_path, encoding="utf-8-sig")

    checks: Dict[str, str] = {}
    # 1) Shape & columns
    assert len(sub) == 8760, f"Expected 8760 rows, got {len(sub)}"
    assert list(sub.columns) == list(sample.columns), f"Columns mismatch: {list(sub.columns)}"
    checks["1_shape_cols"] = f"PASS (8760 x {len(sub.columns)})"

    # 2) Exact forecast_id & forecast_kst_dtm match
    assert (sub["forecast_id"].astype(str) == sample["forecast_id"].astype(str)).all()
    assert (sub["forecast_kst_dtm"].astype(str) == sample["forecast_kst_dtm"].astype(str)).all()
    checks["2_id_timestamp_match"] = "PASS (exact match)"

    # 3) Zero NaN / Inf
    vals = sub[TARGET_COLS].to_numpy(dtype=np.float64)
    assert np.isfinite(vals).all(), "Non-finite values in submission!"
    checks["3_finite_no_nan"] = "PASS (0 NaN, 0 Inf)"

    # 4) Bounds [0, C_g]
    for j, g in enumerate(TARGET_COLS):
        lo, hi = float(vals[:, j].min()), float(vals[:, j].max())
        assert lo >= -1e-9 and hi <= CAPACITY_KWH[g] + 1e-9, f"{g} out of bounds [{lo}, {hi}]"
    checks["4_range_bounds"] = "PASS (all in [0, C_g])"

    # 5) Mean CF sanity [0.15, 0.55]
    cf_rows = []
    c1_sub = pd.read_csv(C1_SUB_PATH, encoding="utf-8-sig") if C1_SUB_PATH.exists() else None
    for j, g in enumerate(TARGET_COLS):
        cap = CAPACITY_KWH[g]
        cf_c2 = float(vals[:, j].mean() / cap)
        assert 0.15 <= cf_c2 <= 0.55, f"{g} CF {cf_c2:.4f} outside [0.15, 0.55]"
        tr_g = train_df.loc[train_df["group_id"] == g, "target_kwh"].dropna()
        cf_tr = float(tr_g.mean() / cap)
        cf_c1 = float(c1_sub[g].mean() / cap) if c1_sub is not None else float("nan")
        corr_c1 = float(np.corrcoef(vals[:, j], c1_sub[g].to_numpy(dtype=np.float64))[0, 1]) if c1_sub is not None else float("nan")
        cf_rows.append({
            "group": g, "train_cf": round(cf_tr, 4), "cycle1_cf": round(cf_c1, 4),
            "cycle2_cf": round(cf_c2, 4), "diff_c2_c1": round(cf_c2 - cf_c1, 4),
            "corr_c2_c1": round(corr_c1, 4),
        })
    checks["5_cf_sanity"] = "PASS (all CF in [0.15, 0.55])"

    # 6) Monthly & component comparison report
    dt = pd.to_datetime(sub["forecast_kst_dtm"]) - pd.Timedelta(seconds=1)
    month = dt.dt.strftime("%Y-%m")
    mon_c2 = sub.groupby(month)[TARGET_COLS].mean()
    lines = [
        "# Cycle 2 Final Submission Report (`E021_super_pure_2023fit`)",
        "",
        f"- Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- Submission: `{sub_path}`",
        f"- Formula: `0.50 * E019_smooth_ficr + 0.25 * E018_qpp_q9 + 0.25 * E020_resnet_sficr` (clipped `[0, C_g]`)",
        f"- Seeds: `{run_info.get('seeds')}` | Smoke: `{run_info.get('smoke')}` | Elapsed: `{run_info.get('elapsed_sec')}s`",
        "",
        "## 1. 6-Point Integrity Verification",
        "",
    ]
    for k, v in checks.items():
        lines.append(f"- **{k}**: {v}")
    lines.append("- **6_report**: PASS")
    checks["6_report"] = f"PASS ({report_path})"

    lines += ["", "## 2. Group Capacity Factor & Correlation vs Cycle 1 (`E016`)", ""]
    lines.append("| Group | Train 22-24 CF | Cycle 1 (`E016`) CF | Cycle 2 (`E021`) CF | Δ(C2−C1) | Corr(C2, C1) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for r in cf_rows:
        lines.append(
            f"| {r['group']} | {r['train_cf']:.4f} | {r['cycle1_cf']:.4f} | "
            f"{r['cycle2_cf']:.4f} | {r['diff_c2_c1']:+.4f} | {r['corr_c2_c1']:.4f} |"
        )

    lines += ["", "## 3. Component Mean CF on 2025 Test", ""]
    lines.append("| Group | E019_smooth_ficr | E018_qpp_q9 | E020_resnet_sficr | E021_blend |")
    lines.append("|---|---:|---:|---:|---:|")
    for g in TARGET_COLS:
        cap = CAPACITY_KWH[g]
        cg = comp_df[comp_df["group_id"] == g]
        lines.append(
            f"| {g} | {cg['E019_smooth_ficr'].mean()/cap:.4f} | {cg['E018_qpp_q9'].mean()/cap:.4f} | "
            f"{cg['E020_resnet_sficr'].mean()/cap:.4f} | {cg['pred_kwh'].mean()/cap:.4f} |"
        )

    lines += ["", "## 4. Monthly Mean Generation [kWh] (2025 Test: Cycle 2 vs Cycle 1)", ""]
    if c1_sub is not None:
        mon_c1 = c1_sub.groupby(month)[TARGET_COLS].mean()
        lines.append("| Month | G1 C2 | G1 C1 | G2 C2 | G2 C1 | G3 C2 | G3 C1 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for m in mon_c2.index:
            lines.append(
                f"| {m} | {mon_c2.loc[m,'kpx_group_1']:.1f} | {mon_c1.loc[m,'kpx_group_1']:.1f} | "
                f"{mon_c2.loc[m,'kpx_group_2']:.1f} | {mon_c1.loc[m,'kpx_group_2']:.1f} | "
                f"{mon_c2.loc[m,'kpx_group_3']:.1f} | {mon_c1.loc[m,'kpx_group_3']:.1f} |"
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

    # Verify locked weights against cycle2_ensemble.json if present
    if ENS_JSON_PATH.exists():
        ens = json.loads(ENS_JSON_PATH.read_text(encoding="utf-8"))
        assert ens["winner"] == "E021_super_pure_2023fit", f"Unexpected winner: {ens['winner']}"
        for k, w in LOCKED_WEIGHTS.items():
            assert abs(float(ens["winner_weights"][k]) - w) < 1e-6, f"Weight mismatch for {k}"

    ctx = _build_stage4_context(seeds, rebuild_base=False)
    train_df = ctx.bctx.base
    test_full = build_test_stage4_base(train_df)
    test_meta = test_full[["forecast_id", "forecast_kst_dtm", "group_id"]].copy()
    test_df = test_full.drop(columns=["forecast_id"])

    # 1) E019_smooth_ficr
    t1 = time.perf_counter()
    cfg19 = SficrConfig(lam=0.5, n_estimators=150 if args.smoke else 600)
    fp19 = make_fp_e019(ctx, use_physics=True, cfg=cfg19, c2=None)
    p19 = fp19(train_df, test_df)
    dt19 = time.perf_counter() - t1
    print(f"[predict] E019_smooth_ficr done in {dt19:.1f}s", flush=True)

    # 2) E018_qpp_q9
    t2 = time.perf_counter()
    ctx18 = _build_stage4_context(seeds[:1], rebuild_base=False)
    fp18 = make_fp_e018(ctx18, use_physics=True, alphas=make_quantile_levels(9), n_estimators=100 if args.smoke else 200)
    p18 = fp18(train_df, test_df)
    dt18 = time.perf_counter() - t2
    print(f"[predict] E018_qpp_q9 done in {dt18:.1f}s", flush=True)

    # 3) E020_resnet_sficr
    t3 = time.perf_counter()
    ctx20 = _build_stage4_context(seeds, rebuild_base=False)
    fp20 = make_fp_e020(
        ctx20, use_physics=True, arch="resnet", loss_type="smooth_ficr",
        max_epochs=5 if args.smoke else 25, fixed_epochs=5 if args.smoke else None,
    )
    p20 = fp20(train_df, test_df)
    dt20 = time.perf_counter() - t3
    print(f"[predict] E020_resnet_sficr done in {dt20:.1f}s", flush=True)

    caps = test_meta["group_id"].map(CAPACITY_KWH).to_numpy(dtype=np.float64)
    p_blend = np.clip(0.50 * p19 + 0.25 * p18 + 0.25 * p20, 0.0, caps)

    comp = test_meta.copy()
    comp["E019_smooth_ficr"] = p19
    comp["E018_qpp_q9"] = p18
    comp["E020_resnet_sficr"] = p20
    comp["pred_kwh"] = p_blend

    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = SUB_SMOKE_CSV_PATH if args.smoke else SUB_CSV_PATH
    make_submission(comp, out_csv)

    if not args.smoke:
        comp.to_parquet(COMP_PARQUET_PATH, index=False)
        # Optional R2 candidate (C2-D1: unison_wtg01 Dec 2024 99.7% stop carry-over into Jan 2025 -> G3 * 0.80 in Jan)
        comp_avail = comp.copy()
        jan_g3 = (comp_avail["group_id"] == "kpx_group_3") & (pd.to_datetime(comp_avail["forecast_kst_dtm"]) <= "2025-02-01 00:00:00")
        comp_avail.loc[jan_g3, "pred_kwh"] = np.clip(comp_avail.loc[jan_g3, "pred_kwh"] * 0.80, 0.0, CAPACITY_KWH["kpx_group_3"])
        make_submission(comp_avail, SUB_AVAIL_CSV_PATH)
        print(f"[predict] Optional R2 availability candidate saved -> {SUB_AVAIL_CSV_PATH}", flush=True)

    elapsed = round(time.perf_counter() - t0, 1)
    run_info = {
        "winner": "E021_super_pure_2023fit",
        "weights": LOCKED_WEIGHTS,
        "seeds": list(seeds),
        "smoke": args.smoke,
        "elapsed_sec": elapsed,
        "component_sec": {"E019": round(dt19, 1), "E018": round(dt18, 1), "E020": round(dt20, 1)},
        "e018_diag": ctx18.diag.get("qpp", []),
        "e020_diag": ctx20.diag.get("neural", []),
    }
    rep_path = SUBMISSION_DIR / "_smoke_cycle2_report.md" if args.smoke else REPORT_MD_PATH
    ver = verify_cycle2_submission(out_csv, train_df, comp, run_info, rep_path)
    run_info["verification"] = ver

    if not args.smoke:
        METRICS_DIR.mkdir(parents=True, exist_ok=True)
        tmp = RUN_JSON_PATH.with_suffix(f".json.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(run_info, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
        tmp.replace(RUN_JSON_PATH)
        print(f"[DONE] Cycle 2 submission complete ({elapsed}s) -> {out_csv}", flush=True)


if __name__ == "__main__":
    main()
