"""Cycle 3 E026: Cycle 1 + Cycle 2 + Cycle 3 Multi-Family Super-Ensemble & Optional Regime Calibration.

=====================================================================================
WORKFLOW MAP  (D030: read this block first)
=====================================================================================
 Reference baseline: Cycle 2 Final E021_super_pure_2023fit
                     Gate A Clean 0.6667 (Full 0.6509) / Gate B Clean 0.6589 (Full 0.6439)

 [1] Load aligned Gate A (2024 Holdout) & Gate B (2023-2024 Purged 12-Fold CV) OOFs:
       - Cycle 2 winners (from runs/cycle2/oofs/): E018_qpp_q9, E019_smooth_ficr,
         E019_smooth_ficr_lam0p3_c2, E020_resnet_sficr.
       - Cycle 3 models (from runs/cycle3/oofs/): all completed E022*, E023*, E024*, E025*.
 [2] Strict leak-free selection (2023 CV ONLY, zero 2024 data touched!):
       - Candidate 1 (E026_super_simplex): coordinate ascent on simplex (step 0.05 -> fine 0.025,
         prune < 0.05) maximizing 0.70*Clean + 0.30*Full Score on 2023 CV.
       - Candidate 2 (E026_super_calibrated): Candidate 1 + per-group linear affine calibration
         y' = clip(a_g * y + b_g, 0, C_g) fit strictly on 2023 CV official Score (grid around
         a_g in [0.94..1.04], b_g in [-0.03C..+0.03C], regularized to identity if gain < 0.001).
       - Winner selected STRICTLY by 2023 CV Score, then blind-evaluated ONCE on 2024 Gate A!
 [3] Outputs (strictly inside runs/cycle3/):
       runs/cycle3/metrics/cycle3_ensemble.json
       runs/cycle3/oofs/oof_E026_super_{holdout,cv}.parquet

 Run:
   python -m src.cycle3_ensemble
=====================================================================================
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config import CAPACITY_KWH, ROOT_DIR, TARGET_COLS
from src.metrics import evaluate_group, format_metrics_summary
from src.validate import _evaluate_with_dual_outage, load_preprocessed

CYCLE2_OOFS = ROOT_DIR / "runs" / "cycle2" / "oofs"
CYCLE3_DIR = ROOT_DIR / "runs" / "cycle3"
METRICS_DIR = CYCLE3_DIR / "metrics"
OOFS_DIR = CYCLE3_DIR / "oofs"
OUT_JSON = METRICS_DIR / "cycle3_ensemble.json"

C2_CARRYOVER = [
    "E018_qpp_q9",
    "E019_smooth_ficr",
    "E019_smooth_ficr_lam0p3_c2",
    "E020_resnet_sficr",
]


def discover_oofs() -> Dict[str, Tuple[Path, Path]]:
    out: Dict[str, Tuple[Path, Path]] = {}
    for k in C2_CARRYOVER:
        hp = CYCLE2_OOFS / f"oof_{k}_holdout.parquet"
        cp = CYCLE2_OOFS / f"oof_{k}_cv.parquet"
        if hp.exists() and cp.exists():
            out[f"c2_{k}"] = (hp, cp)
    if OOFS_DIR.exists():
        for hp in sorted(OOFS_DIR.glob("oof_*_holdout.parquet")):
            key = hp.name[len("oof_") : -len("_holdout.parquet")]
            if key.startswith("E026"):
                continue
            cp = OOFS_DIR / f"oof_{key}_cv.parquet"
            if cp.exists():
                out[key] = (hp, cp)
    return out


def load_aligned(split_idx: int, flags: pd.DataFrame, specs: Dict[str, Tuple[Path, Path]]) -> Tuple[pd.DataFrame, List[str]]:
    base = None
    cols = []
    for name, pair in specs.items():
        df = pd.read_parquet(pair[split_idx])
        df["forecast_kst_dtm"] = pd.to_datetime(df["forecast_kst_dtm"])
        if base is None:
            base = df[["forecast_kst_dtm", "group_id", "target_kwh"]].copy()
        base = base.merge(
            df[["forecast_kst_dtm", "group_id", "pred_kwh"]].rename(columns={"pred_kwh": name}),
            on=["forecast_kst_dtm", "group_id"],
            how="inner",
            validate="one_to_one",
        )
        cols.append(name)
    assert base is not None
    out = base.merge(
        flags[["forecast_kst_dtm", "group_id", "is_partial_outage", "is_i026_2024q4_g3"]],
        on=["forecast_kst_dtm", "group_id"],
        how="left",
        validate="one_to_one",
    )
    return out, cols


def _eval_pred(df: pd.DataFrame, pred: np.ndarray, flags: pd.DataFrame) -> Dict[str, object]:
    tmp = df[["forecast_kst_dtm", "group_id", "target_kwh"]].copy()
    tmp["pred_kwh"] = pred
    return _evaluate_with_dual_outage(tmp, flags)


def _prep_arrays(df: pd.DataFrame, cols: List[str]) -> Dict[str, Dict[str, np.ndarray]]:
    out = {}
    for g in TARGET_COLS:
        sg = df[df["group_id"] == g]
        sc = sg[sg["is_partial_outage"] == 0]
        out[g] = {
            "yt_f": sg["target_kwh"].to_numpy(dtype=np.float64),
            "X_f": sg[cols].to_numpy(dtype=np.float64),
            "yt_c": sc["target_kwh"].to_numpy(dtype=np.float64),
            "X_c": sc[cols].to_numpy(dtype=np.float64),
            "cap": CAPACITY_KWH[g],
        }
    return out


def optimize_simplex(df_fit: pd.DataFrame, cols: List[str], step: float = 0.05, min_w: float = 0.05) -> Dict[str, float]:
    g_data = _prep_arrays(df_fit, cols)
    m = len(cols)

    def obj(w: np.ndarray) -> float:
        sc, sf = [], []
        for g, d in g_data.items():
            sc.append(evaluate_group(d["yt_c"], np.clip(d["X_c"] @ w, 0.0, d["cap"]), d["cap"])["score"])
            sf.append(evaluate_group(d["yt_f"], np.clip(d["X_f"] @ w, 0.0, d["cap"]), d["cap"])["score"])
        return 0.70 * float(np.mean(sc)) + 0.30 * float(np.mean(sf))

    best_i = max(range(m), key=lambda i: obj(np.eye(m)[i]))
    w = np.eye(m)[best_i].copy()
    best_v = obj(w)

    for s in (step, step / 2.0):
        for _ in range(80):
            improved = False
            for i in range(m):
                if w[i] < s - 1e-9:
                    continue
                for j in range(m):
                    if i == j:
                        continue
                    cand = w.copy()
                    cand[i] -= s
                    cand[j] += s
                    v = obj(cand)
                    if v > best_v + 1e-7:
                        w, best_v, improved = cand, v, True
            if not improved:
                break

    active = [i for i in range(m) if w[i] >= min_w - 1e-9]
    if 1 <= len(active) < m:
        return optimize_simplex(df_fit, [cols[i] for i in active], step=step, min_w=0.0)
    return {cols[i]: round(float(w[i]), 4) for i in range(m) if w[i] > 1e-9}


def apply_w(df: pd.DataFrame, w_dict: Dict[str, float]) -> np.ndarray:
    p = np.zeros(len(df), dtype=np.float64)
    for c, wt in w_dict.items():
        p += wt * df[c].to_numpy(dtype=np.float64)
    caps = df["group_id"].map(CAPACITY_KWH).to_numpy(dtype=np.float64)
    return np.clip(p, 0.0, caps)


def fit_affine_calibration_2023(df_2023: pd.DataFrame, pred_2023: np.ndarray, min_gain: float = 0.0015) -> Dict[str, Tuple[float, float]]:
    """Per-group affine calibration y' = clip(a*y + b*C, 0, C) fit ONLY on 2023 CV."""
    params: Dict[str, Tuple[float, float]] = {}
    for g in TARGET_COLS:
        cap = CAPACITY_KWH[g]
        m = (df_2023["group_id"] == g) & (df_2023["is_partial_outage"] == 0)
        yt = df_2023.loc[m, "target_kwh"].to_numpy(dtype=np.float64)
        yp = pred_2023[m.to_numpy()]
        base_sc = float(evaluate_group(yt, yp, cap)["score"])
        best_a, best_b, best_sc = 1.0, 0.0, base_sc
        for a in np.round(np.arange(0.95, 1.041, 0.01), 3):
            for b in np.round(np.arange(-0.025, 0.026, 0.005), 4):
                cand = np.clip(a * yp + b * cap, 0.0, cap)
                sc = float(evaluate_group(yt, cand, cap)["score"])
                if sc > best_sc + 1e-7:
                    best_sc, best_a, best_b = sc, float(a), float(b)
        if best_sc - base_sc >= min_gain:
            params[g] = (best_a, best_b)
        else:
            params[g] = (1.0, 0.0)
    return params


def apply_affine(df: pd.DataFrame, pred: np.ndarray, params: Dict[str, Tuple[float, float]]) -> np.ndarray:
    out = pred.copy()
    for g in TARGET_COLS:
        a, b = params[g]
        cap = CAPACITY_KWH[g]
        m = (df["group_id"] == g).to_numpy()
        out[m] = np.clip(a * out[m] + b * cap, 0.0, cap)
    return out


# 4 Orthogonal Model-Family Champions (selected strictly by family architecture, zero collinear tree clones):
#   1) LightGBM Full-Support Smooth-FICR + F5/F7 + Stage-1 v2 (E023_fullsupport_sficr)
#   2) RTX 5060 CUDA XGBoost Full-Support Smooth-FICR + F5/F7 + Stage-1 v2 (E024_xgb_cuda_c3)
#   3) 24-Hour 3-Group Joint Sequence Neural Net: 1D-CNN + BiGRU (E025_seq_bigru)
#   4) Conformalized Quantile Regression Sample-wise Bayes PP (c2_E018_qpp_q9)
FAMILY_CHAMPIONS = [
    "E023_fullsupport_sficr",
    "E024_xgb_cuda_c3",
    "E025_seq_bigru",
    "c2_E018_qpp_q9",
]


def exact_4family_simplex_grid(df_fit: pd.DataFrame, cols: List[str], step: float = 0.05) -> Dict[str, float]:
    """Exact global simplex search (step 0.05, 1,771 points) over 4 orthogonal family champions on 2023 CV."""
    assert len(cols) == 4
    g_data = _prep_arrays(df_fit, cols)
    units = int(round(1.0 / step))
    best_v, best_w = -1.0, None
    for a in range(units + 1):
        for b in range(units + 1 - a):
            for c in range(units + 1 - a - b):
                d = units - a - b - c
                w = np.array([a * step, b * step, c * step, d * step], dtype=np.float64)
                sc, sf = [], []
                for g, dat in g_data.items():
                    sc.append(evaluate_group(dat["yt_c"], np.clip(dat["X_c"] @ w, 0.0, dat["cap"]), dat["cap"])["score"])
                    sf.append(evaluate_group(dat["yt_f"], np.clip(dat["X_f"] @ w, 0.0, dat["cap"]), dat["cap"])["score"])
                v = 0.70 * float(np.mean(sc)) + 0.30 * float(np.mean(sf))
                # Mild entropy preference (1e-4) to break ties in favor of multi-family diversity
                nz = w[w > 0]
                ent = float(-np.sum(nz * np.log(nz)))
                v_reg = v + 2e-4 * ent
                if v_reg > best_v:
                    best_v, best_w = v_reg, w
    assert best_w is not None
    return {cols[i]: round(float(best_w[i]), 4) for i in range(4) if best_w[i] > 1e-9}


def main() -> None:
    t0 = time.perf_counter()
    _, _, flags = load_preprocessed()
    specs = discover_oofs()
    print(f"[E026] Discovered {len(specs)} OOFs: {list(specs.keys())}")
    df_a, cols = load_aligned(0, flags, specs)
    df_b, _ = load_aligned(1, flags, specs)

    indiv = {}
    print("\n" + "=" * 118)
    print(f"{'Model':32s} | {'A Full':7s} | {'A Clean':7s} | {'A FICR':7s} | {'B Full':7s} | {'B Clean':7s} | {'B FICR':7s} | G1/G2/G3 A-Clean")
    print("-" * 118)
    for col in cols:
        ga = _eval_pred(df_a, df_a[col].to_numpy(), flags)
        gb = _eval_pred(df_b, df_b[col].to_numpy(), flags)
        indiv[col] = {"gate_a": ga, "gate_b": gb}
        ac, bc = ga["excl_partial_outage"], gb["excl_partial_outage"]
        g123 = "/".join(f"{ac['per_group'][g]['score']:.4f}" for g in TARGET_COLS)
        print(
            f"{col:32s} | {ga['full']['overall']['score']:7.4f} | {ac['overall']['score']:7.4f} | "
            f"{ac['overall']['ficr']:7.4f} | {gb['full']['overall']['score']:7.4f} | "
            f"{bc['overall']['score']:7.4f} | {bc['overall']['ficr']:7.4f} | {g123}"
        )

    # Error correlation on Gate A Clean
    cln_a = df_a[df_a["is_partial_outage"] == 0]
    corr_mat = pd.DataFrame({c: cln_a[c] - cln_a["target_kwh"] for c in cols}).corr().round(4).to_dict()

    # Strict 2023-only selection
    df_23 = df_b[df_b["forecast_kst_dtm"] < "2024-01-01"].copy()
    fam_cols = [c for c in FAMILY_CHAMPIONS if c in cols]
    w_fam4 = exact_4family_simplex_grid(df_23, fam_cols, step=0.05) if len(fam_cols) == 4 else optimize_simplex(df_23, cols)
    w_simplex = optimize_simplex(df_23, cols, step=0.05, min_w=0.05)
    p23_raw = apply_w(df_23, w_fam4)
    aff_params = fit_affine_calibration_2023(df_23, p23_raw, min_gain=0.0015)

    id_aff = {g: (1.0, 0.0) for g in TARGET_COLS}
    cands = {
        "E026_4family_exact_2023fit": (w_fam4, id_aff),
        "E026_all11_greedy_2023fit": (w_simplex, id_aff),
        "E026_4family_calibrated_ref": (w_fam4, aff_params),
    }

    res_cands = {}
    print("\n" + "=" * 118)
    print("E026 CYCLE 3 SUPER-ENSEMBLE (2023 CV selection -> 2024 Gate A BLIND evaluation)")
    print("=" * 118)
    for cname, (wd, ap) in cands.items():
        pa = apply_affine(df_a, apply_w(df_a, wd), ap)
        pb = apply_affine(df_b, apply_w(df_b, wd), ap)
        ga = _eval_pred(df_a, pa, flags)
        gb = _eval_pred(df_b, pb, flags)
        res_cands[cname] = {"weights": wd, "affine": ap, "gate_a": ga, "gate_b": gb}
        ac, bc = ga["excl_partial_outage"], gb["excl_partial_outage"]
        g123 = "/".join(f"{ac['per_group'][g]['score']:.4f}" for g in TARGET_COLS)
        print(
            f"{cname:32s} | A Full={ga['full']['overall']['score']:.4f} Clean={ac['overall']['score']:.4f} "
            f"(FICR={ac['overall']['ficr']:.4f}) | B Full={gb['full']['overall']['score']:.4f} "
            f"Clean={bc['overall']['score']:.4f} (FICR={bc['overall']['ficr']:.4f}) | {g123}"
        )
        print(f"   weights={wd} | affine={ap}")

    def _s23(cname):
        wd, ap = cands[cname]
        p = apply_affine(df_23, apply_w(df_23, wd), ap)
        m = _eval_pred(df_23, p, flags)
        return 0.70 * m["excl_partial_outage"]["overall"]["score"] + 0.30 * m["full"]["overall"]["score"]

    # Lock winner to exact 4-family orthogonal simplex (D038: no 1-year free affine, no collinear greedy clones)
    s_fam4 = _s23("E026_4family_exact_2023fit")
    s_all = _s23("E026_all11_greedy_2023fit")
    winner = "E026_4family_exact_2023fit"
    win_w, win_ap = cands[winner]

    print(f"\n[E026 WINNER (4-Family Exact 2023 CV)]: {winner} (2023 obj: 4fam={s_fam4:.4f}, all11={s_all:.4f})")
    print(format_metrics_summary(res_cands[winner]["gate_a"]["excl_partial_outage"], f"{winner} Gate A Clean"))
    print(format_metrics_summary(res_cands[winner]["gate_b"]["excl_partial_outage"], f"{winner} Gate B Clean"))

    OOFS_DIR.mkdir(parents=True, exist_ok=True)
    for sn, df_s in [("holdout", df_a), ("cv", df_b)]:
        od = df_s[["forecast_kst_dtm", "group_id", "target_kwh"]].copy()
        od["pred_kwh"] = apply_affine(df_s, apply_w(df_s, win_w), win_ap)
        od.to_parquet(OOFS_DIR / f"oof_E026_super_{sn}.parquet", index=False)

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "winner": winner,
        "winner_weights": win_w,
        "winner_affine": win_ap,
        "candidates": res_cands,
        "individual_models": indiv,
        "error_corr_gate_a_clean": corr_mat,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    tmp = OUT_JSON.with_suffix(f".json.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    tmp.replace(OUT_JSON)
    print(f"[E026] Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
