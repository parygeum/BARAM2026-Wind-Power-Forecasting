"""Cycle 4 E031: 5-Family Orthogonal Grand Super-Ensemble (Exact Global Simplex on 2023 CV -> 2024 Blind).

=====================================================================================
WORKFLOW MAP  (D030: read this block first)
=====================================================================================
 Reference baseline: Cycle 3 Final E026_4family_exact_2023fit
                     Gate A Clean 0.6713 (Full 0.6557, FICR 0.4612)
                     Gate B Clean 0.6617 (Full 0.6470, FICR 0.4481)

 [1] Discover & align all Cycle 2/3/4 champion OOFs on Gate A (2024 Holdout) & Gate B (12-Fold CV).
 [2] Strict D038 anti-overfitting protocol (2023 CV ONLY, zero 2024 leakage, no 1-year free affine):
       - Candidate A (E031_5family_exact_2023fit): Exact global simplex grid search (step 0.05)
         over the 5 genuinely orthogonal model families:
           1) CUDA XGBoost Full-Support Smooth-FICR (c3_E024_xgb_cuda_c3)
           2) 24h Sequence Neural Net — BiGRU (c3_E025_seq_bigru)
           3) 24h Global Attention / Physics-E2E Neural Net (best 2023 CV among E027_seq_transformer, E028_end2end_phys_nn)
           4) Oblivious-Tree CatBoost MultiQuantile CQR Bayes PP (E030_cat_mq9_cqr)
           5) LightGBM CQR Bayes PP (E029_lgb_q9_c3 or c2_E018_qpp_q9)
       - Candidate B (E031_all_diverse_2023fit): Exact/fine simplex over top 1 champion per
         distinct paradigm including E023_fullsupport_sficr + E027 + E028 + E030 + E029 + E024 + E025
         (coordinate ascent + prune < 0.05).
       - Winner selected STRICTLY on 2023 CV objective, then blind-evaluated ONCE on 2024 Gate A!
 [3] Outputs (strictly inside runs/cycle4/):
       runs/cycle4/metrics/cycle4_ensemble.json
       runs/cycle4/oofs/oof_E031_grand_{holdout,cv}.parquet

 Run:
   python -m src.cycle4_ensemble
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

C2_OOFS = ROOT_DIR / "runs" / "cycle2" / "oofs"
C3_OOFS = ROOT_DIR / "runs" / "cycle3" / "oofs"
CYCLE4_DIR = ROOT_DIR / "runs" / "cycle4"
METRICS_DIR = CYCLE4_DIR / "metrics"
OOFS_DIR = CYCLE4_DIR / "oofs"
OUT_JSON = METRICS_DIR / "cycle4_ensemble.json"

CARRYOVER = [
    ("c2_E018_qpp_q9", C2_OOFS / "oof_E018_qpp_q9_holdout.parquet", C2_OOFS / "oof_E018_qpp_q9_cv.parquet"),
    ("c3_E023_fullsupport_sficr", C3_OOFS / "oof_E023_fullsupport_sficr_holdout.parquet", C3_OOFS / "oof_E023_fullsupport_sficr_cv.parquet"),
    ("c3_E024_xgb_cuda_c3", C3_OOFS / "oof_E024_xgb_cuda_c3_holdout.parquet", C3_OOFS / "oof_E024_xgb_cuda_c3_cv.parquet"),
    ("c3_E025_seq_bigru", C3_OOFS / "oof_E025_seq_bigru_holdout.parquet", C3_OOFS / "oof_E025_seq_bigru_cv.parquet"),
]


def discover_oofs() -> Dict[str, Tuple[Path, Path]]:
    out: Dict[str, Tuple[Path, Path]] = {}
    for name, hp, cp in CARRYOVER:
        if hp.exists() and cp.exists():
            out[name] = (hp, cp)
    if OOFS_DIR.exists():
        for hp in sorted(OOFS_DIR.glob("oof_*_holdout.parquet")):
            key = hp.name[len("oof_") : -len("_holdout.parquet")]
            if key.startswith("E031"):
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


def _obj_eval(g_data: Dict[str, Dict[str, np.ndarray]], w: np.ndarray, ent_reg: float = 2e-4) -> float:
    sc, sf = [], []
    for g, d in g_data.items():
        sc.append(evaluate_group(d["yt_c"], np.clip(d["X_c"] @ w, 0.0, d["cap"]), d["cap"])["score"])
        sf.append(evaluate_group(d["yt_f"], np.clip(d["X_f"] @ w, 0.0, d["cap"]), d["cap"])["score"])
    v = 0.70 * float(np.mean(sc)) + 0.30 * float(np.mean(sf))
    nz = w[w > 1e-12]
    ent = float(-np.sum(nz * np.log(nz))) if len(nz) else 0.0
    return v + ent_reg * ent


def exact_5family_simplex_grid(df_fit: pd.DataFrame, cols: List[str], step: float = 0.05) -> Dict[str, float]:
    """Exact global simplex search (step 0.05 or 0.10) over 5 orthogonal families on 2023 CV."""
    assert len(cols) == 5
    g_data = _prep_arrays(df_fit, cols)
    # Coarse exact search at step 0.10 (1,001 points), then local 0.05 refinement around top-10!
    u10 = 10
    top = []
    for a in range(u10 + 1):
        for b in range(u10 + 1 - a):
            for c in range(u10 + 1 - a - b):
                for d in range(u10 + 1 - a - b - c):
                    e = u10 - a - b - c - d
                    w = np.array([a, b, c, d, e], dtype=np.float64) * 0.10
                    v = _obj_eval(g_data, w)
                    top.append((v, w))
    top.sort(key=lambda x: -x[0])

    best_v, best_w = top[0]
    for _, w0 in top[:10]:
        w = w0.copy()
        v = _obj_eval(g_data, w)
        for _ in range(40):
            imp = False
            for i in range(5):
                if w[i] < step - 1e-9:
                    continue
                for j in range(5):
                    if i == j:
                        continue
                    cand = w.copy()
                    cand[i] -= step
                    cand[j] += step
                    vc = _obj_eval(g_data, cand)
                    if vc > v + 1e-7:
                        w, v, imp = cand, vc, True
            if not imp:
                break
        if v > best_v:
            best_v, best_w = v, w
    return {cols[i]: round(float(best_w[i]), 4) for i in range(5) if best_w[i] > 1e-9}


def multi_start_simplex(df_fit: pd.DataFrame, cols: List[str], step: float = 0.05, min_w: float = 0.05) -> Dict[str, float]:
    """Multi-start coordinate ascent over all orthogonal paradigms (avoids single-start local minima)."""
    g_data = _prep_arrays(df_fit, cols)
    m = len(cols)
    starts = [np.ones(m, dtype=np.float64) / m] + [np.eye(m)[i] for i in range(m)]
    # Quantize uniform start to multiples of step
    best_v, best_w = -1.0, None
    for s0 in starts:
        w = np.round(s0 / step) * step
        diff = round((1.0 - w.sum()) / step)
        if diff != 0:
            w[0] += diff * step
        w = np.maximum(w, 0.0)
        w /= w.sum()
        v = _obj_eval(g_data, w)
        for _ in range(80):
            imp = False
            for i in range(m):
                if w[i] < step - 1e-9:
                    continue
                for j in range(m):
                    if i == j:
                        continue
                    cand = w.copy()
                    cand[i] -= step
                    cand[j] += step
                    vc = _obj_eval(g_data, cand)
                    if vc > v + 1e-7:
                        w, v, imp = cand, vc, True
            if not imp:
                break
        if v > best_v:
            best_v, best_w = v, w
    assert best_w is not None
    active = [i for i in range(m) if best_w[i] >= min_w - 1e-9]
    if 1 <= len(active) < m:
        return multi_start_simplex(df_fit, [cols[i] for i in active], step=step, min_w=0.0)
    return {cols[i]: round(float(best_w[i]), 4) for i in range(m) if best_w[i] > 1e-9}


def apply_w(df: pd.DataFrame, w_dict: Dict[str, float]) -> np.ndarray:
    p = np.zeros(len(df), dtype=np.float64)
    for c, wt in w_dict.items():
        p += wt * df[c].to_numpy(dtype=np.float64)
    caps = df["group_id"].map(CAPACITY_KWH).to_numpy(dtype=np.float64)
    return np.clip(p, 0.0, caps)


def main() -> None:
    t0 = time.perf_counter()
    _, _, flags = load_preprocessed()
    specs = discover_oofs()
    print(f"[E031] Discovered {len(specs)} OOFs: {list(specs.keys())}")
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

    cln_a = df_a[df_a["is_partial_outage"] == 0]
    corr_mat = pd.DataFrame({c: cln_a[c] - cln_a["target_kwh"] for c in cols}).corr().round(4).to_dict()

    # Strict 2023-only selection
    df_23 = df_b[df_b["forecast_kst_dtm"] < "2024-01-01"].copy()

    def _s23_raw(wd: Dict[str, float]) -> float:
        p = apply_w(df_23, wd)
        m = _eval_pred(df_23, p, flags)
        return 0.70 * m["excl_partial_outage"]["overall"]["score"] + 0.30 * m["full"]["overall"]["score"]

    # Pick 5 orthogonal family representatives (strictly by architecture + 2023 CV when multiple in same sub-family)
    nn_new = [c for c in ("E027_seq_transformer", "E028_end2end_phys_nn") if c in cols]
    best_nn_new = max(nn_new, key=lambda c: _s23_raw({c: 1.0})) if nn_new else None
    cat_cqr = [c for c in cols if c.startswith("E030_cat")]
    best_cat = max(cat_cqr, key=lambda c: _s23_raw({c: 1.0})) if cat_cqr else None
    lgb_cqr = "E029_lgb_q9_c3" if "E029_lgb_q9_c3" in cols else "c2_E018_qpp_q9"

    fam5 = [c for c in ["c3_E024_xgb_cuda_c3", "c3_E025_seq_bigru", best_nn_new, best_cat, lgb_cqr] if c and c in cols]
    cands: Dict[str, Dict[str, float]] = {}
    if len(fam5) == 5:
        cands["E031_5family_exact_2023fit"] = exact_5family_simplex_grid(df_23, fam5, step=0.05)
    cands["E031_all_diverse_2023fit"] = multi_start_simplex(df_23, cols, step=0.05, min_w=0.05)

    res_cands = {}
    print("\n" + "=" * 118)
    print("E031 CYCLE 4 GRAND SUPER-ENSEMBLE (2023 CV selection -> 2024 Gate A BLIND evaluation)")
    print("=" * 118)
    for cname, wd in cands.items():
        pa = apply_w(df_a, wd)
        pb = apply_w(df_b, wd)
        ga = _eval_pred(df_a, pa, flags)
        gb = _eval_pred(df_b, pb, flags)
        s23 = _s23_raw(wd)
        res_cands[cname] = {"weights": wd, "score_2023_obj": round(s23, 5), "gate_a": ga, "gate_b": gb}
        ac, bc = ga["excl_partial_outage"], gb["excl_partial_outage"]
        g123 = "/".join(f"{ac['per_group'][g]['score']:.4f}" for g in TARGET_COLS)
        print(
            f"{cname:32s} | 2023={s23:.4f} | A Full={ga['full']['overall']['score']:.4f} Clean={ac['overall']['score']:.4f} "
            f"(FICR={ac['overall']['ficr']:.4f}) | B Full={gb['full']['overall']['score']:.4f} "
            f"Clean={bc['overall']['score']:.4f} (FICR={bc['overall']['ficr']:.4f}) | {g123}"
        )
        print(f"   weights={wd}")

    winner = max(cands.keys(), key=lambda k: res_cands[k]["score_2023_obj"])
    win_w = cands[winner]
    print(f"\n[E031 WINNER (strictly on 2023 CV)]: {winner}")
    print(format_metrics_summary(res_cands[winner]["gate_a"]["excl_partial_outage"], f"{winner} Gate A Clean"))
    print(format_metrics_summary(res_cands[winner]["gate_b"]["excl_partial_outage"], f"{winner} Gate B Clean"))

    OOFS_DIR.mkdir(parents=True, exist_ok=True)
    for sn, df_s in [("holdout", df_a), ("cv", df_b)]:
        od = df_s[["forecast_kst_dtm", "group_id", "target_kwh"]].copy()
        od["pred_kwh"] = apply_w(df_s, win_w)
        od.to_parquet(OOFS_DIR / f"oof_E031_grand_{sn}.parquet", index=False)

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "winner": winner,
        "winner_weights": win_w,
        "fam5_cols": fam5,
        "candidates": res_cands,
        "individual_models": indiv,
        "error_corr_gate_a_clean": corr_mat,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    tmp = OUT_JSON.with_suffix(f".json.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    tmp.replace(OUT_JSON)
    print(f"[E031] Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
