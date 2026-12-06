"""Cycle 2 E020: Non-tree Neural Diversity — PyTorch Tabular ResNet / MLP on E-res Residual (spec §4.4).

=====================================================================================
WORKFLOW MAP  (D030: read this block first)
=====================================================================================
 Reference baseline: E014_eres_f346 (single) & E016 (ensemble contribution)
 Single change (D009): Replace stage-2 GBDT with PyTorch Tabular ResNet (or MLP)
                       predicting capacity-normalized E-res residual r_i = (y_i - base_kwh_i) / C_g.

 [A] Preprocessing (strictly fit on outer train_df ONLY; val_df transform ONLY)
       1. Unify GFS cloud cover columns (0-100%) to 0-1 (D015, required for NN).
       2. Replace inf with NaN; compute train-fold medians; add binary missingness indicators
          only for numeric columns that have any NaN in train_df.
       3. QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=42)
          fit on train_df ONLY, clipped to [-5.0, 5.0].
       4. Group ID mapped to {0, 1, 2} -> nn.Embedding(3, 4).

 [B] Architecture
       TabularResNet (default):
         Linear(d_in + 4, 256)
         -> 3 x [BatchNorm1d(256) -> ReLU -> Linear(256, 512) -> Dropout(0.15)
                 -> Linear(512, 256) + residual skip]
         -> BatchNorm1d(256) -> ReLU -> Linear(256, 1)
       TabularMLP (--arch mlp):
         Linear(d_in + 4, 512) -> BN -> ReLU -> Dropout(0.15) -> 256 -> 128 -> 1.

 [C] Loss & Training
       - --loss smooth_l1 (default): weighted SmoothL1Loss(beta=0.01) on r_hat vs r_true.
       - --loss smooth_ficr: src.smooth_ficr.smooth_ficr_torch_loss on base_kwh + C_g*r_hat
         with annealed temperature s: 0.02 -> 0.01 -> 0.005 across epoch thirds.
       - AdamW(lr=2e-3, weight_decay=1e-4), OneCycleLR, batch_size=512.
       - Epoch selection (zero leakage): hold out last 2 months of outer train_df (+-48h purge),
         select best_epoch in [10..max_epochs] by official group Score, then refit on FULL
         outer train_df for exact fixed best_epoch across seeds.

 [D] Outputs
       runs/cycle2/metrics/cycle2_experiments.json (atomic merge-write)
       runs/cycle2/oofs/oof_{key}_{holdout,cv}.parquet

 Run:
   python -m src.cycle2_neural --selftest
   python -m src.cycle2_neural --smoke
   python -m src.cycle2_neural --loss smooth_l1 --seeds 42,2024,2026 --max-epochs 30
   python -m src.cycle2_neural --loss smooth_ficr --seeds 42,2024,2026 --max-epochs 30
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
import torch
import torch.nn as nn
from sklearn.preprocessing import QuantileTransformer

from src.config import ARTIFACTS_DIR, CAPACITY_KWH, ROOT_DIR, TARGET_COLS
from src.metrics import evaluate_group
from src.smooth_ficr import LAMBDA_DEFAULT, S_SCHEDULE, compute_omegas, smooth_ficr_torch_loss, temperature

CYCLE2_DIR = ROOT_DIR / "runs" / "cycle2"
METRICS_DIR = CYCLE2_DIR / "metrics"
OOFS_DIR = CYCLE2_DIR / "oofs"
RESULT_JSON_PATH = METRICS_DIR / "cycle2_experiments.json"
GROUP_TO_IDX = {g: i for i, g in enumerate(TARGET_COLS)}
GFS_CLOUD_TOKENS = ("_lcc_", "_mcc_", "_hcc_", "_tcc_")


def _is_gfs_cloud_col(col: str) -> bool:
    return col.startswith("gfs_") and any(tok in col for tok in GFS_CLOUD_TOKENS)


class NeuralTabularPreprocessor:
    """Fold-safe numeric preprocessor for Tabular ResNet/MLP (D015 cloud scaling + QT)."""

    def __init__(self, feature_cols: Sequence[str], random_state: int = 42) -> None:
        self.feature_cols = [c for c in feature_cols if c != "group_id"]
        self.random_state = int(random_state)
        self.medians_: Optional[np.ndarray] = None
        self.miss_idx_: Optional[np.ndarray] = None
        self.qt_: Optional[QuantileTransformer] = None
        self.gfs_cloud_mask_: Optional[np.ndarray] = None

    def _extract_raw(self, df: pd.DataFrame) -> np.ndarray:
        arr = df[self.feature_cols].to_numpy(dtype=np.float64, copy=True)
        arr[~np.isfinite(arr)] = np.nan
        if self.gfs_cloud_mask_ is None:
            self.gfs_cloud_mask_ = np.array([_is_gfs_cloud_col(c) for c in self.feature_cols], dtype=bool)
        if self.gfs_cloud_mask_.any():
            arr[:, self.gfs_cloud_mask_] = np.clip(arr[:, self.gfs_cloud_mask_] / 100.0, 0.0, 1.0)
        return arr

    def fit(self, train_df: pd.DataFrame) -> "NeuralTabularPreprocessor":
        raw = self._extract_raw(train_df)
        self.medians_ = np.nanmedian(raw, axis=0)
        self.medians_ = np.where(np.isfinite(self.medians_), self.medians_, 0.0)
        nan_mask = np.isnan(raw)
        self.miss_idx_ = np.where(nan_mask.any(axis=0))[0]
        filled = np.where(nan_mask, self.medians_[None, :], raw)
        n_q = min(1000, max(10, len(train_df)))
        self.qt_ = QuantileTransformer(
            output_distribution="normal",
            n_quantiles=n_q,
            subsample=min(100_000, len(train_df)),
            random_state=self.random_state,
        )
        self.qt_.fit(filled)
        return self

    def transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        assert self.qt_ is not None and self.medians_ is not None and self.miss_idx_ is not None
        raw = self._extract_raw(df)
        nan_mask = np.isnan(raw)
        filled = np.where(nan_mask, self.medians_[None, :], raw)
        x_num = np.clip(self.qt_.transform(filled), -5.0, 5.0).astype(np.float32)
        if len(self.miss_idx_) > 0:
            x_miss = nan_mask[:, self.miss_idx_].astype(np.float32)
            x_num = np.concatenate([x_num, x_miss], axis=1)
        g_idx = df["group_id"].map(GROUP_TO_IDX).to_numpy(dtype=np.int64)
        return x_num, g_idx


class ResBlock(nn.Module):
    def __init__(self, dim: int = 256, hidden: int = 512, dropout: float = 0.15) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.BatchNorm1d(dim),
            nn.ReLU(),
            nn.Linear(dim, hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class TabularResNet(nn.Module):
    def __init__(self, d_num: int, n_groups: int = 3, emb_dim: int = 4, dim: int = 256,
                 hidden: int = 512, n_blocks: int = 3, dropout: float = 0.15) -> None:
        super().__init__()
        self.emb = nn.Embedding(n_groups, emb_dim)
        self.in_proj = nn.Linear(d_num + emb_dim, dim)
        self.blocks = nn.ModuleList([ResBlock(dim, hidden, dropout) for _ in range(n_blocks)])
        self.head = nn.Sequential(nn.BatchNorm1d(dim), nn.ReLU(), nn.Linear(dim, 1))

    def forward(self, x_num: torch.Tensor, g_idx: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(torch.cat([x_num, self.emb(g_idx)], dim=1))
        for blk in self.blocks:
            h = blk(h)
        return self.head(h).squeeze(-1)


class TabularMLP(nn.Module):
    def __init__(self, d_num: int, n_groups: int = 3, emb_dim: int = 4, dropout: float = 0.15) -> None:
        super().__init__()
        self.emb = nn.Embedding(n_groups, emb_dim)
        self.net = nn.Sequential(
            nn.Linear(d_num + emb_dim, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, x_num: torch.Tensor, g_idx: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x_num, self.emb(g_idx)], dim=1)).squeeze(-1)


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _build_model(arch: str, d_num: int) -> nn.Module:
    if arch == "mlp":
        return TabularMLP(d_num)
    return TabularResNet(d_num)


def _train_single_model(
    x_tr: np.ndarray,
    g_tr: np.ndarray,
    y_tr: np.ndarray,
    base_tr: np.ndarray,
    cap_tr: np.ndarray,
    w_tr: np.ndarray,
    wN_tr: np.ndarray,
    wF_tr: np.ndarray,
    arch: str,
    loss_type: str,
    epochs: int,
    seed: int,
    batch_size: int = 512,
    lr: float = 2e-3,
    lam: float = LAMBDA_DEFAULT,
    eval_cb=None,
) -> Tuple[nn.Module, Dict[int, float]]:
    _set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _build_model(arch, x_tr.shape[1]).to(device)

    n = len(x_tr)
    r_tr = ((y_tr - base_tr) / cap_tr).astype(np.float32)

    X_t = torch.from_numpy(x_tr).to(device)
    G_t = torch.from_numpy(np.ascontiguousarray(g_tr)).to(device)
    R_t = torch.from_numpy(r_tr).to(device)
    Y_t = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    B_t = torch.from_numpy(base_tr.astype(np.float32)).to(device)
    C_t = torch.from_numpy(cap_tr.astype(np.float32)).to(device)
    W_t = torch.from_numpy(w_tr.astype(np.float32)).to(device)
    WN_t = torch.from_numpy(wN_tr.astype(np.float32)).to(device)
    WF_t = torch.from_numpy(wF_tr.astype(np.float32)).to(device)

    steps_per_epoch = max(1, (n + batch_size - 1) // batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, epochs=max(1, epochs), steps_per_epoch=steps_per_epoch, pct_start=0.2
    )
    huber = nn.SmoothL1Loss(beta=0.01, reduction="none")

    rng = np.random.default_rng(seed)
    history: Dict[int, float] = {}

    for ep in range(epochs):
        model.train()
        perm = rng.permutation(n)
        s_ep = temperature(ep, epochs, S_SCHEDULE)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            if len(idx) < 4:
                continue  # BatchNorm1d safety on tiny tail batch
            idx_t = torch.from_numpy(idx).to(device)
            opt.zero_grad(set_to_none=True)
            r_hat = model(X_t[idx_t], G_t[idx_t])
            if loss_type == "smooth_ficr":
                p_hat = B_t[idx_t] + C_t[idx_t] * r_hat
                loss = smooth_ficr_torch_loss(
                    p_hat, Y_t[idx_t], C_t[idx_t],
                    omega_n=WN_t[idx_t], omega_f=WF_t[idx_t],
                    lam=lam, s=s_ep, reduction="mean",
                )
            else:
                loss = (huber(r_hat, R_t[idx_t]) * W_t[idx_t]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
        if eval_cb is not None and ((ep + 1) % 5 == 0 or (ep + 1) == epochs):
            history[ep + 1] = float(eval_cb(model, device))

    return model, history


@torch.no_grad()
def _predict_model(model: nn.Module, x_va: np.ndarray, g_va: np.ndarray, base_va: np.ndarray,
                   cap_va: np.ndarray, device: torch.device, batch_size: int = 2048) -> np.ndarray:
    model.eval()
    preds = np.empty(len(x_va), dtype=np.float64)
    for start in range(0, len(x_va), batch_size):
        end = min(start + batch_size, len(x_va))
        xb = torch.from_numpy(x_va[start:end]).to(device)
        gb = torch.from_numpy(g_va[start:end]).to(device)
        r_hat = model(xb, gb).detach().cpu().numpy().astype(np.float64)
        preds[start:end] = base_va[start:end] + cap_va[start:end] * r_hat
    return np.clip(preds, 0.0, cap_va)


def _official_mean_score(group_ids: np.ndarray, y: np.ndarray, pred: np.ndarray) -> float:
    scores = [
        evaluate_group(y[group_ids == g], pred[group_ids == g], CAPACITY_KWH[g])["score"]
        for g in TARGET_COLS
        if (group_ids == g).any()
    ]
    return float(np.mean(scores))


def run_selftest() -> Dict[str, object]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(7)
    n = 256
    df = pd.DataFrame({
        "group_id": np.random.choice(TARGET_COLS, size=n),
        "f1": rng.normal(size=n),
        "gfs_lowCloudLayer_0_lcc_near": rng.uniform(0, 100, size=n),
        "f_miss": np.where(rng.uniform(size=n) < 0.1, np.nan, rng.normal(size=n)),
    })
    prep = NeuralTabularPreprocessor(["group_id", "f1", "gfs_lowCloudLayer_0_lcc_near", "f_miss"]).fit(df)
    x, g = prep.transform(df)
    assert x.shape[1] == 4, f"expected 3 num + 1 miss indicator, got {x.shape[1]}"
    assert np.isfinite(x).all()

    y = rng.uniform(5000, 18000, size=n)
    base = y + rng.normal(0, 1000, size=n)
    cap = np.array([CAPACITY_KWH[k] for k in df["group_id"]])
    w = np.ones(n)
    wN, wF = compute_omegas(y, df["group_id"].to_numpy(), w)

    # Determinism check
    m1, _ = _train_single_model(x, g, y, base, cap, w, wN, wF, "resnet", "smooth_l1", 2, seed=42, batch_size=64)
    m2, _ = _train_single_model(x, g, y, base, cap, w, wN, wF, "resnet", "smooth_l1", 2, seed=42, batch_size=64)
    dev = next(m1.parameters()).device
    p1 = _predict_model(m1, x, g, base, cap, dev)
    p2 = _predict_model(m2, x, g, base, cap, dev)
    assert np.max(np.abs(p1 - p2)) < 1e-4, "Determinism check failed"

    # Smooth-FICR loss path check
    m3, _ = _train_single_model(x, g, y, base, cap, w, wN, wF, "resnet", "smooth_ficr", 2, seed=42, batch_size=64)
    p3 = _predict_model(m3, x, g, base, cap, dev)
    assert np.isfinite(p3).all()

    dt = time.perf_counter() - t0
    print(f"[selftest] PASS in {dt:.2f}s | device={dev} | det_diff={float(np.max(np.abs(p1-p2))):.2e}")
    return {"device": str(dev), "det_diff": float(np.max(np.abs(p1 - p2)))}


def make_fp_e020(ctx, use_physics: bool, arch: str, loss_type: str, max_epochs: int,
                 lam: float = LAMBDA_DEFAULT, fixed_epochs: Optional[int] = None):
    from src.stage3_batch2 import _finalize, _group_weights, _outage_mask
    from src.stage4_experiments import EresSpec, _eres_prepare

    spec = EresSpec(use_physics=use_physics, add_f346=True, backend="lgb")
    fold_diag = ctx.diag.setdefault("neural", [])

    def fit_predict(train_df: pd.DataFrame, val_df: pd.DataFrame) -> np.ndarray:
        fd = _eres_prepare(ctx, train_df, val_df, spec)
        b = ctx.bctx
        tr = fd.tr
        va = fd.va

        # 1) Select best_epoch strictly inside outer train fold (last 2 months +-48h purge)
        if fixed_epochs is not None:
            best_epoch = int(fixed_epochs)
            ep_hist: Dict[int, float] = {}
        else:
            dt_all = pd.to_datetime(tr["forecast_kst_dtm"])
            max_dt = dt_all.max()
            val_start = max_dt - pd.Timedelta(days=60)
            purge_start = val_start - pd.Timedelta(hours=48)
            in_tr_m = dt_all < purge_start
            in_va_m = dt_all >= val_start
            if int(in_tr_m.sum()) < 2000 or int(in_va_m.sum()) < 500:
                best_epoch = max(15, max_epochs // 2)
                ep_hist = {}
            else:
                in_tr = tr.loc[in_tr_m]
                in_va = tr.loc[in_va_m]
                prep_in = NeuralTabularPreprocessor(fd.feats2).fit(in_tr)
                x_it, g_it = prep_in.transform(in_tr)
                x_iv, g_iv = prep_in.transform(in_va)
                y_it = in_tr["target_kwh"].to_numpy(dtype=np.float64)
                b_it = in_tr["base_kwh"].to_numpy(dtype=np.float64)
                gid_it = in_tr["group_id"].to_numpy()
                c_it = np.array([CAPACITY_KWH[g] for g in gid_it], dtype=np.float64)
                w_it = _group_weights(gid_it)
                wN_it, wF_it = compute_omegas(y_it, gid_it, w_it)

                y_iv = in_va["target_kwh"].to_numpy(dtype=np.float64)
                b_iv = in_va["base_kwh"].to_numpy(dtype=np.float64)
                gid_iv = in_va["group_id"].to_numpy()
                c_iv = np.array([CAPACITY_KWH[g] for g in gid_iv], dtype=np.float64)
                valid_iv = np.isfinite(y_iv) & ~_outage_mask(in_va, b.outage_flags)

                def _cb(m, dev):
                    p = _predict_model(m, x_iv, g_iv, b_iv, c_iv, dev)
                    return _official_mean_score(gid_iv[valid_iv], y_iv[valid_iv], p[valid_iv])

                _, ep_hist = _train_single_model(
                    x_it, g_it, y_it, b_it, c_it, w_it, wN_it, wF_it,
                    arch=arch, loss_type=loss_type, epochs=max_epochs,
                    seed=ctx.seeds[0], lam=lam, eval_cb=_cb,
                )
                valid_eps = {e: s for e, s in ep_hist.items() if e >= 10}
                best_epoch = max(valid_eps, key=lambda e: valid_eps[e]) if valid_eps else max_epochs

        # 2) Refit on full outer train fold for exact fixed best_epoch across seeds
        prep = NeuralTabularPreprocessor(fd.feats2).fit(tr)
        x_tr, g_tr = prep.transform(tr)
        x_va, g_va = prep.transform(va)
        y_tr = tr["target_kwh"].to_numpy(dtype=np.float64)
        b_tr = tr["base_kwh"].to_numpy(dtype=np.float64)
        gid_tr = tr["group_id"].to_numpy()
        c_tr = np.array([CAPACITY_KWH[g] for g in gid_tr], dtype=np.float64)
        w_tr = _group_weights(gid_tr)
        wN_tr, wF_tr = compute_omegas(y_tr, gid_tr, w_tr)

        b_va = va["base_kwh"].to_numpy(dtype=np.float64)
        gid_va = va["group_id"].to_numpy()
        c_va = np.array([CAPACITY_KWH[g] for g in gid_va], dtype=np.float64)

        preds = []
        for seed in ctx.seeds:
            m, _ = _train_single_model(
                x_tr, g_tr, y_tr, b_tr, c_tr, w_tr, wN_tr, wF_tr,
                arch=arch, loss_type=loss_type, epochs=best_epoch, seed=seed, lam=lam,
            )
            dev = next(m.parameters()).device
            preds.append(_predict_model(m, x_va, g_va, b_va, c_va, dev))
        out = np.mean(preds, axis=0)
        fold_diag.append({"n_val": int(len(out)), "best_epoch": int(best_epoch), "ep_hist": ep_hist})
        print(f"[E020] fold#{len(fold_diag)} arch={arch} loss={loss_type} best_ep={best_epoch}", flush=True)
        return _finalize(out, va)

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
    data["meta"].setdefault("E020", {}).update(meta)
    tmp = RESULT_JSON_PATH.with_suffix(f".json.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    tmp.replace(RESULT_JSON_PATH)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--arch", choices=["resnet", "mlp"], default="resnet")
    ap.add_argument("--loss", choices=["smooth_l1", "smooth_ficr"], default="smooth_l1")
    ap.add_argument("--seeds", type=str, default="42,2024,2026")
    ap.add_argument("--max-epochs", type=int, default=30)
    ap.add_argument("--lam", type=float, default=LAMBDA_DEFAULT)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    st = run_selftest()
    if args.selftest:
        return

    from src.stage3_batch2 import CLEAN, run_gate_a_only
    from src.stage4_experiments import _build_stage4_context
    from src.validate import run_dual_gate_experiment

    seeds = tuple(int(s) for s in args.seeds.split(",") if s.strip())
    loss_tag = "l1" if args.loss == "smooth_l1" else "sficr"
    key = f"E020_{args.arch}_{loss_tag}"

    if not args.smoke and not args.force:
        if key in _load_json(RESULT_JSON_PATH)["experiments"]:
            print(f"[skip] {key} already in {RESULT_JSON_PATH}")
            return

    ctx = _build_stage4_context(seeds[:1] if args.smoke else seeds, rebuild_base=False)
    fp = make_fp_e020(
        ctx, use_physics=True, arch=args.arch, loss_type=args.loss,
        max_epochs=5 if args.smoke else args.max_epochs,
        lam=args.lam, fixed_epochs=5 if args.smoke else None,
    )

    t0 = time.perf_counter()
    if args.smoke:
        ga = run_gate_a_only(ctx.bctx.base, ctx.bctx.outage_flags, fp, f"{key} [SMOKE]")
        print(
            f"[SMOKE done] {key} in {time.perf_counter()-t0:.1f}s | "
            f"Gate A Full={ga['full']['overall']['score']:.4f} "
            f"Clean={ga[CLEAN]['overall']['score']:.4f}"
        )
        return

    res = run_dual_gate_experiment(ctx.bctx.base, ctx.bctx.outage_flags, fp, key)
    dt = time.perf_counter() - t0
    OOFS_DIR.mkdir(parents=True, exist_ok=True)
    res["holdout_pred"].to_parquet(OOFS_DIR / f"oof_{key}_holdout.parquet", index=False)
    res["cv_oof"].to_parquet(OOFS_DIR / f"oof_{key}_cv.parquet", index=False)

    rec = {
        "name": key,
        "gate_a": res["gate_a"],
        "gate_b": res["gate_b"],
        "elapsed_sec": round(dt, 1),
        "config": {"arch": args.arch, "loss": args.loss, "seeds": list(seeds), "max_epochs": args.max_epochs},
        "diag": ctx.diag.get("neural", []),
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
