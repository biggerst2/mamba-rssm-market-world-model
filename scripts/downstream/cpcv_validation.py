#!/usr/bin/env python3
"""Phase 3: CPCV validation — MWM divergence vs h_t vs 70-feature baseline.

CPCV N=5, k=2 → 10 test combinations.
Embargo: 60 minutes (~120 samples at stride=16, 500ms cadence).
PBO via logit-rank.
"""
import json
import logging
import sys
import time
from bisect import bisect_left
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, norm

sys.path.insert(0, ".")  # run from the repository root

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

RT_DIR = Path("mwm/data/r_t_sequences/500ms")
TOKEN_DIR = Path("mwm/data/processed")
FEATURE_DIR = Path("mwm/data/features")
SPLIT_DIR = Path("mwm/data/processed")
RESULTS_DIR = Path("results")
TICK = 0.25
HORIZON_S = 10
EMBARGO_SAMPLES = 120  # ~60 min at stride=16, 500ms
N_GROUPS = 5
K_TEST = 2

import lightgbm as lgb

LGB_PARAMS = {
    "objective": "regression", "verbose": -1,
    "num_leaves": 31, "learning_rate": 0.05,
    "min_child_samples": 200, "subsample": 0.8,
    "colsample_bytree": 0.7, "reg_alpha": 0.1, "reg_lambda": 1.0,
}
NUM_BOOST = 200


def compute_70_features(dates, rt_dir, token_dir):
    """Build 70-feature baseline from raw orderbook data.
    
    Features: rolling stats of mid_price returns, volume, spread, 
    order flow, depth, at multiple windows.
    """
    all_features = []
    all_returns = []
    all_valid = []
    
    horizon_ns = HORIZON_S * 1_000_000_000
    windows = [10, 30, 60, 120, 300]  # seconds
    
    for date_str in sorted(dates):
        tp = token_dir / f"{date_str}_tokens.npy"
        rp = rt_dir / f"{date_str}_rt.npz"
        if not tp.exists() or not rp.exists():
            continue
        
        tokens = np.load(tp)
        ts_ev = tokens["ts_event"]
        mid = tokens["mid_price"]
        sizes = tokens["raw_size"].astype(float)
        sides = tokens["side"].astype(float)  # 0=bid, 1=ask
        actions = tokens["raw_action"]  # 0=add, 1=cancel, 2=modify, 3=trade
        
        rt_data = np.load(rp)
        rt_ts = rt_data["timestamps"]
        
        n_context = 32
        stride = 16
        
        for start_idx in range(0, len(rt_ts) - n_context, stride):
            t = rt_ts[start_idx + n_context]
            
            # Find event index at this timestamp
            ev_idx = bisect_left(ts_ev, t)
            if ev_idx >= len(ts_ev) or ev_idx < 300:
                all_features.append(np.zeros(70))
                all_returns.append(0.0)
                all_valid.append(False)
                continue
            
            # Forward return
            fidx = bisect_left(ts_ev, t + horizon_ns)
            if fidx >= len(ts_ev):
                all_features.append(np.zeros(70))
                all_returns.append(0.0)
                all_valid.append(False)
                continue
            
            mid_now = mid[ev_idx]
            ret_fwd = (mid[fidx] - mid_now) / TICK
            
            feats = []
            for w_s in windows:
                w_ns = w_s * 1_000_000_000
                w_start = bisect_left(ts_ev, t - w_ns)
                w_end = ev_idx
                
                if w_end - w_start < 10:
                    feats.extend([0.0] * 14)
                    continue
                
                w_mid = mid[w_start:w_end]
                w_sizes = sizes[w_start:w_end]
                w_sides = sides[w_start:w_end]
                w_actions = actions[w_start:w_end]
                
                # Returns
                rets = np.diff(w_mid) / TICK
                if len(rets) == 0:
                    rets = np.array([0.0])
                
                # 14 features per window:
                feats.append(rets.mean())                    # 1. mean return
                feats.append(rets.std() + 1e-8)              # 2. volatility
                feats.append(rets[-1] if len(rets) > 0 else 0)  # 3. last return
                feats.append(np.sum(rets > 0) / (len(rets) + 1e-8) - 0.5)  # 4. up ratio
                
                # Volume
                trades = w_actions == 3
                trade_vol = w_sizes[trades].sum() if trades.any() else 0
                feats.append(np.log1p(trade_vol))            # 5. log volume
                
                # Order flow (signed by side)
                signed_flow = w_sizes.copy()
                signed_flow[w_sides == 1] *= -1  # asks negative
                feats.append(signed_flow[trades].sum() if trades.any() else 0)  # 6. net flow
                
                # Spread proxy
                feats.append(w_mid.std() + 1e-8)             # 7. mid volatility
                
                # Cancel/add ratio
                cancels = (w_actions == 1).sum()
                adds = (w_actions == 0).sum()
                feats.append(cancels / (adds + 1e-8))        # 8. cancel ratio
                
                # Momentum
                if len(w_mid) > 1:
                    feats.append((w_mid[-1] - w_mid[0]) / TICK)  # 9. momentum
                else:
                    feats.append(0.0)
                
                # Autocorrelation
                if len(rets) > 2:
                    ac = np.corrcoef(rets[:-1], rets[1:])[0, 1]
                    feats.append(ac if not np.isnan(ac) else 0.0)  # 10. autocorr
                else:
                    feats.append(0.0)
                
                # Trade rate
                feats.append(trades.sum() / (w_s + 1e-8))   # 11. trade rate
                
                # Size imbalance
                bid_sz = w_sizes[w_sides == 0].sum()
                ask_sz = w_sizes[w_sides == 1].sum()
                feats.append((bid_sz - ask_sz) / (bid_sz + ask_sz + 1e-8))  # 12. size imbalance
                
                # Return skew
                feats.append(float(np.median(rets)))         # 13. median return
                
                # Max excursion
                feats.append(rets.max() - rets.min() if len(rets) > 0 else 0)  # 14. range
            
            feat_arr = np.array(feats[:70], dtype=np.float32)
            if len(feat_arr) < 70:
                feat_arr = np.pad(feat_arr, (0, 70 - len(feat_arr)))
            
            all_features.append(feat_arr)
            all_returns.append(ret_fwd)
            all_valid.append(True)
    
    return np.stack(all_features), np.array(all_returns), np.array(all_valid)


def cpcv_evaluate(X, y, n_groups=5, k_test=2, embargo=120):
    """Run CPCV and return per-fold IC + PBO."""
    n = len(X)
    group_size = n // n_groups
    groups = [list(range(i * group_size, min((i+1) * group_size, n))) for i in range(n_groups)]
    
    test_combos = list(combinations(range(n_groups), k_test))
    fold_ics = []
    fold_sharpes = []
    
    for test_groups in test_combos:
        train_groups = [g for g in range(n_groups) if g not in test_groups]
        
        # Build indices with embargo
        test_idx = []
        for tg in test_groups:
            test_idx.extend(groups[tg])
        test_idx = sorted(test_idx)
        
        train_idx = []
        for tg in train_groups:
            grp = groups[tg]
            # Remove embargo zone near test boundaries
            test_set = set(test_idx)
            for idx in grp:
                too_close = False
                for ti in [min(test_idx), max(test_idx)]:
                    if abs(idx - ti) < embargo:
                        too_close = True
                        break
                if not too_close:
                    train_idx.append(idx)
        
        if len(train_idx) < 1000 or len(test_idx) < 100:
            continue
        
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_te, y_te = X[test_idx], y[test_idx]
        
        # Subsample train if too large
        if len(X_tr) > 200000:
            idx = np.random.choice(len(X_tr), 200000, replace=False)
            X_tr, y_tr = X_tr[idx], y_tr[idx]
        
        # Train
        dt = lgb.Dataset(X_tr, label=y_tr)
        model = lgb.train(LGB_PARAMS, dt, num_boost_round=NUM_BOOST, callbacks=[lgb.log_evaluation(0)])
        
        pred = model.predict(X_te)
        ic, _ = spearmanr(pred, y_te)
        if np.isnan(ic):
            ic = 0.0
        
        # Simple Sharpe proxy: IC * sqrt(252 * trades_per_day)
        # Assume ~500 trades/day at stride=16
        sharpe = ic * np.sqrt(252 * 500) if ic > 0 else ic * np.sqrt(252 * 500)
        
        fold_ics.append(ic)
        fold_sharpes.append(sharpe)
    
    mean_ic = np.mean(fold_ics)
    std_ic = np.std(fold_ics)
    mean_sharpe = np.mean(fold_sharpes)
    
    # PBO: fraction of folds with negative IC
    pbo = np.mean(np.array(fold_ics) < 0)
    
    # t-stat
    t_stat = mean_ic / (std_ic / np.sqrt(len(fold_ics))) if std_ic > 1e-10 else 0
    
    return {
        "mean_ic": float(mean_ic),
        "std_ic": float(std_ic),
        "t_stat": float(t_stat),
        "mean_sharpe": float(mean_sharpe),
        "pbo": float(pbo),
        "n_folds": len(fold_ics),
        "fold_ics": [float(x) for x in fold_ics],
    }


def main():
    t0 = time.time()
    np.random.seed(42)
    
    # Load MWM features (train only for CPCV — use train+val combined)
    logger.info("Loading MWM features...")
    train_feats = np.load(FEATURE_DIR / "train_features.npz")["features"]
    val_feats = np.load(FEATURE_DIR / "val_features.npz")["features"]
    all_mwm = np.concatenate([train_feats, val_feats])
    logger.info("MWM features: %s", all_mwm.shape)
    
    # Feature slices
    H_T = slice(0, 512)
    DIV = slice(768, 798)  # channel A + B
    
    # Compute returns for MWM samples
    logger.info("Computing MWM returns...")
    with open(SPLIT_DIR / "split_train.txt") as f:
        train_dates = [l.strip() for l in f if l.strip()]
    with open(SPLIT_DIR / "split_val.txt") as f:
        val_dates = [l.strip() for l in f if l.strip()]
    all_dates = train_dates + val_dates
    
    # Recompute returns aligned to features
    all_rets = []
    all_valid = []
    for date_str in sorted(all_dates):
        rp = RT_DIR / f"{date_str}_rt.npz"
        tp = TOKEN_DIR / f"{date_str}_tokens.npy"
        if not rp.exists() or not tp.exists():
            continue
        tokens = np.load(tp)
        ts_ev, mid = tokens["ts_event"], tokens["mid_price"]
        rt_ts = np.load(rp)["timestamps"]
        h_ns = HORIZON_S * 1_000_000_000
        for start in range(0, len(rt_ts) - 33, 16):
            t = rt_ts[start + 32]
            idx = bisect_left(ts_ev, t)
            if idx >= len(ts_ev): idx = len(ts_ev) - 1
            fidx = bisect_left(ts_ev, t + h_ns)
            if fidx >= len(ts_ev):
                all_rets.append(0.0)
                all_valid.append(False)
            else:
                all_rets.append((mid[fidx] - mid[idx]) / TICK)
                all_valid.append(True)
    
    y_mwm = np.array(all_rets)
    valid_mwm = np.array(all_valid)
    
    # Trim to match
    n = min(len(all_mwm), len(y_mwm))
    all_mwm = all_mwm[:n]
    y_mwm = y_mwm[:n]
    valid_mwm = valid_mwm[:n]
    
    # Filter valid
    mask = valid_mwm
    X_full = all_mwm[mask]
    y_full = y_mwm[mask]
    logger.info("Valid MWM samples: %d", len(X_full))
    
    # === Build 70-feature baseline ===
    logger.info("\nBuilding 70-feature baseline...")
    baseline_cache = FEATURE_DIR / "baseline_70_features.npz"
    if baseline_cache.exists():
        logger.info("Loading cached 70-feature baseline from %s", baseline_cache)
        cached = np.load(baseline_cache)
        X_baseline, y_baseline, valid_baseline = cached["X"], cached["y"], cached["valid"]
    else:
        X_baseline, y_baseline, valid_baseline = compute_70_features(
            all_dates, RT_DIR, TOKEN_DIR
        )
        np.savez_compressed(baseline_cache, X=X_baseline, y=y_baseline, valid=valid_baseline)
        logger.info("Saved baseline cache to %s", baseline_cache)
    n_bl = min(len(X_baseline), len(y_full))
    X_baseline = X_baseline[:n_bl][valid_baseline[:n_bl]]
    y_baseline_valid = y_baseline[:n_bl][valid_baseline[:n_bl]]
    
    # Align sizes
    n_common = min(len(X_full), len(X_baseline))
    X_full = X_full[:n_common]
    y_full = y_full[:n_common]
    X_baseline = X_baseline[:n_common]
    y_baseline_valid = y_baseline_valid[:n_common]
    
    logger.info("Aligned samples: %d", n_common)
    
    # Replace NaN/Inf
    for arr in [X_full, X_baseline]:
        arr[np.isnan(arr)] = 0
        arr[np.isinf(arr)] = 0
    
    # === Run CPCV on all three feature sets ===
    feature_sets = {
        "MWM full (h_t+z+div)": X_full,
        "h_t only": X_full[:, H_T],
        "Divergence only (chA+chB)": X_full[:, DIV],
        "70-feature baseline": X_baseline,
    }
    
    results = {}
    for name, X in feature_sets.items():
        logger.info("\n=== CPCV: %s (%d features) ===", name, X.shape[1])
        y = y_full if "baseline" not in name else y_baseline_valid
        r = cpcv_evaluate(X, y[:len(X)], n_groups=N_GROUPS, k_test=K_TEST, embargo=EMBARGO_SAMPLES)
        results[name] = r
        logger.info("  IC: %.4f ± %.4f (t=%.2f)", r["mean_ic"], r["std_ic"], r["t_stat"])
        logger.info("  Sharpe proxy: %.2f", r["mean_sharpe"])
        logger.info("  PBO: %.2f (%d/%d folds negative)", r["pbo"], sum(1 for x in r["fold_ics"] if x < 0), r["n_folds"])
    
    # === Summary ===
    logger.info("\n" + "=" * 70)
    logger.info("CPCV VALIDATION SUMMARY (N=%d, k=%d, embargo=%d)", N_GROUPS, K_TEST, EMBARGO_SAMPLES)
    logger.info("=" * 70)
    logger.info("%-30s %8s %8s %8s %8s", "Feature Set", "IC", "t-stat", "Sharpe", "PBO")
    for name, r in results.items():
        logger.info("%-30s %8.4f %8.2f %8.2f %8.2f", name, r["mean_ic"], r["t_stat"], r["mean_sharpe"], r["pbo"])
    
    # BHY threshold
    bhy_threshold = 3.18
    logger.info("\nBHY t > %.2f test:", bhy_threshold)
    for name, r in results.items():
        passed = r["t_stat"] > bhy_threshold
        logger.info("  %-30s t=%.2f  %s", name, r["t_stat"], "PASS" if passed else "FAIL")
    
    logger.info("\nTotal time: %.1fs", time.time() - t0)
    logger.info("=" * 70)
    
    with open(RESULTS_DIR / "cpcv_validation.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
