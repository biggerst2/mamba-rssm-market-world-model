#!/usr/bin/env python3
"""Train a LightGBM decision model on packaged MWM features.

Labels are computed from the saved feature timestamps rather than being
reconstructed from implicit stride assumptions in a training script.
"""
import json
import logging
import time
from bisect import bisect_left
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

RT_DIR = Path("mwm/data/r_t_sequences/500ms")
TOKEN_DIR = Path("mwm/data/processed")
FEATURE_DIR = Path("mwm/data/features")
RESULTS_DIR = Path("results")
SPLIT_DIR = Path("mwm/data/processed")

TICK_SIZE = 0.25  # NQ tick
HORIZON_S = 10    # forward return horizon


def compute_labels(dates, token_dir, feature_timestamps, horizon_s=10):
    """Compute forward returns at each saved feature timestamp."""
    returns_ticks = []
    mid_at_t = []
    valid_mask = []
    feature_timestamps = np.asarray(feature_timestamps, dtype=np.int64)

    for date_str in sorted(dates):
        token_path = token_dir / f"{date_str}_tokens.npy"
        if not token_path.exists():
            continue

        tokens = np.load(token_path)
        ts_events = tokens["ts_event"]
        mid_prices = tokens["mid_price"]
        if len(ts_events) == 0:
            continue

        day_mask = (feature_timestamps >= ts_events[0]) & (feature_timestamps <= ts_events[-1])
        day_feature_ts = feature_timestamps[day_mask]
        horizon_ns = horizon_s * 1_000_000_000

        for t in day_feature_ts:
            # Find mid_price at current time
            ev_idx = bisect_left(ts_events, t)
            if ev_idx >= len(ts_events):
                ev_idx = len(ts_events) - 1

            # Find mid_price at horizon
            future_idx = bisect_left(ts_events, t + horizon_ns)
            if future_idx >= len(ts_events):
                # Can't compute forward return — end of day
                returns_ticks.append(0.0)
                mid_at_t.append(mid_prices[ev_idx])
                valid_mask.append(False)
                continue
            
            mid_now = mid_prices[ev_idx]
            mid_future = mid_prices[future_idx]
            ret = (mid_future - mid_now) / TICK_SIZE
            
            returns_ticks.append(ret)
            mid_at_t.append(mid_now)
            valid_mask.append(True)
    
    return np.array(returns_ticks), np.array(mid_at_t), np.array(valid_mask)


def main():
    t0 = time.time()
    
    # Load splits
    splits = {}
    for name in ["train", "val", "test"]:
        with open(SPLIT_DIR / f"split_{name}.txt") as f:
            splits[name] = [l.strip() for l in f if l.strip()]
    
    # Load features
    features = {}
    feature_names = {}
    feature_timestamps = {}
    for name in ["train", "val", "test"]:
        d = np.load(FEATURE_DIR / f"{name}_features.npz")
        features[name] = d["features"]
        feature_timestamps[name] = d["timestamps"]
        if "feature_names" in d:
            feature_names[name] = [str(v) for v in d["feature_names"]]
        else:
            feature_names[name] = [f"f{i}" for i in range(features[name].shape[1])]
        logger.info("Loaded %s features: %s", name, features[name].shape)
    
    # Compute labels
    logger.info("\nComputing labels (forward returns at +%ds)...", HORIZON_S)
    labels = {}
    for name in ["train", "val", "test"]:
        logger.info("  %s...", name)
        rets, mids, valid = compute_labels(
            splits[name],
            TOKEN_DIR,
            feature_timestamps[name],
            horizon_s=HORIZON_S,
        )
        labels[name] = {"returns": rets, "mids": mids, "valid": valid}
        logger.info("    %d samples, %d valid (%.1f%%), ret mean=%.2f, std=%.2f ticks",
                    len(rets), valid.sum(), 100*valid.mean(), 
                    rets[valid].mean() if valid.any() else 0,
                    rets[valid].std() if valid.any() else 0)
    
    # Align features and labels (should match by construction)
    for name in ["train", "val", "test"]:
        n_feat = len(features[name])
        n_lab = len(labels[name]["returns"])
        if n_feat != n_lab:
            logger.warning("%s: features=%d, labels=%d — trimming to min", name, n_feat, n_lab)
            n = min(n_feat, n_lab)
            features[name] = features[name][:n]
            labels[name]["returns"] = labels[name]["returns"][:n]
            labels[name]["valid"] = labels[name]["valid"][:n]
    
    # Filter to valid samples
    X_train = features["train"][labels["train"]["valid"]]
    y_train = labels["train"]["returns"][labels["train"]["valid"]]
    X_val = features["val"][labels["val"]["valid"]]
    y_val = labels["val"]["returns"][labels["val"]["valid"]]
    X_test = features["test"][labels["test"]["valid"]]
    y_test = labels["test"]["returns"][labels["test"]["valid"]]
    
    logger.info("\nFiltered datasets:")
    logger.info("  train: %d samples, y mean=%.3f, std=%.3f", len(X_train), y_train.mean(), y_train.std())
    logger.info("  val:   %d samples, y mean=%.3f, std=%.3f", len(X_val), y_val.mean(), y_val.std())
    logger.info("  test:  %d samples, y mean=%.3f, std=%.3f", len(X_test), y_test.mean(), y_test.std())
    
    # === Train LightGBM ===
    import lightgbm as lgb
    
    # Direction model: predict sign(return)
    logger.info("\n=== Training Direction Model ===")
    y_train_dir = (y_train > 0).astype(int)
    y_val_dir = (y_val > 0).astype(int)
    y_test_dir = (y_test > 0).astype(int)
    
    dtrain = lgb.Dataset(X_train, label=y_train_dir)
    dval = lgb.Dataset(X_val, label=y_val_dir, reference=dtrain)
    
    params_dir = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "max_depth": 6,
        "min_child_samples": 100,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "verbose": -1,
        "seed": 42,
    }
    
    model_dir = lgb.train(
        params_dir, dtrain, num_boost_round=500,
        valid_sets=[dval], callbacks=[lgb.early_stopping(50), lgb.log_evaluation(50)]
    )
    
    # Evaluate direction
    from sklearn.metrics import roc_auc_score, accuracy_score
    
    pred_dir_val = model_dir.predict(X_val)
    pred_dir_test = model_dir.predict(X_test)
    
    auc_val = roc_auc_score(y_val_dir, pred_dir_val)
    auc_test = roc_auc_score(y_test_dir, pred_dir_test)
    acc_val = accuracy_score(y_val_dir, (pred_dir_val > 0.5).astype(int))
    acc_test = accuracy_score(y_test_dir, (pred_dir_test > 0.5).astype(int))
    
    logger.info("Direction Model:")
    logger.info("  Val  AUC=%.4f, Acc=%.4f", auc_val, acc_val)
    logger.info("  Test AUC=%.4f, Acc=%.4f", auc_test, acc_test)
    
    # Magnitude model: predict |return|
    logger.info("\n=== Training Magnitude Model ===")
    y_train_mag = np.abs(y_train)
    y_val_mag = np.abs(y_val)
    
    dtrain_mag = lgb.Dataset(X_train, label=y_train_mag)
    dval_mag = lgb.Dataset(X_val, label=y_val_mag, reference=dtrain_mag)
    
    params_mag = {
        "objective": "regression",
        "metric": "mae",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "max_depth": 6,
        "min_child_samples": 100,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "verbose": -1,
        "seed": 42,
    }
    
    model_mag = lgb.train(
        params_mag, dtrain_mag, num_boost_round=500,
        valid_sets=[dval_mag], callbacks=[lgb.early_stopping(50), lgb.log_evaluation(50)]
    )
    
    pred_mag_test = model_mag.predict(X_test)
    mae_test = np.abs(pred_mag_test - np.abs(y_test)).mean()
    logger.info("Magnitude Model: Test MAE=%.4f ticks", mae_test)
    
    # === Feature importance ===
    logger.info("\n=== Top-20 Feature Importance (Direction) ===")
    importance = model_dir.feature_importance(importance_type="gain")
    feat_names = feature_names["train"]
    sorted_idx = np.argsort(importance)[::-1]
    for rank, idx in enumerate(sorted_idx[:20]):
        logger.info("  %2d. %s: %.1f", rank+1, feat_names[idx], importance[idx])
    
    # Group importance
    group_imp = {"h_t": 0.0, "z_probs": 0.0, "channel_a": 0.0, "channel_b": 0.0}
    for feat_name, feat_importance in zip(feat_names, importance):
        if feat_name.startswith("h_proj_"):
            group_imp["h_t"] += float(feat_importance)
        elif feat_name.startswith("z_cat"):
            group_imp["z_probs"] += float(feat_importance)
        elif feat_name.startswith("probe_"):
            group_imp["channel_b"] += float(feat_importance)
        else:
            group_imp["channel_a"] += float(feat_importance)
    total_imp = sum(group_imp.values())
    logger.info("\nFeature group importance:")
    for g, imp in sorted(group_imp.items(), key=lambda x: -x[1]):
        logger.info("  %s: %.1f (%.1f%%)", g, imp, 100*imp/total_imp)
    
    # === IC (Information Coefficient) ===
    from scipy.stats import spearmanr
    ic_val, _ = spearmanr(pred_dir_val, y_val)
    ic_test, _ = spearmanr(pred_dir_test, y_test)
    logger.info("\nIC (Spearman, direction score vs actual return):")
    logger.info("  Val:  %.4f", ic_val)
    logger.info("  Test: %.4f", ic_test)
    
    # === Summary ===
    logger.info("\n" + "=" * 60)
    logger.info("DECISION MODEL — RESULTS")
    logger.info("=" * 60)
    logger.info("  Direction AUC (test): %.4f", auc_test)
    logger.info("  Direction Acc (test): %.4f", acc_test)
    logger.info("  Magnitude MAE (test): %.4f ticks", mae_test)
    logger.info("  IC (test):            %.4f", ic_test)
    logger.info("  Top feature group:    %s", max(group_imp, key=group_imp.get))
    logger.info("  Total time:           %.1fs", time.time() - t0)
    logger.info("=" * 60)
    
    # Save results
    results = {
        "direction_auc_val": float(auc_val),
        "direction_auc_test": float(auc_test),
        "direction_acc_test": float(acc_test),
        "magnitude_mae_test": float(mae_test),
        "ic_val": float(ic_val),
        "ic_test": float(ic_test),
        "feature_group_importance": {k: float(v) for k, v in group_imp.items()},
        "horizon_s": HORIZON_S,
    }
    with open(RESULTS_DIR / "decision_model_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    # Save models
    model_dir.save_model(str(RESULTS_DIR / "lgbm_direction.txt"))
    model_mag.save_model(str(RESULTS_DIR / "lgbm_magnitude.txt"))
    logger.info("Models saved.")


if __name__ == "__main__":
    main()
