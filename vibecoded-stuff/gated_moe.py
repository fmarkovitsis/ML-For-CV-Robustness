"""Gated GT and DL mixture of experts with end-to-end single-sample timings."""

import argparse
import time
import warnings
from pathlib import Path

import cupy as cp
import cuml
from cuml import ForestInference
from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_squared_error, r2_score
import torch
from xgboost import XGBClassifier


DEFAULT_GT = Path(
    r"C:\Users\sol77\Desktop\ML-For-CV-Robustness\datasets\shadows-detection-dataset\trees-gt-shadows.csv"
)
DEFAULT_DL = Path(
    r"C:\Users\sol77\Desktop\ML-For-CV-Robustness\datasets\shadows-detection-dataset\trees-dl-shadows.csv"
)
SAMPLES_PER_CLASS = 100
GPU_WARMUP = 30
SPLIT_SEED = 42
TIMING_SEED = 42

# Silence LightGBM's feature-name warning, as in the original notebook.
warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names, but LGBMRegressor was fitted with feature names",
    category=UserWarning,
)


def make_lgbm():
    return LGBMRegressor(
        n_estimators=450,
        min_child_samples=15,
        num_leaves=255,
        colsample_bytree=0.7,
        verbosity=-1,
    )


def gt_clear_features(x):
    # Equivalent to deleting column 6, then column 4 in the training
    # notebook, or deleting [4, 6] simultaneously at prediction time.
    return np.delete(x, [4, 6], axis=-1)


def print_metrics(name, y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    relative_rmse = 100 * rmse / (y_true.max() - y_true.min())
    r2 = r2_score(y_true, y_pred)
    print(f"{name}: RelRMSE: {relative_rmse:.8f}%, R2: {r2:.8f}")


def predict_gt_clear_gpu(sample, gt_high_gpu):
    # All preprocessing, transfers, and synchronization are part of
    # this call, including when called by the timed gated predictor.
    x_cpu = gt_clear_features(sample).reshape(1, -1)

    x_gpu = cp.asarray(x_cpu, dtype=cp.float32)
    cp.cuda.Device().synchronize()

    pred_gpu = gt_high_gpu.predict(x_gpu)
    cp.cuda.Device().synchronize()

    pred_cpu = cp.asnumpy(pred_gpu)
    return pred_cpu


def predict_gt(sample, gate, gt_low, gt_high_gpu):
    gate_input = np.delete(sample, 0).reshape(1, -1)

    if round(gate.predict(gate_input).item()):
        return gt_low.predict(sample.reshape(1, -1)).item()
    else:
        # Only the GT clear expert uses CUDA. Both boundary
        # synchronizations are inside the timed gated GPU branch.
        cp.cuda.Device().synchronize()
        pred_cpu = predict_gt_clear_gpu(sample, gt_high_gpu)
        cp.cuda.Device().synchronize()
        return pred_cpu.item()


def predict_dl(sample, gate, dl_low, dl_high):
    gate_input = np.delete(sample, 0).reshape(1, -1)

    if round(gate.predict(gate_input).item()):
        return dl_low.predict(sample.reshape(1, -1)).item()
    else:
        return dl_high.predict(sample.reshape(1, -1)).item()


def measure_inference(predict, samples):
    """Time one complete gated prediction per sample, in seconds."""
    times = np.empty(len(samples), dtype=np.float64)
    for i, sample in enumerate(samples):
        start = time.perf_counter()
        predict(sample)
        end = time.perf_counter()
        times[i] = end - start
    return times


def print_timings(name, times):
    print(
        f"{name} inference time ({len(times)} measurements): "
        f"{times.mean():.9f} s (std: {times.std(ddof=0):.9f} s)"
    )


def main(gt_path, dl_path):
    dataset_gt = pd.read_csv(gt_path)
    dataset_dl = pd.read_csv(dl_path)

    if len(dataset_gt) != len(dataset_dl):
        raise ValueError("GT and DL datasets must contain the same number of rows.")

    labels_gt = dataset_gt["grviOut"].to_numpy(dtype=np.float32)
    labels_dl = dataset_dl["grviOut"].to_numpy(dtype=np.float32)
    labels_cl = dataset_dl["shadows"].to_numpy(dtype=np.float32)

    feature_frame = dataset_gt.drop(columns=["grviOut", "sunRoll", "camRoll"])
    if len(feature_frame.columns) != 11 or feature_frame.columns[10] != "shadows":
        raise ValueError("Unexpected feature layout: expected 'shadows' at index 10.")
    if not np.array_equal(feature_frame["shadows"].to_numpy(dtype=np.float32), labels_cl):
        raise ValueError("GT and DL shadow labels are not aligned.")
    inputs = feature_frame.to_numpy(dtype=np.float32)

    # Preserve the original seeded permutation and 90/10 split,
    # including the original integer rounding.
    n_total = len(inputs)
    n_train = int(0.9 * n_total)
    n_val = int(0.1 * n_total)
    generator = torch.Generator().manual_seed(SPLIT_SEED)
    perm = torch.randperm(n_total, generator=generator).numpy()

    train_idx = perm[:n_train]
    val_idx = perm[n_train:n_train + n_val]

    train_inputs = inputs[train_idx]
    val_inputs = inputs[val_idx]
    train_labels_gt = labels_gt[train_idx]
    val_labels_gt = labels_gt[val_idx]
    train_labels_dl = labels_dl[train_idx]
    val_labels_dl = labels_dl[val_idx]
    train_labels_cl = labels_cl[train_idx]
    val_labels_cl = labels_cl[val_idx]

    # True clear/shadow labels determine the expert training subsets
    # and balanced timing samples, but are never passed to the gate.
    train_clear = train_inputs[:, 10] == 0.0
    val_clear = val_inputs[:, 10] == 0.0
    train_inputs = np.delete(train_inputs, 10, axis=1)
    val_inputs = np.delete(val_inputs, 10, axis=1)

    train_inputs_high = train_inputs[train_clear]
    train_inputs_low = train_inputs[~train_clear]
    val_inputs_high = val_inputs[val_clear]
    val_inputs_low = val_inputs[~val_clear]

    train_inputs_gate = np.delete(train_inputs, 0, axis=1)
    val_inputs_gate = np.delete(val_inputs, 0, axis=1)
    train_inputs_gth = gt_clear_features(train_inputs_high)
    val_inputs_gth = gt_clear_features(val_inputs_high)

    # Same gate and experts, with unchanged training hyperparameters.
    gate = XGBClassifier(
        n_estimators=400,
        max_depth=15,
        min_child_weight=3,
        learning_rate=0.05,
        tree_method="hist",
    )
    gt_high = ExtraTreesRegressor(
        n_estimators=50,
        max_depth=21,
        min_samples_leaf=4,
        max_features=1.0,
    )
    gt_low = make_lgbm()
    dl_high = make_lgbm()
    dl_low = make_lgbm()

    gate.fit(train_inputs_gate, train_labels_cl)
    gt_high.fit(train_inputs_gth, train_labels_gt[train_clear])

    # Same conversion as classicalML.ipynb: train sklearn ET on CPU,
    # then load its trained trees into cuML for GPU inference.
    gt_high_gpu = ForestInference.load_from_sklearn(gt_high)

    gt_low.fit(train_inputs_low, train_labels_gt[~train_clear])
    dl_high.fit(train_inputs_high, train_labels_dl[train_clear])
    dl_low.fit(train_inputs_low, train_labels_dl[~train_clear])

    # Select the same 100 true-clear and 100 true-shadow validation
    # examples for both models, without replacement.
    rng = np.random.default_rng(TIMING_SEED)
    clear_idx = np.flatnonzero(val_clear)
    shadow_idx = np.flatnonzero(~val_clear)
    if min(len(clear_idx), len(shadow_idx)) < SAMPLES_PER_CLASS:
        raise ValueError("Timing requires at least 100 validation samples per class.")

    timing_idx = np.concatenate((
        rng.choice(clear_idx, size=SAMPLES_PER_CLASS, replace=False),
        rng.choice(shadow_idx, size=SAMPLES_PER_CLASS, replace=False),
    ))
    dl_samples = val_inputs[timing_idx]  # 100 clear, then 100 shadow.
    gt_samples = val_inputs[rng.permutation(timing_idx)]  # Same 200, shuffled.

    # Use separate clear validation samples for GPU warmup when possible.
    warmup_pool = np.setdiff1d(clear_idx, timing_idx)
    if len(warmup_pool) < GPU_WARMUP:
        warmup_pool = clear_idx
    warmup_idx = rng.choice(warmup_pool, size=GPU_WARMUP, replace=False)

    def gt_predict(sample):
        return predict_gt(sample, gate, gt_low, gt_high_gpu)

    def dl_predict(sample):
        return predict_dl(sample, gate, dl_low, dl_high)

    # Timing is separate from full-validation evaluation and training.
    # DL inference is entirely CPU-based.
    dl_times = measure_inference(dl_predict, dl_samples)

    # Run 30 direct GPU predictions to guarantee that all warmups
    # actually reach the GPU, regardless of the gate's classification.
    with cuml.using_output_type("cupy"):
        for idx in warmup_idx:
            cp.cuda.Device().synchronize()
            predict_gt_clear_gpu(val_inputs[idx], gt_high_gpu)
            cp.cuda.Device().synchronize()

        gt_times = measure_inference(gt_predict, gt_samples)

        # Use the same GPU-based gated path for full-validation metrics.
        results_gt = np.fromiter(
            (gt_predict(sample) for sample in val_inputs),
            dtype=np.float64,
            count=len(val_inputs),
        )

    results_dl = np.fromiter(
        (dl_predict(sample) for sample in val_inputs),
        dtype=np.float64,
        count=len(val_inputs),
    )

    # Report results only. Keep the standalone expert evaluations
    # from the original notebook, including the CPU ET baseline.
    print(f"Gate accuracy: {gate.score(val_inputs_gate, val_labels_cl):.8f}")
    print_metrics("GT clear expert (CPU ET baseline)",
                  val_labels_gt[val_clear], gt_high.predict(val_inputs_gth))
    print_metrics("GT shadow expert", val_labels_gt[~val_clear],
                  gt_low.predict(val_inputs_low))
    print_metrics("DL clear expert", val_labels_dl[val_clear],
                  dl_high.predict(val_inputs_high))
    print_metrics("DL shadow expert", val_labels_dl[~val_clear],
                  dl_low.predict(val_inputs_low))
    print_metrics("Gated GT (GPU ET)", val_labels_gt, results_gt)
    print_metrics("Gated DL (CPU)", val_labels_dl, results_dl)
    print_timings("Gated GT (GPU ET)", gt_times)
    print_timings("Gated DL (CPU)", dl_times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt", type=Path, default=DEFAULT_GT, help="GT CSV path")
    parser.add_argument("--dl", type=Path, default=DEFAULT_DL, help="DL CSV path")
    args = parser.parse_args()
    main(args.gt, args.dl)
