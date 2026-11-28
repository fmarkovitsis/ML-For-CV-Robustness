"""Fixed-ranking shadow ablation. Run python shadow_ablation.py --help for options.

Requires numpy, pandas, torch, scikit-learn, xgboost, lightgbm and matplotlib.
Default GPU mode also requires CUDA-enabled XGBoost, CuPy and cuML with FIL.
The classifier uses all split rows. Each regressor uses its true regime's rows.
Relative RMSE uses the whole validation GRVI range, as in the regression notebook.
"""

import argparse
from copy import deepcopy
from datetime import datetime
import inspect
import json
from pathlib import Path
import pickle
import tempfile
from time import perf_counter
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, get_scorer, mean_squared_error, r2_score


FEATURES = ("grviIn", "meanRefR", "meanRefG", "illumR", "illumG", "blockIdx",
            "sunPitch", "sunYaw", "camPitch", "camYaw")
TASKS = ("classifier", "clear", "shadows")
FAMILIES = ("et", "xgb", "lgbm")
KEY = ["Dataset", "Model"]
MODERN_XGB = int(xgb.__version__.split(".")[0]) >= 2


def read_dataset(root, name, labels_dir):
    path = root / (name + ".csv")
    data = pd.read_csv(path)
    if "shadows" not in data:
        companion = (labels_dir or root / "shadows-detection-dataset") / (
            name.removesuffix("-real") + "-shadows.csv")
        if not companion.is_file():
            raise ValueError(f"{path} lacks shadows. Supply the matching labeled CSV at "
                             f"{companion} or specify --labels-dir.")
        labels = pd.read_csv(companion)
        if ("shadows" not in labels or not set(data).issubset(labels)
                or not data.equals(labels[data.columns])):
            raise ValueError(f"{companion} must match every {path.name} row and column.")
        data["shadows"] = labels["shadows"]
        print(f"{name}: verified labels from {companion}", flush=True)
    cols = [c for c in data if c not in {"grviOut", "sunRoll", "camRoll", "shadows"}]
    if set(cols) != set(FEATURES) or "grviOut" not in data:
        raise ValueError(f"{path}: expected grviOut and ten named predictors, found {cols}")
    if not data.shadows.isin([0, 1]).all():
        raise ValueError(f"{path}: expected shadows=0 (clear) or 1 (shadows)")
    values = np.ascontiguousarray(data[cols], dtype=np.float32)
    grvi = data.grviOut.to_numpy(dtype=np.float32)
    shadows = data.shadows.to_numpy(dtype=np.float32)
    if not np.isfinite(values).all() or not np.isfinite(grvi).all():
        raise ValueError(f"{path}: nonfinite feature or target")
    n = len(values)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(42)).numpy()
    train = perm[:int(.9*n)]
    val = perm[int(.9*n):int(.9*n) + int(.1*n)]
    groups = {}
    for task in TASKS:
        tr, va = train, val
        target = shadows
        if task != "classifier":
            flag = int(task == "shadows")
            tr, va = train[shadows[train] == flag], val[shadows[val] == flag]
            target = grvi
        if len(tr) < 1 or len(va) < 2:
            raise ValueError(f"{name}/{task}: insufficient train or validation samples")
        groups[task] = (values[tr], target[tr], values[va], target[va])
    return cols, groups, float(grvi[val].max()) - float(grvi[val].min())


def fit_model(family, classifier, X, y, gpu, smoke):
    if family == "et":
        cls = ExtraTreesClassifier if classifier else ExtraTreesRegressor
        params = dict(n_estimators=50, max_depth=21, min_samples_leaf=4, max_features=1.0)
    elif family == "xgb":
        cls = xgb.XGBClassifier if classifier else xgb.XGBRegressor
        params = dict(n_estimators=400 if classifier else 500, max_depth=15,
                      min_child_weight=3, learning_rate=.05, tree_method="hist")
        if MODERN_XGB:
            params["device"] = "cuda:0" if gpu else "cpu"
        elif gpu:
            params.update(tree_method="gpu_hist", gpu_id=0)
    else:
        cls = LGBMClassifier if classifier else LGBMRegressor
        params = dict(n_estimators=200 if classifier else 450,
                      min_child_samples=7 if classifier else 15, num_leaves=255,
                      colsample_bytree=.7, verbosity=-1)
    if smoke:
        params.update(n_estimators=3, n_jobs=1)
    model = cls(random_state=42, **params).fit(X, y)
    if family == "xgb":
        if gpu and MODERN_XGB:
            config = json.loads(model.get_booster().save_config())
            if not config["learner"]["generic_param"]["device"].startswith("cuda"):
                raise RuntimeError("XGBoost did not train on the requested CUDA device")
        model.set_params(**({"device": "cpu"} if MODERN_XGB else {"predictor": "cpu_predictor"}))
    return model


def gpu_setup():
    try:
        import cupy as cp
        import cuml
        from cuml.fil import ForestInference
        cp.cuda.Device(0).use()
        runtime = cp.cuda.runtime
        print(f"GPU 0: {runtime.getDeviceProperties(0)['name']}, CUDA driver "
              f"{runtime.driverGetVersion()}, runtime {runtime.runtimeGetVersion()}, "
              f"CuPy {cp.__version__}, cuML {cuml.__version__}, XGBoost {xgb.__version__}")
        cp.asnumpy(cp.asarray([1], dtype=cp.float32))
        cp.cuda.Device().synchronize()
    except (ImportError, OSError, RuntimeError) as exc:
        raise RuntimeError(f"CUDA/CuPy/cuML FIL startup failed: {exc}. "
                           "Check the driver and RAPIDS environment, or select --cpu-only.") from exc
    return cp, cuml, ForestInference


def et_for_fil(model):
    """Encode sklearn's <= splits exactly for the study's float32 inputs."""
    forest = deepcopy(model)
    for estimator in forest.estimators_:
        thresholds = estimator.tree_.threshold
        rounded = thresholds.astype(np.float32)
        # A nearest-float cast can round upward. An input equal to that
        # rounded value would then take the opposite branch in FIL.
        up = rounded > thresholds
        rounded[up] = np.nextafter(rounded[up], np.float32(-np.inf))
        thresholds[:] = rounded
    return forest


def convert_fil(model, family, classifier, fil, temp):
    load = fil.load_from_sklearn if family == "et" else fil.load
    # Newer FIL loaders take is_classifier; historical versions take output_class.
    signature = inspect.signature(load).parameters
    key = "output_class" if "output_class" in signature and "is_classifier" not in signature else "is_classifier"
    options = {key: classifier}
    if family == "et":
        return load(et_for_fil(model), **options)
    if family == "xgb":
        path = temp / "forest.json"
        model.save_model(str(path))
        kind = "xgboost_json"
    else:
        path = temp / "forest.txt"
        model.booster_.save_model(str(path))
        kind = "lightgbm"
    return load(str(path), model_type=kind, **options)


def cpu_call(model, batch):
    start = perf_counter()
    pred = model.predict(batch)
    return pred, (perf_counter() - start,)


def gpu_call(model, batch, cp):
    sync = cp.cuda.runtime.deviceSynchronize
    sync()
    start = perf_counter()
    device = cp.asarray(batch)
    sync()
    transferred = perf_counter()
    pred = model.predict(device)
    sync()
    predicted = perf_counter()
    host = cp.asnumpy(pred)
    sync()
    end = perf_counter()
    if not isinstance(pred, cp.ndarray):
        raise RuntimeError("FIL must return a CuPy device array")
    return host, (transferred-start, predicted-transferred, end-predicted, end-start)


def benchmark(model, X, args, cp=None):
    stats = {}
    segments = (" CPU to GPU", " inference", " GPU to CPU", " overall") if cp else ("",)
    backend = "GPU" if cp else "CPU"
    for workload in ("single", "dataset"):
        observations = []
        for i in range(-args.warmups, args.timing_repeats):
            idx = (i if i >= 0 else i + args.warmups) % len(X)
            batch = X[idx:idx+1] if workload == "single" else X
            _, times = gpu_call(model, batch, cp) if cp else cpu_call(model, batch)
            if i >= 0:
                observations.append(times)
        for segment, samples in zip(segments, np.transpose(observations)):
            prefix = f"{backend} {workload}{segment}"
            stats[prefix + " mean (s)"] = np.mean(samples)
            stats[prefix + " std (s)"] = np.std(samples)
    return stats


def complexity(model, family):
    if family == "et":
        trees = len(model.estimators_)
        leaves = sum(est.tree_.n_leaves for est in model.estimators_)
        nodes = sum(est.tree_.node_count for est in model.estimators_)
    elif family == "xgb":
        table = model.get_booster().trees_to_dataframe()
        trees, leaves, nodes = table.Tree.nunique(), (table.Feature == "Leaf").sum(), len(table)
    else:
        table = model.booster_.trees_to_dataframe()
        trees, leaves, nodes = table.tree_index.nunique(), table.split_feature.isna().sum(), len(table)
    return {"Trees": trees, "Leaves": leaves, "Nodes": nodes, "Leaves/Tree": leaves/trees,
            "Nodes/Tree": nodes/trees, "Size (MiB)": len(pickle.dumps(model)) / 1024**2}


def metrics(y, pred, classifier, span):
    if classifier:
        return {"Accuracy": accuracy_score(y, pred)}
    rmse = np.sqrt(mean_squared_error(y, pred))
    return {"RMSE": rmse, "Relative RMSE (%)": 100*rmse/span if span else np.nan,
            "R2": r2_score(y, pred)}


def evaluate(model, family, classifier, X, y, span, args, gpu):
    pred = model.predict(X)
    row = metrics(y, pred, classifier, span)
    row.update(complexity(model, family))
    row.update(benchmark(model, X, args))
    if gpu:
        cp, cuml, fil = gpu
        with tempfile.TemporaryDirectory() as tmp, cuml.using_output_type("cupy"):
            device_model = convert_fil(model, family, classifier, fil, Path(tmp))
            other, _ = gpu_call(device_model, X, cp)
            other = other.reshape(-1)
            if other.shape != pred.shape or not np.isfinite(other).all():
                raise ValueError("FIL must return one finite prediction per validation row")
            if classifier:
                mismatch = other != pred
            else:
                mismatch = ~np.isclose(other, pred, atol=1e-5, rtol=1e-4)
            row["FIL mismatch rows"] = int(np.count_nonzero(mismatch))
            row["FIL max absolute difference"] = float(np.max(np.abs(other - pred)))
            row.update({"FIL " + k: v for k, v in metrics(y, other, classifier, span).items()})
            row.update(benchmark(device_model, X, args, cp))
    return row


def rank_features(model, X, y, cols, dataset, name, scoring, repeats):
    scores = permutation_importance(model, X, y, scoring=scoring, n_repeats=repeats,
                                    n_jobs=1, random_state=42)
    if not np.isfinite(scores.importances).all():
        raise ValueError(f"{dataset}/{name}: nonfinite permutation scores")
    table = pd.DataFrame({"Dataset": dataset, "Model": name, "feature": cols,
                          "importance": scores.importances_mean, "std": scores.importances_std,
                          "scoring": scoring, "n_repeats": repeats, "n_samples": len(y)})
    table = table.sort_values(["importance", "feature"], ascending=[False, True])
    table["rank"] = range(1, len(cols)+1)
    return table


def save(table, path):
    tmp = path.with_suffix(".tmp")
    table.to_csv(tmp, index=False)
    tmp.replace(path)


def report(raw, output, gpu):
    relative = ["Nodes", "Size (MiB)", "CPU single mean (s)", "CPU dataset mean (s)"]
    if gpu:
        relative += ["GPU single overall mean (s)", "GPU dataset overall mean (s)"]
    absolute = ["Accuracy", "Relative RMSE (%)", "R2"]
    baseline = raw[raw.Stage == 0].set_index(KEY).reindex(pd.MultiIndex.from_frame(raw[KEY]))
    for metric in absolute + relative:
        ref = baseline[metric].to_numpy()
        diff = raw[metric] - ref
        if metric in absolute:
            raw["Delta " + metric] = diff
        else:
            raw[f"Change {metric} (%)"] = 100 * diff / np.where(ref == 0, np.nan, ref)
    save(raw, output / "ablation_results.csv")
    for (dataset, name), group in raw.groupby(KEY):
        save(group, output / f"{dataset}_{name}_ablation.csv")
    for (dataset, task), group in raw.groupby(["Dataset", "Task"]):
        for metric in (absolute[:1] if task == "classifier" else absolute[1:]) + relative:
            if group[metric].isna().all():
                continue
            fig, ax = plt.subplots(figsize=(6, 4))
            for name, series in group.groupby("Model"):
                ax.plot(series.Stage, series[metric], marker="o", label=name)
            ax.set(xlabel="Features removed (stage)", ylabel=metric, xticks=range(7),
                   title=f"{dataset} · {task}")
            ax.legend()
            ax.grid(alpha=.35)
            fig.tight_layout()
            fig.savefig(output / f"{dataset}_{task}_{metric}.png", dpi=180)
            plt.close(fig)


def run(args):
    # Load once to keep row membership fixed across models, PFI and all stages.
    datasets = {d: read_dataset(args.data_dir, d, args.labels_dir) for d in args.datasets}
    gpu = None if args.cpu_only else gpu_setup()
    output = args.output_dir or Path(datetime.now().strftime("shadow-ablation-%Y%m%d-%H%M%S-%f"))
    output.mkdir(parents=True, exist_ok=False)
    print(f"Results: {output.resolve()}", flush=True)
    rows, rankings, orders = [], [], {}
    for stage in range(7):
        for dataset, (cols, groups, span) in datasets.items():
            for task, (train, y_train, val, y_val) in groups.items():
                classifier = task == "classifier"
                for family in FAMILIES:
                    name = f"{family}-{task}"
                    key = (dataset, name)
                    removed = orders[key][:stage] if stage else []
                    keep = [j for j, col in enumerate(cols) if col not in removed]
                    X = np.ascontiguousarray(train[:, keep]) if stage else train
                    V = np.ascontiguousarray(val[:, keep]) if stage else val
                    assert X.shape[1] == V.shape[1] == 10-stage
                    print(f"{dataset} {name} stage {stage}, validation n={len(V)}", flush=True)
                    model = fit_model(family, classifier, X, y_train, gpu, args.smoke_test)
                    row = {"Dataset": dataset, "Model": name, "Stage": stage,
                           "Features removed": stage, "Features remaining": len(keep),
                           "Reduction (%)": 10*stage, "Newly removed": removed[-1] if stage else "",
                           "Removed features": ",".join(removed),
                           "Remaining features": ",".join(cols[j] for j in keep),
                           "Task": task, "Training rows": len(X), "Validation rows": len(V),
                           "Validation GRVI range": span, "Zero GRVI range": span == 0,
                           "Warmups": args.warmups, "Timing repeats": args.timing_repeats}
                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore", category=UserWarning,
                            message=r"X does not have valid feature names, but LGBM(Classifier|Regressor) was fitted with feature names")
                        row.update(evaluate(model, family, classifier, V, y_val, span, args, gpu))
                        rows.append(row)
                        raw = pd.DataFrame(rows).sort_values(KEY + ["Stage"])
                        save(raw, output / "ablation_results_raw.csv")
                        if stage == 0:
                            scoring = args.classifier_scoring if classifier else args.regressor_scoring
                            table = rank_features(model, V, y_val, cols, dataset, name,
                                                  scoring, args.pfi_repeats)
                            orders[key] = table.feature.tolist()[::-1]
                            assert sorted(orders[key]) == sorted(FEATURES)
                            save(table, output / f"{dataset}_{name}_permutation_importance.csv")
                            rankings.append(table)
                            save(pd.concat(rankings).sort_values(KEY + ["rank"]),
                                 output / "permutation_importance.csv")
                    del model
        if stage == 0:
            plan = [dict(Dataset=d, Model=m, **{f"Stage {i}": f for i, f in enumerate(fs[:6], 1)})
                    for (d, m), fs in orders.items()]
            save(pd.DataFrame(plan).sort_values(KEY), output / "feature_removal_plan.csv")
    assert len(raw) == 63 * len(datasets) and not raw.duplicated(KEY + ["Stage"]).any()
    report(raw, output, gpu)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data_dir", type=Path, nargs="?", help="Directory containing the real CSVs")
    parser.add_argument("--datasets", nargs="+", default=["trees-dl-real", "trees-gt-real"])
    parser.add_argument("--labels-dir", type=Path, help="Directory of matching *-shadows.csv companions")
    parser.add_argument("--output-dir", type=Path, help="New directory (default: timestamped)")
    parser.add_argument("--cpu-only", action="store_true", help="Skip CUDA training and FIL measurements")
    parser.add_argument("--classifier-scoring", default="accuracy")
    parser.add_argument("--regressor-scoring", default="neg_root_mean_squared_error")
    parser.add_argument("--pfi-repeats", type=int, default=10)
    parser.add_argument("--warmups", type=int, default=20)
    parser.add_argument("--timing-repeats", type=int, default=100)
    parser.add_argument("--smoke-test", action="store_true",
                        help="Use two synthetic datasets, three trees, and short benchmarks")
    args = parser.parse_args()
    if len(set(args.datasets)) != len(args.datasets) or any(Path(d).name != d for d in args.datasets):
        parser.error("Dataset names must be unique file stems")
    if min(args.pfi_repeats, args.timing_repeats) < 1 or args.warmups < 0:
        parser.error("Repetitions must be positive and warmups nonnegative")
    for scoring in (args.classifier_scoring, args.regressor_scoring):
        get_scorer(scoring)
    if args.smoke_test:
        if args.data_dir:
            parser.error("--smoke-test generates its own data; omit data_dir")
        args.datasets = ["smoke-dl", "smoke-gt"]
        args.pfi_repeats, args.warmups, args.timing_repeats = 2, 1, 2
        with tempfile.TemporaryDirectory() as tmp:
            args.data_dir = Path(tmp)
            rng = np.random.default_rng(42)
            for name in args.datasets:
                frame = pd.DataFrame(rng.normal(size=(400, 10)), columns=FEATURES[::-1])
                frame["sunRoll"], frame["camRoll"] = 180., 0.
                frame["shadows"] = (frame.illumG + frame.sunYaw > 0).astype(int)
                frame["grviOut"] = np.where(frame.shadows, frame.grviIn, frame.meanRefR) + .1*frame.camYaw
                frame.to_csv(args.data_dir / f"{name}.csv", index=False)
            run(args)
    elif args.data_dir:
        run(args)
    else:
        parser.error("Provide data_dir or --smoke-test")


if __name__ == "__main__":
    main()
