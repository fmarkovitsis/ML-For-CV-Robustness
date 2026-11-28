#!/usr/bin/env python3
# # PCA dimensionality reduction — ET, XGBoost, LightGBM
#
# Four datasets × three models × seven stages = 84 model training runs. The two constant features (`sunRoll`, `camRoll`) are removed first. For each dataset, fit StandardScaler and a full 10-component PCA **only on the training split**, once. Keep the leading 10 − stage components, in descending explained variance order, without whitening. Stage 0 uses all ten PCs (not the original ten features); stage 6 uses four. The original 90/10 split, fixed hyperparameters, seed, metrics and model-only CPU/FIL timing are preserved. The same PCA basis is used for all three models of a dataset.
#
# In addition, measure preprocessing and end-to-end inference with a CPU-based scaler/PCA projection, including the GPU transfers for the GPU pipeline. Model-only timing excludes preprocessing, as before. `Size (MiB)` is the pickled estimator size; `Pipeline size (MiB)` includes the fitted scaler and the retained PCA projection. These are serialized sizes, not peak RAM/VRAM. PCA fit and model training are outside all inference timings. All times are seconds. A separate optional original-feature control (disabled by default) can be enabled for a direct same-run comparison; it does not enter the PCA stage reports.
#
# The existing held-out 10% split is used for comparison; if used to select the final component count, treat it as validation rather than an independent test. No permutation importance is used.

def main():
    import argparse
    import gc
    import pickle
    import tempfile
    import time
    import warnings
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import torch
    import xgboost as xgb
    from lightgbm import LGBMRegressor
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.metrics import mean_squared_error, r2_score

    # Standalone paths; override them with command-line arguments.
    parser = argparse.ArgumentParser(description="Run PCA ablation for four datasets and three tree models.")
    parser.add_argument('--data-dir', type=Path, default=Path('.'), help='Directory containing the four dataset CSVs (default: current directory).')
    parser.add_argument('--output-dir', type=Path, default=Path('feature_ablation/pca'), help='Output directory (default: feature_ablation/pca).')
    parser.add_argument('--cpu', action='store_true', help='Disable GPU training and benchmarking.')
    parser.add_argument('--raw-baseline', action='store_true', help='Also train 12 original-feature baseline models.')
    args = parser.parse_args()
    DATA_DIR = args.data_dir
    OUTPUT_DIR = args.output_dir
    DATASETS = ['notrees-dl', 'notrees-gt', 'trees-dl-aoi', 'trees-gt-aoi']
    MODELS = ['et', 'xgb', 'lgbm']
    SEED = 42
    WARMUP = 20
    REPEATS = 100
    RUN_RAW_BASELINE = args.raw_baseline  # Adds 12 original-feature control runs when enabled.
    BENCHMARK_PIPELINE = True  # Also time CPU scaler/PCA + CPU or GPU inference.
    RUN_GPU = not args.cpu  # GPU enabled by default, as in the notebook.

    # Prevent this specific warning from adding output overhead to CPU timing.
    warnings.filterwarnings(
        "ignore",
        message="X does not have valid feature names, but LGBMRegressor was fitted with feature names",
        category=UserWarning,
    )

    if RUN_GPU:
        import cupy as cp
        import cuml
        from cuml import ForestInference

    missing = [str(DATA_DIR / f"{name}.csv") for name in DATASETS if not (DATA_DIR / f"{name}.csv").is_file()]
    if missing:
        parser.error("Missing dataset files: " + ", ".join(missing))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Original tuned model settings (not retuned during ablation).
    # LGBM used nl-1 in its actual constructor: 256-1 = 255 leaves.
    ET = dict(n_estimators=50, max_depth=21, min_samples_leaf=4, max_features=1.0)
    X = dict(n_estimators=500, max_depth=15, min_child_weight=3, learning_rate=0.05)
    LGBM = dict(n_estimators=450, min_child_samples=15, num_leaves=255, colsample_bytree=0.7)

    FEATURES = ['grviIn', 'meanRefR', 'meanRefG', 'illumR', 'illumG',
                'blockIdx', 'sunPitch', 'sunYaw', 'camPitch', 'camYaw']

    def load_dataset(dataset_name):
        dataset = pd.read_csv(DATA_DIR / f'{dataset_name}.csv')
        labels = dataset['grviOut'].to_numpy(dtype=np.float32)
        frame = dataset.drop(columns=['grviOut', 'sunRoll', 'camRoll'])
        assert len(frame.columns) == 10 and set(frame.columns) == set(FEATURES), frame.columns
        # Retain original CSV feature order, just as in the original notebook.
        inputs = frame.to_numpy(dtype=np.float32)
        n_total = len(inputs)
        n_train = int(0.9 * n_total)
        n_val = int(0.1 * n_total)
        g = torch.Generator().manual_seed(SEED)
        perm = torch.randperm(n_total, generator=g).numpy()
        train_idx = perm[:n_train]
        val_idx = perm[n_train:n_train + n_val]
        return (inputs[train_idx], labels[train_idx], inputs[val_idx],
                labels[val_idx], list(frame.columns))


    def make_model(name):
        if name == 'et':
            return ExtraTreesRegressor(**ET, random_state=SEED)
        if name == 'xgb':
            # GPU training syntax changed in XGBoost 2.0.
            major = int(xgb.__version__.split('.')[0])
            if RUN_GPU:
                gpu_params = (dict(tree_method='hist', device='cuda:0') if major >= 2
                              else dict(tree_method='gpu_hist', gpu_id=0))
            else:
                gpu_params = dict(tree_method='hist')
            return xgb.XGBRegressor(**X, **gpu_params, random_state=SEED)
        if name == 'lgbm':
            return LGBMRegressor(**LGBM, random_state=SEED, verbosity=-1)
        raise ValueError(name)


    def prepare_cpu_prediction(model, name):
        # Prevent native XGB .predict() from timing GPU work under the CPU label.
        # The trained trees are unchanged; FIL is benchmarked separately.
        if name == 'xgb':
            if int(xgb.__version__.split('.')[0]) >= 2:
                model.set_params(device='cpu')
            else:
                model.set_params(predictor='cpu_predictor')


    def make_fil_model(model, name):
        if name == 'et':
            return ForestInference.load_from_sklearn(model)
        with tempfile.TemporaryDirectory() as directory:
            if name == 'xgb':
                path = str(Path(directory) / 'model.json')
                model.save_model(path)
                return ForestInference.load(path, model_type='xgboost_json')
            if name == 'lgbm':
                path = str(Path(directory) / 'model.txt')
                model.booster_.save_model(path)
                return ForestInference.load(path, model_type='lightgbm',
                                            is_classifier=False, output_type='cupy')
        raise ValueError(name)


    def prediction_metrics(labels, prediction):
        rmse = float(np.sqrt(mean_squared_error(labels, prediction)))
        span = float(labels.max() - labels.min())
        return {'RMSE': rmse, 'Relative RMSE (%)': rmse * 100 / span if span else np.nan,
                'R2': float(r2_score(labels, prediction))}


    def get_model_complexity(model, name):
        if name == 'et':
            trees = len(model.estimators_)
            leaves = sum(t.tree_.n_leaves for t in model.estimators_)
            nodes = sum(t.tree_.node_count for t in model.estimators_)
        elif name == 'xgb':
            df = model.get_booster().trees_to_dataframe()
            trees = df['Tree'].nunique()
            leaves = (df['Feature'] == 'Leaf').sum()
            nodes = len(df)
        elif name == 'lgbm':
            df = model.booster_.trees_to_dataframe()
            trees = df['tree_index'].nunique()
            leaves = df['split_feature'].isna().sum()
            nodes = len(df)
        return {'Trees': int(trees), 'Leaves': int(leaves), 'Nodes': int(nodes),
                'Leaves/Tree': leaves / trees, 'Nodes/Tree': nodes / trees,
                'Size (MiB)': len(pickle.dumps(model)) / (1024 ** 2)}


    def timing_stats(prefix, values):
        # Same population standard deviation convention as the original notebook.
        return {f'{prefix} mean (s)': float(np.mean(values)),
                f'{prefix} std (s)': float(np.std(values))}


    def benchmark_cpu(model, val_inputs, single):
        def sample(i):
            j = i % len(val_inputs)
            return val_inputs[j:j+1] if single else val_inputs
        for i in range(WARMUP):
            model.predict(sample(i))
        times = []
        for i in range(REPEATS):
            x = sample(i)
            t0 = time.perf_counter()
            model.predict(x)
            times.append(time.perf_counter() - t0)
        return timing_stats('CPU single' if single else 'CPU dataset', times)


    def benchmark_gpu(model, val_inputs, single):
        def sample(i):
            j = i % len(val_inputs)
            return val_inputs[j:j+1] if single else val_inputs
        sync = cp.cuda.Device().synchronize
        h2d, inference, d2h, overall = [], [], [], []
        with cuml.using_output_type('cupy'):
            for i in range(WARMUP):
                x_gpu = cp.asarray(sample(i), dtype=cp.float32)
                pred_gpu = model.predict(x_gpu)
                cp.asnumpy(pred_gpu)
            sync()
            for i in range(REPEATS):
                x = sample(i)
                sync()
                t0 = time.perf_counter()
                x_gpu = cp.asarray(x, dtype=cp.float32)
                sync()
                t1 = time.perf_counter()
                pred_gpu = model.predict(x_gpu)
                sync()
                t2 = time.perf_counter()
                pred_cpu = cp.asnumpy(pred_gpu)
                sync()
                t3 = time.perf_counter()
                h2d.append(t1 - t0)
                inference.append(t2 - t1)
                d2h.append(t3 - t2)
                overall.append(t3 - t0)
        prefix = 'GPU single' if single else 'GPU dataset'
        result = {}
        for label, values in [('CPU to GPU', h2d), ('inference', inference),
                              ('GPU to CPU', d2h), ('overall', overall)]:
            result.update(timing_stats(f'{prefix} {label}', values))
        return result


    # Fit preprocessing on training data only, using one shared basis per dataset.
    def fit_pca(train_inputs, columns, dataset_name):
        scaler = StandardScaler().fit(train_inputs)
        pca = PCA(n_components=len(columns), svd_solver='full', whiten=False)
        pca.fit(scaler.transform(train_inputs))
        ratio = pca.explained_variance_ratio_.astype(np.float64)
        variance = pd.DataFrame({
            'Dataset': dataset_name,
            'Component': [f'PC{i}' for i in range(1, len(columns)+1)],
            'Components retained': np.arange(1, len(columns)+1),
            'Explained variance': pca.explained_variance_,
            'Explained variance ratio': ratio,
            'Cumulative explained variance ratio': np.cumsum(ratio),
            'Cumulative explained variance (%)': 100*np.cumsum(ratio),
        })
        loadings = pd.DataFrame(pca.components_.T, index=columns,
                                columns=variance['Component'].tolist())
        loadings.index.name = 'Feature'
        loadings.to_csv(OUTPUT_DIR / f'{dataset_name}_pca_loadings.csv')
        variance.to_csv(OUTPUT_DIR / f'{dataset_name}_explained_variance.csv', index=False)
        return scaler, pca, variance


    def projection_state(scaler, pca, k):
        # Only retain projection parameters needed for this stage at inference.
        return {'scaler': scaler,
                'pca_mean': pca.mean_.copy(),
                'components': np.ascontiguousarray(pca.components_[:k]).copy()}


    def project(x, state):
        scaled = state['scaler'].transform(x)
        # Equivalent to non-whitened PCA.transform(x)[:, :k].
        projected = (scaled - state['pca_mean']) @ state['components'].T
        return np.ascontiguousarray(projected, dtype=np.float32)


    def benchmark_pipeline(model, raw_inputs, state, single, gpu=False):
        # Start with the original ten input features; end with predictions on CPU.
        # On the GPU path, preprocessing still runs on the CPU.
        def sample(i):
            j = i % len(raw_inputs)
            return raw_inputs[j:j+1] if single else raw_inputs

        def run(x):
            z = project(x, state)
            if gpu:
                return cp.asnumpy(model.predict(cp.asarray(z, dtype=cp.float32)))
            return model.predict(z)

        if gpu:
            sync = cp.cuda.Device().synchronize
            context = cuml.using_output_type('cupy')
        else:
            from contextlib import nullcontext
            sync = lambda: None
            context = nullcontext()
        preprocess, overall = [], []
        with context:
            for i in range(WARMUP):
                run(sample(i))
            sync()
            for i in range(REPEATS):
                x = sample(i)
                sync()
                t0 = time.perf_counter()
                z = project(x, state)
                t1 = time.perf_counter()
                if gpu:
                    pred = cp.asnumpy(model.predict(cp.asarray(z, dtype=cp.float32)))
                else:
                    pred = model.predict(z)
                sync()
                t2 = time.perf_counter()
                preprocess.append(t1 - t0)
                overall.append(t2 - t0)
        prefix = ('GPU' if gpu else 'CPU') + (' single' if single else ' dataset')
        return {**timing_stats(prefix + ' PCA preprocessing', preprocess),
                **timing_stats(prefix + ' pipeline overall', overall)}


    def evaluate_stage(model, dataset_name, model_name, stage, val_inputs, val_labels,
                       raw_val, state, variance):
        is_pca = state is not None
        k = val_inputs.shape[1]
        assert k == (10-stage if is_pca else 10)
        removed = [f'PC{i}' for i in range(10, k, -1)] if is_pca else []
        remaining = [f'PC{i}' for i in range(1,k+1)] if is_pca else []
        row = {'Dataset': dataset_name, 'Model': model_name, 'Stage': stage,
               'Representation': 'PCA' if is_pca else 'Original features',
               'Features removed': stage if is_pca else 0,
               'Features remaining': k, 'Reduction (%)': stage*10 if is_pca else 0,
               'Newly removed': removed[-1] if removed else '',
               'Removed features': ', '.join(removed),
               'Remaining features': ', '.join(remaining),
               'Components removed': stage if is_pca else np.nan,
               'Components retained': k if is_pca else np.nan,
               'Cumulative explained variance (%)': float(variance.iloc[k-1]['Cumulative explained variance (%)']) if is_pca else np.nan}
        row.update(prediction_metrics(val_labels, model.predict(val_inputs)))
        row.update(get_model_complexity(model, model_name))
        row['Preprocessing size (MiB)'] = len(pickle.dumps(state))/(1024**2) if is_pca else 0.0
        row['Pipeline size (MiB)'] = len(pickle.dumps((model,state)))/(1024**2) if is_pca else row['Size (MiB)']
        for single in (True, False):
            row.update(benchmark_cpu(model, val_inputs, single))
            if BENCHMARK_PIPELINE and is_pca:
                row.update(benchmark_pipeline(model, raw_val, state, single))
        if RUN_GPU:
            fil_model = make_fil_model(model, model_name)
            with cuml.using_output_type('cupy'):
                pred_gpu = cp.asnumpy(fil_model.predict(cp.asarray(val_inputs)))
            row.update({f'FIL {key}': val for key,val in prediction_metrics(val_labels,pred_gpu).items()})
            for single in (True, False):
                row.update(benchmark_gpu(fil_model, val_inputs, single))
                if BENCHMARK_PIPELINE and is_pca:
                    row.update(benchmark_pipeline(fil_model, raw_val, state, single, gpu=True))
            del fil_model, pred_gpu
            gc.collect()
            cp.get_default_memory_pool().free_all_blocks()
        return row


    # Train each dataset/model/stage and checkpoint results after every finished run.
    results, raw_results, variance_tables = [], [], []
    for dataset_name in DATASETS:
        train_full, train_labels, val_full, val_labels, columns = load_dataset(dataset_name)
        train_full = np.ascontiguousarray(train_full)
        val_full = np.ascontiguousarray(val_full)
        scaler, pca, variance = fit_pca(train_full, columns, dataset_name)
        variance_tables.append(variance)
        pd.concat(variance_tables, ignore_index=True).to_csv(OUTPUT_DIR / 'pca_explained_variance.csv', index=False)

        # Validate projection against sklearn before starting model training.
        check = val_full[:min(128, len(val_full))]
        np.testing.assert_allclose(project(check, projection_state(scaler,pca,10)),
                                   pca.transform(scaler.transform(check)), rtol=1e-4, atol=1e-5)
        print(variance.to_string(index=False))
        if RUN_RAW_BASELINE:
            for model_name in MODELS:
                print(f'{dataset_name} | {model_name} | original-feature control', flush=True)
                model = make_model(model_name)
                model.fit(train_full, train_labels)
                prepare_cpu_prediction(model, model_name)
                row = evaluate_stage(model,dataset_name,model_name,-1,val_full,val_labels,val_full,None,None)
                row['Remaining features'] = ', '.join(columns)
                raw_results.append(row)
                pd.DataFrame(raw_results).to_csv(OUTPUT_DIR / 'original_feature_baselines.csv', index=False)
                del model
                gc.collect()

        for stage in range(7):
            k = 10-stage
            state = projection_state(scaler, pca, k)
            train_inputs = project(train_full, state)
            val_inputs = project(val_full, state)
            for model_name in MODELS:
                print(f'{dataset_name} | {model_name} | stage {stage} | {k} PCs', flush=True)
                model = make_model(model_name)
                model.fit(train_inputs, train_labels)
                prepare_cpu_prediction(model, model_name)
                row = evaluate_stage(model, dataset_name, model_name, stage,
                                     val_inputs, val_labels, val_full, state, variance)
                results.append(row)
                pd.DataFrame(results).sort_values(['Dataset','Model','Stage']).to_csv(
                    OUTPUT_DIR / 'ablation_results_raw.csv', index=False)
                print(f"  Relative RMSE: {row['Relative RMSE (%)']:.4f}% | R2: {row['R2']:.5f} | Nodes: {row['Nodes']:,}", flush=True)
                del model
                gc.collect()
            del train_inputs, val_inputs, state
        del train_full, train_labels, val_full, val_labels, scaler, pca

    results_df = pd.DataFrame(results).sort_values(['Dataset','Model','Stage']).reset_index(drop=True)
    assert len(results_df) == len(DATASETS)*len(MODELS)*7


    # Compare each stage against its own newly trained 10-component PCA baseline.
    results_df = pd.DataFrame(results).sort_values(["Dataset", "Model", "Stage"]).reset_index(drop=True)
    keys = ['Dataset', 'Model']
    metrics = ['Relative RMSE (%)', 'R2', 'Nodes', 'Size (MiB)',
               'CPU single mean (s)', 'CPU dataset mean (s)']
    if RUN_GPU:
        metrics += ['GPU single overall mean (s)', 'GPU dataset overall mean (s)']
    metrics += ['Pipeline size (MiB)']
    if BENCHMARK_PIPELINE:
        metrics += ['CPU single pipeline overall mean (s)', 'CPU dataset pipeline overall mean (s)']
        if RUN_GPU:
            metrics += ['GPU single pipeline overall mean (s)', 'GPU dataset pipeline overall mean (s)']
    base = results_df.loc[results_df['Stage'].eq(0), keys + metrics].set_index(keys)
    report = results_df.copy()
    for metric in metrics:
        reference = report.set_index(keys).index.map(base[metric])
        if metric in ['Relative RMSE (%)', 'R2']:
            # Relative RMSE is already a percentage: report its change in percentage points.
            report[f'Delta {metric}'] = report[metric] - np.asarray(reference)
        else:
            ref = np.asarray(reference, dtype=float)
            report[f'Change {metric} (%)'] = 100 * (report[metric] - ref) / ref

    report.to_csv(OUTPUT_DIR / 'ablation_results.csv', index=False)
    summary_cols = ['Stage', 'Newly removed', 'Components retained', 'Cumulative explained variance (%)', 'Relative RMSE (%)',
                    'R2', 'Nodes', 'Size (MiB)', 'CPU single mean (s)', 'CPU dataset mean (s)']
    if RUN_GPU:
        summary_cols += ['GPU single overall mean (s)', 'GPU dataset overall mean (s)']
    for (d, m), group in report.groupby(keys, sort=False):
        print(f'\n{d} — {m.upper()}')
        print(group[summary_cols].to_string(index=False))
        group.to_csv(OUTPUT_DIR / f'{d}_{m}_ablation.csv', index=False)

    # Plot the progression: one figure per dataset and metric.
    import matplotlib
    matplotlib.use("Agg")  # Save plots without opening blocking GUI windows.
    import matplotlib.pyplot as plt

    plot_metrics = ['Relative RMSE (%)', 'R2', 'Nodes', 'Size (MiB)',
                    'CPU single mean (s)', 'CPU dataset mean (s)']
    if RUN_GPU:
        plot_metrics += ['GPU single overall mean (s)', 'GPU dataset overall mean (s)']
    plot_metrics += ['Pipeline size (MiB)']
    if BENCHMARK_PIPELINE:
        plot_metrics += ['CPU single pipeline overall mean (s)', 'CPU dataset pipeline overall mean (s)']
        if RUN_GPU:
            plot_metrics += ['GPU single pipeline overall mean (s)', 'GPU dataset pipeline overall mean (s)']
    for d in DATASETS:
        for metric in plot_metrics:
            fig, ax = plt.subplots(figsize=(6, 4))
            for m in MODELS:
                group = report[(report['Dataset'] == d) & (report['Model'] == m)].sort_values('Stage')
                ax.plot(group['Stage'], group[metric], marker='o', label=m.upper())
            ax.set_xticks(range(7))
            ax.set_xlabel('Number of principal components removed (out of 10)')
            ax.set_ylabel(metric)
            ax.set_title(d)
            ax.legend()
            ax.grid(alpha=0.25)
            fig.tight_layout()
            filename = ''.join(c if c.isalnum() else '_' for c in metric).strip('_').lower()
            fig.savefig(OUTPUT_DIR / f'{d}_{filename}.png', dpi=300)
            plt.close(fig)


    # Cumulative explained variance vs. number of retained PCs (all 1–10).
    variance_df = pd.concat(variance_tables, ignore_index=True)

    def variance_plot(datasets, filename):
        fig, ax = plt.subplots(figsize=(6,4))
        for dataset_name in datasets:
            data = variance_df[variance_df['Dataset'].eq(dataset_name)]
            ax.plot(data['Components retained'], data['Cumulative explained variance (%)'],
                    marker='o', label=dataset_name)
        ax.set_xticks(range(1,11))
        ax.set_xlim(0.8,10.2)
        ax.set_ylim(0,101)
        ax.set_xlabel('Number of principal components retained')
        ax.set_ylabel('Cumulative explained variance (%)')
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / f'{filename}.png', dpi=300)
        plt.close(fig)

    for d in DATASETS:
        variance_plot([d], f'{d}_cumulative_explained_variance')
    variance_plot(DATASETS, 'all_datasets_cumulative_explained_variance')


if __name__ == "__main__":
    main()
