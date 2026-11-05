"""Run the reproducible Milestone 1 clustering baseline."""
import hashlib
import json
import platform
import time
import numpy as np
import pandas as pd
import sklearn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from threadpoolctl import threadpool_limits
from src.clustering.data import load_data, make_features, NUMERIC, CATEGORICAL, SOURCE_FEATURES, URL
from src.clustering.preprocessing import build_preprocessor
from src.artifacts.saver import save_artifact
from src.utils.config import load_config, load_yaml, resolve

def run(model='baseline', n_jobs=1, save_artifacts=True):
    """Run the clustering baseline using the shared project layout."""
    with threadpool_limits(limits=max(1, n_jobs)):
        return _run(model, save_artifacts)


def _run(model, save_artifacts):
    if model not in ('baseline', 'kmeans'):
        raise ValueError(f'Unknown clustering model: {model}')
    cfg = load_config()
    config = {'seed': cfg['project']['seed'], **load_yaml('configs/clustering.yaml')}
    for key in ['n_clusters', 'n_init', 'max_iter', 'silhouette_sample_size', 'plot_sample_size']:
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    if not 2 <= config['n_clusters'] < config['silhouette_sample_size']:
        raise ValueError('Require 2 <= n_clusters < silhouette_sample_size')
    out = resolve(cfg['paths']['outputs_dir']) / 'clustering'
    out.mkdir(parents=True, exist_ok=True)
    df = load_data(cfg)
    if len(df) <= config['n_clusters']:
        raise ValueError('Not enough rows for the configured cluster count')
    x = make_features(df)
    audit = pd.DataFrame({'dtype': df.dtypes.astype(str), 'missing': df.isna().sum(),
                          'unique_nonmissing': df.nunique()})
    audit.to_csv(out / 'data_audit.csv', index_label='feature')
    df.select_dtypes(include='number').describe().T.to_csv(out / 'numeric_summary.csv')
    quality = {
        'rows': len(df), 'source_columns': len(df.columns),
        'duplicate_rows_after_string_cleanup': int(df.duplicated().sum()),
        'zero_nights_rows': int(x.TotalNights.eq(0).sum()),
        'zero_known_guests_rows': int(df[['Adults', 'Children', 'Babies']].sum(axis=1, min_count=3).eq(0).sum()),
        'missing_children_rows': int(df.Children.isna().sum()),
        'rows_removed': 0,
    }
    (out / 'data_quality.json').write_text(json.dumps(quality, indent=2))
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, col in zip(axes.flat, NUMERIC):
        ax.hist(x[col].dropna(), bins=40, color='#287c8e')
        ax.set(title=col, ylabel='Bookings')
    axes.flat[-1].bar(CATEGORICAL, [x[c].nunique() for c in CATEGORICAL], color='#287c8e')
    axes.flat[-1].tick_params(axis='x', rotation=25)
    axes.flat[-1].set_title('Categorical cardinality')
    fig.suptitle('Input distributions before preprocessing'); fig.tight_layout()
    fig.savefig(out / 'feature_distributions.png', dpi=160); plt.close(fig)
    prep = build_preprocessor()
    t0 = time.perf_counter()
    z = prep.fit_transform(x)
    prep_time = time.perf_counter() - t0
    model = KMeans(n_clusters=config['n_clusters'], random_state=config['seed'],
                   n_init=config['n_init'], max_iter=config['max_iter'], init='k-means++')
    t0 = time.perf_counter(); labels = model.fit_predict(z)
    fit_time = time.perf_counter() - t0
    sample = np.sort(np.random.default_rng(config['seed']).choice(len(z), min(config['silhouette_sample_size'],len(z)), replace=False))
    pd.DataFrame({'source_row_0based': sample}).to_csv(out / 'silhouette_sample_rows.csv', index=False)
    metrics = {'algorithm': 'KMeans', 'configuration': 'untuned_baseline', **config,
               'rows_fit': len(z), 'transformed_features': z.shape[1],
               'silhouette': float(silhouette_score(z[sample], labels[sample])),
               'silhouette_rows': len(sample),
               'davies_bouldin': float(davies_bouldin_score(z, labels)),
               'inertia': float(model.inertia_), 'iterations': int(model.n_iter_),
               'preprocessing_seconds': prep_time, 'model_fit_seconds': fit_time}
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    pd.DataFrame([metrics]).to_csv(out / 'metrics.csv', index=False)
    pd.DataFrame({'source_row_0based': np.arange(len(df)), 'cluster': labels}).to_csv(out / 'cluster_assignments.csv', index=False)
    profile = x.assign(cluster=labels)
    sizes = profile.groupby('cluster').size().rename('count').to_frame()
    sizes['percent'] = sizes['count'] / len(x) * 100
    sizes.to_csv(out / 'cluster_sizes.csv')
    numeric = profile.groupby('cluster')[NUMERIC].agg(['mean', 'median'])
    numeric.to_csv(out / 'cluster_numeric_profiles.csv')
    cat_rows = []
    for c in CATEGORICAL:
        table = pd.crosstab(profile.cluster, profile[c].fillna('Missing'), normalize='index')
        for cluster in table.index:
            for value in table.columns:
                cat_rows.append({'cluster': int(cluster), 'feature': c, 'category': value, 'proportion': float(table.loc[cluster,value])})
    cats = pd.DataFrame(cat_rows); cats.to_csv(out / 'cluster_categorical_profiles.csv', index=False)
    pca = PCA(n_components=2, svd_solver='full')
    coordinates = pca.fit_transform(z)  # Visualization only; K-Means used all transformed features.
    plot_rows = np.random.default_rng(config['seed']).choice(len(z), min(config['plot_sample_size'],len(z)), replace=False)
    variance = pca.explained_variance_ratio_
    fig, ax = plt.subplots(figsize=(9,6))
    for c in sorted(sizes.index):
        ids = plot_rows[labels[plot_rows] == c]
        ax.scatter(coordinates[ids,0], coordinates[ids,1], s=6, alpha=.3, label=f'Cluster {c}')
    ax.set(xlabel=f'PC1 ({variance[0]:.1%})', ylabel=f'PC2 ({variance[1]:.1%})',
           title=f'Untuned K-Means: PCA display only | {len(plot_rows):,} sampled bookings')
    ax.legend(markerscale=3); fig.tight_layout(); fig.savefig(out / 'clusters_pca.png', dpi=170); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7,4)); ax.bar(sizes.index.astype(str), sizes['percent'], color='#287c8e')
    ax.set(xlabel='Cluster', ylabel='Share of bookings (%)', title='Baseline cluster sizes')
    fig.tight_layout(); fig.savefig(out / 'cluster_sizes.png', dpi=160); plt.close(fig)
    manifest = {'source_url': URL, 'sha256': hashlib.sha256(resolve(cfg['paths']['raw_data']).read_bytes()).hexdigest(),
                'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__,
                'scikit_learn': sklearn.__version__, 'matplotlib': matplotlib.__version__,
                'pca_explained_variance_ratio': variance.tolist(), 'configuration': config,
                'feature_names': prep.get_feature_names_out().tolist()}
    (out / 'run_manifest.json').write_text(json.dumps(manifest, indent=2))
    from src.clustering.diagnostics import diagnose
    diagnose(x, z, labels, sample, config, out)
    from src.clustering.report import write_report
    write_report(out, metrics, quality, sizes, numeric, cats, variance)
    if save_artifacts:
        save_artifact(Pipeline([('features', FunctionTransformer(make_features)), ('preprocessor', prep), ('kmeans', model)]),
                      'clustering', 'kmeans_baseline', metadata={'input_columns': SOURCE_FEATURES, 'seed': config['seed'], 'metrics': metrics}, cfg=cfg)
        save_artifact(pca, 'clustering', 'visualization_pca', cfg=cfg)
    print(json.dumps(metrics, indent=2))
    return metrics

if __name__ == '__main__':
    run()
