"""Baseline diagnostics; never select parameters or use outcome labels."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_samples, adjusted_rand_score
from sklearn.cluster import KMeans

def diagnose(x, z, labels, sample, config, out):
    values = silhouette_samples(z[sample], labels[sample])
    s = pd.DataFrame({'source_row_0based': sample, 'cluster': labels[sample], 'silhouette': values})
    s.to_csv(out/'silhouette_samples.csv', index=False)
    summary = s.groupby('cluster').silhouette.agg(['count','mean','median','min'])
    summary['negative_fraction'] = s.assign(negative=s.silhouette < 0).groupby('cluster').negative.mean()
    summary.to_csv(out/'silhouette_by_cluster.csv')
    fig, ax=plt.subplots(figsize=(8,5)); bottom=0
    for c, group in s.groupby('cluster'):
        v=np.sort(group.silhouette.to_numpy()); yy=np.arange(bottom,bottom+len(v))
        ax.fill_betweenx(yy,0,v,alpha=.65,label=f'Cluster {c}')
        bottom += len(v)+60
    ax.axvline(values.mean(),color='black',linestyle='--',label='Sample mean')
    ax.set(xlabel='Silhouette coefficient',ylabel='Sampled bookings, grouped by cluster',title='Baseline cohesion and separation')
    ax.legend();fig.tight_layout();fig.savefig(out/'silhouette_plot.png',dpi=160);plt.close(fig)
    trials=[]
    for seed in [7,21,84]:
        other=KMeans(n_clusters=config['n_clusters'], n_init=config['n_init'],max_iter=config['max_iter'],random_state=seed).fit_predict(z)
        trials.append({'seed':seed,'adjusted_rand_vs_baseline':adjusted_rand_score(labels,other)})
    pd.DataFrame(trials).to_csv(out/'seed_stability.csv',index=False)
    rows=[]
    for col in x.select_dtypes(include='number'):
        a=x[col];q1,q3=a.quantile([.25,.75]);iqr=q3-q1
        rows.append({'feature':col,'missing':int(a.isna().sum()),'skewness':a.skew(),
                     'p01':a.quantile(.01),'p50':a.median(),'p99':a.quantile(.99),'max':a.max(),
                     'iqr_flag_count':int(((a<q1-1.5*iqr)|(a>q3+1.5*iqr)).sum())})
    pd.DataFrame(rows).to_csv(out/'input_outlier_summary.csv',index=False)
    lines=['# Review diagnostics','',
        'The fixed baseline is retained. Additional seeds test initialization stability; no seed or parameter is selected by these results.', '',
        '| Seed | Adjusted Rand agreement with baseline |','|---|---:|']
    lines += [f"| {r['seed']} | {r['adjusted_rand_vs_baseline']:.4f} |" for r in trials]
    lines += ['', 'ARI compares two unsupervised assignments, not cancellation labels. High seed agreement does not prove robustness to different features or data samples.', '',
              'Per-cluster silhouette scores and negative-score fractions are in silhouette_by_cluster.csv. Scores use the same configured sample as the baseline; small clusters have less precise estimates.', '',
              'input_outlier_summary.csv records skewness, quantiles and IQR flags. For sparse counts, IQR may be zero and flag any nonzero value; flags are diagnostic and never automatic removal rules.', '',
              'The artifact now includes deterministic feature engineering, so it accepts raw source-column records. Numeric profiles retain observed values (missing values omitted from summaries), while fitting uses imputed values.', '',
              'Milestone 1 baseline requirements are covered. Cluster-count search, systematic optimization and additional algorithms remain Milestone 2 work. Team identity, GitHub history and the other tasks must be supplied by the team.']
    (out/'REVIEW_DIAGNOSTICS.md').write_text('\n'.join(lines)+'\n')
