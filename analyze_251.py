"""
analyze_251.py — Descriptive analysis and visualization of ii-V-I note choices.

Run after extract_251.py to generate plots and comparative statistics.

Usage:
    python analyze_251.py output/251_instances.csv output/251_notes.csv
"""

import sys
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from scipy import stats
from scipy.spatial.distance import jensenshannon
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA

DEGREE_ORDER = ['1', 'b9', '9', 'b3', '3', '11', '#11', '5', 'b13', '13', 'b7', '7']


def plot_scale_degree_profile(notes_df: pd.DataFrame, 
                                group_col: str = None,
                                chord_function: str = None,
                                title: str = 'Scale Degree Profile',
                                out_path: str = None):
    """
    Plot the distribution of scale degrees (relative to key center).
    
    If group_col is specified, overlay distributions for each group value
    (e.g., style, performer).
    """
    df = notes_df.copy()
    if chord_function:
        df = df[df['chord_function'] == chord_function]
    
    fig, ax = plt.subplots(figsize=(12, 5))
    
    if group_col and group_col in df.columns:
        groups = df[group_col].value_counts().head(8).index  # top 8
        for g in groups:
            sub = df[df[group_col] == g]
            counts = sub['scale_degree_global_label'].value_counts()
            # Normalize to proportions
            total = counts.sum()
            props = [counts.get(d, 0) / total for d in DEGREE_ORDER]
            ax.plot(DEGREE_ORDER, props, marker='o', label=g, linewidth=2, alpha=0.8)
        ax.legend(fontsize=9, loc='upper right')
    else:
        counts = df['scale_degree_global_label'].value_counts()
        total = counts.sum()
        props = [counts.get(d, 0) / total for d in DEGREE_ORDER]
        ax.bar(DEGREE_ORDER, props, color='steelblue', alpha=0.8, edgecolor='white')
    
    ax.set_xlabel('Scale Degree (relative to key center)', fontsize=12)
    ax.set_ylabel('Proportion', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    
    if out_path:
        fig.savefig(out_path, dpi=150, bbox_inches='tight')
        print(f"  Saved: {out_path}")
    plt.close(fig)


def plot_chord_function_comparison(notes_df: pd.DataFrame,
                                     out_path: str = None):
    """
    Side-by-side scale-degree distributions for ii, V, and I.
    Uses LOCAL scale degrees (relative to each chord's root).
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    
    for ax, cf in zip(axes, ['ii', 'V', 'I']):
        sub = notes_df[notes_df['chord_function'] == cf]
        counts = sub['scale_degree_local_label'].value_counts()
        total = counts.sum()
        props = [counts.get(d, 0) / total if total > 0 else 0 for d in DEGREE_ORDER]
        
        colors = []
        chord_tone_degrees = {'1', '3', '5', 'b7', '7', 'b3'}
        for d in DEGREE_ORDER:
            colors.append('#2171b5' if d in chord_tone_degrees else '#9ecae1')
        
        ax.bar(DEGREE_ORDER, props, color=colors, edgecolor='white', alpha=0.85)
        ax.set_title(f'{cf} chord', fontsize=13, fontweight='bold')
        ax.set_xlabel('Scale Degree (relative to chord root)')
        ax.grid(axis='y', alpha=0.3)
        ax.tick_params(axis='x', rotation=0)
    
    axes[0].set_ylabel('Proportion')
    fig.suptitle('Note Choice Distribution by Chord Function (local scale degrees)',
                 fontsize=14, y=1.02)
    plt.tight_layout()
    
    if out_path:
        fig.savefig(out_path, dpi=150, bbox_inches='tight')
        print(f"  Saved: {out_path}")
    plt.close(fig)


def plot_metrics_by_group(instances_df: pd.DataFrame,
                           metric: str,
                           group_col: str,
                           title: str = None,
                           out_path: str = None):
    """Box plots of a metric grouped by a categorical variable."""
    df = instances_df.dropna(subset=[metric, group_col])
    
    # Keep groups with at least 10 instances
    group_counts = df[group_col].value_counts()
    valid_groups = group_counts[group_counts >= 10].index
    df = df[df[group_col].isin(valid_groups)]
    
    if len(valid_groups) == 0:
        print(f"  Skipping {metric} by {group_col}: no groups with ≥10 instances")
        return
    
    # Order by median
    medians = df.groupby(group_col)[metric].median().sort_values()
    order = medians.index.tolist()
    
    fig, ax = plt.subplots(figsize=(10, max(4, len(order) * 0.5)))
    
    data_to_plot = [df[df[group_col] == g][metric].values for g in order]
    bp = ax.boxplot(data_to_plot, vert=False, labels=order,
                    patch_artist=True, widths=0.6)
    
    for patch in bp['boxes']:
        patch.set_facecolor('#74a9cf')
        patch.set_alpha(0.7)
    
    ax.set_xlabel(metric, fontsize=12)
    ax.set_title(title or f'{metric} by {group_col}', fontsize=13)
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    
    if out_path:
        fig.savefig(out_path, dpi=150, bbox_inches='tight')
        print(f"  Saved: {out_path}")
    plt.close(fig)


def plot_era_trend(instances_df: pd.DataFrame,
                    metric: str,
                    out_path: str = None):
    """Plot a metric's evolution over recording decades."""
    df = instances_df.copy()
    # Parse year from recordingdate (format varies: might be 'YYYY-MM-DD' or 'YYYY')
    df['year'] = pd.to_numeric(
        df['recordingdate'].astype(str).str[:4], errors='coerce'
    )
    df = df.dropna(subset=['year', metric])
    df = df[df['year'] >= 1920]  # filter invalid dates
    df['decade'] = (df['year'] // 10 * 10).astype(int)
    
    grouped = df.groupby('decade')[metric].agg(['mean', 'std', 'count'])
    grouped = grouped[grouped['count'] >= 5]
    
    if len(grouped) == 0:
        print(f"  Skipping era trend for {metric}: insufficient data")
        return
    
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.errorbar(grouped.index, grouped['mean'], yerr=grouped['std'],
                marker='o', capsize=4, linewidth=2, color='#2171b5')
    
    # Annotate with count
    for dec, row in grouped.iterrows():
        ax.annotate(f"n={int(row['count'])}", (dec, row['mean']),
                    textcoords='offset points', xytext=(0, 12),
                    fontsize=8, ha='center', color='gray')
    
    ax.set_xlabel('Decade', fontsize=12)
    ax.set_ylabel(metric, fontsize=12)
    ax.set_title(f'{metric} over time', fontsize=13)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    
    if out_path:
        fig.savefig(out_path, dpi=150, bbox_inches='tight')
        print(f"  Saved: {out_path}")
    plt.close(fig)


def generate_census(instances_df: pd.DataFrame, out_path: str = None):
    """Print and optionally save a census of ii-V-I instances by axis."""
    lines = []
    lines.append("═" * 60)
    lines.append("ii-V-I INSTANCE CENSUS")
    lines.append("═" * 60)
    lines.append(f"\nTotal instances: {len(instances_df)}")
    lines.append(f"Unique solos: {instances_df.melid.nunique()}")
    lines.append(f"Unique performers: {instances_df.performer.nunique()}")
    
    for col, label in [('style', 'Style'), ('mode', 'Mode'),
                        ('instrument', 'Instrument'), ('tempoclass', 'Tempo Class')]:
        lines.append(f"\n── By {label} ──")
        vc = instances_df[col].value_counts()
        for val, count in vc.items():
            lines.append(f"  {val:20s}: {count:5d} ({100*count/len(instances_df):5.1f}%)")
    
    lines.append(f"\n── Top 15 Performers ──")
    vc = instances_df['performer'].value_counts().head(15)
    for val, count in vc.items():
        lines.append(f"  {val:25s}: {count:5d}")
    
    lines.append(f"\n── Key Centers ──")
    vc = instances_df['key_center'].value_counts()
    for val, count in vc.items():
        lines.append(f"  {val:5s}: {count:5d} ({100*count/len(instances_df):5.1f}%)")
    
    report = '\n'.join(lines)
    print(report)
    
    if out_path:
        Path(out_path).write_text(report)
        print(f"\n  Census saved to: {out_path}")



# ─── Experiment 1: Classification (metric vector vs. histogram) ──────────────

METRIC_COLS = [
    'ct_density_ii', 'ct_density_v', 'ct_density_i',
    'ct_strong_overall', 'ct_weak_overall', 'ct_sw_ratio_overall',
    'extension_rate', 'altered_rate',
    'chromaticism', 'pc_entropy', 'vl_smoothness', 'resolution_strength',
]

DEGREE_COLS = [f'deg_{d}' for d in DEGREE_ORDER]

# Minimum instances per style to include in classification
MIN_STYLE_COUNT = 30


def _filter_viable_styles(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only styles with enough instances for classification."""
    counts = df['style'].value_counts()
    valid = counts[counts >= MIN_STYLE_COUNT].index
    return df[df['style'].isin(valid)].copy()


def _build_histogram_features(df: pd.DataFrame) -> np.ndarray:
    """Build normalized 12-dim pitch-class histogram from degree count columns."""
    raw = df[DEGREE_COLS].values.astype(float)
    row_sums = raw.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1  # avoid division by zero
    return raw / row_sums


def run_experiment_1(inst: pd.DataFrame, out_dir: Path):
    """Experiment 1: Style classification — metric vector vs. PC histogram."""
    print("\n" + "─" * 60)
    print("EXPERIMENT 1: Style Classification")
    print("─" * 60)

    df = _filter_viable_styles(inst).dropna(subset=METRIC_COLS)
    print(f"  Instances after filtering: {len(df)}")
    print(f"  Styles: {sorted(df['style'].unique())}")

    le = LabelEncoder()
    y = le.fit_transform(df['style'])

    X_metrics = df[METRIC_COLS].values
    X_hist = _build_histogram_features(df)
    X_combined = np.hstack([X_metrics, X_hist])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = ['accuracy', 'f1_macro']

    results = {}
    for feat_name, X in [('Metrics', X_metrics), ('Histogram', X_hist),
                          ('Combined', X_combined)]:
        for clf_name, clf in [('LogReg', LogisticRegression(max_iter=1000, random_state=42)),
                               ('RF', RandomForestClassifier(n_estimators=200, random_state=42))]:
            pipe = Pipeline([('scaler', StandardScaler()), ('clf', clf)])
            scores = cross_validate(pipe, X, y, cv=cv, scoring=scoring)
            acc = scores['test_accuracy']
            f1 = scores['test_f1_macro']
            key = f"{feat_name} + {clf_name}"
            results[key] = {'acc_mean': acc.mean(), 'acc_std': acc.std(),
                            'f1_mean': f1.mean(), 'f1_std': f1.std(),
                            'n_features': X.shape[1]}
            print(f"  {key:30s}  dims={X.shape[1]:3d}  "
                  f"acc={acc.mean():.3f}±{acc.std():.3f}  "
                  f"f1={f1.mean():.3f}±{f1.std():.3f}")

    # Save results table
    res_df = pd.DataFrame(results).T
    res_df.to_csv(out_dir / 'exp1_classification.csv')
    print(f"  Saved: {out_dir / 'exp1_classification.csv'}")

    # Bar chart comparing accuracy
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, score_col, label in zip(axes, ['acc_mean', 'f1_mean'],
                                     ['Accuracy', 'F1 (macro)']):
        bars = res_df[score_col]
        errs = res_df[score_col.replace('mean', 'std')]
        colors = ['#2171b5' if 'Metrics' in k else '#cb181d' if 'Histogram' in k
                  else '#238b45' for k in res_df.index]
        ax.barh(range(len(bars)), bars, xerr=errs, color=colors, alpha=0.8,
                edgecolor='white', capsize=3)
        ax.set_yticks(range(len(bars)))
        ax.set_yticklabels(res_df.index, fontsize=9)
        ax.set_xlabel(label)
        ax.set_title(f'Style Classification — {label}')
        ax.set_xlim(0, 1)
        ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_dir / 'exp1_classification.png', dpi=150, bbox_inches='tight')
    print(f"  Saved: {out_dir / 'exp1_classification.png'}")
    plt.close(fig)


# ─── Experiment 2: Correlation structure & PCA ───────────────────────────────

def run_experiment_2(inst: pd.DataFrame, out_dir: Path):
    """Experiment 2: Metric correlation structure and PCA."""
    print("\n" + "─" * 60)
    print("EXPERIMENT 2: Correlation Structure & PCA")
    print("─" * 60)

    df = inst[METRIC_COLS].dropna()
    print(f"  Instances with complete metrics: {len(df)}")

    # Correlation matrix
    corr = df.corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
    ax.set_xticks(range(len(METRIC_COLS)))
    ax.set_yticks(range(len(METRIC_COLS)))
    short_labels = [c.replace('ct_density_', 'ct_').replace('_overall', '_all')
                    for c in METRIC_COLS]
    ax.set_xticklabels(short_labels, rotation=45, ha='right', fontsize=9)
    ax.set_yticklabels(short_labels, fontsize=9)
    for i in range(len(METRIC_COLS)):
        for j in range(len(METRIC_COLS)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha='center', va='center',
                    fontsize=7, color='white' if abs(corr.iloc[i, j]) > 0.5 else 'black')
    plt.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title('Metric Correlation Matrix', fontsize=13)
    plt.tight_layout()
    fig.savefig(out_dir / 'exp2_correlation_matrix.png', dpi=150, bbox_inches='tight')
    print(f"  Saved: {out_dir / 'exp2_correlation_matrix.png'}")
    plt.close(fig)

    # PCA
    X = StandardScaler().fit_transform(df.values)
    pca = PCA()
    pca.fit(X)

    print("\n  PCA explained variance:")
    cumvar = np.cumsum(pca.explained_variance_ratio_)
    for i, (ev, cv) in enumerate(zip(pca.explained_variance_ratio_, cumvar)):
        print(f"    PC{i+1}: {ev:.3f}  (cumulative: {cv:.3f})")

    # Scree plot
    fig, ax = plt.subplots(figsize=(8, 5))
    n_comp = len(pca.explained_variance_ratio_)
    ax.bar(range(1, n_comp + 1), pca.explained_variance_ratio_,
           color='#2171b5', alpha=0.8, label='Individual')
    ax.plot(range(1, n_comp + 1), cumvar, 'o-', color='#cb181d', label='Cumulative')
    ax.set_xlabel('Principal Component')
    ax.set_ylabel('Explained Variance Ratio')
    ax.set_title('PCA Scree Plot — Metric Space')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_dir / 'exp2_pca_scree.png', dpi=150, bbox_inches='tight')
    print(f"  Saved: {out_dir / 'exp2_pca_scree.png'}")
    plt.close(fig)

    # PC loadings
    loadings = pd.DataFrame(pca.components_[:3].T,
                             index=METRIC_COLS,
                             columns=['PC1', 'PC2', 'PC3'])
    loadings.to_csv(out_dir / 'exp2_pca_loadings.csv')
    print(f"\n  Top PC loadings:")
    for pc in ['PC1', 'PC2', 'PC3']:
        top = loadings[pc].abs().sort_values(ascending=False).head(3)
        items = ', '.join(f"{idx}={loadings.loc[idx, pc]:+.2f}" for idx in top.index)
        print(f"    {pc}: {items}")
    print(f"  Saved: {out_dir / 'exp2_pca_loadings.csv'}")

    # PCA scatter colored by style
    df_full = inst.dropna(subset=METRIC_COLS).copy()
    df_full = _filter_viable_styles(df_full)
    X_full = StandardScaler().fit_transform(df_full[METRIC_COLS].values)
    coords = pca.transform(X_full)

    fig, ax = plt.subplots(figsize=(10, 7))
    styles = sorted(df_full['style'].unique())
    cmap = plt.cm.Set2
    for i, s in enumerate(styles):
        mask = df_full['style'].values == s
        ax.scatter(coords[mask, 0], coords[mask, 1], label=s,
                   alpha=0.5, s=20, color=cmap(i / max(len(styles) - 1, 1)))
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})')
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
    ax.set_title('ii-V-I Instances in Metric PCA Space')
    ax.legend(fontsize=9, markerscale=2)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_dir / 'exp2_pca_scatter.png', dpi=150, bbox_inches='tight')
    print(f"  Saved: {out_dir / 'exp2_pca_scatter.png'}")
    plt.close(fig)


# ─── Experiment 3: Style profiles & statistical tests ────────────────────────

def run_experiment_3(inst: pd.DataFrame, out_dir: Path):
    """Experiment 3: Style metric profiles with Kruskal-Wallis + effect sizes."""
    print("\n" + "─" * 60)
    print("EXPERIMENT 3: Style Metric Profiles")
    print("─" * 60)

    df = _filter_viable_styles(inst).dropna(subset=METRIC_COLS)
    styles = sorted(df['style'].unique())
    print(f"  Styles: {styles}")

    # Kruskal-Wallis tests + eta-squared
    test_results = []
    for metric in METRIC_COLS:
        groups = [df[df['style'] == s][metric].values for s in styles]
        H, p = stats.kruskal(*groups)
        # Eta-squared for Kruskal-Wallis: (H - k + 1) / (n - k)
        n = len(df)
        k = len(styles)
        eta_sq = (H - k + 1) / (n - k) if n > k else float('nan')
        eta_sq = max(eta_sq, 0)  # floor at 0
        test_results.append({
            'metric': metric, 'H': H, 'p': p,
            'eta_squared': eta_sq, 'significant': p < 0.05
        })
        sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
        print(f"  {metric:28s}  H={H:8.2f}  p={p:.2e}  η²={eta_sq:.4f}  {sig}")

    res_df = pd.DataFrame(test_results)
    res_df.to_csv(out_dir / 'exp3_kruskal_wallis.csv', index=False)
    print(f"  Saved: {out_dir / 'exp3_kruskal_wallis.csv'}")

    # Radar chart: mean metric profile per style
    means = df.groupby('style')[METRIC_COLS].mean()
    # Normalize each metric to 0-1 for radar comparison
    mins = means.min()
    maxs = means.max()
    ranges = maxs - mins
    ranges[ranges == 0] = 1
    normed = (means - mins) / ranges

    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))
    angles = np.linspace(0, 2 * np.pi, len(METRIC_COLS), endpoint=False).tolist()
    angles += angles[:1]  # close polygon

    short_labels = [c.replace('ct_density_', 'ct_').replace('_overall', '_all')
                    for c in METRIC_COLS]
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(short_labels, fontsize=8)

    cmap = plt.cm.Set2
    for i, style in enumerate(normed.index):
        vals = normed.loc[style].values.tolist()
        vals += vals[:1]
        ax.plot(angles, vals, 'o-', label=style, linewidth=2, markersize=4,
                color=cmap(i / max(len(normed) - 1, 1)), alpha=0.8)
        ax.fill(angles, vals, alpha=0.05,
                color=cmap(i / max(len(normed) - 1, 1)))

    ax.set_title('Mean Metric Profiles by Style (normalized)', fontsize=13, y=1.08)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=9)
    plt.tight_layout()
    fig.savefig(out_dir / 'exp3_radar_profiles.png', dpi=150, bbox_inches='tight')
    print(f"  Saved: {out_dir / 'exp3_radar_profiles.png'}")
    plt.close(fig)

    # Parallel coordinates
    fig, ax = plt.subplots(figsize=(14, 6))
    for i, style in enumerate(normed.index):
        ax.plot(range(len(METRIC_COLS)), normed.loc[style].values, 'o-',
                label=style, linewidth=2, markersize=5,
                color=cmap(i / max(len(normed) - 1, 1)), alpha=0.8)
    ax.set_xticks(range(len(METRIC_COLS)))
    ax.set_xticklabels(short_labels, rotation=30, ha='right', fontsize=9)
    ax.set_ylabel('Normalized value (0–1)')
    ax.set_title('Style Metric Profiles — Parallel Coordinates')
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_dir / 'exp3_parallel_coords.png', dpi=150, bbox_inches='tight')
    print(f"  Saved: {out_dir / 'exp3_parallel_coords.png'}")
    plt.close(fig)


# ─── Experiment 4: What distributions miss (Jensen-Shannon) ─────────────────

def run_experiment_4(inst: pd.DataFrame, out_dir: Path):
    """Experiment 4: Find style pairs with similar histograms but different metrics."""
    print("\n" + "─" * 60)
    print("EXPERIMENT 4: What Distributions Miss")
    print("─" * 60)

    df = _filter_viable_styles(inst).dropna(subset=METRIC_COLS)
    styles = sorted(df['style'].unique())

    # Compute mean histogram and mean metric vector per style
    hist_means = {}
    metric_means = {}
    for s in styles:
        sub = df[df['style'] == s]
        hist = _build_histogram_features(sub).mean(axis=0)
        hist_means[s] = hist
        metric_means[s] = sub[METRIC_COLS].mean().values

    # Pairwise JS divergence (histogram) and Euclidean distance (metrics, standardized)
    all_metric_vals = df[METRIC_COLS].values
    metric_std = all_metric_vals.std(axis=0)
    metric_std[metric_std == 0] = 1

    pairs = []
    for i, s1 in enumerate(styles):
        for s2 in styles[i+1:]:
            js = jensenshannon(hist_means[s1], hist_means[s2])
            metric_dist = np.sqrt(np.sum(
                ((metric_means[s1] - metric_means[s2]) / metric_std) ** 2
            ))
            pairs.append({'style_1': s1, 'style_2': s2,
                          'js_divergence': js, 'metric_distance': metric_dist})

    pairs_df = pd.DataFrame(pairs).sort_values('js_divergence')
    pairs_df['js_rank'] = range(1, len(pairs_df) + 1)
    pairs_df = pairs_df.sort_values('metric_distance', ascending=False)
    pairs_df['metric_rank'] = range(1, len(pairs_df) + 1)
    pairs_df = pairs_df.sort_values('js_divergence')

    print("\n  Style-pair distances (sorted by JS divergence, lowest first):")
    print(f"  {'Pair':30s}  {'JS div':>8s}  {'Metric dist':>11s}")
    for _, row in pairs_df.iterrows():
        label = f"{row['style_1']} vs {row['style_2']}"
        print(f"  {label:30s}  {row['js_divergence']:8.4f}  {row['metric_distance']:11.4f}")

    pairs_df.to_csv(out_dir / 'exp4_js_vs_metrics.csv', index=False)
    print(f"  Saved: {out_dir / 'exp4_js_vs_metrics.csv'}")

    # Scatter: JS divergence vs metric distance
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(pairs_df['js_divergence'], pairs_df['metric_distance'],
               s=80, alpha=0.8, color='#2171b5', edgecolors='white', zorder=5)
    for _, row in pairs_df.iterrows():
        ax.annotate(f"{row['style_1'][:4]}–{row['style_2'][:4]}",
                    (row['js_divergence'], row['metric_distance']),
                    fontsize=7, textcoords='offset points', xytext=(5, 5))
    ax.set_xlabel('Jensen-Shannon Divergence (PC histogram)')
    ax.set_ylabel('Standardized Metric Distance')
    ax.set_title('Histogram Similarity vs. Metric Distance between Styles')
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_dir / 'exp4_js_vs_metrics.png', dpi=150, bbox_inches='tight')
    print(f"  Saved: {out_dir / 'exp4_js_vs_metrics.png'}")
    plt.close(fig)

    # Highlight the most interesting case: low JS but high metric distance
    pairs_df['discrepancy'] = (pairs_df['metric_distance'] /
                                (pairs_df['js_divergence'] + 1e-8))
    top = pairs_df.sort_values('discrepancy', ascending=False).iloc[0]
    print(f"\n  Largest discrepancy: {top['style_1']} vs {top['style_2']}")
    print(f"    JS divergence = {top['js_divergence']:.4f} (similar histograms)")
    print(f"    Metric distance = {top['metric_distance']:.4f} (different metrics)")


# ─── Experiment 5: Beat-position interaction ─────────────────────────────────

def run_experiment_5(inst: pd.DataFrame, notes: pd.DataFrame, out_dir: Path):
    """Experiment 5: Strong-beat vs weak-beat chord-tone density across styles."""
    print("\n" + "─" * 60)
    print("EXPERIMENT 5: Beat-Position Interaction")
    print("─" * 60)

    df = _filter_viable_styles(inst).dropna(subset=['ct_strong_overall', 'ct_weak_overall'])
    styles = sorted(df['style'].unique())

    # Paired comparison: strong vs weak per style
    print("\n  Strong-beat vs weak-beat CT density by style:")
    print(f"  {'Style':15s}  {'CT strong':>10s}  {'CT weak':>10s}  {'Ratio':>8s}  {'Wilcoxon p':>12s}")
    beat_results = []
    for s in styles:
        sub = df[df['style'] == s]
        strong = sub['ct_strong_overall']
        weak = sub['ct_weak_overall']
        # Paired Wilcoxon signed-rank test
        both_valid = sub.dropna(subset=['ct_strong_overall', 'ct_weak_overall'])
        if len(both_valid) > 10:
            stat, p = stats.wilcoxon(both_valid['ct_strong_overall'],
                                      both_valid['ct_weak_overall'])
        else:
            stat, p = float('nan'), float('nan')
        ratio = strong.mean() / weak.mean() if weak.mean() > 0 else float('nan')
        beat_results.append({
            'style': s, 'ct_strong_mean': strong.mean(), 'ct_weak_mean': weak.mean(),
            'ratio': ratio, 'wilcoxon_stat': stat, 'wilcoxon_p': p
        })
        sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
        print(f"  {s:15s}  {strong.mean():10.4f}  {weak.mean():10.4f}  "
              f"{ratio:8.3f}  {p:12.2e}  {sig}")

    beat_df = pd.DataFrame(beat_results)
    beat_df.to_csv(out_dir / 'exp5_beat_position.csv', index=False)
    print(f"  Saved: {out_dir / 'exp5_beat_position.csv'}")

    # Grouped bar chart: strong vs weak by style
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(styles))
    w = 0.35
    strong_means = [beat_df[beat_df['style'] == s]['ct_strong_mean'].values[0] for s in styles]
    weak_means = [beat_df[beat_df['style'] == s]['ct_weak_mean'].values[0] for s in styles]

    ax.bar(x - w/2, strong_means, w, label='Strong beats (1, 3)',
           color='#2171b5', alpha=0.85, edgecolor='white')
    ax.bar(x + w/2, weak_means, w, label='Weak beats (2, 4)',
           color='#cb181d', alpha=0.85, edgecolor='white')

    # Significance stars
    for i, s in enumerate(styles):
        row = beat_df[beat_df['style'] == s].iloc[0]
        if row['wilcoxon_p'] < 0.001:
            sig = '***'
        elif row['wilcoxon_p'] < 0.01:
            sig = '**'
        elif row['wilcoxon_p'] < 0.05:
            sig = '*'
        else:
            sig = 'ns'
        top = max(strong_means[i], weak_means[i])
        ax.text(i, top + 0.01, sig, ha='center', fontsize=10, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(styles, fontsize=10)
    ax.set_ylabel('Chord-Tone Density')
    ax.set_title('Chord-Tone Density on Strong vs. Weak Beats by Style')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_dir / 'exp5_beat_position.png', dpi=150, bbox_inches='tight')
    print(f"  Saved: {out_dir / 'exp5_beat_position.png'}")
    plt.close(fig)

    # Note-level analysis: CT rate by beat and chord function
    if 'is_chord_tone' in notes.columns and 'beat_strength' in notes.columns:
        notes_filt = notes[notes['style'].isin(styles)]
        ct_by_beat_chord = notes_filt.groupby(
            ['style', 'chord_function', 'beat_strength']
        )['is_chord_tone'].mean().unstack('beat_strength')

        fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
        for ax, cf in zip(axes, ['ii', 'V', 'I']):
            sub = ct_by_beat_chord.loc[(slice(None), cf), :].droplevel('chord_function')
            x = np.arange(len(sub))
            ax.bar(x - w/2, sub['strong'], w, label='Strong beats',
                   color='#2171b5', alpha=0.85, edgecolor='white')
            ax.bar(x + w/2, sub['weak'], w, label='Weak beats',
                   color='#cb181d', alpha=0.85, edgecolor='white')
            ax.set_xticks(x)
            ax.set_xticklabels(sub.index, fontsize=9)
            ax.set_title(f'{cf} chord', fontsize=12, fontweight='bold')
            ax.grid(axis='y', alpha=0.3)
        axes[0].set_ylabel('Chord-Tone Rate')
        axes[0].legend(fontsize=9)
        fig.suptitle('Chord-Tone Rate by Beat Position and Chord Function', fontsize=13, y=1.02)
        plt.tight_layout()
        fig.savefig(out_dir / 'exp5_beat_by_chord_function.png', dpi=150, bbox_inches='tight')
        print(f"  Saved: {out_dir / 'exp5_beat_by_chord_function.png'}")
        plt.close(fig)

    # Overall: does beat position matter? (Kruskal-Wallis on ratio across styles)
    H, p = stats.kruskal(*[df[df['style'] == s]['ct_sw_ratio_overall'].dropna().values
                            for s in styles])
    print(f"\n  Kruskal-Wallis on strong/weak ratio across styles: H={H:.2f}, p={p:.2e}")


# ─── Experiment 6: Extension and alteration usage ────────────────────────────

def run_experiment_6(inst: pd.DataFrame, notes: pd.DataFrame, out_dir: Path):
    """Experiment 6: Extension/alteration usage across styles and chord functions."""
    print("\n" + "─" * 60)
    print("EXPERIMENT 6: Extension & Alteration Usage")
    print("─" * 60)

    if 'note_category' not in notes.columns:
        print("  Skipping: note_category column not found (re-run extraction)")
        return

    df = _filter_viable_styles(inst).dropna(subset=['extension_rate', 'altered_rate'])
    notes_filt = notes[notes['style'].isin(df['style'].unique())].copy()
    styles = sorted(df['style'].unique())

    # ── Overall category breakdown ──
    total = len(notes_filt)
    cat_counts = notes_filt['note_category'].value_counts()
    print(f"\n  Note category breakdown (n = {total}):")
    for cat in ['chord_tone', 'extension', 'avoid', 'chromatic']:
        n = cat_counts.get(cat, 0)
        print(f"    {cat:15s}: {n:6d} ({100*n/total:5.1f}%)")

    # ── Extension breakdown ──
    ext_notes = notes_filt[notes_filt['note_category'] == 'extension']
    ext_counts = ext_notes['extension_label'].value_counts()
    print(f"\n  Extension usage (n = {len(ext_notes)} extension notes):")
    for ext, n in ext_counts.items():
        alt_mark = " *" if ext in ('b9', '#9', '#11', 'b13') else ""
        print(f"    {ext:6s}: {n:5d} ({100*n/len(ext_notes):5.1f}%){alt_mark}")
    print("    (* = altered extension)")

    # ── Extension rate by style — Kruskal-Wallis ──
    print(f"\n  Extension & alteration rates by style:")
    print(f"  {'Style':15s}  {'Ext rate':>9s}  {'Alt rate':>9s}  {'Avoid rate':>10s}")
    for s in styles:
        sub = df[df['style'] == s]
        print(f"  {s:15s}  {sub['extension_rate'].mean():9.4f}  "
              f"{sub['altered_rate'].mean():9.4f}  "
              f"{sub['avoid_rate'].mean():10.4f}")

    for metric, label in [('extension_rate', 'Extension rate'),
                           ('altered_rate', 'Altered extension rate')]:
        groups = [df[df['style'] == s][metric].values for s in styles]
        H, p = stats.kruskal(*groups)
        n = len(df)
        k = len(styles)
        eta_sq = max((H - k + 1) / (n - k), 0) if n > k else float('nan')
        sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
        print(f"  Kruskal-Wallis {label}: H={H:.2f}, p={p:.2e}, η²={eta_sq:.4f} {sig}")

    # ── Extension usage by chord function and style ──
    cat_by_chord_style = notes_filt.groupby(
        ['style', 'chord_function', 'note_category']
    ).size().unstack('note_category', fill_value=0)
    # Compute extension rate per group
    cat_by_chord_style['ext_rate'] = (
        cat_by_chord_style.get('extension', 0) / cat_by_chord_style.sum(axis=1)
    )

    print(f"\n  Extension rate by chord function and style:")
    print(f"  {'Style':15s}  {'ii':>8s}  {'V':>8s}  {'I':>8s}")
    for s in styles:
        vals = []
        for cf in ['ii', 'V', 'I']:
            try:
                vals.append(cat_by_chord_style.loc[(s, cf), 'ext_rate'])
            except KeyError:
                vals.append(float('nan'))
        print(f"  {s:15s}  {vals[0]:8.4f}  {vals[1]:8.4f}  {vals[2]:8.4f}")

    # ── Specific extension breakdown on V chord by style ──
    # The V chord is most interesting because it allows the most extensions (b9, 9, #9, #11, b13, 13)
    v_ext = notes_filt[(notes_filt['chord_function'] == 'V') &
                        (notes_filt['note_category'] == 'extension')]
    v_total = notes_filt[notes_filt['chord_function'] == 'V']

    print(f"\n  V-chord extension detail by style (% of V-chord notes):")
    ext_labels_ordered = ['b9', '9', '#9', '#11', 'b13', '13']
    header = f"  {'Style':15s}" + "".join(f"  {e:>6s}" for e in ext_labels_ordered)
    print(header)
    v_ext_data = {}
    for s in styles:
        s_v_total = len(v_total[v_total['style'] == s])
        s_v_ext = v_ext[v_ext['style'] == s]['extension_label'].value_counts()
        row = []
        for e in ext_labels_ordered:
            pct = 100 * s_v_ext.get(e, 0) / s_v_total if s_v_total > 0 else 0
            row.append(pct)
        v_ext_data[s] = row
        print(f"  {s:15s}" + "".join(f"  {v:6.2f}" for v in row))

    # ── Figure: Extension rate by style (bar chart) ──
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Panel 1: Extension rate and altered rate by style
    x = np.arange(len(styles))
    w = 0.35
    ext_means = [df[df['style'] == s]['extension_rate'].mean() for s in styles]
    alt_means = [df[df['style'] == s]['altered_rate'].mean() for s in styles]
    axes[0].bar(x - w/2, ext_means, w, label='All extensions',
                color='#2171b5', alpha=0.85, edgecolor='white')
    axes[0].bar(x + w/2, alt_means, w, label='Altered extensions',
                color='#cb181d', alpha=0.85, edgecolor='white')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(styles, fontsize=10)
    axes[0].set_ylabel('Rate (fraction of notes)')
    axes[0].set_title('Extension & Alteration Usage by Style')
    axes[0].legend()
    axes[0].grid(axis='y', alpha=0.3)

    # Panel 2: V-chord extension breakdown (stacked bar)
    bottom = np.zeros(len(styles))
    colors = ['#08519c', '#3182bd', '#6baed6', '#9ecae1', '#c6dbef', '#eff3ff']
    for j, ext in enumerate(ext_labels_ordered):
        vals = [v_ext_data[s][j] for s in styles]
        axes[1].bar(x, vals, 0.6, bottom=bottom, label=ext,
                    color=colors[j], edgecolor='white')
        bottom += np.array(vals)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(styles, fontsize=10)
    axes[1].set_ylabel('% of V-chord notes')
    axes[1].set_title('Extension Breakdown over V Chord by Style')
    axes[1].legend(fontsize=9, title='Extension')
    axes[1].grid(axis='y', alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_dir / 'exp6_extensions.png', dpi=150, bbox_inches='tight')
    print(f"\n  Saved: {out_dir / 'exp6_extensions.png'}")
    plt.close(fig)

    # ── Figure: Extension usage over time ──
    df_time = inst.copy()
    df_time['year'] = pd.to_numeric(
        df_time['recordingdate'].astype(str).str[:4], errors='coerce')
    df_time = df_time.dropna(subset=['year', 'extension_rate', 'altered_rate'])
    df_time = df_time[df_time['year'] >= 1920]  # filter invalid dates
    df_time['decade'] = (df_time['year'] // 10 * 10).astype(int)

    grouped = df_time.groupby('decade')[['extension_rate', 'altered_rate']].agg(['mean', 'std', 'count'])
    # Filter decades with enough data
    valid = grouped[('extension_rate', 'count')] >= 5
    grouped = grouped[valid]

    if len(grouped) > 0:
        fig, ax = plt.subplots(figsize=(10, 5))
        decades = grouped.index
        for metric, color, label in [('extension_rate', '#2171b5', 'Extension rate'),
                                      ('altered_rate', '#cb181d', 'Altered extension rate')]:
            means = grouped[(metric, 'mean')]
            stds = grouped[(metric, 'std')]
            counts = grouped[(metric, 'count')]
            ax.errorbar(decades, means, yerr=stds, marker='o', capsize=4,
                        linewidth=2, color=color, label=label)
            for dec, m, c in zip(decades, means, counts):
                ax.annotate(f"n={int(c)}", (dec, m), textcoords='offset points',
                            xytext=(0, 12), fontsize=8, ha='center', color='gray')
        ax.set_xlabel('Decade')
        ax.set_ylabel('Rate')
        ax.set_title('Extension & Alteration Usage Over Time')
        ax.legend()
        ax.grid(alpha=0.3)
        plt.tight_layout()
        fig.savefig(out_dir / 'exp6_extensions_over_time.png', dpi=150, bbox_inches='tight')
        print(f"  Saved: {out_dir / 'exp6_extensions_over_time.png'}")
        plt.close(fig)

    # Save detailed CSV
    ext_summary = notes_filt.groupby(['style', 'chord_function', 'extension_label']).size()
    ext_summary = ext_summary.reset_index(name='count')
    ext_summary.to_csv(out_dir / 'exp6_extension_detail.csv', index=False)
    print(f"  Saved: {out_dir / 'exp6_extension_detail.csv'}")


# ─── Main analysis runner ────────────────────────────────────────────────────

def run_full_analysis(instances_path: str, notes_path: str):
    """Run the complete analysis suite."""
    inst = pd.read_csv(instances_path)
    notes = pd.read_csv(notes_path)

    out_dir = Path('output/figures')
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print("ii-V-I NOTE CHOICE ANALYSIS — WJD")
    print("=" * 60)

    # Census
    generate_census(inst, 'output/census.txt')

    # Scale degree profiles
    print("\n── Generating scale-degree profiles ──")
    plot_scale_degree_profile(notes, title='Overall Scale Degree Distribution (all ii-V-Is)',
                               out_path=str(out_dir / '01_overall_sd_profile.png'))

    plot_scale_degree_profile(notes, group_col='style',
                               title='Scale Degree Distribution by Style',
                               out_path=str(out_dir / '02_sd_by_style.png'))

    plot_scale_degree_profile(notes, group_col='performer',
                               title='Scale Degree Distribution by Performer (top 8)',
                               out_path=str(out_dir / '03_sd_by_performer.png'))

    # Per-chord-function profiles
    print("\n── Generating chord-function comparison ──")
    plot_chord_function_comparison(notes,
                                    out_path=str(out_dir / '04_chord_function_comparison.png'))

    # Over V chord by style (the most theoretically interesting)
    plot_scale_degree_profile(notes, group_col='style', chord_function='V',
                               title='Note Choice over V Chord by Style',
                               out_path=str(out_dir / '05_V_chord_by_style.png'))

    # Metric comparisons
    print("\n── Generating metric comparisons ──")
    metrics_to_plot = ['chromaticism', 'ct_density_v', 'pc_entropy', 'vl_smoothness',
                       'ct_strong_overall', 'ct_weak_overall', 'ct_sw_ratio_overall',
                       'extension_rate', 'altered_rate']

    for metric in metrics_to_plot:
        plot_metrics_by_group(inst, metric, 'style',
                               out_path=str(out_dir / f'06_{metric}_by_style.png'))

        plot_metrics_by_group(inst, metric, 'performer',
                               title=f'{metric} by Performer (top performers)',
                               out_path=str(out_dir / f'07_{metric}_by_performer.png'))

    # Era trends
    print("\n── Generating era trends ──")
    for metric in metrics_to_plot:
        plot_era_trend(inst, metric,
                        out_path=str(out_dir / f'08_{metric}_over_time.png'))

    # ── Experiments ──
    run_experiment_1(inst, out_dir)
    run_experiment_2(inst, out_dir)
    run_experiment_3(inst, out_dir)
    run_experiment_4(inst, out_dir)
    run_experiment_5(inst, notes, out_dir)
    run_experiment_6(inst, notes, out_dir)

    print("\n" + "=" * 60)
    print("Analysis complete. See output/figures/")
    print("=" * 60)


if __name__ == '__main__':
    if len(sys.argv) < 3:
        print("Usage: python analyze_251.py output/251_instances.csv output/251_notes.csv")
        sys.exit(1)
    
    run_full_analysis(sys.argv[1], sys.argv[2])
