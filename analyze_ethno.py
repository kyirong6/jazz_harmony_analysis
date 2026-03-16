"""
analyze_ethno.py -- Ethnomusicology-oriented follow-up analysis.

This script does not replace the main MIR-style analysis. It generates a
parallel set of outputs that emphasize historically meaningful practices,
pairwise style contrasts, and performer-level variation.

Usage:
    python3 analyze_ethno.py output/251_instances.csv output/251_notes.csv
"""

from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


MIN_STYLE_COUNT = 30
MIN_PERFORMER_COUNT = 20

KEY_METRICS = {
    "ct_strong_overall": "Strong-beat chord-tone density",
    "altered_rate": "Altered extension rate",
    "pc_entropy": "Pitch-class entropy",
    "vl_smoothness": "Voice-leading smoothness",
    "extension_rate": "Extension rate",
    "chromaticism": "Chromaticism",
}

CASE_STUDY_PERFORMERS = [
    "Benny Carter",
    "Charlie Parker",
    "Lee Konitz",
    "Gerry Mulligan",
    "John Coltrane",
    "Joe Lovano",
    "Miles Davis",
]


def filter_viable_styles(inst: pd.DataFrame) -> pd.DataFrame:
    counts = inst["style"].value_counts()
    valid = counts[counts >= MIN_STYLE_COUNT].index
    return inst[inst["style"].isin(valid)].copy()


def benjamini_hochberg(p_values: pd.Series) -> pd.Series:
    ranked = p_values.sort_values()
    n = len(ranked)
    adjusted = pd.Series(index=ranked.index, dtype=float)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        rank = i + 1
        value = min(prev, ranked.iloc[i] * n / rank)
        adjusted.iloc[i] = value
        prev = value
    return adjusted.reindex(p_values.index)


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    # Pairwise comparison is acceptable here because style groups are moderate in size.
    diff = x[:, None] - y[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / diff.size)


def metric_pairwise_tests(inst: pd.DataFrame) -> pd.DataFrame:
    styles = sorted(inst["style"].unique())
    rows = []
    for metric, label in KEY_METRICS.items():
        for style_a, style_b in combinations(styles, 2):
            x = inst.loc[inst["style"] == style_a, metric].dropna().to_numpy()
            y = inst.loc[inst["style"] == style_b, metric].dropna().to_numpy()
            stat, p_value = stats.mannwhitneyu(x, y, alternative="two-sided")
            rows.append(
                {
                    "metric": metric,
                    "metric_label": label,
                    "style_a": style_a,
                    "style_b": style_b,
                    "n_a": len(x),
                    "n_b": len(y),
                    "mean_a": x.mean(),
                    "mean_b": y.mean(),
                    "median_a": np.median(x),
                    "median_b": np.median(y),
                    "difference_mean": x.mean() - y.mean(),
                    "mannwhitney_u": stat,
                    "p_value": p_value,
                    "cliffs_delta": cliffs_delta(x, y),
                }
            )
    result = pd.DataFrame(rows)
    result["p_bh"] = np.nan
    for metric in result["metric"].unique():
        mask = result["metric"] == metric
        result.loc[mask, "p_bh"] = benjamini_hochberg(result.loc[mask, "p_value"])
    result["significant_bh"] = result["p_bh"] < 0.05
    return result.sort_values(["metric", "p_bh", "style_a", "style_b"])


def kruskal_eta(groups: list[np.ndarray]) -> tuple[float, float, float]:
    h_stat, p_value = stats.kruskal(*groups)
    n = sum(len(group) for group in groups)
    k = len(groups)
    eta_sq = max((h_stat - k + 1) / (n - k), 0.0) if n > k else np.nan
    return float(h_stat), float(p_value), float(eta_sq)


def style_vs_performer_effects(inst: pd.DataFrame) -> pd.DataFrame:
    performer_counts = inst["performer"].value_counts()
    valid_performers = performer_counts[performer_counts >= MIN_PERFORMER_COUNT].index
    inst_perf = inst[inst["performer"].isin(valid_performers)].copy()
    styles = sorted(inst["style"].unique())

    rows = []
    for metric, label in KEY_METRICS.items():
        style_groups = [inst.loc[inst["style"] == style, metric].dropna().to_numpy() for style in styles]
        performer_groups = [
            inst_perf.loc[inst_perf["performer"] == performer, metric].dropna().to_numpy()
            for performer in valid_performers
        ]
        h_style, p_style, eta_style = kruskal_eta(style_groups)
        h_perf, p_perf, eta_perf = kruskal_eta(performer_groups)
        rows.append(
            {
                "metric": metric,
                "metric_label": label,
                "style_h": h_style,
                "style_p": p_style,
                "style_eta_sq": eta_style,
                "performer_h": h_perf,
                "performer_p": p_perf,
                "performer_eta_sq": eta_perf,
                "n_performers": len(valid_performers),
                "n_instances_performer_subset": len(inst_perf),
            }
        )
    return pd.DataFrame(rows).sort_values("performer_eta_sq", ascending=False)


def performer_profiles(inst: pd.DataFrame) -> pd.DataFrame:
    metrics = list(KEY_METRICS)
    performer_counts = inst["performer"].value_counts()
    valid_performers = performer_counts[performer_counts >= MIN_PERFORMER_COUNT].index
    style_means = inst.groupby("style")[metrics].mean()
    style_sds = inst.groupby("style")[metrics].std()

    rows = []
    for performer in valid_performers:
        sub = inst[inst["performer"] == performer]
        main_style = sub["style"].mode().iloc[0]
        perf_mean = sub[metrics].mean()
        z_scores = (perf_mean - style_means.loc[main_style]) / style_sds.loc[main_style]
        z_scores = z_scores.replace([np.inf, -np.inf], np.nan)
        style_counts = {style: int(count) for style, count in sub["style"].value_counts().items()}
        rows.append(
            {
                "performer": performer,
                "n_instances": len(sub),
                "main_style": main_style,
                "style_counts": style_counts,
                "distance_from_style_profile": float(np.sqrt(np.nansum(z_scores ** 2))),
                "largest_deviation_metric": z_scores.abs().idxmax(),
                "largest_deviation_z": float(z_scores.abs().max()),
                **{f"{metric}_mean": perf_mean[metric] for metric in metrics},
                **{f"{metric}_z_vs_style": z_scores[metric] for metric in metrics},
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["distance_from_style_profile", "n_instances"], ascending=[False, False]
    )


def case_study_summary(inst: pd.DataFrame) -> pd.DataFrame:
    metrics = list(KEY_METRICS)
    style_means = inst.groupby("style")[metrics].mean()
    style_sds = inst.groupby("style")[metrics].std()

    rows = []
    for performer in CASE_STUDY_PERFORMERS:
        sub = inst[inst["performer"] == performer]
        if sub.empty:
            continue
        main_style = sub["style"].mode().iloc[0]
        perf_mean = sub[metrics].mean()
        z_scores = ((perf_mean - style_means.loc[main_style]) / style_sds.loc[main_style]).replace(
            [np.inf, -np.inf], np.nan
        )
        style_counts = {style: int(count) for style, count in sub["style"].value_counts().items()}
        row = {
            "performer": performer,
            "n_instances": len(sub),
            "main_style": main_style,
            "style_counts": style_counts,
        }
        for metric in metrics:
            row[f"{metric}_mean"] = perf_mean[metric]
            row[f"{metric}_style_mean"] = style_means.loc[main_style, metric]
            row[f"{metric}_z_vs_style"] = z_scores[metric]
        rows.append(row)
    return pd.DataFrame(rows)


def plot_effect_comparison(effect_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    y = np.arange(len(effect_df))
    ax.barh(y + 0.2, effect_df["style_eta_sq"], height=0.35, label="Style", color="#2b8cbe")
    ax.barh(y - 0.2, effect_df["performer_eta_sq"], height=0.35, label="Performer", color="#a63603")
    ax.set_yticks(y)
    ax.set_yticklabels(effect_df["metric_label"])
    ax.set_xlabel("Eta-squared")
    ax.set_title("Performer Effects Often Exceed Style Effects")
    ax.legend()
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_case_studies(case_df: pd.DataFrame, out_path: Path) -> None:
    metrics = list(KEY_METRICS)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    image = case_df[[f"{metric}_z_vs_style" for metric in metrics]].to_numpy()
    im = ax.imshow(image, cmap="coolwarm", aspect="auto", vmin=-0.75, vmax=0.75)
    ax.set_yticks(np.arange(len(case_df)))
    ax.set_yticklabels(case_df["performer"])
    ax.set_xticks(np.arange(len(metrics)))
    ax.set_xticklabels([KEY_METRICS[metric] for metric in metrics], rotation=25, ha="right")
    ax.set_title("Case-Study Performers Relative to Their Main Style Means")
    plt.colorbar(im, ax=ax, label="Z-score vs style mean")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(instances_path: str, notes_path: str) -> None:
    inst = pd.read_csv(instances_path)
    _ = pd.read_csv(notes_path, nrows=5)  # Ensures both pipeline outputs are present.

    out_dir = Path("output/ethno")
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    inst = filter_viable_styles(inst)

    pairwise = metric_pairwise_tests(inst)
    effects = style_vs_performer_effects(inst)
    performers = performer_profiles(inst)
    case_df = case_study_summary(inst)

    pairwise.to_csv(out_dir / "style_pairwise_key_metrics.csv", index=False)
    effects.to_csv(out_dir / "performer_vs_style_effects.csv", index=False)
    performers.to_csv(out_dir / "performer_metric_profiles.csv", index=False)
    case_df.to_csv(out_dir / "case_study_performers.csv", index=False)

    plot_effect_comparison(effects.sort_values("performer_eta_sq"), fig_dir / "style_vs_performer_effects.png")
    plot_case_studies(case_df, fig_dir / "case_study_performers.png")

    print(f"Saved: {out_dir / 'style_pairwise_key_metrics.csv'}")
    print(f"Saved: {out_dir / 'performer_vs_style_effects.csv'}")
    print(f"Saved: {out_dir / 'performer_metric_profiles.csv'}")
    print(f"Saved: {out_dir / 'case_study_performers.csv'}")
    print(f"Saved: {fig_dir / 'style_vs_performer_effects.png'}")
    print(f"Saved: {fig_dir / 'case_study_performers.png'}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python3 analyze_ethno.py output/251_instances.csv output/251_notes.csv")
        raise SystemExit(1)
    main(sys.argv[1], sys.argv[2])
