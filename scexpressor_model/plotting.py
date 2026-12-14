"""Plotting and evaluation utilities for scExpressor protein predictions."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.ticker import MaxNLocator
from scipy.sparse import issparse
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def load_raw_adt_nonzero_masks(raw_adt_path, cell_ids, protein_names, name_mapping):
    """Return positive-count masks in the prediction tensor's cell order."""
    import anndata as ad

    adata = ad.read_h5ad(raw_adt_path)
    if not adata.obs_names.is_unique:
        raise ValueError("Raw ADT cell IDs must be unique.")
    missing_cells = pd.Index(cell_ids).difference(adata.obs_names)
    if len(missing_cells):
        raise ValueError(f"Raw ADT is missing {len(missing_cells)} prediction cells.")

    names = adata.var.rename(index=name_mapping).index
    first_columns = np.flatnonzero(~names.duplicated(keep="first"))
    positions = names[first_columns].get_indexer(protein_names)
    if (positions < 0).any():
        missing = [name for name, position in zip(protein_names, positions) if position < 0]
        raise ValueError(f"Proteins missing from the measured ADT panel: {', '.join(missing)}")

    matched = adata[cell_ids, first_columns[positions]]
    counts = next((matched.layers[key] for key in ("raw", "counts") if key in matched.layers), matched.X)
    counts = counts.toarray() if issparse(counts) else np.asarray(counts)
    if not np.isfinite(counts).all() or (counts < 0).any():
        raise ValueError("Measured ADT counts must be nonnegative and finite.")
    return {name: counts[:, index] > 0 for index, name in enumerate(protein_names)}


def _pearson_score(pred, true):
    return pearsonr(pred, true).statistic if np.ptp(pred) and np.ptp(true) else np.nan


def show_paper_figure(figure, output_dir, filename):
    if output_dir is not None:
        figure.savefig(output_dir / filename, dpi=600)
    plt.show()
    plt.close(figure)


def plot_abundance_scatter(
    proteins, pearson_scores, plots_per_page, output_dir, *, limits=None, columns=4, nonzero_only=False,
    show_cell_counts=True, note=None, output_prefix="scExpressor_level2",
):
    lower = min(min(true.min(), pred.min()) for _, pred, true in proteins)
    upper = max(max(true.max(), pred.max()) for _, pred, true in proteins)
    margin = max(0.03 * (upper - lower), 0.05)
    data_limits = (lower - margin, upper + margin)
    if limits is None:
        limits = data_limits
    elif len(limits) != 2 or not np.isfinite(limits).all() or limits[0] >= limits[1]:
        raise ValueError("scatter_limits must be two finite numbers in increasing order.")
    elif limits[0] > lower or limits[1] < upper:
        raise ValueError("scatter_limits must include all values for the selected proteins.")
    edges = np.linspace(*data_limits, 65)

    # Count overlapping cells in the same two-dimensional bins across all panels.
    densities = []
    for _, pred, true in proteins:
        counts, _, _ = np.histogram2d(true, pred, bins=(edges, edges))
        x_bins = np.searchsorted(edges, true, side="right") - 1
        y_bins = np.searchsorted(edges, pred, side="right") - 1
        densities.append(counts[x_bins, y_bins])

    density_norm = LogNorm(vmin=1, vmax=max(2, max(values.max() for values in densities)))
    density_cmap = LinearSegmentedColormap.from_list(
        "cell_density", ["#BDD3E5", "#6192B8", "#24547E", "#102F50"]
    )
    columns = min(columns, plots_per_page, len(proteins))
    for start in range(0, len(proteins), plots_per_page):
        page = proteins[start : start + plots_per_page]
        rows = (len(page) + columns - 1) // columns
        fig, axes = plt.subplots(
            rows, columns, figsize=(3.20 * columns + 0.90, 3.00 * rows + 0.90),
            sharex=True, sharey=True, squeeze=False, layout="constrained",
        )

        for i, (protein, pred, true) in enumerate(page):
            ax = axes.flat[i]
            index = start + i
            density = densities[index]
            order = np.argsort(density, kind="stable")
            points = ax.scatter(
                true[order], pred[order], c=density[order], cmap=density_cmap,
                norm=density_norm, s=5, linewidths=0, rasterized=True,
            )
            ax.plot(limits, limits, color="#6E7781", linewidth=0.75, dashes=(3, 3))
            ax.set(xlim=limits, ylim=limits, aspect="equal")
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.tick_params(labelbottom=i + columns >= len(page))
            ax.set_title(protein, loc="left", fontweight="semibold")
            score = pearson_scores[index]
            label = f"$r$ = {score:.2f}" if np.isfinite(score) else "$r$ unavailable"
            if nonzero_only and show_cell_counts:
                label += f"   $n$ = {true.size:,}"
            ax.set_title(label, loc="right", fontsize=9.5, color="#48535E")

        for ax in axes.flat[len(page) :]:
            ax.set_visible(False)

        xlabel = "Measured abundance (scaled ADT)"
        if note:
            xlabel += f"\n{note}"
        elif nonzero_only:
            xlabel += "\nRaw ADT counts > 0"
        fig.supxlabel(xlabel, fontsize=11)
        fig.supylabel("Predicted abundance (scaled ADT)", fontsize=11)
        colorbar = fig.colorbar(points, ax=list(axes.flat[:len(page)]), shrink=0.83, pad=0.025)
        if show_cell_counts:
            colorbar.set_label("Cells per bin")
        else:
            colorbar.set_label("Point density")
            colorbar.set_ticks([density_norm.vmin, density_norm.vmax], labels=["Low", "High"])
        colorbar.ax.minorticks_off()
        suffix = f"_{start // plots_per_page + 1:02d}" if len(proteins) > plots_per_page else ""
        show_paper_figure(fig, output_dir, f"{output_prefix}_scatter{suffix}.pdf")


def plot_metric_boxplots(pearson_scores, rmse_scores, output_dir, *, output_prefix="scExpressor_level2"):
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 4.0), layout="constrained")
    metrics = [
        (pearson_scores, "Pearson $r$", "#F1D5D1", "#A83E3B"),
        (rmse_scores, "RMSE", "#D5E4F0", "#24547E"),
    ]
    rng = np.random.default_rng(42)
    for ax, (scores, label, fill, color) in zip(axes, metrics):
        values = np.asarray(scores)
        values = values[np.isfinite(values)]
        ax.set_ylabel(label)
        ax.set_xticks([])
        ax.set_xlim(0.55, 1.52)
        ax.spines["bottom"].set_visible(False)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E6EAEE", linewidth=0.6)
        if values.size:
            ax.boxplot(
                values, positions=[0.84], widths=0.29, patch_artist=True, showfliers=False,
                manage_ticks=False,
                boxprops={"facecolor": fill, "edgecolor": color, "linewidth": 0.9},
                whiskerprops={"color": color, "linewidth": 0.85},
                capprops={"color": color, "linewidth": 0.85},
                medianprops={"color": color, "linewidth": 1.2},
            )
            jitter = rng.uniform(-0.09, 0.09, size=values.size)
            ax.scatter(
                1.23 + jitter, values, s=34, color=color, edgecolors="white",
                linewidths=0.4, zorder=3,
            )
            ax.set_title(f"{values.size} proteins", loc="right", fontsize=10, color="#48535E")
            ax.margins(y=0.12)
        else:
            ax.text(0.5, 0.5, "Unavailable", transform=ax.transAxes, ha="center", va="center")

    show_paper_figure(fig, output_dir, f"{output_prefix}_metric_boxplots.pdf")


def create_scatter_plots(
    protein_data, plots_per_page=8, *, scatter_proteins=None, scatter_limits=None, scatter_columns=4,
    scatter_nonzero_masks=None, show_scatter_cell_counts=True, scatter_note=None,
    output_dir=None, output_prefix="scExpressor_level2",
):
    """Plot selected proteins and summarize metrics across all proteins."""
    if plots_per_page < 1 or scatter_columns < 1:
        raise ValueError("plots_per_page and scatter_columns must be positive.")
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    proteins = []
    pearson_scores = []
    rmse_scores = []
    for protein, (pred, true) in protein_data.items():
        pred, true = np.asarray(pred).ravel(), np.asarray(true).ravel()
        if pred.size != true.size:
            print(f"Skipping {protein}: Length mismatch (pred: {pred.size}, true: {true.size})")
            continue
        proteins.append((protein, pred, true))
        pearson_scores.append(_pearson_score(pred, true))
        rmse_scores.append(np.sqrt(mean_squared_error(true, pred)))
    if not proteins:
        raise ValueError("No paired protein values to plot.")

    scatter_items, scatter_scores = proteins, pearson_scores
    if scatter_proteins is not None:
        if not scatter_proteins or len(set(scatter_proteins)) != len(scatter_proteins):
            raise ValueError("scatter_proteins must contain one or more unique names.")
        by_name = {item[0]: (item, score) for item, score in zip(proteins, pearson_scores)}
        missing = [name for name in scatter_proteins if name not in by_name]
        if missing:
            raise ValueError(f"Unknown scatter proteins: {', '.join(missing)}")
        scatter_items, scatter_scores = zip(*(by_name[name] for name in scatter_proteins))

    if scatter_nonzero_masks is not None:
        filtered = []
        for protein, pred, true in scatter_items:
            mask = scatter_nonzero_masks.get(protein)
            if mask is None or mask.shape != true.shape or mask.dtype != np.bool_:
                raise ValueError(f"Provide a cell-aligned boolean scatter mask for {protein}.")
            if not mask.any():
                raise ValueError(f"No cells with positive raw ADT counts for {protein}.")
            filtered.append((protein, pred[mask], true[mask]))
        scatter_items = filtered
        scatter_scores = [_pearson_score(pred, true) for _, pred, true in filtered]

    style = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 10.5,
        "axes.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#36414A",
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "pdf.fonttype": 42,
    }
    with plt.rc_context(style):
        plot_abundance_scatter(
            scatter_items, scatter_scores, plots_per_page, output_dir, limits=scatter_limits,
            columns=scatter_columns, nonzero_only=scatter_nonzero_masks is not None,
            show_cell_counts=show_scatter_cell_counts, note=scatter_note, output_prefix=output_prefix,
        )
        plot_metric_boxplots(pearson_scores, rmse_scores, output_dir, output_prefix=output_prefix)

    all_pred = np.concatenate([pred for _, pred, _ in proteins])
    all_true = np.concatenate([true for _, _, true in proteins])
    print("\n=== Statistical Summary ===")
    print(f"Total proteins: {len(proteins)}")
    print(f"Total cell–protein pairs: {all_true.size}")
    for label, values in (("Pearson correlation", pearson_scores), ("RMSE", rmse_scores)):
        print(f"{label} - Mean: {np.nanmean(values):.4f}")
        print(f"{label} - Median: {np.nanmedian(values):.4f}")
        print(f"{label} - Std: {np.nanstd(values):.4f}")
    print(f"Global RMSE: {np.sqrt(mean_squared_error(all_true, all_pred)):.4f}")

    return pd.DataFrame({
        "Metric": ["Pearson"] * len(proteins) + ["RMSE"] * len(proteins),
        "Score": pearson_scores + rmse_scores,
    }).dropna()


def safe_corr(x, y, method="pearson"):
    x = np.asarray(x)
    y = np.asarray(y)

    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return np.nan
    if method == "pearson":
        return pearsonr(x, y)[0]
    if method == "spearman":
        return spearmanr(x, y)[0]
    raise ValueError("method must be pearson or spearman")


def compute_protein_metrics(protein_data):
    """
    Compute per-protein and global prediction metrics.

    Parameters
    ----------
    protein_data : dict
        Mapping from protein name to a tuple of (predicted_values, true_values).

    Returns
    -------
    tuple[pandas.DataFrame, dict]
        A sorted per-protein metrics dataframe and a dictionary of global metrics.
    """
    rows = []
    all_true = []
    all_pred = []

    for protein, (pred, true) in protein_data.items():
        pred = np.asarray(pred).ravel()
        true = np.asarray(true).ravel()

        rmse = np.sqrt(mean_squared_error(true, pred))
        mae = mean_absolute_error(true, pred)
        r2 = r2_score(true, pred)
        pcc = safe_corr(pred, true, method="pearson")
        spm = safe_corr(pred, true, method="spearman")

        # Normalize RMSE by the true-value range; use np.nan when the range is zero.
        true_range = np.max(true) - np.min(true)
        nrmse = rmse / true_range if true_range > 1e-12 else np.nan

        rows.append(
            {
                "protein": protein,
                "PCC": pcc,
                "Spearman": spm,
                "RMSE": rmse,
                "MAE": mae,
                "R2": r2,
                "NRMSE": nrmse,
            }
        )

        all_true.append(true)
        all_pred.append(pred)

    metrics_df = (
        pd.DataFrame(rows).sort_values("PCC", ascending=False).reset_index(drop=True)
    )

    # Compute global metrics after concatenating all proteins and cells.
    all_true = np.concatenate(all_true)
    all_pred = np.concatenate(all_pred)
    global_metrics = {
        "Global_PCC": safe_corr(all_pred, all_true, "pearson"),
        "Global_Spearman": safe_corr(all_pred, all_true, "spearman"),
        "Global_RMSE": np.sqrt(mean_squared_error(all_true, all_pred)),
        "Global_MAE": mean_absolute_error(all_true, all_pred),
        "Global_R2": r2_score(all_true, all_pred),
    }

    return metrics_df, global_metrics
