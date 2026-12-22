import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from plot_style import BINARY, BRICK, DARK, GRAY, LIGHT, NAVY, SINGLE, SLATE, TRUE, WEIGHTED, bars, save


METHODS = ("Known true network", "Single estimated network", "Uncertain binary networks", "Uncertain weighted networks")
COMMON = "True topology, common weight"
COLORS = dict(zip(METHODS + (COMMON,), (DARK, GRAY, NAVY, BRICK, SLATE)))
NAMES = dict(zip(METHODS, (TRUE, SINGLE, BINARY, WEIGHTED)))
MARKERS = dict(zip(METHODS[1:], "s^o"))
CVS = (0.25, 1.0)
TOPOLOGIES = {"ER": "Erdős–Rényi", "SBM": "Stochastic block", "Chung-Lu": "Chung–Lu", "Barabasi-Albert": "Barabási–Albert"}
WINDOWS = (1, 3, 10)


def interval(values, metric, absolute=False):
    point = values[metric].to_numpy()
    low = values[f"{metric}_low"].to_numpy()
    high = values[f"{metric}_high"].to_numpy()
    if absolute:
        point = np.abs(point)
        lower = np.where((low <= 0) & (high >= 0), 0, np.minimum(np.abs(low), np.abs(high)))
        upper = np.maximum(np.abs(low), np.abs(high))
        low, high = lower, upper
    return point, [np.maximum(point - low, 0), np.maximum(high - point, 0)]


def absolute_bias(results, directory):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4), sharey=True)
    x, width = np.arange(3), 0.25
    for ax, cv in zip(axes, CVS):
        for index, method in enumerate(METHODS[1:]):
            values = results[(results.cv == cv) & (results.method == method)].set_index("K").loc[list(WINDOWS)]
            point, error = interval(values, "bias", absolute=True)
            bars(ax, x + (index - 1) * width, point, 0.92 * width, error, color=COLORS[method], label=NAMES[method])
        ax.set(title=f"CV = {cv:g}", xlabel="Contact-observation windows, $K$", xticks=x, xticklabels=WINDOWS)
    axes[0].set_ylabel(r"Absolute bias in $\beta$")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    save(fig, directory, "absolute_bias")


def topologies(results, characteristics, examples, directory):
    for metric, ylabel, name in (("bias", r"Absolute bias in $\beta$", "absolute_bias_by_topology"), ("coverage90", "90% interval coverage", "coverage_by_topology")):
        fig, axes = plt.subplots(2, 4, figsize=(13, 6.2), sharex=True, sharey="row")
        for row, cv in enumerate(CVS):
            for column, topology in enumerate(TOPOLOGIES):
                ax = axes[row, column]
                for method in METHODS[1:]:
                    values = results[(results.cv == cv) & (results.topology == topology) & (results.method == method)].set_index("K").loc[list(WINDOWS)]
                    point, error = interval(values, metric, absolute=metric == "bias")
                    ax.errorbar(WINDOWS, point, yerr=error, marker=MARKERS[method], color=COLORS[method], label=NAMES[method])
                if metric == "coverage90":
                    ax.axhline(0.9, color=DARK, linewidth=1, linestyle="--")
                ax.set(title=f"{TOPOLOGIES[topology]}, CV = {cv:g}", xticks=WINDOWS)
                if row == 1:
                    ax.set_xlabel("Contact-observation windows, $K$")
                if column == 0:
                    ax.set_ylabel(ylabel)
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        save(fig, directory, name)
    panels = (("mean_degree", "Mean degree"), ("degree_cv", "Degree CV"),
              ("transitivity", "Transitivity"), ("largest_component_fraction", "Largest-component fraction"))
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.4))
    values = characteristics.set_index("topology").loc[list(TOPOLOGIES)[1:]]
    for ax, (metric, label) in zip(axes, panels):
        bars(ax, np.arange(3), values[metric], 0.6, 2 * values[f"{metric}_se"], color=NAVY)
        ax.set(ylabel=label, xticks=np.arange(3), xticklabels=["SBM", "Chung–Lu", "BA"])
    fig.tight_layout()
    save(fig, directory, "topology_characteristics")
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.8))
    block_colors = (NAVY, SLATE, LIGHT)
    for ax, (topology, graph, labels, seed) in zip(axes, examples):
        colors = NAVY
        if topology == "SBM":
            weighted = graph.copy()
            for u, v in weighted.edges():
                weighted[u][v]["weight"] = 1 if labels[u] == labels[v] else 0.03
            position = nx.spring_layout(weighted, seed=3, iterations=200)
            colors = [block_colors[label] for label in labels]
        elif topology == "Barabasi-Albert":
            ranked = sorted(graph, key=lambda node: graph.degree(node), reverse=True)
            position = nx.shell_layout(graph, nlist=[ranked[:3], ranked[3:]])
        else:
            position = nx.spring_layout(graph, seed=3)
        degree = np.array([value for _, value in graph.degree()])
        nx.draw_networkx_edges(graph, position, ax=ax, edge_color="#b0b8bf", width=1)
        nx.draw_networkx_nodes(graph, position, ax=ax, node_size=45 + 16 * degree, node_color=colors, edgecolors=NAVY, linewidths=0.8)
        ax.set_title(f"{TOPOLOGIES[topology]}\nMean degree {degree.mean():.2f}, degree CV {degree.std() / degree.mean():.2f}")
        ax.set_axis_off()
    fig.tight_layout()
    save(fig, directory, "topology_examples")


def reconstruction(results, thresholds, directory):
    for panels, name in (((("edge_recall", "Edge recall"), ("edge_precision", "Edge precision")), "edge_recovery"),
                         ((("weight_correlation", "Weight correlation"), ("edge_entropy", "Mean edge entropy (nats)")), "network_posterior_quality")):
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
        for ax, (metric, label) in zip(axes, panels):
            for cv, color, marker in zip(CVS, (GRAY, NAVY), "so"):
                selected = results[results.cv == cv].sort_values("K")
                ax.errorbar(selected.K, selected[metric], yerr=2 * selected[f"{metric}_se"], marker=marker, color=color, label=f"CV = {cv:g}")
            ax.set(xlabel="Contact-observation windows, $K$", ylabel=label, xticks=WINDOWS)
        axes[0].legend()
        fig.tight_layout()
        save(fig, directory, name)
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.6), sharex=True, sharey="row")
    for row, (metric, label) in enumerate((("edge_recall", "Edge recall"), ("edge_precision", "Edge precision"))):
        for column, cv in enumerate(CVS):
            ax = axes[row, column]
            for windows, color, marker in zip(WINDOWS, (LIGHT, SLATE, NAVY), "s^o"):
                selected = thresholds[(thresholds.cv == cv) & (thresholds.K == windows)].sort_values("threshold")
                ax.errorbar(selected.threshold, selected[metric], yerr=2 * selected[f"{metric}_se"], marker=marker, color=color, label=f"$K$ = {windows}")
            ax.axvline(0.5, color=DARK, linewidth=1, linestyle=":")
            ax.set_xticks(np.arange(1, 10) / 10)
            if row == 0:
                ax.set_title(f"CV = {cv:g}")
            if row == 1:
                ax.set_xlabel("Edge-classification threshold")
            if column == 0:
                ax.set_ylabel(label)
    axes[0, 0].legend()
    fig.tight_layout()
    save(fig, directory, "threshold_sensitivity")


def summary_comparison(results, directory):
    kinds = ("DeepSets", "Aggregate summaries", "Energy distance")
    panels = (("bias", r"Signed bias in $\beta$"), ("mae", r"MAE in $\beta$"), ("coverage90", "90% coverage"), ("width90", "90% interval width"))
    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    for ax, (metric, label) in zip(axes, panels):
        for index, method in enumerate(METHODS[1:]):
            values = results[results.method == method].set_index("summary").loc[list(kinds)]
            point, error = interval(values, metric)
            bars(ax, np.arange(3) + (index - 1) * 0.25, point, 0.23, error, color=COLORS[method], label=NAMES[method])
        if metric == "coverage90":
            ax.axhline(0.9, color=DARK, linewidth=1, linestyle="--")
        ax.set(ylabel=label, xticks=np.arange(3), xticklabels=("DeepSets", "Aggregate\nsummaries", "Energy\ndistance"))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    save(fig, directory, "summary_comparison")


def mechanism(results, offsets, directory):
    order = (METHODS[0], COMMON, METHODS[2], METHODS[3])
    labels = ("True\nnetwork", "True topology,\ncommon\nweight", "Uncertain\nbinary\nnetworks", "Uncertain\nweighted\nnetworks")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, frame, metric, ylabel in ((axes[0], results, "bias", r"ABC bias in $\beta$"),
                                     (axes[1], offsets, "offset", "Forward mean-summary offset")):
        for index, cv in enumerate(CVS):
            values = frame[frame.cv == cv].set_index("method").loc[list(order)]
            bars(ax, np.arange(4) + (index - 0.5) * 0.36, values[metric], 0.34, 2 * values[f"{metric}_se"],
                 color=[COLORS[method] for method in order], alpha=0.45 if index == 0 else 1, label=f"CV = {cv:g}")
        ax.axhline(0, color=DARK, linewidth=0.8)
        ax.set(ylabel=ylabel, xticks=np.arange(4), xticklabels=labels)
    axes[0].legend()
    fig.tight_layout()
    save(fig, directory, "contact_intensity_diagnostic")
