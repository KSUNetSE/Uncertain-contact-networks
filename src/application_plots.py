import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.lines import Line2D

from plot_style import BINARY, BRICK, DARK, GRAY, LIGHT, NAVY, SINGLE, SLATE, WEIGHTED, save


TREATMENTS = ("fixed_weighted", "common_weight", "weighted_uncertainty")
COLORS = dict(zip(TREATMENTS, (GRAY, NAVY, BRICK)))
LABELS = dict(zip(TREATMENTS, (SINGLE, BINARY, WEIGHTED)))
MARKERS = dict(zip(TREATMENTS, "s^o"))


def network_figures(data, nodes, dyads, folder):
    graph = nx.Graph()
    graph.add_nodes_from(data["nodes"])
    active = dyads[dyads.contact_count > 0]
    graph.add_edges_from(zip(active.node_i, active.node_j))
    positions = nx.spring_layout(graph, seed=20260818)
    strongest = dyads.nlargest(int(round(0.1 * len(dyads))), "weight")
    fig, ax = plt.subplots(figsize=(5, 6))
    for edge in dyads[dyads.weight > 0].itertuples():
        ax.plot(*zip(positions[edge.node_i], positions[edge.node_j]), color=GRAY,
                linewidth=0.7, alpha=0.10, solid_capstyle="round", zorder=1)
    for edge in strongest.itertuples():
        ax.plot(*zip(positions[edge.node_i], positions[edge.node_j]), color=SLATE,
                linewidth=1 + 9 * edge.weight / strongest.weight.max(),
                alpha=max(0.15, edge.probability), solid_capstyle="round", zorder=2)
    coordinates = np.array([positions[node] for node in nodes.node])
    ax.scatter(coordinates[:, 0], coordinates[:, 1], s=20 + 200 * nodes.strength / nodes.strength.max(),
               color=NAVY, edgecolor="white", linewidth=0.6, zorder=3)
    ax.set_axis_off()
    save(fig, folder, "network_posterior")
    weights = np.sort(dyads.weight.to_numpy())[::-1]
    x, y = 100 * np.arange(1, len(weights) + 1) / len(weights), 100 * np.cumsum(weights) / weights.sum()
    top = int(round(0.1 * len(weights))) - 1
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 100], [0, 100], color=GRAY, linewidth=1, linestyle="--")
    ax.plot(x, y, color=NAVY, linewidth=2)
    ax.plot([x[top], x[top], 0], [0, y[top], y[top]], color=GRAY, linewidth=1, linestyle=":")
    ax.scatter([x[top]], [y[top]], color=NAVY, edgecolor="white", s=45, zorder=3)
    ax.annotate(f"Strongest 10% of dyads\ncarry {y[top]:.1f}% of total weight",
                xy=(x[top], y[top]), xytext=(x[top] + 6, y[top] - 22))
    ax.set(xlim=(0, 100), ylim=(0, 100), xlabel="% of dyads (strongest to weakest)",
           ylabel="Cumulative % of posterior mean contact weight")
    save(fig, folder, "contact_weight_concentration")
    shifted = (nodes.degree_rank - nodes.strength_rank).abs() >= 5
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([1, len(nodes)], [1, len(nodes)], color=GRAY, linewidth=1, linestyle="--")
    ax.scatter(nodes.degree_rank, nodes.strength_rank,
               c=np.where(shifted, NAVY, LIGHT), s=np.where(shifted, 45, 30), zorder=3)
    ax.set(xlabel="Degree rank", ylabel="Strength rank")
    ax.set_title(f"{shifted.sum()} of {len(nodes)} animals differ by at least 5 ranks (rank 1 = highest)", fontsize=13)
    save(fig, folder, "node_degree_vs_strength")


def select(frame, **changes):
    settings = dict(epsilon=0.05, duration=14, K=10, lambda0=0.002,
                    beta_prior_high=10, max_diagnosis_day=70, kappa="calibrated")
    settings.update(changes)
    selected = frame[frame.treatment.isin(TREATMENTS)]
    for column, value in settings.items():
        if value is None:
            continue
        if column == "kappa" and value == "calibrated":
            selected = selected[selected.kappa.isna()]
        else:
            selected = selected[np.isclose(selected[column].to_numpy(dtype=float), value)]
    return selected


def intervals(ax, x, rows, treatment, offset=0, alpha=1, label=None):
    positions = np.asarray(x, dtype=float) + offset
    values = rows.post_median.to_numpy()
    errors = np.vstack([values - rows.ci_low.to_numpy(), rows.ci_high.to_numpy() - values])
    ax.errorbar(positions, values, yerr=errors, fmt=MARKERS[treatment],
                color=COLORS[treatment], alpha=alpha, label=label)


def legend(treatments=TREATMENTS):
    return [Line2D([], [], color=COLORS[t], marker=MARKERS[t], linestyle="none", label=LABELS[t]) for t in treatments]


def one_factor(frame, column, filename, xlabel, folder):
    block = select(frame, **{column: None})
    display = "contact_kappa" if column == "kappa" else column
    values = sorted(block[display].unique())
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for i, treatment in enumerate(TREATMENTS):
        rows = block[block.treatment == treatment].sort_values(display)
        intervals(ax, [values.index(value) for value in rows[display]], rows, treatment,
                  offset=(i - 1) * 0.18, label=LABELS[treatment])
    ax.set_xticks(range(len(values)), [f"{value:.3f}" if column == "kappa" else f"{value:g}" for value in values])
    ax.set(xlabel=xlabel, ylabel=r"$\beta$ posterior median and 90% interval")
    fig.legend(handles=legend(), loc="upper center", ncol=3, fontsize=12, columnspacing=1, handletextpad=0)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, folder, filename)


def transmission_figures(summary, samples, scalars, trajectories, folder):
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    values = np.concatenate([samples[treatment] for treatment in TREATMENTS])
    bins = np.linspace(values.min(), values.max(), 40)
    ax.hist(samples["weighted_uncertainty"], bins=bins, density=True, histtype="stepfilled", alpha=0.15, color=BRICK)
    for treatment in TREATMENTS:
        ax.hist(samples[treatment], bins=bins, density=True, histtype="step", linewidth=1.8,
                color=COLORS[treatment], label=LABELS[treatment])
        ax.axvline(np.median(samples[treatment]), color=COLORS[treatment], linewidth=1.2, linestyle="--")
    ax.set(xlabel=r"$\beta$", ylabel="Posterior density")
    ax.legend()
    fig.tight_layout()
    save(fig, folder, "transmission_posteriors")
    block = select(summary, epsilon=None, duration=None)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    for ax, duration in zip(axes, (7, 14, 28)):
        for treatment, offset in (("fixed_weighted", -0.0015), ("weighted_uncertainty", 0.0015)):
            rows = block[(block.duration == duration) & (block.treatment == treatment)].sort_values("epsilon")
            intervals(ax, rows.epsilon, rows, treatment, offset)
        ax.set(xlabel=r"Background infection hazard $\epsilon$", title=f"$D$ = {duration} days")
    axes[0].set_ylabel(r"$\beta$ posterior median and 90% interval")
    fig.legend(handles=legend(TREATMENTS[::2]), loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    save(fig, folder, "epidemic_assumptions_sensitivity")
    one_factor(summary, "K", "contact_aggregation_sensitivity", "Contact windows over 70 days, $K$", folder)
    one_factor(summary, "lambda0", "background_contact_rate_sensitivity", r"Background contact rate $\lambda_0$", folder)
    one_factor(summary, "kappa", "contact_dispersion_sensitivity", r"Contact-count dispersion $\kappa$", folder)
    block = select(summary, epsilon=0, duration=None, beta_prior_high=None)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for position, duration in enumerate((7, 14, 28)):
        for i, treatment in enumerate(TREATMENTS):
            for upper, offset, alpha in ((10, -0.055, 1), (20, 0.055, 0.45)):
                row = block[(block.duration == duration) & (block.treatment == treatment) & (block.beta_prior_high == upper)]
                intervals(ax, [position + (i - 1) * 0.22], row, treatment, offset, alpha)
    ax.set_xticks(range(3), [f"$D$ = {duration} days" for duration in (7, 14, 28)])
    ax.set_ylabel(r"$\beta$ posterior median and 90% interval")
    handles = legend() + [Line2D([], [], color=DARK, linewidth=4, label="Uniform(0, 10)"),
                          Line2D([], [], color=DARK, linewidth=4, alpha=0.45, label="Uniform(0, 20)")]
    ax.legend(handles=handles)
    fig.tight_layout()
    save(fig, folder, "transmission_prior_sensitivity")
    epidemic_predictive(scalars, trajectories, folder)


def contact_predictive(frame, folder):
    statistics = ("zero_fraction", "positive_median", "q90_positive", "active_dyads_per_window",
                  "dyad_total_q90", "lag1_persistence_lift")
    names = ("Zero fraction", "Median positive count", "90th percentile, positive counts",
             "Active dyads per window", "90th percentile, dyad totals", "Persistence ratio")
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4), sharey=True)
    for ax, k in zip(axes, (5, 10, 70)):
        block = frame[frame.K == k].set_index("statistic")
        for position, statistic in enumerate(statistics):
            row = block.loc[statistic]
            scale = max(abs(row.observed), 1e-12)
            ax.plot([row.ppc_lo95 / scale, row.ppc_hi95 / scale], [position, position],
                    color=LIGHT, linewidth=6, solid_capstyle="butt")
            ax.plot(row.ppc_mean / scale, position, "o", color=NAVY, markerfacecolor=NAVY if row.inside_95 else "white")
        ax.axvline(1, color=DARK, linewidth=1, linestyle=":")
        ax.set_yticks(range(len(names)), names)
        ax.set(xlabel="95% predictive interval / observed value", title=f"$K$ = {k}")
    axes[0].invert_yaxis()
    fig.tight_layout()
    save(fig, folder, "contact_predictive_checks")


def epidemic_predictive(scalars, trajectories, folder):
    scenarios = ((0, 28), (0.05, 14), (0.10, 7))
    statistics = ("overall_prevalence", "n_zero_to_one", "n_one_to_zero",
                  "n_repeat_positive_animals", "final_session_prevalence")
    names = ("Overall prevalence", "Negative-to-positive transitions", "Positive-to-negative transitions",
             "Animals with repeated positive episodes", "Final-session prevalence")
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.6), sharey="row")
    for column, (epsilon, duration) in enumerate(scenarios):
        curves = trajectories[(trajectories.epsilon == epsilon) & (trajectories.duration == duration)]
        values = scalars[(scalars.epsilon == epsilon) & (scalars.duration == duration)]
        ax = axes[0, column]
        for treatment in TREATMENTS:
            rows = curves[curves.treatment == treatment].sort_values("session")
            ax.fill_between(rows.session.to_numpy(), rows.ppc_lo95.to_numpy(), rows.ppc_hi95.to_numpy(),
                            color=COLORS[treatment], alpha=0.14, linewidth=0)
            ax.plot(rows.session, rows.ppc_mean, color=COLORS[treatment], linewidth=1.6)
        observed = curves.drop_duplicates("session").sort_values("session")
        ax.plot(observed.session, observed.observed, "D", color="black", markersize=5)
        ax.set(ylim=(0, 1.05), xlabel="Diagnosis session", title=rf"$\epsilon$ = {epsilon:g}, $D$ = {duration} days")
        if column == 0:
            ax.set_ylabel("Prevalence among observed animals")
        ax = axes[1, column]
        for position, statistic in enumerate(statistics):
            for i, treatment in enumerate(TREATMENTS):
                row = values[(values.statistic == statistic) & (values.treatment == treatment)].iloc[0]
                scale = max(abs(row.observed), 1e-9)
                y = position + (i - 1) * 0.22
                ax.plot([row.ppc_lo95 / scale, row.ppc_hi95 / scale], [y, y], color=COLORS[treatment],
                        linewidth=5, alpha=0.7, solid_capstyle="butt")
                ax.plot(row.ppc_mean / scale, y, "o", color=COLORS[treatment], markersize=4, markeredgecolor="white")
        ax.axvline(1, color=DARK, linewidth=1, linestyle=":")
        ax.set_yticks(range(len(names)), names)
        ax.set_xlabel("95% predictive interval / observed value")
    fig.legend(handles=legend() + [Line2D([], [], color="black", marker="D", linestyle=":", label="Observed")],
               loc="lower center", ncol=4)
    axes[1, 0].invert_yaxis()
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, folder, "epidemic_predictive_checks")
