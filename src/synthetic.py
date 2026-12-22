from itertools import product

from parallel import run_jobs

import networkx as nx
import numpy as np
import pandas as pd
from numba import njit
from scipy.spatial.distance import cdist
from scipy.special import entr, expit, gammaln

import synthetic_plots as plots
from deepsets import embed, fit


N = 36
DYADS = np.triu_indices(N, 1)
METHODS = ("Known true network", "Single estimated network", "Uncertain binary networks", "Uncertain weighted networks")
COMMON = "True topology, common weight"
TOPOLOGIES = ("ER", "SBM", "Chung-Lu", "Barabasi-Albert")
CVS = (0.25, 1.0)
WINDOWS = (1, 3, 10)
LEVELS = (90, 50, 80, 95)
PRIOR = (0.04, 0.40)
N_NETWORKS = 50
N_EVALUATIONS = 10
N_TRAIN = 4000
N_BANK = 10000
N_ACCEPT = 200
N_BOOTSTRAP = 10000

# An SIR history over 7 observations is fixed by its numbers of S and I records, so only 36 exist.
SPLITS = [(s, i) for s in range(8) for i in range(8 - s)]
HISTORIES = np.array([np.eye(3)[[0] * s + [1] * i + [2] * (7 - s - i)].ravel() for s, i in SPLITS], dtype=np.float32)
CODE = np.zeros((8, 8), dtype=np.int64)
CODE[tuple(np.transpose(SPLITS))] = np.arange(len(SPLITS))


def matrix(values):
    result = np.zeros((N, N))
    result[DYADS] = values
    return result + result.T


def sample_edges(topology, rng):
    labels = np.zeros(N, dtype=int)
    if topology == "ER":
        edges = rng.random(DYADS[0].size) < 4 / 35
    elif topology == "SBM":
        labels = rng.permutation(np.repeat(np.arange(3), 12))
        probability = np.where(labels[DYADS[0]] == labels[DYADS[1]], 20 / 79, 4 / 79)
        edges = rng.random(probability.size) < probability
    elif topology == "Chung-Lu":
        degree = rng.permutation(np.repeat([2.0, 4.0, 10.0], [18, 12, 6]))
        probability = degree[DYADS[0]] * degree[DYADS[1]] / 138
        edges = rng.random(probability.size) < probability
    else:
        adjacency = np.zeros((N, N), dtype=bool)
        adjacency[:3, :3] = ~np.eye(3, dtype=bool)
        degree = adjacency.sum(axis=1).astype(float)
        for node in range(3, N):
            targets = rng.choice(node, size=2, replace=False, p=degree[:node] / degree[:node].sum())
            adjacency[node, targets] = adjacency[targets, node] = True
            degree[node] = 2
            degree[targets] += 1
        edges = adjacency[DYADS]
    return edges, labels


def network_state(topology, cv, windows, seed):
    rng = np.random.default_rng(seed)
    edges, _ = sample_edges(topology, rng)
    shape, scale = 1 / cv**2, cv**2
    weights = np.zeros(edges.size)
    weights[edges] = rng.gamma(shape, scale, int(edges.sum()))
    counts = rng.poisson(2 * np.where(edges, weights, 0.22)[:, None] * np.ones((1, windows)))
    total = counts.sum(axis=1)
    effort = 2 * windows
    edge_log = gammaln(total + shape) - gammaln(shape) - shape * np.log(scale) - (total + shape) * np.log(effort + 1 / scale)
    absent_log = total * np.log(0.22) - effort * 0.22
    probability = expit(np.log((4 / 35) / (1 - 4 / 35)) + edge_log - absent_log)
    post_shape, post_scale = shape + total, 1 / (effort + 1 / scale)
    mean_weight = probability * post_shape * post_scale
    initial = np.sort(rng.choice(np.flatnonzero(matrix(weights).sum(axis=1) > 0), size=3, replace=False))
    binary_weight = mean_weight.sum() / probability.sum()
    networks = {METHODS[0]: (0, weights), METHODS[1]: (0, mean_weight),
                METHODS[2]: (1, np.full(edges.size, binary_weight)), METHODS[3]: (2, mean_weight),
                COMMON: (0, edges * weights.sum() / edges.sum())}
    return dict(edges=edges, weights=weights, probability=probability, shape=post_shape, scale=post_scale,
                mean_weight=mean_weight, binary_weight=binary_weight, networks=networks, initial=initial)


def recall_precision(edges, called):
    return dict(edge_recall=called[edges].mean(), edge_precision=edges[called].mean() if called.any() else np.nan)


def diagnostics(state):
    edges, probability, weights, mean_weight = (state[name] for name in ("edges", "probability", "weights", "mean_weight"))
    graph = nx.from_numpy_array(matrix(edges))
    degree = matrix(edges).sum(axis=1)
    return dict(**recall_precision(edges, probability > 0.5),
                ambiguous_dyads=((probability > 0.1) & (probability < 0.9)).sum(),
                edge_entropy=(entr(probability) + entr(1 - probability)).mean(),
                weight_correlation=np.corrcoef(weights, mean_weight)[0, 1],
                weight_rmse=np.sqrt(np.mean((weights - mean_weight)**2)),
                total_weight_ratio=mean_weight.sum() / weights.sum(),
                n_true_edges=edges.sum(), binary_weight=state["binary_weight"],
                mean_degree=degree.mean(), degree_cv=degree.std() / degree.mean(),
                max_degree=degree.max(), transitivity=nx.transitivity(graph),
                largest_component_fraction=max(map(len, nx.connected_components(graph))) / N)


@njit(cache=True)
def simulate_histories(kind, weight, probability, shape, scale, betas, initial, rng):
    """kind 0: fixed weights; 1: sampled edges with fixed weights; 2: sampled edges and weights."""
    codes = np.zeros((betas.size, N), dtype=np.int64)
    network = np.zeros((N, N))
    recovery = 1 - np.exp(-0.25)
    for b in range(betas.size):
        if b == 0 or kind > 0:
            dyad = 0
            for i in range(N):
                for j in range(i + 1, N):
                    value = weight[dyad]
                    if kind > 0 and rng.random() >= probability[dyad]:
                        value = 0.0
                    elif kind == 2:
                        value = scale * rng.standard_gamma(shape[dyad])
                    network[i, j] = network[j, i] = value
                    dyad += 1
        state = np.zeros(N, dtype=np.int64)
        state[initial] = 1
        susceptible = np.zeros(N, dtype=np.int64)
        infectious = np.zeros(N, dtype=np.int64)
        for step in range(1, 15):
            exposure = np.zeros(N)
            for i in range(N):
                if state[i] == 1:
                    exposure += network[i]
            for i in range(N):
                if state[i] == 0:
                    if exposure[i] > 0 and rng.random() < 1 - np.exp(-betas[b] * exposure[i]):
                        state[i] = 1
                elif state[i] == 1 and rng.random() < recovery:
                    state[i] = 2
            if step % 2 == 0:
                susceptible += state == 0
                infectious += state == 1
        for i in range(N):
            codes[b, i] = CODE[susceptible[i], infectious[i]]
    return codes


def simulate(method, betas, state, rng):
    kind, weight = state["networks"][method]
    return simulate_histories(kind, weight, state["probability"], state["shape"], state["scale"], betas, state["initial"], rng)


def occupancy(codes):
    size = len(HISTORIES)
    flat = codes + size * np.arange(len(codes))[:, None]
    return np.bincount(flat.ravel(), minlength=size * len(codes)).reshape(-1, size).astype(float)


def aggregate_summary(counts):
    states = HISTORIES.reshape(-1, 7, 3).astype(float)
    prevalence = counts @ states[:, :, 1] / N
    affected = 1 - counts @ states[:, -1, 0] / N
    return np.column_stack((affected, prevalence.max(axis=1), prevalence.argmax(axis=1) / 6, prevalence))


def alternative_distances(training, simulated, observed):
    training, simulated, observed = occupancy(training), occupancy(simulated), occupancy(observed)
    spread = aggregate_summary(training).std(axis=0)
    aggregate = cdist(aggregate_summary(simulated) / spread, aggregate_summary(observed) / spread)
    share = training.sum(axis=0) / training.sum()
    scaled = HISTORIES / np.sqrt(share @ HISTORIES**2 - (share @ HISTORIES)**2)
    pairwise = cdist(scaled, scaled)
    simulated, observed = simulated / N, observed / N
    energy = (2 * simulated @ pairwise @ observed.T - ((simulated @ pairwise) * simulated).sum(axis=1)[:, None]
              - ((observed @ pairwise) * observed).sum(axis=1))
    return {"Aggregate summaries": aggregate, "Energy distance": energy}


def posterior_metrics(distance, proposals, truths):
    accepted = proposals[np.argpartition(distance, N_ACCEPT - 1, axis=0)[:N_ACCEPT]]
    metrics = dict(episode=np.arange(truths.size), error=np.median(accepted, axis=0) - truths)
    for level in LEVELS:
        low, high = np.quantile(accepted, [0.5 - level / 200, 0.5 + level / 200], axis=0)
        metrics.update({f"coverage{level}": ((low <= truths) & (truths <= high)).astype(float), f"width{level}": high - low})
    return pd.DataFrame(metrics)


def run_network(topology, cv, windows, index, base, mechanism):
    state = network_state(topology, cv, windows, base + 1)
    identity = dict(topology=topology, cv=cv, K=windows, network=index)
    rng = np.random.default_rng(base + 2)
    betas = rng.uniform(*PRIOR, N_TRAIN)
    training = simulate(METHODS[3], betas, state, rng)
    model = fit(HISTORIES, training, betas[:, None], base + 3)
    truths = rng.uniform(*PRIOR, N_EVALUATIONS)
    observed = simulate(METHODS[0], truths, state, rng)
    proposals = rng.uniform(*PRIOR, N_BANK)
    methods = (METHODS[0], COMMON, METHODS[2], METHODS[3]) if mechanism else METHODS
    evaluation, forward = [], []
    for method in methods:
        simulated = simulate(method, proposals, state, rng)
        distances = {"DeepSets": np.abs(embed(model, simulated) - embed(model, observed).T)}
        if topology == "ER" and not mechanism:
            distances.update(alternative_distances(training, simulated, observed))
        for summary, distance in distances.items():
            evaluation.append(posterior_metrics(distance, proposals, truths).assign(**identity, method=method, summary=summary))
    if mechanism:
        for beta, method in product((0.10, 0.18, 0.28), methods):
            simulated = simulate(method, np.full(1500, beta), state, rng)
            forward.append(dict(identity, beta=beta, method=method, mean_summary=embed(model, simulated).mean(),
                                final_size=1 - HISTORIES[simulated, -3].mean()))
    thresholds = [dict(identity, threshold=threshold, **recall_precision(state["edges"], state["probability"] > threshold))
                  for threshold in np.arange(1, 10) / 10]
    return pd.concat(evaluation), dict(identity, **diagnostics(state)), thresholds, forward


def bootstrap(values, rng):
    weights = rng.multinomial(len(values), np.full(len(values), 1 / len(values)), N_BOOTSTRAP) / len(values)
    low, high = np.quantile(weights @ values.to_numpy(), [0.025, 0.975], axis=0)
    row = {}
    for index, name in enumerate(values):
        row.update({name: values[name].mean(), f"{name}_low": low[index], f"{name}_high": high[index],
                    f"{name}_se": values[name].std() / np.sqrt(len(values))})
    return row


def inference_table(evaluation, groups, rng):
    frame = evaluation.assign(bias=evaluation.error, mae=evaluation.error.abs(), mse=evaluation.error**2)
    metrics = ["bias", "mae", "mse"] + [f"{name}{level}" for level in LEVELS for name in ("coverage", "width")]
    networks = frame.groupby(["topology", "cv", "K", "network", "method", "summary"], as_index=False)[metrics].mean()
    rows = []
    for keys, values in networks.groupby(groups):
        row = dict(zip(groups, keys), n_networks=len(values), **bootstrap(values[metrics], rng))
        row.update({name.replace("mse", "rmse"): np.sqrt(row[name]) for name in ("mse", "mse_low", "mse_high")})
        rows.append(row)
    return pd.DataFrame(rows)


def paired_contrasts(evaluation, pairs, rng):
    rows = []
    for (topology, cv, windows), sub in evaluation.groupby(["topology", "cv", "K"]):
        wide = sub.pivot(index=["network", "episode"], columns="method", values=["error", "coverage90", "width90"])
        for first, second in pairs:
            differences = pd.DataFrame({"bias_difference": wide["error"][first] - wide["error"][second],
                                        "mae_difference": wide["error"][first].abs() - wide["error"][second].abs(),
                                        "coverage_difference": wide["coverage90"][first] - wide["coverage90"][second],
                                        "width_difference": wide["width90"][first] - wide["width90"][second]})
            rows.append(dict(topology=topology, cv=cv, K=windows, comparison=f"{first} minus {second}",
                             **bootstrap(differences.groupby(level="network").mean(), rng)))
    return pd.DataFrame(rows)


def mean_se_table(frame, groups, columns):
    grouped = frame.groupby(groups)[columns]
    table = grouped.mean().join(grouped.sem().add_suffix("_se"))
    return table[[name for column in columns for name in (column, f"{column}_se")]].reset_index()


def forward_offsets(forward):
    reference = forward[forward.method == METHODS[0]].set_index(["cv", "network", "beta"]).mean_summary
    offset = forward.set_index(["cv", "network", "beta", "method"]).mean_summary - reference
    networks = offset.groupby(["cv", "network", "method"]).mean().rename("offset").reset_index()
    slopes = {cv: np.mean([np.polyfit(rows.index.get_level_values("beta"), rows, 1)[0] for _, rows in values.groupby("network")])
              for cv, values in reference.groupby("cv")}
    table = mean_se_table(networks, ["cv", "method"], ["offset"])
    table["slope"] = table.cv.map(slopes)
    table["predicted_bias"] = -table.offset / table.slope
    return table


def topology_examples():
    examples = []
    for index, topology in enumerate(TOPOLOGIES):
        seed, connected = 900000 + 1000 * index, False
        while not connected:
            seed += 1
            edges, labels = sample_edges(topology, np.random.default_rng(seed))
            graph = nx.from_numpy_array(matrix(edges))
            connected = nx.is_connected(graph)
            if topology == "SBM":
                connected = connected and all(any(labels[v] == labels[u] for v in graph.neighbors(u)) for u in graph)
        examples.append((topology, graph, labels, seed))
    return examples


def write_table(report, title, frame):
    report.write(f"\n{title}\n{'=' * len(title)}\n{frame.to_string(index=False, float_format='{:.6g}'.format)}\n")


def write_inference(report, title, table):
    identifiers = [name for name in ("topology", "cv", "K", "method", "summary", "n_networks") if name in table]
    for names in (("bias", "mae", "mse", "rmse"), ("coverage90", "width90"), ("coverage50", "coverage80", "coverage95"), ("width50", "width80", "width95")):
        columns = identifiers + [column for name in names for column in (name, f"{name}_low", f"{name}_high")]
        write_table(report, title + ": " + ", ".join(names), table[columns])


def run(figures, report_path, workers):
    jobs = []
    for t, topology in enumerate(TOPOLOGIES):
        root = 7000000 if topology == "ER" else 12000000 + 600000 * (t - 1)
        jobs += [(topology, cv, windows, index, root + 100000 * c + 1000 * index, False)
                 for c, (cv, windows) in enumerate(product(CVS, WINDOWS)) for index in range(N_NETWORKS)]
    n_main = len(jobs)
    jobs += [("ER", cv, 10, index, 3000000 + 100000 * (2 + 3 * c) + 1000 * index, True)
             for c, cv in enumerate(CVS) for index in range(N_NETWORKS)]
    results = run_jobs(run_network, jobs, workers, "Synthetic networks")

    evaluation = pd.concat([result[0] for result in results[:n_main]])
    networks = pd.DataFrame([result[1] for result in results[:n_main]])
    thresholds = pd.DataFrame([row for result in results[:n_main] for row in result[2]])
    diagnostic = pd.concat([result[0] for result in results[n_main:]])
    forward = pd.DataFrame([row for result in results[n_main:] for row in result[3]])
    er, er_networks = evaluation[evaluation.topology == "ER"], networks[networks.topology == "ER"]
    deep = evaluation[evaluation.summary == "DeepSets"]

    rng = np.random.default_rng(7999999)
    groups = ["topology", "cv", "K", "method", "summary"]
    inference = inference_table(deep, groups, rng)
    contrasts = paired_contrasts(deep, [(METHODS[1], METHODS[3]), (METHODS[2], METHODS[3])], rng)
    pooled = inference_table(er, ["method", "summary"], rng)
    mechanism = inference_table(diagnostic, groups, rng)
    offsets = forward_offsets(forward)
    reconstruction = mean_se_table(er_networks, ["cv", "K"], list(networks.columns[4:]))
    threshold_table = mean_se_table(thresholds[thresholds.topology == "ER"], ["cv", "K", "threshold"], ["edge_recall", "edge_precision"])
    characteristics = mean_se_table(networks, ["topology"], ["mean_degree", "degree_cv", "max_degree", "transitivity", "largest_component_fraction"])
    examples = topology_examples()

    with report_path.open("w") as report:
        report.write("Synthetic analyses\nIntervals are 95% network-cluster bootstrap intervals; columns ending in _se are standard errors.\n")
        for topology in TOPOLOGIES:
            write_inference(report, f"{topology} transmission inference", inference[inference.topology == topology])
            write_table(report, f"{topology} paired treatment comparisons", contrasts[contrasts.topology == topology])
        write_table(report, "Contact-network reconstruction", reconstruction)
        write_table(report, "Reconstruction threshold sensitivity", threshold_table)
        write_table(report, "Topology characteristics", characteristics)
        write_table(report, "Topology illustration seeds", pd.DataFrame([dict(topology=item[0], seed=item[3]) for item in examples]))
        write_inference(report, "Alternative summary statistics by condition", inference_table(er, groups, rng))
        write_inference(report, "Alternative summary statistics pooled over six conditions", pooled)
        write_inference(report, "Contact-intensity diagnostic", mechanism)
        write_table(report, "Contact-intensity diagnostic: paired contrasts",
                    paired_contrasts(diagnostic, [(COMMON, METHODS[0]), (COMMON, METHODS[3])], rng))
        write_table(report, "Forward offsets", offsets)
        write_table(report, "Forward simulations by generating transmission parameter",
                    mean_se_table(forward, ["cv", "beta", "method"], ["mean_summary", "final_size"]))

    plots.absolute_bias(inference[inference.topology == "ER"], figures)
    plots.topologies(inference, characteristics, examples, figures)
    plots.reconstruction(reconstruction, threshold_table, figures)
    plots.summary_comparison(pooled, figures)
    plots.mechanism(mechanism, offsets, figures)
