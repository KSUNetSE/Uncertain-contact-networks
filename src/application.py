from itertools import product

from parallel import run_jobs

import numpy as np
import pandas as pd
from numba import njit
from scipy.special import expit, gammaln, logsumexp

import application_plots as plots
from deepsets import embed, fit


TREATMENTS = ("fixed_weighted", "weighted_uncertainty", "common_weight")
THRESHOLDS = (0.1, 0.3, 0.5, 0.7, 0.9)
SELECTED = ((0.05, 14), (0.0, 28), (0.10, 7))
BACKGROUND = 0.002
N_TRAIN = 50000
N_BANK = 50000
N_ACCEPT = 500
N_FITS = 5


def load_data(data_dir, last_day=70):
    edges = pd.read_csv(data_dir / "edgelist_lizard_site2.csv")
    records = pd.read_csv(data_dir / "infection_data_lizard_site2.csv")
    nodes = np.unique(np.concatenate([edges.node1, edges.node2, records.node]))
    n = nodes.size
    iu = np.triu_indices(n, 1)
    dyad = np.zeros((n, n), dtype=int)
    dyad[iu] = np.arange(iu[0].size)
    dyad += dyad.T
    daily = np.zeros((iu[0].size, 70))
    daily[dyad[np.searchsorted(nodes, edges.node1), np.searchsorted(nodes, edges.node2)], edges.timestep - 1] = edges.weight_freq
    records = records[records.timestep <= last_day].sort_values(["node", "timestep"])
    animal = np.searchsorted(nodes, records.node)
    day, observed = records.timestep.to_numpy(), records.diagnosis.to_numpy(dtype=np.int8)
    days, slot = np.unique(day, return_inverse=True)
    session = np.r_[0, np.cumsum(np.diff(days) > 2)]
    initial = np.zeros(n, dtype=np.int64)
    initial[animal[day == days[0]]] = observed[day == days[0]]

    # Every possible diagnosis history of each animal, with one-hot (negative, positive) channels per diagnosis day.
    histories, bits, offsets = [], np.zeros(day.size, dtype=np.int64), np.zeros(n, dtype=np.int64)
    for i in range(n):
        own = np.flatnonzero(animal == i)
        bits[own] = 2 ** np.arange(own.size)
        offsets[i] = len(histories)
        for states in product((0, 1), repeat=own.size):
            history = np.zeros((days.size, 2), dtype=np.float32)
            history[slot[own], states[::-1]] = 1
            histories.append(history.ravel())
    return dict(nodes=nodes, iu=iu, daily=daily, animal=animal, day=day, days=days, observed=observed[None],
                session=session[slot], first=np.flatnonzero(np.r_[True, np.diff(animal) > 0]), initial=initial,
                histories=np.array(histories), bits=bits, offsets=offsets, scale=edges.weight_freq.max())


def encode(states, data):
    return np.add.reduceat(states * data["bits"], data["first"], axis=1) + data["offsets"]


class ContactPosterior:
    def __init__(self, data, k, background, dispersion=None):
        daily = data["daily"]
        windows = np.array_split(np.arange(70), k)
        self.k, self.background = k, background
        self.counts = np.stack([daily[:, window].sum(axis=1) for window in windows], axis=1)
        self.effort = np.array([window.size for window in windows], dtype=float)
        totals = daily.sum(axis=1)
        active = totals > 0
        rates = totals[active] / 70
        rho, shape, scale = active.mean(), rates.mean()**2 / rates.var(ddof=1), rates.var(ddof=1) / rates.mean()

        means, counts = np.outer(rates, self.effort), self.counts[active]
        candidates = np.geomspace(0.02, 50, 300)
        likelihoods = np.array([
            np.sum(gammaln(counts + value) - gammaln(value) - gammaln(counts + 1)
                   + value * np.log(value / (value + means)) + counts * np.log(means / (value + means)))
            for value in candidates])
        interval = candidates[likelihoods >= likelihoods.max() - 1.92]
        self.kappa = dispersion or candidates[np.argmax(likelihoods)]

        grid = np.geomspace(1e-40, 400, 3200)
        log_prior = shape * np.log(grid) - grid / scale - gammaln(shape) - shape * np.log(scale) + np.log(np.log(grid[1] / grid[0]))
        joint = log_prior + self.log_likelihood(grid + background)
        marginal = logsumexp(joint, axis=1)
        absent = self.log_likelihood(np.array([background]))[:, 0] if background > 0 else np.where(active, -np.inf, 0)
        self.probability = expit(np.log(rho / (1 - rho)) + marginal - absent)
        mass = np.exp(joint - marginal[:, None])
        self.cdf = np.cumsum(mass, axis=1)
        self.grid = grid / data["scale"]
        self.mean = mass @ self.grid
        self.calibration = dict(K=k, lambda0=background, kappa=self.kappa, kappa_low=interval.min(), kappa_high=interval.max(),
                                rho=rho, gamma_shape=shape, gamma_scale=scale, active_dyads=active.sum())

    def log_likelihood(self, rates):
        total = 0
        for effort in np.unique(self.effort):
            counts = self.counts[:, self.effort == effort]
            means = effort * rates
            total = total + (counts.shape[1] * self.kappa * np.log(self.kappa / (self.kappa + means))
                             + counts.sum(axis=1)[:, None] * np.log(means / (self.kappa + means)))
        return total

    def network(self, treatment):
        if treatment == "fixed_weighted":
            return 0, self.probability * self.mean
        if treatment == "weighted_uncertainty":
            return 2, self.mean
        if treatment == "common_weight":
            return 1, np.full(self.mean.size, self.probability @ self.mean / self.probability.sum())
        return 0, np.where(self.probability >= float(treatment.split("_")[1]), self.mean, 0)


@njit(cache=True)
def draw_weights(kind, weight, probability, cdf, grid, rng):
    """kind 0: fixed weights; 1: sampled edges with fixed weights; 2: sampled edges and weights."""
    values = weight.copy()
    if kind > 0:
        for j in range(weight.size):
            if rng.random() >= probability[j]:
                values[j] = 0
            elif kind == 2:
                values[j] = grid[min(np.searchsorted(cdf[j], rng.random()), grid.size - 1)]
    return values


@njit(cache=True)
def simulate_records(kind, weight, probability, cdf, grid, betas, epsilons, duration, initial, animal, day, rng):
    n = initial.size
    states = np.zeros((betas.size, day.size), dtype=np.int8)
    order = np.argsort(day)
    network = np.zeros((n, n))
    clearance = 1 - np.exp(-1 / duration)
    for b in range(betas.size):
        if b == 0 or kind > 0:
            values = draw_weights(kind, weight, probability, cdf, grid, rng)
            dyad = 0
            for i in range(n):
                for j in range(i + 1, n):
                    network[i, j] = network[j, i] = values[dyad]
                    dyad += 1
        state = initial.copy()
        record = 0
        for today in range(1, day.max() + 1):
            exposure = np.zeros(n)
            for i in range(n):
                if state[i] == 1:
                    exposure += network[i]
            for i in range(n):
                if state[i] == 1:
                    if rng.random() < clearance:
                        state[i] = 0
                elif rng.random() < 1 - np.exp(-betas[b] * exposure[i] - epsilons[b]):
                    state[i] = 1
            while record < day.size and day[order[record]] == today:
                states[b, order[record]] = state[animal[order[record]]]
                record += 1
    return states


def simulate(contact, treatment, betas, epsilon, duration, data, rng):
    epsilons = np.broadcast_to(epsilon, betas.shape).astype(float)
    return simulate_records(*contact.network(treatment), contact.probability, contact.cdf, contact.grid,
                            betas, epsilons, duration, data["initial"], data["animal"], data["day"], rng)


def condition(epsilon=0.05, duration=14, k=10, background=BACKGROUND, dispersion=None, upper=10, last_day=70, family="primary"):
    name = f"eps{epsilon:.3f}_D{duration:02d}_K{k:02d}_lam{background:.3f}_kap{dispersion or 'cal'}_prior{upper}_day{last_day}"
    return dict(condition=name, family=family, epsilon=epsilon, duration=duration, K=k, lambda0=background,
                kappa=np.nan if dispersion is None else dispersion, beta_prior_high=upper, max_diagnosis_day=last_day)


def conditions():
    values = [condition(e, d) for e, d in product((0.0, 0.025, 0.05, 0.075, 0.10), (7, 14, 28))]
    values += [condition(k=k, family="aggregation") for k in (5, 20, 35, 70)]
    values += [condition(background=b, family="background") for b in (0, 0.001, 0.005, 0.01)]
    values += [condition(dispersion=v, family="dispersion") for v in (0.329, 0.395)]
    values += [condition(e, d, last_day=78, family="extended_period") for e, d in SELECTED]
    values += [condition(0.0, d, upper=20, family="wide_prior") for d in (7, 14, 28)]
    return values


def accept(summary, parameters, target, count):
    return parameters[np.argsort(np.linalg.norm(summary - target, axis=1))[:count]]


def posterior_row(draws):
    low, high = np.quantile(draws, [0.05, 0.95])
    return dict(post_median=np.median(draws), post_mean=draws.mean(), post_sd=draws.std(ddof=1),
                ci_low=low, ci_high=high, ci_width=high - low)


def epidemic_statistics(states, data):
    same = np.diff(data["animal"]) == 0
    starts = states == 1
    starts[:, 1:] &= (states[:, :-1] == 0) | ~same
    prevalence = np.stack([states[:, data["session"] == s].mean(axis=1) for s in np.unique(data["session"])], axis=1)
    return dict(overall_prevalence=states.mean(axis=1),
                n_zero_to_one=((np.diff(states, axis=1) == 1) & same).sum(axis=1),
                n_one_to_zero=((np.diff(states, axis=1) == -1) & same).sum(axis=1),
                n_repeat_positive_animals=(np.add.reduceat(starts.astype(int), data["first"], axis=1) >= 2).sum(axis=1),
                final_session_prevalence=prevalence[:, -1]), prevalence


def predictive_row(observed, replicated):
    low, high = np.quantile(replicated, [0.025, 0.975])
    return dict(observed=observed, ppc_mean=np.mean(replicated), ppc_lo95=low, ppc_hi95=high,
                inside_95=low <= observed <= high, tail_probability=np.mean(replicated >= observed))


def epidemic_ppc(draws, spec, treatment, contact, data, rng):
    betas = rng.choice(draws, 200, replace=False)
    states = simulate(contact, treatment, betas, spec["epsilon"], spec["duration"], data, rng)
    replicated, replicated_prevalence = epidemic_statistics(states, data)
    observed, observed_prevalence = epidemic_statistics(data["observed"], data)
    scalars = [dict(statistic=name, **predictive_row(observed[name][0], replicated[name])) for name in observed]
    trajectories = [dict(session=s + 1, **predictive_row(observed_prevalence[0, s], replicated_prevalence[:, s]))
                    for s in range(observed_prevalence.shape[1])]
    return scalars, trajectories


def is_selected(spec):
    return spec["family"] == "primary" and (spec["epsilon"], spec["duration"]) in SELECTED


def run_condition(data_dir, spec, seed):
    data = load_data(data_dir, spec["max_diagnosis_day"])
    contact = ContactPosterior(data, spec["K"], spec["lambda0"], None if np.isnan(spec["kappa"]) else spec["kappa"])
    rng = np.random.default_rng(seed)

    def codes(treatment, betas):
        return encode(simulate(contact, treatment, betas, spec["epsilon"], spec["duration"], data, rng), data)

    training = rng.uniform(0, spec["beta_prior_high"], N_TRAIN)
    model = fit(data["histories"], codes("weighted_uncertainty", training), training[:, None], seed)
    target = embed(model, encode(data["observed"], data))
    proposals = rng.uniform(0, spec["beta_prior_high"], N_BANK)
    treatments = TREATMENTS + (tuple(f"threshold_{t}" for t in THRESHOLDS) if is_selected(spec) else ())
    draws = {treatment: accept(embed(model, codes(treatment, proposals)), proposals, target, 2 * N_ACCEPT) for treatment in treatments}
    return draws, dict(contact_kappa=contact.kappa, **model.info)


def pool_condition(spec, fits, data, contact, rng):
    tables = {name: [] for name in ("summary", "tolerance", "fits", "scalars", "trajectories", "training")}
    tables["training"] = [dict(spec, fit=index + 1, **info) for index, (_, info) in enumerate(fits)]
    samples = {}
    for treatment in fits[0][0]:
        row = dict(spec, contact_kappa=fits[0][1]["contact_kappa"], treatment=treatment)
        draws = np.stack([accepted[treatment] for accepted, _ in fits])
        pooled = samples[treatment] = draws[:, :N_ACCEPT].ravel()
        tables["summary"].append(dict(row, **posterior_row(pooled), upper_tail_mass=(pooled > 0.95 * spec["beta_prior_high"]).mean()))
        tables["tolerance"] += [dict(row, accepted_per_fit=count, **posterior_row(draws[:, :count].ravel()))
                                for count in (N_ACCEPT // 2, N_ACCEPT, 2 * N_ACCEPT)]
        tables["fits"] += [dict(row, fit=index + 1, **posterior_row(values[:N_ACCEPT])) for index, values in enumerate(draws)]
        if is_selected(spec) and treatment in TREATMENTS:
            scalars, trajectories = epidemic_ppc(pooled, spec, treatment, contact, data, rng)
            tables["scalars"] += [dict(row, **entry) for entry in scalars]
            tables["trajectories"] += [dict(row, **entry) for entry in trajectories]
    return tables, samples


def contact_statistics(table):
    positive, totals, active = table[table > 0], table.sum(axis=1), table > 0
    seen = table[totals > 0]
    return dict(zero_fraction=(table == 0).mean(), positive_mean=positive.mean(), positive_median=np.median(positive),
                q90_positive=np.quantile(positive, 0.9), q99_all=np.quantile(table, 0.99), max_count=table.max(),
                active_dyads_per_window=active.sum(axis=0).mean(), dyad_total_median=np.median(totals[totals > 0]),
                dyad_total_q90=np.quantile(totals, 0.9),
                within_dyad_dispersion_median=np.median(seen.var(axis=1, ddof=1) / seen.mean(axis=1)),
                lag1_persistence_lift=active[:, 1:][active[:, :-1]].mean() / active.mean())


def sample_networks(contact, count, rng):
    return np.stack([draw_weights(*contact.network("weighted_uncertainty"), contact.probability, contact.cdf, contact.grid, rng)
                     for _ in range(count)])


def contact_ppc(contact, data, rng):
    replicated = []
    for weights in sample_networks(contact, 400, rng):
        means = (weights * data["scale"] + contact.background)[:, None] * contact.effort
        replicated.append(contact_statistics(rng.poisson(rng.gamma(contact.kappa, means / contact.kappa))))
    replicated, observed = pd.DataFrame(replicated), contact_statistics(contact.counts)
    return [dict(K=contact.k, statistic=name, **predictive_row(observed[name], replicated[name])) for name in observed]


def network_results(data, contact, rng):
    (i, j), n = data["iu"], len(data["nodes"])
    weights = contact.probability * contact.mean
    degree = np.bincount(i, contact.probability, n) + np.bincount(j, contact.probability, n)
    strength = np.bincount(i, weights, n) + np.bincount(j, weights, n)
    nodes = pd.DataFrame(dict(node=data["nodes"], degree=degree, strength=strength))
    nodes["degree_rank"], nodes["strength_rank"] = nodes.degree.rank(ascending=False), nodes.strength.rank(ascending=False)
    dyads = pd.DataFrame(dict(node_i=data["nodes"][i], node_j=data["nodes"][j], contact_count=data["daily"].sum(axis=1),
                              probability=contact.probability, conditional_weight=contact.mean, weight=weights))
    sampled = sample_networks(contact, 5000, rng)
    edges_low, edges_high = np.quantile((sampled > 0).sum(axis=1), [0.05, 0.95])
    weight_low, weight_high = np.quantile(sampled.sum(axis=1), [0.05, 0.95])
    top = round(0.1 * weights.size)
    result = dict(K=contact.k, lambda0=contact.background, kappa=contact.kappa,
                  expected_edges=contact.probability.sum(), edges_q05=edges_low, edges_q95=edges_high,
                  total_weight=weights.sum(), weight_q05=weight_low, weight_q95=weight_high,
                  top_decile_weight_fraction=np.sort(weights)[-top:].sum() / weights.sum(),
                  degree_strength_correlation=np.corrcoef(degree, strength)[0, 1],
                  rank_shift_at_least_five=((nodes.degree_rank - nodes.strength_rank).abs() >= 5).sum())
    return result, nodes, dyads


def joint_row(draws):
    (beta_low, epsilon_low), (beta_high, epsilon_high) = np.quantile(draws, [0.05, 0.95], axis=0)
    beta, epsilon = np.median(draws, axis=0)
    return dict(beta_median=beta, beta_low=beta_low, beta_high=beta_high, beta_width=beta_high - beta_low,
                epsilon_median=epsilon, epsilon_low=epsilon_low, epsilon_high=epsilon_high,
                epsilon_width=epsilon_high - epsilon_low, posterior_correlation=np.corrcoef(draws.T)[0, 1])


JOINT_UPPER = np.array([10, 0.15])
JOINT_TRUTHS = np.array(list(product((np.arange(6) + 0.5) / 6, repeat=2))) * JOINT_UPPER


def run_joint(data_dir, duration, seed):
    data = load_data(data_dir)
    contact = ContactPosterior(data, 10, BACKGROUND)
    rng = np.random.default_rng(seed)

    def codes(parameters, rng):
        return encode(simulate(contact, "weighted_uncertainty", parameters[:, 0], parameters[:, 1], duration, data, rng), data)

    training = rng.uniform(0, JOINT_UPPER, (N_TRAIN, 2))
    model = fit(data["histories"], codes(training, rng), training, seed)
    proposals = rng.uniform(0, JOINT_UPPER, (12000, 2))
    bank = embed(model, codes(proposals, rng))
    spread = bank.std(axis=0)
    # Every fit sees the same recovery epidemics; the observed data come first.
    targets = np.concatenate([encode(data["observed"], data), codes(JOINT_TRUTHS, np.random.default_rng(duration))])
    return np.stack([accept(bank / spread, proposals, target / spread, 250) for target in embed(model, targets)])


def pool_joint(duration, fits):
    rows = [dict(duration=duration, **joint_row(draws)) for draws in np.concatenate(fits, axis=1)]
    recovery, metrics = pd.DataFrame(rows[1:]), []
    for name, truth, high in zip(("beta", "epsilon"), JOINT_TRUTHS.T, JOINT_UPPER):
        recovery[f"{name}_true"] = truth
        median, width = recovery[f"{name}_median"], recovery[f"{name}_width"].median()
        covered = (recovery[f"{name}_low"] <= truth) & (truth <= recovery[f"{name}_high"])
        metrics.append(dict(duration=duration, parameter=name, correlation=np.corrcoef(truth, median)[0, 1],
                            bias=(median - truth).mean(), mae=(median - truth).abs().mean(), coverage=covered.mean(),
                            median_width=width, width_fraction_of_prior=width / (0.9 * high)))
    return rows[0], recovery, metrics


def median_ranges(frame):
    ranges = frame.groupby(["condition", "treatment"]).post_median.agg(["min", "max"])
    ranges["median_range"] = ranges["max"] - ranges["min"]
    return ranges.reset_index()


def run(data_dir, figures, report_path, workers):
    data = load_data(data_dir)
    rng = np.random.default_rng(20260818)
    primary = ContactPosterior(data, 10, BACKGROUND)
    result, nodes, dyads = network_results(data, primary, rng)
    sensitivity, calibration, predictive = [], [], []
    for k, background in product((5, 10, 70), (0, BACKGROUND, 0.01)):
        contact = ContactPosterior(data, k, background)
        sensitivity.append(network_results(data, contact, rng)[0])
        calibration.append(contact.calibration)
        if background == BACKGROUND:
            predictive += contact_ppc(contact, data, rng)

    specs = conditions()
    fits = run_jobs(run_condition, [(data_dir, spec, 11000000 + 1000 * index + repeat)
                                    for index, spec in enumerate(specs) for repeat in range(N_FITS)], workers, "Lizard scenarios")
    results = [pool_condition(spec, fits[index * N_FITS:(index + 1) * N_FITS], data, primary, rng) for index, spec in enumerate(specs)]
    durations = (7, 14, 28)
    fits = run_jobs(run_joint, [(data_dir, duration, 9000000 + 1000 * index + repeat)
                                for index, duration in enumerate(durations) for repeat in range(N_FITS)], workers, "Joint inference")
    joint = [pool_joint(duration, fits[index * N_FITS:(index + 1) * N_FITS]) for index, duration in enumerate(durations)]
    summary, tolerance, repeats, scalars, trajectories, training = (
        pd.DataFrame([row for tables, _ in results for row in tables[key]])
        for key in ("summary", "tolerance", "fits", "scalars", "trajectories", "training"))
    samples = results[specs.index(condition())][1]

    main = summary[(summary.family == "primary") & summary.treatment.isin(TREATMENTS)]
    wide = main.pivot(index=["epsilon", "duration"], columns="treatment", values=["post_median", "ci_width"])
    comparison = pd.DataFrame(dict(median_difference=wide["post_median"].fixed_weighted - wide["post_median"].weighted_uncertainty,
                                   width_ratio=wide["ci_width"].fixed_weighted / wide["ci_width"].weighted_uncertainty)).reset_index()
    tolerance_ranges, fit_ranges = median_ranges(tolerance), median_ranges(repeats)
    main_ranges = median_ranges(tolerance[(tolerance.family == "primary") & tolerance.treatment.isin(TREATMENTS)])
    tables = {
        "Primary network summary": [result],
        "Node summaries": nodes,
        "Dyad summaries": dyads,
        "Network sensitivity": sensitivity,
        "Contact calibration": calibration,
        "Contact posterior predictive checks": predictive,
        "Transmission posteriors": summary,
        "Single estimated network minus uncertain weighted networks": comparison,
        "ABC acceptance sensitivity": tolerance,
        "ABC acceptance median ranges": tolerance_ranges,
        "Independent DeepSets fits": repeats,
        "Independent DeepSets fits median ranges": fit_ranges,
        "Range summaries": [dict(quantity=name, median=frame.median_range.median(), maximum=frame.median_range.max())
                            for name, frame in (("acceptance, primary scenarios", main_ranges), ("acceptance, all scenarios", tolerance_ranges),
                                                ("independent fits", fit_ranges))],
        "Training": training,
        "Epidemic predictive statistics": scalars,
        "Epidemic predictive trajectories": trajectories,
        "Joint observed posteriors": [row for row, _, _ in joint],
        "Joint parameter recovery": pd.concat([recovery for _, recovery, _ in joint]),
        "Joint recovery metrics": [row for _, _, metrics in joint for row in metrics],
        "Primary transmission posterior draws": pd.DataFrame({treatment: samples[treatment] for treatment in TREATMENTS}),
    }
    with report_path.open("w") as report:
        report.write("Site 2 empirical results\n")
        for title, rows in tables.items():
            report.write(f"\n{title}\n{'=' * len(title)}\n{pd.DataFrame(rows).to_string(index=False, float_format='{:.6g}'.format)}\n")

    plots.network_figures(data, nodes, dyads, figures)
    plots.contact_predictive(pd.DataFrame(predictive), figures)
    plots.transmission_figures(summary, samples, scalars, trajectories, figures)
