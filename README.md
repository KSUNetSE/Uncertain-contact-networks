# Weighted contact networks and epidemic ABC

Standalone reproduction code for the main manuscript and supplementary material. The synthetic study generates its data; the empirical application reads the two supplied Site 2 CSV files.

## Run

Use Python 3.10 or newer with the packages in `requirements.txt` installed:

```bash
python -m pip install -r requirements.txt
cd src
python run_synthetic.py
python run_application.py
```

Both scripts use every CPU by default, up to 60; pass `--workers 60` to choose the number. Each worker uses one thread.

## Contents

- `src/`: entry points, the two studies, the shared DeepSets summary, plots, and the multiprocessing helper.
- `data/`: the two raw Site 2 input CSV files.
- `results/`: PDF figures and the text reports `synthetic_results.txt` and `application_results.txt`. Rerunning replaces them.

## Synthetic study

The runner covers the six main settings, the alternative network structures, the summary-statistic comparison (computed on the same networks and simulations as the main study), and the contact-intensity diagnostic.

The two runners generate 21 analysis figures. The methodological workflow figure is maintained separately.

| PDF | Manuscript use |
| --- | --- |
| `absolute_bias.pdf` | Main synthetic transmission inference |
| `contact_intensity_diagnostic.pdf` | Controlled contact-intensity diagnostic |
| `topology_examples.pdf` | S1 network examples |
| `topology_characteristics.pdf` | S1 topology summaries |
| `absolute_bias_by_topology.pdf` | S1 transmission bias |
| `coverage_by_topology.pdf` | S1 credible-interval coverage |
| `edge_recovery.pdf` | S2 edge recall and precision |
| `network_posterior_quality.pdf` | S2 weight recovery and edge entropy |
| `threshold_sensitivity.pdf` | S2 classification thresholds |
| `summary_comparison.pdf` | S5 alternative summaries and distances |

## Empirical application

The runner covers weighted contact-network inference, the empirical transmission analysis, sensitivity to epidemic and contact assumptions, joint transmission and background-infection inference, prior and diagnosis-period checks, predictive checks, ABC acceptance fractions, and variation between DeepSets fits. Every scenario is fitted five times, each time with new training simulations and a new ABC bank, and the accepted draws are pooled.

| PDF | Manuscript use |
| --- | --- |
| `network_posterior.pdf` | Posterior mean weighted network |
| `contact_weight_concentration.pdf` | Concentration of contact weight |
| `node_degree_vs_strength.pdf` | Degree and strength rankings |
| `transmission_posteriors.pdf` | Primary transmission posteriors |
| `epidemic_assumptions_sensitivity.pdf` | S3 background infection and clearance |
| `contact_aggregation_sensitivity.pdf` | S3 contact aggregation |
| `background_contact_rate_sensitivity.pdf` | S3 background contact rate |
| `contact_dispersion_sensitivity.pdf` | S3 contact dispersion |
| `transmission_prior_sensitivity.pdf` | S3 transmission prior |
| `contact_predictive_checks.pdf` | S4 contact predictive checks |
| `epidemic_predictive_checks.pdf` | S4 epidemic predictive checks |

## Data

The data are from Sah, Pratha (2021), *Replication Data for: Revealing mechanisms of infectious disease transmission through empirical contact networks*, Harvard Dataverse, V1, [doi:10.7910/DVN/YAHRDJ](https://doi.org/10.7910/DVN/YAHRDJ). The supplied files are the CSV conversions of the Site 2 tabular files, distributed under CC0 1.0.

`edgelist_lizard_site2.csv` contains `node1`, `node2`, `weight_freq`, and `timestep`: undirected daily interaction counts for 44 animals over 70 days. An absent dyad-day has count zero. `infection_data_lizard_site2.csv` contains `node`, `timestep`, and `diagnosis`: observed binary diagnoses through day 78. Missing diagnoses remain unobserved. Primary inference uses diagnoses through day 70; the extended-period check includes days 71–78.

## Reproducibility

All seeds are fixed, and results do not depend on the number of workers. Small numerical differences are possible across library versions and machines.
