from pathlib import Path
from parallel import parse_workers
import matplotlib
matplotlib.use("Agg")
from synthetic import run


if __name__ == "__main__":
    results = Path(__file__).resolve().parents[1] / "results"
    run(results, results / "synthetic_results.txt", parse_workers())
