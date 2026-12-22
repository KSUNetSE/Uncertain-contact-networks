from pathlib import Path
from parallel import parse_workers
import matplotlib
matplotlib.use("Agg")
from application import run


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    run(root / "data", root / "results", root / "results" / "application_results.txt", parse_workers())
