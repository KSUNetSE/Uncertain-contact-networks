import os

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import torch
from tqdm import tqdm

torch.set_num_threads(1)


def parse_workers():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=min(60, os.cpu_count()))
    return parser.parse_args().workers


def run_jobs(function, jobs, workers, label):
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(tqdm(pool.map(function, *zip(*jobs)), total=len(jobs), desc=label))
