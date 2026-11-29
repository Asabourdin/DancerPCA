"""Synthetic examples: the toy video, random low-rank + sparse matrices, the success grid, and the CVXPY check"""

import itertools
import time
from pathlib import Path

import cvxpy as cp
import numpy as np

from rpca_dance.evaluation import classic_pca
from rpca_dance.rpca import rpca_fista


def make_toy_example() -> tuple[np.ndarray, np.ndarray]:
    """Build the toy video: an empty studio under changing light, plus one dancer

    Studio b = (0.5, 0.5, 0.2, 0.8), brightness 1.0 / 0.9 / 1.1 for the 3 frames
    The dancer adds +0.6 to pixel 3 in frame 2
    Output: the background (4 x 3, rank 1) and the dancer (4 x 3, one non-zero); M is their sum
    """
    studio = np.array([0.5, 0.5, 0.2, 0.8])
    brightness = np.array([1.0, 0.9, 1.1])
    # Each column is the studio times the brightness of that frame -> rank 1
    background = np.outer(studio, brightness)
    dancer = np.zeros((4, 3))
    dancer[2, 1] = 0.6  # pixel 3, frame 2 (Python counts from 0)
    return background, dancer


def singular_values(matrix: np.ndarray) -> np.ndarray:
    """Return the singular values of a matrix, from the largest to the smallest"""
    return np.linalg.svd(matrix, compute_uv=False)


def print_matrix(title: str, matrix: np.ndarray) -> None:
    """Print a small matrix with 3 decimals, under a title (rows = pixels, columns = frames)"""
    print(title)
    # Adding 0.0 turns -0.0 (from soft thresholding) into 0.0, so the zeros print without a minus sign
    print(np.array2string(matrix + 0.0, precision=3, suppress_small=True))
    print()


def make_low_rank_plus_sparse(
    size: int, rank: int, sparsity: float, random_generator: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Build a random test problem M = L0 + S0 of shape (size, size)

    L0 = dot prod of U and V.T with Gaussian U and V of shape (size, rank), scaled by 1/sqrt(size)
    (co its entries are about 1 in size whatever the size)
    S0: each entry is non-zero with probability sparsity, with value +1 or -1
    Output: L0 and S0 (M is their sum)
    """
    left_factor = random_generator.standard_normal((size, rank))
    right_factor = random_generator.standard_normal((size, rank))
    low_rank = left_factor @ right_factor.T / np.sqrt(size)
    is_corrupted = random_generator.random((size, size)) < sparsity
    random_signs = random_generator.choice([-1.0, 1.0], size=(size, size))
    sparse = is_corrupted * random_signs
    return low_rank, sparse


def relative_error(estimate: np.ndarray, truth: np.ndarray) -> float:
    """Return ||estimate - truth||_F / ||truth||_F"""
    return float(np.linalg.norm(estimate - truth) / np.linalg.norm(truth))


def run_one_trial(
    size: int, rank: int, sparsity: float, low_rank_weight: float,
    tolerance: float, max_iterations: int, random_generator: np.random.Generator,
) -> dict:
    """Build one random problem, solve it with Robust PCA (FISTA) and with classic PCA

    lambda2 = lambda1 / sqrt(size)
    Output: a dictionary with the Frobenius errors ||L_hat - L0||_F of both methods,
    the rank found by Robust PCA, its number of iterations and its run time
    """
    low_rank, sparse = make_low_rank_plus_sparse(size, rank, sparsity, random_generator)
    matrix = low_rank + sparse
    sparse_weight = low_rank_weight / np.sqrt(size)
    rpca_low_rank, _, history = rpca_fista(matrix, low_rank_weight, sparse_weight, tolerance, max_iterations)
    pca_low_rank, _ = classic_pca(matrix, rank)
    return {
        "rpca_error": float(np.linalg.norm(rpca_low_rank - low_rank)),
        "rpca_rank": history["rank"][-1],
        "pca_error": float(np.linalg.norm(pca_low_rank - low_rank)),
        "iterations": len(history["objective"]),
        "run_time": history["run_time"],
    }


def run_simulation_grid(
    size: int, rank_ratios: list[float], sparsities: list[float], number_of_trials: int,
    low_rank_weight: float, tolerance: float, max_iterations: int, seed: int,
) -> dict:
    """Run every (rank ratio, sparsity, trial) combination once

    The true rank is round(rank_ratio * size)
    Output: a dictionary of arrays of shape (number of ranks, number of sparsities, number of trials)
    for "rpca_error", "rpca_rank", "pca_error", "iterations", "run_time",
    plus the grid itself ("true_ranks", "rank_ratios", "sparsities")
    """
    random_generator = np.random.default_rng(seed)
    true_ranks = np.round(np.array(rank_ratios) * size).astype(int)
    shape = (len(rank_ratios), len(sparsities), number_of_trials)
    results = {key: np.zeros(shape) for key in ["rpca_error", "rpca_rank", "pca_error", "iterations", "run_time"]}
    # All the (rank index, sparsity index, trial) triples, so that a single loop is enough
    all_cells = list(itertools.product(range(len(rank_ratios)), range(len(sparsities)), range(number_of_trials)))
    for rank_index, sparsity_index, trial in all_cells:
        trial_result = run_one_trial(
            size, int(true_ranks[rank_index]), sparsities[sparsity_index],
            low_rank_weight, tolerance, max_iterations, random_generator,
        )
        store_trial(results, trial_result, (rank_index, sparsity_index, trial))
        if trial == number_of_trials - 1:
            print(f"Simulation: rank {true_ranks[rank_index]}, sparsity {sparsities[sparsity_index]:.2f} done")
    results["true_ranks"] = true_ranks
    results["rank_ratios"] = np.array(rank_ratios)
    results["sparsities"] = np.array(sparsities)
    return results


def store_trial(results: dict, trial_result: dict, position: tuple[int, int, int]) -> None:
    """Copy the numbers of one trial into the result arrays, at the given (rank, sparsity, trial) position"""
    for key in trial_result:
        results[key][position] = trial_result[key]


def success_fraction(results: dict, low_rank_weight: float, factor: float) -> tuple[np.ndarray, np.ndarray]:
    """Share of successful trials in each cell, for Robust PCA and for classic PCA

    Robust PCA succeeds if ||L_hat - L0||_F < factor * lambda1 * sqrt(r) AND the rank of L_hat is r
    (lambda1 * sqrt(r) is the shrinkage bias: SVT lowers each of the r singular values by about lambda1)
    Classic PCA is given the true rank, so only the error condition applies to it
    Output: two arrays of shape (number of ranks, number of sparsities), values in [0, 1]
    """
    # Reshape the true ranks to (number of ranks, 1, 1) so they line up with the result arrays
    true_ranks = results["true_ranks"].reshape(-1, 1, 1)
    threshold = factor * low_rank_weight * np.sqrt(true_ranks)
    rpca_success = (results["rpca_error"] < threshold) & (results["rpca_rank"] == true_ranks)
    pca_success = results["pca_error"] < threshold
    return rpca_success.mean(axis=2), pca_success.mean(axis=2)


def save_results(results: dict, output_path: Path) -> None:
    """Save the simulation results in a .npz file"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, **results)


def load_results(input_path: Path) -> dict:
    """Load simulation results saved by save_results"""
    saved = np.load(input_path)
    return {key: saved[key] for key in saved.files}


def solve_with_cvxpy(
    matrix: np.ndarray, low_rank_weight: float, sparse_weight: float
) -> tuple[np.ndarray, np.ndarray, float, float, str]:
    """Solve min 1/2 ||M - L - S||_F^2 + lambda1 ||L||_* + lambda2 ||S||_1 with CVXPY

    cp.normNuc is the nuclear norm, cp.norm1 the sum of the absolute values of all entries
    Output: L, S, the optimal objective value, the run time in seconds, the solver name
    """
    low_rank_variable = cp.Variable(matrix.shape)
    sparse_variable = cp.Variable(matrix.shape)
    fit_term = 0.5 * cp.sum_squares(matrix - low_rank_variable - sparse_variable)
    penalty = low_rank_weight * cp.normNuc(low_rank_variable) + sparse_weight * cp.norm1(sparse_variable)
    problem = cp.Problem(cp.Minimize(fit_term + penalty))
    start_time = time.perf_counter()
    problem.solve()
    run_time = time.perf_counter() - start_time
    solver_name = problem.solver_stats.solver_name
    return low_rank_variable.value, sparse_variable.value, float(problem.value), run_time, solver_name


def make_check_problem(size: int, rank: int, sparsity: float, seed: int) -> tuple[np.ndarray, float, float]:
    """Build a random M = L0 + S0 for the check, with lambda1 = 0.1 and lambda2 = lambda1 / sqrt(size)

    Output: M, lambda1, lambda2
    """
    random_generator = np.random.default_rng(seed)
    low_rank, sparse = make_low_rank_plus_sparse(size, rank, sparsity, random_generator)
    low_rank_weight = 0.1
    return low_rank + sparse, low_rank_weight, low_rank_weight / np.sqrt(size)


def compare_with_cvxpy(
    size: int, rank: int, sparsity: float, seed: int, tolerance: float, max_iterations: int
) -> dict:
    """Solve the same problem with our FISTA solver and with CVXPY, and compare the answers

    Output: a dictionary with both objective values, the relative gap between them, the relative differences between the two L and the two S, both run times, the solver name
    """
    matrix, low_rank_weight, sparse_weight = make_check_problem(size, rank, sparsity, seed)
    our_low_rank, our_sparse, history = rpca_fista(matrix, low_rank_weight, sparse_weight, tolerance, max_iterations)
    cvx_low_rank, cvx_sparse, cvx_objective, cvx_time, solver_name = solve_with_cvxpy(matrix, low_rank_weight, sparse_weight)
    our_objective = history["objective"][-1]
    return {
        "our_objective": our_objective,
        "cvxpy_objective": cvx_objective,
        "objective_gap": abs(our_objective - cvx_objective) / cvx_objective,
        "low_rank_difference": np.linalg.norm(our_low_rank - cvx_low_rank) / np.linalg.norm(cvx_low_rank),
        "sparse_difference": np.linalg.norm(our_sparse - cvx_sparse) / np.linalg.norm(cvx_sparse),
        "our_time": history["run_time"],
        "cvxpy_time": cvx_time,
        "solver": solver_name,
    }
