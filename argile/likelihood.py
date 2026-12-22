import numpy as np
from numpy.linalg import matrix_power
from numba import njit, prange
import scipy
import scipy.linalg
from .migration_matrix import build_transition_matrices


def _build_binary_powers(exponentiated_transition_matrices, max_branch_length):
    """Powers expm(Q)^(2^k) for every epoch, enough to build any integer branch length up to `max_branch_length`

    Returns
    -------
    powers : numpy.ndarray
        Shape is #epochs x #bits x #demes x #demes
    """

    num_epochs, num_demes, _ = exponentiated_transition_matrices.shape
    num_bits = max(1, int(max_branch_length).bit_length())
    powers = np.empty((num_epochs, num_bits, num_demes, num_demes))
    powers[:, 0] = exponentiated_transition_matrices
    for k in range(1, num_bits):
        powers[:, k] = powers[:, k-1] @ powers[:, k-1]
    return powers


def _build_full_epoch_matrices(binary_powers, epoch_durations, max_branch_length):
    """expm(Q)^duration for every epoch short enough to be covered by a branch (others are never used)"""

    num_epochs, num_bits, num_demes, _ = binary_powers.shape
    full = np.zeros((num_epochs, num_demes, num_demes))
    for epoch in range(num_epochs):
        duration = int(epoch_durations[epoch])
        if 0 < duration <= max_branch_length:
            result = None
            bit = 0
            while duration > 0:
                if duration & 1:
                    result = binary_powers[epoch, bit] if result is None else result @ binary_powers[epoch, bit]
                duration >>= 1
                bit += 1
            full[epoch] = result
    return full


@njit()
def _propagate_message(
        message,
        branch_above,
        binary_powers,
        epoch_durations,
        full_epoch
    ):
    """Moves a normalized message up a branch

    A branch segment that covers a whole epoch costs one matrix-vector product with the precomputed matrix for that epoch.
    Any other segment costs one matrix-vector product per set bit of its length.
    """

    for epoch in range(len(branch_above)):
        length = branch_above[epoch]
        if length == 0:
            continue
        if length == epoch_durations[epoch]:
            message = full_epoch[epoch] @ message
        else:
            remaining = length
            bit = 0
            while remaining > 0:
                if remaining & 1:
                    message = binary_powers[epoch, bit] @ message
                remaining = remaining >> 1
                bit += 1
        message = np.maximum(message, 1e-99)
    return message


@njit()
def _likelihood_of_tree(
        parents,
        branch_above,
        node_epoch,
        ids_asc_time,
        sample_row,
        sample_locations,
        binary_powers,
        epoch_durations,
        full_epoch,
        coal_rates
    ):
    """Log-likelihood of one tree, with messages kept in natural space and rescaled at every node

    P preserves total probability, so the log of every normalizer adds up to the log-likelihood.
    """

    incoming = np.ones((len(parents), sample_locations.shape[1]))
    incoming_log_scale = np.zeros(len(parents))
    loglikelihood = 0.0
    for id in ids_asc_time:
        row = sample_row[id]
        if row >= 0:
            u = sample_locations[row].copy()
            log_scale = 0.0
        else:
            u = coal_rates[node_epoch[id]] * incoming[id]
            log_scale = incoming_log_scale[id]
        s = np.sum(u)
        loglikelihood += np.log(s) + log_scale
        parent = parents[id]
        if parent != -1:
            incoming[parent] = incoming[parent] * _propagate_message(
                u / s, branch_above[id], binary_powers, epoch_durations, full_epoch
            )
            c = np.sum(incoming[parent])
            incoming[parent] = incoming[parent] / c
            incoming_log_scale[parent] += np.log(c)
    return loglikelihood


@njit(parallel=True)
def _process_trees(
        parents,
        branch_above,
        node_epoch,
        ids_asc_time,
        sample_row,
        sample_locations,
        binary_powers,
        epoch_durations,
        full_epoch,
        coal_rates
    ):

    composite_likelihood = 0.0
    for i in prange(len(branch_above)):
        composite_likelihood += _likelihood_of_tree(
            parents[i], branch_above[i], node_epoch[i], ids_asc_time[i],
            sample_row, sample_locations, binary_powers, epoch_durations, full_epoch, coal_rates
        )
    return composite_likelihood


def calc_composite_likelihood_for_parameters(
        parameters,
        world_map,
        parents,
        branch_above,
        node_epoch,
        ids_asc_time,
        sample_locations_array,
        sample_ids,
        max_branch_length,
        output_file=None,
        verbose=False
    ):
    """
    Parameters
    ----------
    parameters : numpy.ndarray
        Combination of parameters used to build the migration surface
    world_map : argile.WorldMap
        Custom object built using the `demes.tsv`, `connections.tsv`, and `samples.tsv` files
    parents : list
        Arrays containing ID of parent for each node, one array per tree
    branch_above : list
        Arrays containing branch above length (split across epochs) for each node, one array per tree
    node_epoch : list
        Arrays containing the epochs of each node, one array per tree
    ids_asc_time : list
        Arrays of nodes IDs in time ascending order, one array per tree
    sample_locations_array : numpy.ndarray
        Probability distribution vector for each sample location (generally 0 in all demes except one)
    sample_ids : numpy.ndarray
        Order of sample IDs for `sample_locations_array`
    output_file : str
        Path to an output file to write to (default is `None`, ignored)
    verbose : bool
        Whether to print log-likelihoods to the terminal (default is False)

    Returns
    -------
    composite_likelihood : float
        Log-likelihood of the parameter combination
    """

    backward_transition_matrices = build_transition_matrices(world_map=world_map, parameters=parameters, direction="backward")
    exponentiated = np.array([scipy.linalg.expm(q) for q in backward_transition_matrices])
    binary_powers = _build_binary_powers(exponentiated, max_branch_length)

    pop_sizes = np.maximum(world_map.suitabilities_by_combined_epochs(), 1e-99)
    coal_rates = 1 / np.maximum(pop_sizes, 0.1)

    sample_row = np.full(max(len(p) for p in parents), -1, dtype="int64")
    sample_row[np.asarray(sample_ids)] = np.arange(len(sample_ids))

    epoch_durations = np.asarray(world_map.combined_epoch_durations, dtype="int64")
    full_epoch = _build_full_epoch_matrices(binary_powers, epoch_durations, max_branch_length)

    composite_likelihood = _process_trees(
        parents,
        branch_above,
        node_epoch,
        ids_asc_time,
        sample_row,
        sample_locations_array,
        binary_powers,
        epoch_durations,
        full_epoch,
        coal_rates
    )

    if output_file is not None:
        with open(output_file, "a") as outfile:
            outfile.write(f"{parameters}\t{composite_likelihood}\n")
    if verbose:
        print(parameters, composite_likelihood, flush=True)
    return composite_likelihood