import numpy as np
from numpy.linalg import matrix_power
from numba import njit, prange
import scipy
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

@njit()
def _calc_current_pos_log(id, messages, parents, coal_rates):
    """Calculates current node position as product of child messages

    Parameters
    ----------
    id : int
        ID of node
    messages : np.array
        Messages being passed in tree. Shape is #nodes x #demes.
    parents : np.array
        Parent IDs for each node. Length is #nodes.
    coal_rates : numpy.ndarray
        Recipricol of suitability values for each deme in the node's corresponding epoch, converted to log space
    
    Returns
    -------
    current_pos : np.array
        Probability distribution of node's current position given subtree below. Length is #demes.
    """

    current_pos = coal_rates + np.sum(messages[np.where(parents==id)[0]], axis=0)[np.newaxis, :]
    return current_pos

@njit()
def int_to_bin_array(num, width=32):
    out = np.zeros(width, dtype=np.uint8)
    for i in range(width):
        # Extract bit from most significant to least significant
        out[width - 1 - i] = (num >> i) & 1
    return out

@njit()
def _calc_branch_message_pre_log(
        current_pos,
        branch_above,
        binary_powers,
        epoch_durations,
        precalculated_transitions_log,
    ):
    """Calculates the message to be passed along a branch above specified node

    Parameters
    ----------
    id : int
        ID of node
    current_pos : np.array
        Probability distribution of node's current position given subtree below
    unique_branch_lengths : list
        Arrays containing unique branch lengths in each epoch
    precalculated_transitions : list
        Arrays of transition probabilities corresponding with the unique_branch_lengths, converted to log space
    
    Returns
    -------
    message : np.array
        Probability distribution for location of lineage given subtree below. Length is #demes.
    """

    included_epochs = np.where(branch_above > 0)[0]
    for epoch in included_epochs:
        if branch_above[epoch] == epoch_durations[epoch]:
            trans_prob_log = precalculated_transitions_log[epoch]
        else:
            reversed_binary_length = int_to_bin_array(branch_above[epoch])[::-1]
            relevant_binary_powers = np.where(reversed_binary_length==1)[0]
            trans_prob = binary_powers[epoch, relevant_binary_powers[0]]
            if len(relevant_binary_powers) > 1:
                for power in relevant_binary_powers[1:]:
                    trans_prob = trans_prob @ binary_powers[epoch, power]
            trans_prob_log = np.log(np.maximum(trans_prob, 1e-99))
        current_pos = logsumexp_custom(trans_prob_log + current_pos, axis=1)[np.newaxis, :]
    return current_pos

@njit()
def likelihood_of_tree_pre_log(
        parents,
        branch_above,
        node_epoch,
        ids_asc_time,
        sample_locations_array_log,
        sample_ids,
        binary_powers,
        epoch_durations,
        precalculated_transitions_log,
        coal_rates_log
    ):
    """Computes log-likelihood of tree in log-space to avoid underflow

    Parameters
    ----------
    parents : np.array
        Parent IDs for each node. Length is #nodes.
    branch_above : np.array
        Branch lengths above each node split across epochs. Shape is #epochs x #nodes.
    node_epoch : np.array
        Epochs of each node. Length is #nodes.
    ids_asc_time : np.array
        IDs of nodes in tree in time ascending order. Length is #nodes.
    sample_locations_array_log : np.array
        Vector representation of sample locations. Shape is #samples x #demes.
    sample_ids : np.array
        IDs of sample nodes in tree. Length is #samples.
    backward_transition_matrices : np.array

    coal_rates_log : numpy.ndarray
        Recipricol of suitability values for each deme in each epoch, converted to log space. Shape is #epochs x #demes.

    Returns
    -------
    loglikelihood : float
        Log-likelihood of the tree
    """

    num_demes = len(sample_locations_array_log[0])
    messages = np.zeros((len(parents), num_demes), dtype="float64")
    loglikelihood = 0
    for id in ids_asc_time:
        if id in sample_ids:
            current_pos = sample_locations_array_log[np.where(sample_ids==id)[0][0]][np.newaxis, :]
        else:
            current_pos = _calc_current_pos_log(
                id,
                messages,
                parents,
                coal_rates_log[node_epoch[id]]
            )
        messages[id] = _calc_branch_message_pre_log(
            current_pos,
            branch_above[id],
            binary_powers,
            epoch_durations,
            precalculated_transitions_log,
        )
        if parents[id] == -1:
            loglikelihood += logsumexp_custom(current_pos, axis=1)[0]
    return loglikelihood

@njit()
def logsumexp_custom(x, axis):
    """LogSumExp function that can be accessed from numba

    Parameters
    ----------
    x : numpy.ndarray
        Vector to transform
    axis : int
        Which axis of the numpy.array to transform over
    """

    c = np.max(x)
    return c + np.log(np.sum(np.exp(x - c), axis=axis))

@njit(parallel=True)
def _process_trees(
        parents,
        branch_above,
        node_epoch,
        ids_asc_time,
        sample_locations_array_log,
        sample_ids,
        binary_powers,
        epoch_durations,
        precalculated_transitions_log,
        coal_rates_log
    ):
    """
    Parameters
    ----------
    parents : list
        Arrays containing ID of parent for each node, one array per tree
    branch_above : list
        Arrays containing branch above length (split across epochs) for each node, one array per tree
    node_epoch : list
        Arrays containing the epochs of each node, one array per tree
    ids_asc_time : List
        Arrays of nodes IDs in time ascending order, one array per tree
    sample_locations_array : numpy.ndarray
        Probability distribution vector for each sample location, converted to log space
    sample_ids : numpy.ndarray
        Order of sample IDs for `sample_locations_array`
    backward_transition_matrices : np.array

    coal_rates_log : numpy.ndarray
        Recipricol of suitability values for each deme in each epoch, converted to log space
    
    Returns
    -------
    composite_likelihood : float
        Composite log-likelihood across the trees
    """

    composite_likelihood = 0
    for i in prange(len(branch_above)):
        like = likelihood_of_tree_pre_log(
            parents=parents[i],
            branch_above=branch_above[i],
            node_epoch=node_epoch[i],
            ids_asc_time=ids_asc_time[i],
            sample_locations_array_log=sample_locations_array_log,
            sample_ids=sample_ids,
            binary_powers=binary_powers,
            epoch_durations=epoch_durations,
            precalculated_transitions_log=precalculated_transitions_log,
            coal_rates_log=coal_rates_log
        )
        composite_likelihood += like
    return composite_likelihood

def calc_composite_likelihood_for_parameters(
        parameters,
        world_map,
        parents,
        branch_above,
        node_epoch,
        ids_asc_time,
        sample_locations_array_log,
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
    sample_locations_array_log : numpy.ndarray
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
    
    exponentiated_backward_transition_matrices = np.zeros(backward_transition_matrices.shape)
    precalculated_full_epoch_branch_lengths = np.zeros(backward_transition_matrices.shape)
    for i in range(len(backward_transition_matrices)):
        exponentiated_backward_transition_matrices[i] = scipy.linalg.expm(backward_transition_matrices[i])
        if world_map.combined_epoch_durations[i] != -1:
            precalculated_full_epoch_branch_lengths[i] = matrix_power(exponentiated_backward_transition_matrices[i], world_map.combined_epoch_durations[i])
    precalculated_full_epoch_branch_lengths_log = np.log(np.maximum(precalculated_full_epoch_branch_lengths, 1e-99))
    binary_powers = _build_binary_powers(exponentiated_backward_transition_matrices, max_branch_length)
    
    pop_sizes = np.maximum(world_map.suitabilities_by_combined_epochs(), 1e-99)
    coal_rates_log = np.log(1 / (np.maximum(pop_sizes, 0.1)))

    composite_likelihood = _process_trees(        
        parents=parents,
        branch_above=branch_above,
        node_epoch=node_epoch,
        ids_asc_time=ids_asc_time,
        sample_locations_array_log=sample_locations_array_log,
        sample_ids=sample_ids,
        binary_powers=binary_powers,
        epoch_durations=world_map.combined_epoch_durations,
        precalculated_transitions_log=precalculated_full_epoch_branch_lengths_log,
        coal_rates_log=coal_rates_log
    )

    if output_file is not None:
        with open(output_file, "a") as outfile:
            outfile.write(f"{parameters}\t{composite_likelihood}\n")
    if verbose:
        print(parameters, composite_likelihood, flush=True)
    return composite_likelihood