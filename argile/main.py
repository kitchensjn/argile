import numpy as np
import pandas as pd
import tskit
from scipy.optimize import minimize
from glob import glob
from .world_map import WorldMap
from .likelihood import calc_composite_likelihood_for_parameters
from .trees import deconstruct_trees


def _run_from_minimize(
        parameters,
        world_map,
        parents,
        branch_above,
        node_epoch,
        ids_asc_time,
        sample_locations_array,
        sample_ids,
        max_branch_length,
        output_file,
        verbose
    ):
    """Switches the sign of composite likelihood so that it can be minimized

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
        Negative of log-likelihood of the parameter combination

    """

    new_parameters = parameters.copy()
    for p in range(len(world_map.parameters)):
        if world_map.parameters[p] != "alpha":
            new_parameters[p] = np.exp(new_parameters[p])
    
    return -calc_composite_likelihood_for_parameters(
        new_parameters,
        world_map,
        parents,
        branch_above,
        node_epoch,
        ids_asc_time,
        sample_locations_array,
        sample_ids,
        max_branch_length,
        output_file,
        verbose
    )

def run_for_parameters(
        parameters,
        demes_path,
        connections_path,
        samples_path,
        trees_dir_path,
        chop_time=None,
        interpolate_suitability_timesteps=0,
        ignore_uncoalesced=False
    ):

    demes = pd.read_csv(demes_path, sep="\t")
    connections = pd.read_csv(connections_path, sep="\t")
    samples = pd.read_csv(samples_path, sep="\t")
    world_map = WorldMap(demes, connections, samples)

    if interpolate_suitability_timesteps > 0:
        world_map = world_map.linearly_interpolate_suitabilities(timesteps=interpolate_suitability_timesteps)

    sample_ids = np.array(world_map.samples["id"])

    if trees_dir_path[-1] != "/":
        trees_dir_path += "/"
    
    trees = []
    for ts in glob(trees_dir_path+"*"):
        tree = tskit.load(ts)
        if chop_time is not None:
            decap = tree.decapitate(chop_time)
            tree = decap.subset(nodes=np.where(decap.tables.nodes.time <= chop_time)[0])
        trees.append(tree.simplify().first())

    parents, branch_above, node_epoch, time_bin_widths, ids_asc_time, unique_branch_lengths = deconstruct_trees(
        trees=trees,
        epochs=world_map.combined_epochs,
        ignore_uncoalesced=ignore_uncoalesced
    )

    max_branch_length = max([max(epoch) for epoch in unique_branch_lengths])
    
    return calc_composite_likelihood_for_parameters(
        parameters,
        world_map,
        parents,
        branch_above,
        node_epoch,
        ids_asc_time,
        world_map.sample_locations,
        sample_ids,
        max_branch_length
    )

def run(
        demes_path,
        connections_path,
        samples_path,
        trees_dir_path,
        chop_time=None,
        interpolate_suitability_timesteps=0,
        ignore_uncoalesced=False,
        output_file=None,
        verbose=False
    ):
    """Identifies the most likely combination of world map parameters

    Uses an optimization algorithm to search the parameter space. 

    Parameters
    ----------
    demes_path : str
        Path to the `demes.tsv` file
    connections_path : str
        Path to the `connections.tsv` file
    samples_path : str
        Path to the `samples.tsv` file
    trees_dir_path : str
        Path to the `trees/` folder
    chop_time : 
        Time at which to chop trees (default is `None`, ignored)
    output_file : str
        Path to an output file to write to (default is `None`, ignored)
    verbose : bool
        Whether to print log-likelihoods to the terminal (default is False)

    Returns
    -------
    final : numpy.ndarray
        Combination of parameters
    -res.fun : float
        Log-likelihood of the parameter combination
    """
    
    if output_file is not None:
        with open(output_file, "w") as outfile:
            outfile.write("parameters\tloglikelihood\n")

    demes = pd.read_csv(demes_path, sep="\t")
    connections = pd.read_csv(connections_path, sep="\t")
    samples = pd.read_csv(samples_path, sep="\t")
    world_map = WorldMap(demes, connections, samples)

    if interpolate_suitability_timesteps > 0:
        world_map = world_map.linearly_interpolate_suitabilities(timesteps=interpolate_suitability_timesteps)

    sample_ids = np.array(world_map.samples["id"])

    if trees_dir_path[-1] != "/":
        trees_dir_path += "/"
    
    trees = []
    for ts in glob(trees_dir_path+"*"):
        tree = tskit.load(ts)
        if chop_time is not None:
            decap = tree.decapitate(chop_time)
            tree = decap.subset(nodes=np.where(decap.tables.nodes.time <= chop_time)[0])
        trees.append(tree.simplify().first())

    parents, branch_above, node_epoch, time_bin_widths, ids_asc_time, unique_branch_lengths = deconstruct_trees(
        trees=trees,
        epochs=world_map.combined_epochs,
        ignore_uncoalesced=ignore_uncoalesced
    )

    max_branch_length = max([max(epoch) for epoch in unique_branch_lengths])

    start = []
    bounds = []
    for p in world_map.parameters:
        if p == "coefficient":
            start.append(np.log(0.0001))
            bounds.append((-10, 0))
        elif p == "alpha":
            start.append(1)
            bounds.append((0, 1))
        else:
            start.append(0)
            bounds.append((-10, 0))
    
    res = minimize(
        fun=_run_from_minimize,
        x0=np.array(start),
        bounds=bounds,
        args=(
            world_map,
            parents,
            branch_above,
            node_epoch,
            ids_asc_time,
            world_map.sample_locations,
            sample_ids,
            max_branch_length,
            output_file,
            verbose
        ),
        method="L-BFGS-B"
    )

    if output_file is not None:
        with open(output_file, "a") as out:
            out.write("\n")
            final = res.x.copy()
            for p in range(len(world_map.parameters)):
                if world_map.parameters[p] != "alpha":
                    final[p] = np.exp(final[p])
                    out.write(f"{final[p]}\t")
            out.write(f"{-res.fun}")
    else:
        final = res.x.copy()
        for p in range(len(world_map.parameters)):
            if world_map.parameters[p] != "alpha":
                final[p] = np.exp(final[p])

    return final, -res.fun