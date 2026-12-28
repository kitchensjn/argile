import numpy as np
import math


def deconstruct_tree(tree, epochs, ignore_uncoalesced=False):
    """Converts a `tskit.Tree` into primitive elements that can be passed to numba

    Parameters
    ----------
    tree : tskit.Tree
        Single tree object
    epochs : numpy.ndarray
        Order timing of epoch starts from argile.WorldMap

    Returns
    -------
    parents : numpy.ndarray
        Parent IDs for each node
    branch_above : numpy.ndarray
        Branch above length (split across epochs) for each node
    time_bin_widths : numpy.ndarray
        Time bin widths for each node (All 1)
    ids_asc_time : numpy.ndarray
        Nodes IDs in time ascending order
    """

    num_nodes = tree.tree_sequence.num_nodes
    parents = np.full(num_nodes, -1, dtype="int64")
    branch_above = np.zeros((num_nodes, len(epochs)), dtype="int64")
    node_epoch = np.full(num_nodes, -1, dtype="int64")
    time_bin_widths = np.full(num_nodes, -1, dtype="int64")
    ids_asc_time = np.full(num_nodes, -1, dtype="int64")
    for i,node in enumerate(tree.nodes(order="timeasc")):
        node_time = tree.time(node)
        parent = tree.parent(node)
        starting_epoch = np.digitize(node_time, epochs)-1
        node_epoch[node] = starting_epoch
        if parent != -1:
            parent_time = tree.time(parent)
            ending_epoch = np.digitize(parent_time, epochs)-1
            if starting_epoch == ending_epoch:
                branch_above[node, starting_epoch] = math.ceil(parent_time - node_time)
            else:
                branch_above[node, starting_epoch] = math.ceil(epochs[starting_epoch+1] - node_time)
                for e in range(starting_epoch+1, ending_epoch):
                    branch_above[node, e] = math.ceil(epochs[e+1] - epochs[e])
                branch_above[node, ending_epoch] = math.ceil(parent_time - epochs[ending_epoch])
        ids_asc_time[i] = node
        parents[node] = parent
        time_bin_widths[node] = 1

    if ignore_uncoalesced:
        roots = np.where(parents==-1)[0]
        for root in roots:
            if tree.time(root) == 0:
                ids_asc_time = ids_asc_time[ids_asc_time != root]

    return parents, branch_above, node_epoch, time_bin_widths, ids_asc_time

def deconstruct_trees(trees, epochs, ignore_uncoalesced=False):
    """Converts list of `tskit.Tree`s into primitive elements that can be passed to numba

    Parameters
    ----------
    trees : list
        tskit.Tree objects
    epochs : numpy.ndarray
        Order timing of epoch starts from argile.WorldMap

    Returns
    -------
    pl : list
        Arrays containing ID of parent for each node, one array per tree
    bal : list
        Arrays containing branch above length for each node, one array per tree
    tbw : list
        Arrays containaing time bin widths for each node, one array per tree
    iat : list
        Arrays of nodes IDs in time ascending order, one array per tree
    unique_branch_lengths : list
        List of lists containing unique branch lengths in each epoch
    """
    
    pl = []
    bal = []
    nel = []
    tbw = []
    iat = []
    all_branch_lengths = [[] for e in epochs]
    for tree in trees:
        parents, branch_above, node_epoch, time_bin_widths, ids_asc_time = deconstruct_tree(
            tree,
            epochs,
            ignore_uncoalesced=ignore_uncoalesced
        )
        pl.append(parents)
        bal.append(branch_above)
        nel.append(node_epoch)
        tbw.append(time_bin_widths)
        iat.append(ids_asc_time)
        for e in range(len(epochs)):
            all_branch_lengths[e].extend(branch_above[:, e])
    unique_branch_lengths = []
    for e in range(len(epochs)):
        unique_branch_lengths.append(np.unique(all_branch_lengths[e]))
    return pl, bal, nel, tbw, iat, unique_branch_lengths