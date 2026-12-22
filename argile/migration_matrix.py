import numpy as np


def _modifier_values(world_map, parameters):
    """Numeric value of every migration modifier in every combined epoch (#epochs x #connections)"""

    mods = world_map.migration_modifiers_by_combined_epochs()
    values = np.empty(mods.shape, dtype="float64")
    for name in np.unique(mods):
        if name in world_map.parameters:
            value = parameters[world_map.parameters.index(name)]
        else:
            value = float(name)
        values[mods == name] = value
    return values

def build_transition_matrices(world_map, parameters, direction="backward"):
    """Builds the transition matrix for every combined epoch based on the world map and migration rate parameters

    Row is the target deme, column is the source deme backwards in time.

    Parameters
    ----------
    parameters : np.array or list

    Returns
    -------
    transition_matrix : np.array
        Shape is #epochs x #demes x #demes
    """

    if len(parameters) != len(world_map.parameters):
        raise RuntimeError("Length of `parameters` does not equal WorldMap.parameters. You must provide values for all parameters, in order.")

    if "coefficient" in world_map.parameters:
        m = parameters[world_map.parameters.index("coefficient")]
    else:
        m = 1

    row_of_deme = {deme_id: row for row, deme_id in enumerate(world_map.demes["id"])}
    i_0 = np.array([row_of_deme[d] for d in world_map.connections["deme_0"]])
    i_1 = np.array([row_of_deme[d] for d in world_map.connections["deme_1"]])

    suitabilities = world_map.suitabilities_by_combined_epochs()   # epochs x demes
    mods = _modifier_values(world_map, parameters)                 # epochs x connections
    num_epochs, num_demes = suitabilities.shape
    transition_matrix = np.zeros((num_epochs, num_demes, num_demes))
    epochs = np.arange(num_epochs)[:, np.newaxis]

    if direction == "backward":
        s_0 = suitabilities[:, i_0]
        s_1 = suitabilities[:, i_1]
        valid = (s_0 > 0) & (s_1 > 0)
        safe_0 = np.where(valid, s_0, 1.0)
        safe_1 = np.where(valid, s_1, 1.0)
        rate_to_1 = np.where(valid, np.minimum(safe_1 / safe_0, 1000000), 0.0) * m * mods   # i_0 -> i_1
        rate_to_0 = np.where(valid, np.minimum(safe_0 / safe_1, 1000000), 0.0) * m * mods   # i_1 -> i_0
    else:
        rate_to_1 = rate_to_0 = m * mods

    transition_matrix[epochs, i_1[np.newaxis, :], i_0[np.newaxis, :]] = rate_to_1
    transition_matrix[epochs, i_0[np.newaxis, :], i_1[np.newaxis, :]] = rate_to_0
    diag = -np.sum(transition_matrix, axis=1)
    idx = np.arange(num_demes)
    transition_matrix[:, idx, idx] = diag
    return transition_matrix