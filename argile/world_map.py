import numpy as np
import pandas as pd
import warnings


def _parse_value(token, reserved=("coefficient", "alpha")):
    """Return a float for a constant, or the name (str) for a variable."""
    token = token.strip()
    try:
        value = float(token)
    except ValueError:
        if not token.isidentifier() or token in reserved:
            raise ValueError(f"`{token}` is not a number or a usable variable name.")
        return token
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"constant `{token}` must be finite and >= 0.")
    return value

def _format_parameter_string(s):
    """Formats the parameter string to match expected time:value format

    Parameters
    ----------
    s : string
        Input parameter string

    Returns
    -------
    formatted : string
        Formatted parameter string
    """

    if pd.isna(s):
        raise RuntimeError(f"String `{s}` cannot be formatted. Empty values are not allowed.")
    elif ":" in s:
        split_string = s.replace(",", ":").split(":")
        epochs = np.array(split_string[::2]).astype(float)
        if (epochs < 0).any():
            raise RuntimeError(f"Negative epoch times found in `{s}`. Epoch times must always be >= 0.")
        parameters = np.array(split_string[1::2])
        order = np.argsort(epochs, kind="stable")
        int_epochs = epochs[order].astype(int)
        last = np.r_[int_epochs[1:] != int_epochs[:-1], True]
        keep_int_epochs = order[last]
        formatted = ""
        if int_epochs[keep_int_epochs[0]] != 0:
            formatted += "0:0,"
        for e in keep_int_epochs:
            if not float(epochs[e]).is_integer():
                warnings.warn(f"Float time detected: {epochs[e]}. Converting to integer (rounding down): {int_epochs[e]}.")
            val = _parse_value(parameters[e])
            formatted += f"{int_epochs[e]}:{val},"
        if len(keep_int_epochs) != len(epochs):
            warnings.warn(f"When converting epoch times in `{s}` to integers, multiple epochs with the same time. Keeping only the latest per unique time.")
        return formatted[:-1]
    return f"0:{_parse_value(s)}"


class WorldMap:
    """Stores a map of the demes

    Attributes
    ----------
    demes : pandas.DataFrame
        Information about demes, one row per deme. Mandatory columns are `id` and `suitability`, often includes `xcoord` and `ycoord` for plotting
    connections : pandas.DataFrame
        Information about connections between demes. Mandatory columns are `id`, `deme_0`, `deme_1`, and `migration_modifier`. ID in `deme_0` must be smaller than ID in `deme_1`
    suitabilities : numpy.ndarray
        2D array which contains suitability information for all demes over time (#epochs x #demes). Order is the same as `epochs` and `demes.id`
    suitability_epochs : numpy.ndarray
        Ordered epoch durations for suitability changes
    migration_modifiers : numpy.ndarray
        2D array which contains migration modifiers for all connections over time (#epochs x #connections). Order is the same as `epochs` and `connections.id`
    migration_modifier_epochs : numpy.ndarray
        Ordered epoch durations for migration modifier changes
    combined_epochs : numpy.ndarray
        Increasing epoch timings (back in time) based on changes noted in the `demes.suitability` and `connections.migration_modifier` columns
    combined_epoch_durations : numpy.ndarray
        Ordered epoch durations as a combination of `suitability_epochs` and `migration_modifier_epochs`
    samples : pandas.DataFrame
        Information about sample locations. Mandatory columns `id` and `deme`
    sample_locations : numpy.ndarray
        Probability of finding each sample in each deme (#samples x #demes)
    parameters : numpy.ndarray
        Available variables within the map, including the default migration rate ("coefficient") and any variables in the `migration.migration_modifier` column
    """

    def __init__(self, demes, connections, samples=None):
        """Initializes the WorldMap object

        Parameters
        ----------
        demes : pandas.DataFrame
            From demes.tsv file
        connections : pandas.DataFrame
            From connections.tsv file
        samples : pandas.DataFrame
            From samples.tsv file (optional)
        """

        self.demes = demes.copy()  
        self.demes["suitability"] = self.demes["suitability"].astype(str)
        formatted_suitability_strings = []
        for suitability in self.demes["suitability"]:
            formatted_suitability_strings.append(_format_parameter_string(suitability))
        self.demes["suitability"] = formatted_suitability_strings        

        self.connections = connections.copy()
        self.connections["migration_modifier"] = self.connections["migration_modifier"].astype(str)
        formatted_modifier_strings = []
        for modifier in self.connections["migration_modifier"]:
            formatted_modifier_strings.append(_format_parameter_string(modifier))
        self.connections["migration_modifier"] = formatted_modifier_strings
    
        self.suitability_epochs = [0]
        for suitability_string in self.demes["suitability"]:
            epoch_formatter = suitability_string.replace(",", ":").split(":")
            for epoch_assignment in epoch_formatter[::2]:
                epoch_assignment = int(epoch_assignment)
                if epoch_assignment not in self.suitability_epochs:
                    self.suitability_epochs.append(epoch_assignment)
        self.suitability_epochs = np.sort(self.suitability_epochs)

        self.suitabilities = self._build_suitabilities_array()

        self.migration_modifier_epochs = [0]
        migration_modifier_variables = []
        for modifier_string in self.connections["migration_modifier"]:
            epoch_formatter = modifier_string.replace(",", ":").split(":")
            for t in range(0, len(epoch_formatter), 2):
                epoch_assignment = int(epoch_formatter[t])
                if epoch_assignment not in self.migration_modifier_epochs:
                    self.migration_modifier_epochs.append(epoch_assignment)
        self.migration_modifier_epochs = np.sort(self.migration_modifier_epochs)

        self.migration_modifiers = self._build_migration_modifiers_array()

        self.combined_epochs = np.concatenate((self.suitability_epochs, self.migration_modifier_epochs))
        self.combined_epochs = np.unique(self.combined_epochs)
        self.combined_epoch_durations = np.diff(self.combined_epochs, append=(self.combined_epochs[-1]-1))

        names = []
        for s in self.connections["migration_modifier"]:
            for piece in s.split(","):
                time, token = piece.split(":")
                v = _parse_value(token)
                if isinstance(v, str) and v not in names:
                    names.append(v)
        self.parameters = ["coefficient"] + names
        self.modifier_constant, self.modifier_param = self._build_numeric_modifiers()
    
        self.samples = None
        self.sample_locations = None
        if samples is not None:
            self.samples = samples.copy()
            self._validate_samples()
            self.sample_locations = self._build_sample_locations_array()
    
    def _build_suitabilities_array(self):
        """Builds the suitability array described in class attributes

        Returns
        -------
        suitabilities : np.array
            Suitabilities of each deme in each suitability epoch
        """

        suitabilities = np.zeros((len(self.suitability_epochs), len(self.demes)), dtype="float")
        for j, suitability_string in enumerate(self.demes["suitability"]):
            suitability_string = suitability_string.split(",")
            for e in range(len(suitability_string)):
                time, suit = suitability_string[e].split(":")
                time = int(time)
                
                try:
                    suit = float(suit)
                except ValueError:
                    raise ValueError(f"Suitability `{suit}` of deme {self.demes['id'].iloc[j]} must be a number. Variables are only allowed in `migration_modifier`.")

                if (len(suitability_string) > (e+1)):
                    next_time = float(suitability_string[e+1].split(":")[0])
                    relevant_epochs = np.where((self.suitability_epochs>=time)&(self.suitability_epochs<next_time))[0]
                else:
                    relevant_epochs = np.where(self.suitability_epochs>=time)[0]
                suitabilities[relevant_epochs, j] = suit
        return suitabilities

    def get_deme_suitability_at_time(self, id, time):
        """Gets the suitability of a deme at a specified time

        Parameters
        ----------
        id : int
            ID of deme
        time : int or float
            Specified time of map

        Returns
        -------
        suitability : float
            Suitability of deme at time
        """

        deme_index = np.where(self.demes["id"]==id)[0][0]
        epoch_index = np.where(self.suitability_epochs<=time)[0][-1]
        suitability = self.suitabilities[epoch_index][deme_index]
        return suitability
    
    def get_all_deme_suitabilities_at_time(self, time):
        """Gets the suitabilities of all demes at a specified time

        Parameters
        ----------
        time : int or float
            Specified time of world map

        Returns
        -------
        suitabilities_at_time : pd.Series
            Deme types ordered by the demes dataframe
        """

        epoch_index = np.where(self.suitability_epochs<=time)[0][-1]
        suitabilities = self.suitabilities[epoch_index]
        return suitabilities
    
    def suitabilities_by_combined_epochs(self):
        """Suitabilities of every deme in every epoch of `world_map.epochs`

        `WorldMap.suitabilities` has one row per suitability epoch, but `WorldMap.epochs` also contains
        the epochs at which migration modifiers change, and node epochs index into `WorldMap.epochs`.

        Returns
        -------
        suitabilities : numpy.ndarray
            Shape is #epochs x #demes
        """

        rows = np.searchsorted(self.suitability_epochs, self.combined_epochs, side="right") - 1
        return self.suitabilities[rows]

    def get_connection_migration_modifier_at_time(self, id, time):
        connection_index = np.where(self.connections["id"]==id)[0][0]
        epoch_index = np.where(self.migration_modifier_epochs<=time)[0][-1]
        migration_modifier = self.migration_modifiers[epoch_index][connection_index]
        return migration_modifier

    def get_all_connection_migration_modifiers_at_time(self, time):
        epoch_index = np.where(self.migration_modifier_epochs<=time)[0][-1]
        migration_modifiers = self.migration_modifiers[epoch_index]
        return migration_modifiers

    def _build_migration_modifiers_array(self):
        """Builds the migration modifier array described in class attributes

        Returns
        -------
        modifiers
        """
        
        migration_modifiers = np.zeros((len(self.migration_modifier_epochs), len(self.connections)), dtype="object")
        for j, modifier_string in enumerate(self.connections["migration_modifier"]):
            modifier_string = modifier_string.split(",")
            for e in range(len(modifier_string)):
                time, mod = modifier_string[e].split(":")
                time = float(time)
                if (len(modifier_string) > (e+1)):
                    next_time = float(modifier_string[e+1].split(":")[0])
                    relevant_epochs = np.where((self.migration_modifier_epochs>=time)&(self.migration_modifier_epochs<next_time))[0]
                else:
                    relevant_epochs = np.where(self.migration_modifier_epochs>=time)[0]
                migration_modifiers[relevant_epochs, j] = mod
        return migration_modifiers

    def migration_modifiers_by_combined_epochs(self):
        """Migration_modifiers of every connections in every epoch of `world_map.combined_epochs`

        `WorldMap.migration_modifiers` has one row per migration modifier epoch, but `WorldMap.combined_epochs` also contains
        the epochs at which suitabilities change, and node epochs index into `WorldMap.combined_epochs`.

        Returns
        -------
        suitabilities : numpy.ndarray
            Shape is #epochs x #demes
        """

        rows = np.searchsorted(self.migration_modifier_epochs, self.combined_epochs, side="right") - 1
        return self.migration_modifiers[rows]

    def _validate_samples(self):
        """Checks the samples table before it is used to build `sample_locations`

        Sample IDs are tskit node IDs that the likelihood uses as array indices, so they must be
        unique non-negative integers. Duplicates would silently overwrite each other.
        """

        missing = {"id", "deme"} - set(self.samples.columns)
        if missing:
            raise ValueError(f"The samples table is missing required column(s): {sorted(missing)}.")
        if self.samples[["id", "deme"]].isna().any().any():
            raise ValueError("The samples table has missing values in the `id` or `deme` column.")
        ids = self.samples["id"]
        if (not pd.api.types.is_numeric_dtype(ids)) or (ids % 1 != 0).any() or (ids < 0).any():
            raise ValueError("Sample `id`s must be non-negative integers (tskit node IDs).")
        duplicated = ids[ids.duplicated()].unique()
        if len(duplicated) > 0:
            raise ValueError(f"Sample `id`s must be unique, but these appear more than once: {duplicated[:5].tolist()}.")

    def _build_sample_locations_array(self):
        """Formats the sample locations into probability distribution vectors

        Returns
        -------
        sample_locations_array : numpy.ndarray
            Probability distribution vector for each sample location (generally 0 in all demes except one)
        """

        if (self.samples is None):
            raise RuntimeError("No samples provided. Check that you've added samples to your WorldMap.")
        row_of_deme = {deme_id: k for k, deme_id in enumerate(self.demes["id"])}
        try:
            columns = [row_of_deme[d] for d in self.samples["deme"]]
        except KeyError as e:
            raise ValueError(f"Sample refers to deme {e.args[0]}, which is not in the demes table.")
        sample_locations_array = np.zeros((len(self.samples), len(self.demes)), dtype="float64")
        sample_locations_array[np.arange(len(self.samples)), columns] = 1
        return sample_locations_array
    
    def _build_numeric_modifiers(self):
        """Builds `constant` and `indices` on the combined epochs

        `modifier_param` is -1 where the modifier is a constant (stored in `modifier_constant`),
        otherwise the index of the variable in `parameters`. Must be rerun if `combined_epochs` changes.
        """

        modifiers = self.migration_modifiers_by_combined_epochs()
        constants = np.zeros(modifiers.shape, dtype="float64")
        indices = np.full(modifiers.shape, -1, dtype="int64")
        for token in np.unique(modifiers):
            selected = modifiers == token
            if token in self.parameters[1:]:
                indices[selected] = self.parameters.index(token)
            else:
                constants[selected] = float(token)
        return constants, indices

    def linearly_interpolate_suitabilities(self, timesteps):
        """Adds extra timepoints between epochs to smooth the transition between suitability values

        Parameters
        ----------
        timesteps: int
        """
        
        if (timesteps < 0) or (not isinstance(timesteps, int)):
            raise ValueError("`timesteps` must be a natural number (non-negative integer).")
        

        new = copy.deepcopy(self)
        if timesteps > 0:

            suitability_epochs = []
            suitabilities = []
            already_included = list(new.suitability_epochs)
            for i in range(len(new.suitability_epochs)-1):
                a = new.suitability_epochs[i]
                b = new.suitability_epochs[i+1]

                suitability_epochs.append(a)
                suitabilities.append(new.suitabilities[i])

                step = (b - a) / (timesteps + 1)
                for j in range(1, timesteps + 1):
                    virtual = round(a + step * j)
                    if (virtual not in already_included):
                        suitability_epochs.append(virtual)
                        suitabilities.append(new.suitabilities[i]*(((timesteps+1)-j)/(timesteps+1)) + new.suitabilities[i+1]*(j/(timesteps+1)))
                        already_included.append(virtual)
            suitability_epochs.append(new.suitability_epochs[-1])
            suitabilities.append(new.suitabilities[-1])

            new.suitability_epochs = np.array(suitability_epochs)
            new.suitabilities = np.array(suitabilities)

            new.combined_epochs = np.concatenate((new.suitability_epochs, new.migration_modifier_epochs))
            new.combined_epochs = np.unique(new.combined_epochs)
            new.combined_epoch_durations = np.diff(new.combined_epochs, append=(new.combined_epochs[-1]-1))
            new.modifier_constant, new.modifier_param = new._build_numeric_modifiers()
        return new