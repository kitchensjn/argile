--------------------
[0.0.9] - 2026-12-28
--------------------

Vectors scaled in natural space rather than storing in log space

`sample_locations_array` parameter in `calc_composite_likelihood_for_parameters()` now in natural rather than log space

Faster binary exponentiation thanks to matrix-vector multiplication

Integer epoch times now explicitly converted and warned

Removed `interpolate_suitability` parameter from `WorldMap` as it was not used

Fix typo in `linearly_interpolate_suitabilties()` to `linearly_interpolate_suitabilities()`

`linearly_interpolate_suitabilities()` now returns a new WorldMap rather than modifying original

Add warning about epoch times being dropped when multiple round to the same integer time (10.1 and 10.2 both result in 10. Only 10.2's value will be kept.)

Samples are validated to make sure the format is proper (no duplicates, etc...)

Moved `deconstruct_tree` and `deconstruct_trees` to `trees.py` submodule




--------------------
[0.0.8] - 2026-12-18
--------------------

Implement binary exponentiation to speed up likelihood calculation (#38)


--------------------
[0.0.7] - 2026-12-04
--------------------

Fixing typos in reference code leading to errors


--------------------
[0.0.6] - 2026-11-24
--------------------

Changed `WorldMap.epochs` to `WorldMap.combined_epochs`

Claude discovered a bug where I was interating over `WorldMap.suitability_epochs` rather than `WorldMap.combined_epochs`

Added `WorldMap.suitabilities_by_combined_epochs()`


--------------------
[0.0.5] - 2026-11-24
--------------------

Created `WorldMap.suitability_epochs` and `WorldMap.migration_modifier_epochs` (#37)

Reworked retrieval functions (#37)


--------------------
[0.0.4] - 2026-11-19
--------------------

Slightly speed up likelihood calculation when there are many uncoalesced lineages

Fix an error in root location calculation when there are uncoalesced lineages


--------------------
[0.0.3] - 2026-10-29
--------------------

Allow for suitability values = 0 (#33)


--------------------
[0.0.2] - 2026-10-29
--------------------

Fix `run_for_parameters()` (#34)

Constraining bounds for `run()` search updated from (-10,10) to (-10,0)


--------------------
[0.0.1] - 2026-10-22
--------------------

First release!