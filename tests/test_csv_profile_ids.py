"""A CSV column labelled '2' supplies node 2, as it does via read_profiles."""
from io import StringIO

import numpy as np
import pandas as pd
import pytest

from GasNetSim.components import Network, Node, Pipeline
from GasNetSim.simulation.timeseries import run_time_series


def _network():
    source = Node(1, pressure_pa=7e6, node_type="reference")
    demand = Node(2, volumetric_flow=1.0)
    pipe = Pipeline(1, source, demand, diameter=0.5, length=5000)
    return Network(nodes={1: source, 2: demand}, pipelines={1: pipe})


@pytest.mark.parametrize("basis, key", [
    ("volumetric", "nodal_volume_flow_sm3_per_s"),
    ("energy", "nodal_energy_flow_MW"),
])
def test_csv_header_matches_node_id(basis, key):
    profiles = pd.read_csv(StringIO("2\n2.0\n3.0\n"))
    result = run_time_series(_network(), profiles, profile_type=basis, save_to_file=False,
                             results_to_save=[key])
    assert result["converged"] == [True, True]
    np.testing.assert_allclose(result[key][:, result["node_ids"].index(2)], [2., 3.])
    assert list(profiles.columns) == ["2"]


def test_conflicting_columns_fail_before_solving():
    profiles = pd.DataFrame({2: [2.], "2": [3.]})
    with pytest.raises(ValueError, match="Multiple profile columns"):
        run_time_series(_network(), profiles, save_to_file=False)
