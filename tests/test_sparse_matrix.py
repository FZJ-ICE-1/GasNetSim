"""The CPU sparse pressure formulation (sparse_matrix=True, issue #10).

The sparse formulation must give the same results as the dense nodal
formulation (formulation="pressure"); pressure_flow stays dense only.
"""
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

import GasNetSim as gns
from GasNetSim.components.network import Network
from GasNetSim.components.node import Node
from GasNetSim.components.pipeline import Pipeline, Resistance
from GasNetSim.components.utils.utils import delete_matrix_rows_and_columns
from GasNetSim.simulation.formulations import PressureProblem
from GasNetSim.simulation.solvers import NewtonRaphsonSolver
from GasNetSim.simulation.solvers.newton_raphson import solve_linear_system

from test_idle_dead_ends import _network as dead_end_network

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def network(name="Irish13"):
    return gns.create_network_from_folder(EXAMPLES / name)


def assert_same_solution(sp, dense):
    for i, node in sp.nodes.items():
        assert np.ndim(node.volumetric_flow) == 0
        assert node.pressure == pytest.approx(dense.nodes[i].pressure, rel=1e-9, abs=1e-4)
        assert node.volumetric_flow == pytest.approx(
            dense.nodes[i].volumetric_flow, rel=1e-8, abs=1e-7
        )
    for k, edge in sp.connections.items():
        assert edge.flow_rate == pytest.approx(
            dense.connections[k].flow_rate, rel=1e-8, abs=1e-7
        )


def parallel_network():
    """Reference 1 feeds 2 through two parallel pipes; 2 feeds 3 through a
    pipe and a resistance in parallel."""
    gas = {"methane": 0.9, "hydrogen": 0.1}
    nodes = {
        1: Node(node_index=1, pressure_pa=50e5, temperature=288.15, node_type="reference",
                gas_composition=gas),
        2: Node(node_index=2, volumetric_flow=2.0, temperature=288.15, gas_composition=gas),
        3: Node(node_index=3, volumetric_flow=8.0, temperature=288.15, gas_composition=gas),
    }

    def pipe(k, a, b):
        return Pipeline(pipeline_index=k, inlet=nodes[a], outlet=nodes[b], diameter=0.4,
                        length=10_000, efficiency=0.95, roughness=1e-4)

    pipes = {1: pipe(1, 1, 2), 2: pipe(2, 1, 2), 3: pipe(3, 2, 3)}
    resistances = {4: Resistance(nodes[2], nodes[3], resistance=1e3)}
    return Network(nodes=nodes, pipelines=pipes, resistances=resistances)


@pytest.mark.parametrize("name", [
    "Irish13", "Irish13_resistance", "Irish13_h2_injections",
    "minimal_network_with_compressor",
])
def test_sparse_matches_dense_nodal_solve(name):
    dense, sp = network(name), network(name)
    dense.simulation(formulation="pressure")
    sp.simulation(sparse_matrix=True)
    assert_same_solution(sp, dense)


def test_sparse_problem_shapes_and_values():
    dense = PressureProblem(network())
    sp = PressureProblem(network(), sparse_matrix=True)
    x = sp.initial_state()
    np.testing.assert_allclose(x, dense.initial_state())
    j = sp.jacobian(x)
    assert sparse.issparse(j)
    assert j.shape == (x.size, x.size)
    assert sp.residual(x).shape == x.shape == (x.size,)
    np.testing.assert_allclose(j.toarray(), dense.jacobian(x), atol=1e-12)
    np.testing.assert_allclose(sp.residual(x), dense.residual(x), atol=1e-10)


@pytest.mark.parametrize("method", ["create_connection_matrix", "mapping_of_connections"])
def test_sparse_topology_matches_dense(method):
    make = getattr(network(), method)
    result = make(sparse_matrix=True)
    assert sparse.issparse(result)
    np.testing.assert_array_equal(result.toarray(), make())


def test_newton_accepts_sparse_jacobian():
    a = sparse.csr_matrix([[2., -1.], [-1., 2.]])
    result = NewtonRaphsonSolver(underrelaxation_factor=1.0).solve(
        lambda x: a @ x - np.array([0., 3.]), lambda x: a,
        x0=np.zeros(2), tol=1e-10, max_iter=1,
    )
    assert result.converged
    np.testing.assert_allclose(result.x, [1., 2.])


def test_explicit_pressure_flow_remains_dense_only():
    with pytest.raises(NotImplementedError, match="dense"):
        network().simulation(formulation="pressure_flow", sparse_matrix=True)


def test_parallel_connections_match_dense():
    # Two connections between the same nodes: the derivatives are summed in
    # the Jacobian, and the topology matrices keep the later connection.
    dense = PressureProblem(parallel_network())
    sp = PressureProblem(parallel_network(), sparse_matrix=True)
    x = sp.initial_state()
    np.testing.assert_array_equal(dense.initial_state(), x)
    np.testing.assert_allclose(sp.jacobian(x).toarray(), dense.jacobian(x), rtol=1e-12)
    np.testing.assert_allclose(sp.residual(x), dense.residual(x), rtol=1e-12, atol=1e-12)
    net = parallel_network()
    for method in ("create_connection_matrix", "mapping_of_connections"):
        make = getattr(net, method)
        np.testing.assert_array_equal(make(sparse_matrix=True).toarray(), make())
    assert net.create_connection_matrix()[1, 2] == 3

    dense_net, sp_net = parallel_network(), parallel_network()
    dense_net.simulation(formulation="pressure", tol=1e-8)
    sp_net.simulation(sparse_matrix=True, tol=1e-8)
    assert_same_solution(sp_net, dense_net)


def test_idle_dead_ends_are_eliminated_in_sparse_form():
    dense = PressureProblem(dead_end_network())
    sp = PressureProblem(dead_end_network(), sparse_matrix=True)
    assert sp._dead_ends
    x = sp.initial_state()
    np.testing.assert_array_equal(dense.initial_state(), x)
    assert sparse.issparse(sp.jacobian(x))
    np.testing.assert_allclose(sp.jacobian(x).toarray(), dense.jacobian(x), rtol=1e-12)

    dense_net, sp_net = dead_end_network(), dead_end_network()
    dense_net.simulation(formulation="pressure", tol=1e-8)
    sp_net.simulation(sparse_matrix=True, tol=1e-8)
    assert_same_solution(sp_net, dense_net)


def test_staggered_coupling_accepts_sparse_matrices():
    dense, sp = network("Irish13_h2_injections"), network("Irish13_h2_injections")
    dense.simulation(coupling_strategy="staggered")
    sp.simulation(coupling_strategy="staggered", sparse_matrix=True)
    assert_same_solution(sp, dense)


def test_sparse_and_dense_linear_solves_agree():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(6, 6)) + 6 * np.eye(6)
    b = rng.normal(size=6)
    x = solve_linear_system(sparse.csr_matrix(a), b)
    assert x.shape == (6,)
    np.testing.assert_allclose(x, solve_linear_system(a, b), rtol=1e-12)


@pytest.mark.parametrize("as_sparse", [False, True])
def test_singular_jacobian_raises_linalg_error(as_sparse):
    # A singular system is a failed step (LinAlgError, a ValueError), never NaN.
    a = np.array([[1.0, -1.0], [-1.0, 1.0]])
    jacobian = sparse.csr_matrix(a) if as_sparse else a
    with pytest.raises(np.linalg.LinAlgError, match="ingular"):
        NewtonRaphsonSolver(underrelaxation_factor=1.0).solve(
            lambda x: a @ x - np.array([1.0, 0.0]), lambda x: jacobian,
            x0=np.zeros(2), tol=1e-10, max_iter=3,
        )


def test_sparse_rows_and_columns_are_removed_like_dense():
    a = np.arange(25.0).reshape(5, 5)
    kept = delete_matrix_rows_and_columns(sparse.csr_matrix(a), [0, 3])
    assert sparse.issparse(kept)
    np.testing.assert_array_equal(kept.toarray(), delete_matrix_rows_and_columns(a, [0, 3]))


@pytest.mark.parametrize("method", ["hybr", "lm"])
def test_dense_scipy_methods_reject_sparse_jacobians_before_solving(method, monkeypatch):
    from GasNetSim.simulation import timeseries
    from GasNetSim.simulation.solvers import ScipySolver
    from test_timeseries_failed_steps import _three_steps

    net = network()
    solver = ScipySolver(method=method)
    with pytest.raises(NotImplementedError, match="dense Jacobian"):
        net.simulation(sparse_matrix=True, solver=solver)

    def unexpected_step(*args, **kwargs):
        pytest.fail("invalid solver options should be rejected before the first step")

    monkeypatch.setattr(timeseries, "run_snapshot", unexpected_step)
    with pytest.raises(NotImplementedError, match="dense Jacobian"):
        timeseries.run_time_series(
            net, _three_steps(net), profile_type="volumetric", solver=solver,
            sparse_matrix=True, save_to_file=False, log_errors=False,
        )


def test_singular_sparse_solve_fails_only_one_time_step(monkeypatch):
    from GasNetSim.simulation import timeseries
    from test_timeseries_failed_steps import _three_steps

    net = network()
    original = timeseries.run_snapshot
    calls = 0

    def singular_second_step(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            solve_linear_system(sparse.csr_matrix((2, 2)), np.ones(2))
        return original(*args, **kwargs)

    monkeypatch.setattr(timeseries, "run_snapshot", singular_second_step)
    results = timeseries.run_time_series(
        net, _three_steps(net), profile_type="volumetric",
        sparse_matrix=True, save_to_file=False, log_errors=False,
    )
    assert results["converged"] == [True, False, True]
    assert np.isnan(results["nodal_pressure"][1]).all()
