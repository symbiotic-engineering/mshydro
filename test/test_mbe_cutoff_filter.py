"""Tests of the many-body expansion (MBE) with an interaction cut-off, for cylindrical and plane waves.

Groups of bodies that the cut-off leaves uncoupled are not solved. The hydrodynamic
coefficients must be the same as when every group is solved. The isolated bodies are
made-up (random small matrices), so no BEM is needed.

Run with:  python -m pytest test/test_mbe_cutoff_filter.py
"""
import os
import sys

import numpy as np
import pytest

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(TEST_DIR))
from src.mshydro import GlobalData, InteractionSolver, IsolatedBody, ManyBodyExpansion, PlaneWaveApproximation  # noqa: E402

M = 2
OMEGAS = np.array([0.8, 1.2])
WAVENUMBERS = OMEGAS**2 / 9.81
BETAS = np.array([0.0, 0.7])
# A chain (0-1-2, 100 m apart, with 0 and 2 beyond a 150 m cut-off), a separate pair (3-4) and a lone body (5)
X = np.array([0.0, 100.0, 200.0, 1000.0, 1100.0, 3000.0])
Y = np.array([0.0, 10.0, 0.0, 0.0, 30.0, 0.0])


def _bodies():
    rng = np.random.default_rng(0)
    K = 2*M + 1

    def rand(*shape):
        return 0.3*(rng.standard_normal(shape) + 1j*rng.standard_normal(shape))

    bodies = []
    for i in range(len(X)):
        n_dofs = 1 + i % 2  # bodies with different numbers of DOFs
        dofs = [f"body{i}__dof{d}" for d in range(n_dofs)]
        bodies.append(IsolatedBody(
            diffraction_transfer_matrix=rand(K, K, len(OMEGAS)),
            force_transfer_matrix=rand(n_dofs, K, len(OMEGAS)),
            radiated_wave_coefficients=rand(K, n_dofs, len(OMEGAS)),
            added_mass=rand(n_dofs, n_dofs, len(OMEGAS)).real,
            radiation_damping=rand(n_dofs, n_dofs, len(OMEGAS)).real,
            wave_frequencies=OMEGAS, wavenumbers=WAVENUMBERS,
            radiating_dofs=dofs, influenced_dofs=dofs,
            X_location=X[i], Y_location=Y[i], orientation_angle=0.0,
            maximum_radial_distance=5.0))
    return bodies


def _solve(MBE_max_order, use_filter, waveform="cylindrical", n_bodies=len(X), **cut_off):
    bodies = _bodies()[:n_bodies]
    solver = InteractionSolver(waveform=waveform, MBE_max_order=MBE_max_order, truncation_order=M, **cut_off)
    data = GlobalData(isolatedbody_list=bodies, X_locations=X[:n_bodies], Y_locations=Y[:n_bodies],
                      orientation_angles=np.zeros(n_bodies), wave_frequencies=OMEGAS,
                      wavenumbers=WAVENUMBERS, wave_directions=BETAS,
                      num_bodies=n_bodies, truncation_order=M)
    data.assemble_all_global_data(waveform=waveform, **cut_off)
    if not use_filter:
        data.coupled_bodies = None  # solve every group
    problems = data.global_data_to_problems(solver)
    coefficients = solver.assemble_hydrodynamic_coefficients(
        solver.solve_all(problems), [body.radiating_dofs for body in bodies], OMEGAS, WAVENUMBERS, BETAS,
        coupled_bodies=data.coupled_bodies)
    return coefficients, {problem.MBE_body_indices for problem in problems}


def _assert_same(coefficients, reference):
    for name in ("added_mass", "radiation_damping", "excitation_force"):
        ref = reference[name].values
        np.testing.assert_allclose(coefficients[name].values, ref, rtol=0, atol=1e-11*np.abs(ref).max())


@pytest.mark.parametrize("waveform", ["cylindrical", "plane"])
@pytest.mark.parametrize("MBE_max_order", [1, 2, 3])
@pytest.mark.parametrize("cut_off", [
    {"cut_off_distance": 150.0},
    {"cut_off_distance": 1.0},                                          # nothing coupled
    {"cut_off_distance": 1e6},                                          # everything coupled
    {"percent_decay_before_cut_off": 20.0},
    {"cut_off_distance": None, "percent_decay_before_cut_off": None},   # no cut-off
])
def test_filter_does_not_change_coefficients(waveform, MBE_max_order, cut_off):
    filtered, _ = _solve(MBE_max_order, True, waveform, **cut_off)
    reference, _ = _solve(MBE_max_order, False, waveform, **cut_off)
    _assert_same(filtered, reference)


@pytest.mark.parametrize("waveform", ["cylindrical", "plane"])
@pytest.mark.parametrize("n_bodies", [2, 3])
@pytest.mark.parametrize("cut_off_distance", [None, 150.0])
def test_MBE_with_all_bodies_is_the_full_solution(waveform, n_bodies, cut_off_distance):
    # The expansion up to groups of every body in the array has no truncation error
    expansion, _ = _solve(n_bodies, True, waveform, n_bodies, cut_off_distance=cut_off_distance)
    full, _ = _solve(None, True, waveform, n_bodies, cut_off_distance=cut_off_distance)
    _assert_same(expansion, full)


@pytest.mark.parametrize("cut_off", [{}, {"cut_off_distance": 150.0}, {"percent_decay_before_cut_off": 20.0}])
def test_plane_wave_D_P_matrix(cut_off):
    # D_P_global[k, i, i_ex_k] = h_ki @ D_i, computed one pair at a time
    N = len(X)
    data = GlobalData(isolatedbody_list=_bodies(), X_locations=X, Y_locations=Y, wave_frequencies=OMEGAS,
                      wavenumbers=WAVENUMBERS, num_bodies=N, truncation_order=M)
    data.assemble_global_D_P_matrix(**cut_off)
    expected = np.zeros_like(data.D_P_global)
    for w, k_0 in enumerate(WAVENUMBERS):
        limit = cut_off.get("cut_off_distance", np.inf)
        if "percent_decay_before_cut_off" in cut_off:
            # distance where sqrt(2/(pi k L)) falls to 20% of its value at the body radius (5 m)
            limit = 5.0 / 0.2**2
        for k in range(N):
            for i in range(N):
                L = np.hypot(X[k]-X[i], Y[k]-Y[i])
                if i != k and L < limit:
                    h_ki = PlaneWaveApproximation.h_ki(k_0, M, L, np.arctan2(Y[k]-Y[i], X[k]-X[i]))
                    expected[k, i, i - (i > k), :, w] = h_ki @ data.D_global[i, 0, :, :, w]
    np.testing.assert_allclose(data.D_P_global, expected, rtol=0, atol=1e-12*np.abs(expected).max())


def test_groups_solved():
    singles = {(i,) for i in range(len(X))}
    _, pairs_only = _solve(2, True, cut_off_distance=150.0)
    assert pairs_only == singles | {(0, 1), (1, 2), (3, 4)}
    # (0, 2) is beyond the cut-off but is needed for the correction of the chain (0, 1, 2)
    _, with_triples = _solve(3, True, cut_off_distance=150.0)
    assert with_triples == singles | {(0, 1), (0, 2), (1, 2), (3, 4), (0, 1, 2)}
    _, nothing_coupled = _solve(3, True, cut_off_distance=1.0)
    assert nothing_coupled == singles


def test_no_cut_off_keeps_all_groups():
    mbe = ManyBodyExpansion()
    assert mbe.generate_list_of_indices_to_solve(2, 3, 5) == mbe.generate_list_of_indices(2, 5)
