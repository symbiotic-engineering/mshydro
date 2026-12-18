"""Properties the hydrodynamic coefficients of an array must have, whatever the bodies and the layout.

  - Added mass and radiation damping are symmetric (A_ij = A_ji, B_ij = B_ji).
    For heaving vertical cylinders this is checked tightly. For bodies with several DOFs it is checked against
    BEM: on these coarse meshes Capytaine's own surge-pitch added mass is ~1% asymmetric, and NMS, which is built
    from Capytaine's isolated body solution, should be no less symmetric than BEM of the whole array.
  - Radiation damping is positive semi-definite (the bodies can only radiate energy away).
  - Listing the same bodies in a different order permutes the rows and columns of the coefficients and changes
    nothing else.

The array is three different bodies (two horizontal cylinders and a vertical one), irregularly placed and rotated.

Run with:  python -m pytest test/test_array_symmetry.py
"""
import numpy as np
import pytest

from helpers import asymmetry, horizontal_cylinder, msh, nms_solver, solve, vertical_cylinder

X = np.array([0.0, 35.0, -10.0])
Y = np.array([0.0, 15.0, 30.0])
GAMMA = np.array([0.0, 0.3, 1.0])
BETAS = [0.0, np.pi / 3]
DOFS = ("Surge", "Heave", "Pitch")


@pytest.fixture(scope="module")
def bodies():
    return [horizontal_cylinder(DOFS, name="h_cyl"), vertical_cylinder(DOFS, name="v_cyl"),
            horizontal_cylinder(DOFS, name="h_cyl")]


@pytest.fixture(scope="module")
def nms(bodies):
    return solve(nms_solver(), bodies, X, Y, GAMMA, BETAS)


def test_heaving_cylinders_are_symmetric():
    coefficients = solve(nms_solver(z_axisymmetry=True, N_beta=1), [vertical_cylinder()] * 3, X, Y, [0, 0, 0], BETAS)
    assert asymmetry(coefficients.added_mass.values) < 1e-4
    assert asymmetry(coefficients.radiation_damping.values) < 1e-4


def test_NMS_is_as_symmetric_as_BEM(bodies, nms):
    bem = solve(msh.CapytaineSolver(), bodies, X, Y, GAMMA, BETAS)
    for name in ("added_mass", "radiation_damping"):
        nms_asymmetry, bem_asymmetry = asymmetry(nms[name].values), asymmetry(bem[name].values)
        assert nms_asymmetry < 1.1 * bem_asymmetry + 1e-3, \
            f"{name}: NMS asymmetry {nms_asymmetry:.1e}, BEM asymmetry {bem_asymmetry:.1e}"


def test_radiation_damping_is_positive_semidefinite(nms):
    for omega, B in zip(nms.omega.values, nms.radiation_damping.values):
        eigenvalues = np.linalg.eigvalsh((B + B.T) / 2)
        assert eigenvalues.min() > -1e-3 * np.abs(B).max(), f"omega = {omega}: eigenvalues {eigenvalues}"


@pytest.mark.parametrize("order", [[2, 0, 1], [1, 2, 0]])
def test_reordering_bodies_permutes_coefficients(bodies, nms, order):
    reordered = solve(nms_solver(), [bodies[i] for i in order], X[order], Y[order], GAMMA[order], BETAS)
    dof_index = np.concatenate([np.arange(len(DOFS)) + len(DOFS) * i for i in order])
    for name in ("added_mass", "radiation_damping"):
        expected = nms[name].values[:, dof_index][:, :, dof_index]
        np.testing.assert_allclose(reordered[name].values, expected, rtol=0, atol=1e-10 * np.abs(expected).max())
    expected = nms.excitation_force.values[:, :, dof_index]
    np.testing.assert_allclose(reordered.excitation_force.values, expected,
                               rtol=0, atol=1e-10 * np.abs(expected).max())
