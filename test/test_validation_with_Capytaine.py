"""Noniterative multiple scattering (NMS) against BEM (Capytaine) for arrays of two bodies, building up from the
simplest case:

    1. two heaving vertical cylinders (axisymmetric, so one incident wave direction is enough)
    2. two heaving horizontal cylinders (not axisymmetric)
    3. two horizontal cylinders with all 6 rigid body DOFs
    4. as 3, with oblique incident waves
    5. as 4, with the second cylinder rotated by 45 deg

The bodies are 38 m apart in 30 m of water, at 3 frequencies. BEM solves the whole array on the same mesh as the
isolated body problems, so the differences are those of the multiple scattering: the truncation of the
cylindrical wave expansion, the fit on the cylinder around each body, and the evanescent waves that NMS leaves out.

Run with:  python -m pytest test/test_validation_with_Capytaine.py
"""
import numpy as np
import pytest

import helpers
from helpers import ALL_DOFS, horizontal_cylinder, msh, nms_solver, relative_errors, solve, vertical_cylinder

X = [0.0, 35.0]  # [m]
Y = [0.0, 15.0]  # [m]
# max |NMS - BEM| / max |BEM| allowed for each coefficient: about twice what was found when the test was written
# (largest found: added mass 1.9e-3, radiation damping 1.8e-3, excitation force 3.1e-4)
TOLERANCE = {"added_mass": 4e-3, "radiation_damping": 4e-3, "excitation_force": 1e-3}

CASES = {
    "1 heaving vertical cylinders": dict(body=lambda: vertical_cylinder(), betas=[0.0], gamma=[0.0, 0.0],
                                         solver=dict(z_axisymmetry=True, N_beta=1)),
    "2 heaving horizontal cylinders": dict(body=lambda: horizontal_cylinder(), betas=[0.0], gamma=[0.0, 0.0]),
    "3 6-DOF horizontal cylinders": dict(body=lambda: horizontal_cylinder(ALL_DOFS), betas=[0.0], gamma=[0.0, 0.0]),
    "4 oblique waves": dict(body=lambda: horizontal_cylinder(ALL_DOFS), betas=[np.pi / 4], gamma=[0.0, 0.0]),
    "5 rotated body": dict(body=lambda: horizontal_cylinder(ALL_DOFS), betas=[np.pi / 4], gamma=[0.0, np.pi / 4]),
}


@pytest.mark.parametrize("case", CASES)
def test_NMS_matches_BEM(case):
    settings = CASES[case]
    body = settings["body"]()
    bodies = [body, body]
    nms = solve(nms_solver(**settings.get("solver", {})), bodies, X, Y, settings["gamma"], settings["betas"])
    bem = solve(msh.CapytaineSolver(), bodies, X, Y, settings["gamma"], settings["betas"])

    expected_dofs = 2 * len(body.dofs)
    assert nms.added_mass.shape == bem.added_mass.shape == (len(helpers.OMEGAS), expected_dofs, expected_dofs)
    errors = relative_errors(nms, bem)
    for name, error in errors.items():
        assert error < TOLERANCE[name], f"{name}: max |NMS - BEM| / max |BEM| = {error:.1e}"
