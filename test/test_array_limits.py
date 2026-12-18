"""Limits the hydrodynamic coefficients of an array must reach.

  - Far apart: the waves from one body reach another with amplitude ~ 1/sqrt(k L), so as two bodies move apart
    NMS must approach the uncoupled approximation (UA, every body on its own). The difference must shrink every
    time the spacing grows, from 50 m to 12.8 km.
  - Rotating the whole array: rotating every body's position and orientation, and the incident waves, by the
    same angle about the origin changes nothing, since the DOFs turn with the bodies. This holds for bodies that
    are not axisymmetric only if the isolated body properties are rotated correctly (NMS), and the bodies'
    meshes and DOFs are rotated correctly (BEM).

Run with:  python -m pytest test/test_array_limits.py
"""
import numpy as np
import pytest

from helpers import (COEFFICIENTS, UA_SETTINGS, horizontal_cylinder, msh, nms_solver, relative_errors, solve,
                     vertical_cylinder)

DOFS = ("Surge", "Heave", "Pitch")
BETAS = np.array([0.0, np.pi / 3])
SPACINGS = [50.0, 200.0, 800.0, 3200.0, 12800.0]  # [m]
FAR_TOLERANCE = 3e-2  # max |NMS - UA| / max |UA| at the largest spacing (largest found: 1.4e-2)


@pytest.fixture(scope="module")
def body():
    return horizontal_cylinder(DOFS)


def test_far_apart_bodies_approach_uncoupled(body):
    differences = []
    for L in SPACINGS:
        X, Y, gamma = [0.0, L], [0.0, 0.0], [0.0, 0.0]
        nms = solve(nms_solver(), [body, body], X, Y, gamma, BETAS)
        uncoupled = solve(nms_solver(**UA_SETTINGS), [body, body], X, Y, gamma, BETAS)
        errors = relative_errors(nms, uncoupled)
        differences.append([errors[name] for name in COEFFICIENTS])
    differences = np.array(differences)
    for i_name, name in enumerate(COEFFICIENTS):
        assert np.all(np.diff(differences[:, i_name]) < 0), f"{name}: {differences[:, i_name]}"
        assert differences[-1, i_name] < FAR_TOLERANCE, f"{name}: {differences[-1, i_name]:.1e} at {SPACINGS[-1]} m"


@pytest.mark.parametrize("solver", ["NMS", "BEM"])
def test_rotating_the_whole_array_changes_nothing(body, solver):
    make_solver = (lambda: nms_solver()) if solver == "NMS" else (lambda: msh.CapytaineSolver())
    bodies = [body, vertical_cylinder(DOFS), body]
    X, Y = np.array([0.0, 35.0, -10.0]), np.array([0.0, 15.0, 30.0])
    gamma = np.array([0.0, 0.3, 1.0])
    original = solve(make_solver(), bodies, X, Y, gamma, BETAS)

    phi = 0.7
    rotation = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
    X_rotated, Y_rotated = rotation @ np.vstack([X, Y])
    rotated = solve(make_solver(), bodies, X_rotated, Y_rotated, gamma + phi, BETAS + phi)

    for name in COEFFICIENTS:
        difference = np.abs(rotated[name].values - original[name].values).max() / np.abs(original[name].values).max()
        assert difference < 1e-10, f"{name}: {difference:.1e}"
