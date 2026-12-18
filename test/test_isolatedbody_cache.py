"""The isolated body cache (CACHED_IsolatedBody_Objects) and the matching of identical bodies in an array.

A cached isolated body is reused whenever its signature matches, so the signature must change with every input
that changes the isolated body properties; otherwise a stale result is silently reused. Likewise, bodies in an
array are solved once per unique body, so two bodies that differ must never be treated as the same one.

Two bugs were found by these tests and fixed:
  - the signature did not include the lid mesh
  - FloatingBodyFunctions.bodies_are_equal compared obj1's DOFs with themselves, so bodies with the same mesh and
    DOF names but different DOF vectors (e.g. a different rotation center) were treated as one body, and the
    second body was given the first body's isolated body properties

Run with:  python -m pytest test/test_isolatedbody_cache.py
"""
import capytaine as cpt
import numpy as np
import pytest

from helpers import OMEGAS, RHO, G, WATER_DEPTH, horizontal_cylinder, msh, nms_solver, relative_errors, solve
from src.mshydro.floatingbodyfunctions import FloatingBodyFunctions
from src.mshydro.isolatedbody import folder_path as CACHE_FOLDER

DOFS = ("Surge", "Pitch")
SETTINGS = dict(omegas=OMEGAS, water_depth=WATER_DEPTH, rho=RHO, g=G, N_beta=7, N_theta=20, N_h=20,
                z_axisymmetry=False, truncation_order=3)


def _signature(fb, **changes):
    return msh.IsolatedBody(floatingbody=fb).generate_signature(**{**SETTINGS, **changes})


def _with_lid(fb, lid_mesh):
    return cpt.FloatingBody(mesh=fb.mesh, lid_mesh=lid_mesh, dofs=fb.dofs, center_of_mass=fb.center_of_mass,
                            name=fb.name)


def _other_rotation_center():
    return horizontal_cylinder(DOFS, rotation_center=(0.0, 0.0, -1.0))


def test_save_then_load_gives_the_same_coefficients(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)  # the cache folder is relative to the working directory
    body = horizontal_cylinder(DOFS)
    args = ([body.copy(name="a"), body.copy(name="b")], np.array([0.0, 35.0]), np.array([0.0, 15.0]),
            np.zeros(2), OMEGAS, np.array([0.0]))
    environment = dict(water_depth=WATER_DEPTH, rho=RHO, g=G)
    solver_settings = dict(truncation_order=3, N_beta=7, N_theta=20, N_h=20)

    saving = msh.InteractionSolver(use_saved_isolatedbodies=False, save_isolatedbodies=True, **solver_settings)
    computed, _, _ = saving.compute_hydrodynamic_coefficients(*args, **environment)
    cached_files = list((tmp_path / CACHE_FOLDER).glob("*.joblib"))
    assert len(cached_files) == 1, "two identical bodies should give one cached isolated body"

    capsys.readouterr()
    loading = msh.InteractionSolver(use_saved_isolatedbodies=True, save_isolatedbodies=False, **solver_settings)
    loaded, _, _ = loading.compute_hydrodynamic_coefficients(*args, **environment)
    assert "Loading saved cache" in capsys.readouterr().out
    for name, error in relative_errors(loaded, computed).items():
        assert error < 1e-12, name


def test_identical_body_has_the_same_signature():
    body = horizontal_cylinder(DOFS)
    assert _signature(body.copy(name="other_name")) == _signature(body)
    assert _signature(horizontal_cylinder(DOFS)) == _signature(body)


def test_z_axisymmetry_is_the_same_as_one_direction():
    # z_axisymmetry only sets N_beta = 1, and the fit treats one direction as axisymmetric: same calculation
    body = horizontal_cylinder(DOFS)
    assert _signature(body, z_axisymmetry=True) == _signature(body, N_beta=1)


@pytest.mark.parametrize("change", [
    dict(omegas=OMEGAS * 1.01), dict(water_depth=WATER_DEPTH + 1), dict(rho=1000.0), dict(g=9.8),
    dict(N_beta=9), dict(N_theta=21), dict(N_h=21), dict(truncation_order=4)], ids=lambda change: next(iter(change)))
def test_signature_changes_with_settings(change):
    body = horizontal_cylinder(DOFS)
    assert _signature(body, **change) != _signature(body)


@pytest.mark.parametrize("make_changed_body", [
    lambda: horizontal_cylinder(DOFS).translated_x(1.0),
    lambda: horizontal_cylinder(("Surge", "Heave")),
    _other_rotation_center,
], ids=["mesh moved", "other DOFs", "other rotation center"])
def test_signature_changes_with_body(make_changed_body):
    assert _signature(make_changed_body()) != _signature(horizontal_cylinder(DOFS))


@pytest.mark.parametrize("lid", ["none", "deeper"])
def test_signature_changes_with_lid(lid):
    body = horizontal_cylinder(DOFS)
    changed = _with_lid(body, None if lid == "none" else body.mesh.generate_lid(z=-0.3))
    assert _signature(changed) != _signature(body)


def test_bodies_are_equal_for_identical_bodies():
    assert FloatingBodyFunctions.bodies_are_equal(horizontal_cylinder(DOFS), horizontal_cylinder(DOFS))
    assert not FloatingBodyFunctions.bodies_are_equal(horizontal_cylinder(DOFS),
                                                      horizontal_cylinder(DOFS).translated_x(1.0))


def test_bodies_with_other_DOF_vectors_are_not_equal():
    assert not FloatingBodyFunctions.bodies_are_equal(horizontal_cylinder(DOFS), _other_rotation_center())


def test_array_of_bodies_with_other_rotation_centers_matches_BEM():
    bodies = [horizontal_cylinder(DOFS), _other_rotation_center()]
    X, Y, gamma, betas = [0.0, 35.0], [0.0, 15.0], [0.0, 0.0], [0.0]
    nms = solve(nms_solver(), bodies, X, Y, gamma, betas)
    bem = solve(msh.CapytaineSolver(), bodies, X, Y, gamma, betas)
    for name, error in relative_errors(nms, bem).items():
        assert error < 4e-3, f"{name}: max |NMS - BEM| / max |BEM| = {error:.1e}"
