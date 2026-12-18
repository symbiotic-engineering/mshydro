"""Bodies, solvers and error measures shared by the tests. Small, coarse meshes so each BEM solve takes well
under a second; the tests check the multiple scattering, not the meshes."""
import contextlib
import io
import logging
import os
import sys

import capytaine as cpt
import numpy as np

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(TEST_DIR, "figs")  # every figure made by the tests is saved here
os.makedirs(FIG_DIR, exist_ok=True)
sys.path.insert(0, os.path.dirname(TEST_DIR))
import src.mshydro as msh  # noqa: E402

logging.getLogger("capytaine").setLevel(logging.ERROR)

# Water depth: NMS only keeps the propagating cylindrical waves, so the evanescent waves, which decay
# like exp(-pi L / h), are lost. 30 m keeps them small at the ~40 m spacings used in the tests.
WATER_DEPTH = 30.0   # [m]
RHO = 1025.0         # [kg/m^3]
G = 9.81             # [m/s^2]
OMEGAS = np.array([0.6, 1.0, 1.5])  # [rad/s]
COEFFICIENTS = ("added_mass", "radiation_damping", "excitation_force")
ALL_DOFS = ("Surge", "Sway", "Heave", "Roll", "Pitch", "Yaw")
TRANSLATIONS = ("Surge", "Sway", "Heave")

# Uncoupled approximation: no wave leaves a body (same settings as in test_all_methods_9_WECs.py)
UA_SETTINGS = dict(multiple_scattering_method="iterative", maximum_scattering_order=0, cut_off_distance=1e-3)


def _add_dofs(fb, dofs):
    if getattr(fb, "rotation_center", None) is None:
        fb.rotation_center = np.zeros(3)
    for dof in dofs:
        (fb.add_translation_dof if dof in TRANSLATIONS else fb.add_rotation_dof)(name=dof)
    return fb


def vertical_cylinder(dofs=("Heave",), name="vertical_cylinder"):
    """Surface-piercing vertical cylinder, radius 2 m, draft 2 m, with a lid. Axisymmetric about z."""
    mesh = cpt.mesh_vertical_cylinder(length=4.0, radius=2.0, center=(0, 0, 0), resolution=(3, 16, 4),
                                      name=f"{name}_mesh").immersed_part()
    fb = cpt.FloatingBody(mesh=mesh, lid_mesh=mesh.generate_lid(z=-0.01), center_of_mass=(0, 0, -1.0), name=name)
    return _add_dofs(fb, dofs)


def horizontal_cylinder(dofs=("Heave",), name="horizontal_cylinder", rotation_center=(0, 0, 0)):
    """Half-submerged horizontal cylinder along x, length 6 m, radius 1.5 m, with a lid. Not axisymmetric."""
    mesh = cpt.mesh_horizontal_cylinder(length=6.0, radius=1.5, center=(0, 0, 0), resolution=(1, 12, 6),
                                        name=f"{name}_mesh").immersed_part()
    fb = cpt.FloatingBody(mesh=mesh, lid_mesh=mesh.generate_lid(z=-0.01), center_of_mass=(0, 0, -0.5), name=name)
    fb.rotation_center = np.asarray(rotation_center, dtype=float)
    return _add_dofs(fb, dofs)


def nms_solver(M=6, N_beta=16, N_theta=50, N_h=None, z_axisymmetry=False, **settings):
    """InteractionSolver that neither reads nor writes the isolated body cache. For a body that is not
    axisymmetric about z, the fit needs N_beta >= 2M + 1 incident directions."""
    return msh.InteractionSolver(truncation_order=M, N_beta=N_beta, N_theta=N_theta,
                                 N_h=N_theta if N_h is None else N_h, z_axisymmetry=z_axisymmetry,
                                 use_saved_isolatedbodies=False, save_isolatedbodies=False, **settings)


def solve(solver, bodies, X, Y, gamma, betas, omegas=OMEGAS, water_depth=WATER_DEPTH):
    """Hydrodynamic coefficients of the array. `bodies` are copied, so the same list can be passed again."""
    bodies = [fb.copy(name=f"{fb.name}_{i}") for i, fb in enumerate(bodies)]
    with contextlib.redirect_stdout(io.StringIO()):  # the cache and Capytaine print progress
        coefficients, _, _ = solver.compute_hydrodynamic_coefficients(
            bodies, np.asarray(X, dtype=float), np.asarray(Y, dtype=float), np.asarray(gamma, dtype=float),
            np.asarray(omegas, dtype=float), np.asarray(betas, dtype=float), water_depth=water_depth, rho=RHO, g=G)
    return coefficients


def relative_errors(test, reference):
    """max |test - reference| / max |reference| for each coefficient. The two solvers name the DOFs differently
    but list them in the same order, so the coefficients are compared position by position."""
    errors = {}
    for name in COEFFICIENTS:
        values = test[name].values
        reference_values = reference[name].transpose(*test[name].dims).values
        errors[name] = np.abs(values - reference_values).max() / np.abs(reference_values).max()
    return errors


def asymmetry(matrices):
    """max |A - A^T| / max |A| over frequencies, for matrices of shape (N_omega, N_dofs, N_dofs)."""
    return np.abs(matrices - np.swapaxes(matrices, 1, 2)).max() / np.abs(matrices).max()
