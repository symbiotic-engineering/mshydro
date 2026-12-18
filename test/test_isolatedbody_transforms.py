"""Tests of the isolated-body wave-coefficient transformations.

1. orient_isolatedbody: the diffraction transfer matrix D, force transfer matrix G
   and radiated wave coefficients a_R of a non-axisymmetric body, rotated with
   orient_isolatedbody, must match those computed directly from the rotated mesh.

2. Axisymmetric shortcut: for a heaving axisymmetric body, D and G computed from a
   single incident wave direction (diagonal D, G only in the m=0 column) must match
   those fitted from many incident wave directions.

Each test saves a figure of the normalised error |X_test - X_ref| / max|X_ref| in
this folder. Run with:  python -m pytest test/test_isolatedbody_transforms.py
"""
import os
import sys
import logging

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import capytaine as cpt
import pytest

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(TEST_DIR, "figs")  # every figure made by the tests is saved here
os.makedirs(FIG_DIR, exist_ok=True)
sys.path.insert(0, os.path.dirname(TEST_DIR))
from src.mshydro.isolatedbody import IsolatedBody  # noqa: E402

logging.getLogger("capytaine").setLevel(logging.ERROR)

OMEGA = 1.5          # [rad/s]
WATER_DEPTH = 50.0   # [m]
M = 5                # truncation order
N_BETA_MANY = 16     # incident directions for the least-squares fit (>= 2M+1)
N_THETA = 60         # points around the fitting cylinder
N_H = 30             # points down the fitting cylinder

# Tolerances on the error normalised by the largest entry of each reference
# quantity. The rotated and unrotated bodies use the same mesh, so BEM is the same
# up to round-off; what remains is the error of sampling the fitted potential on a
# fixed grid around the cylinder.
ORIENT_RTOL = 1e-3
ORIENT_ATOL_FRACTION = 1e-3
# The single-direction shortcut assumes exact axisymmetry; the panel mesh has
# 24-fold symmetry, so off-diagonal terms of the many-direction fit are not exactly 0.
AXISYM_RTOL = 1e-3
AXISYM_ATOL_FRACTION = 1e-3


def _properties(fb, N_beta):
    ib = IsolatedBody(floatingbody=fb, name=fb.name)
    ib.generate_hydrodynamic_properties(
        np.array([OMEGA]), N_beta=N_beta, N_theta=N_THETA, N_h=N_H,
        truncation_order=M, water_depth=WATER_DEPTH,
        use_saved_isolatedbodies=False, save_isolatedbodies=False)
    return ib


def _box(name):
    # Off-centre, non-square box: neither axisymmetric nor mirror symmetric about
    # the origin, so a wrong sign or index in the rotation cannot cancel out.
    mesh = cpt.mesh_parallelepiped(size=(4.0, 2.0, 3.0), center=(0.5, 0.3, 0.0),
                                   resolution=(8, 4, 6), name=f"{name}_mesh")
    fb = cpt.FloatingBody(mesh=mesh, name=name).immersed_part()
    fb.center_of_mass = np.zeros(3)
    fb.rotation_center = np.zeros(3)
    fb.add_all_rigid_body_dofs()
    return fb


def _vertical_cylinder(name):
    mesh = cpt.mesh_vertical_cylinder(length=4.0, radius=2.0, center=(0, 0, 0),
                                      resolution=(3, 24, 8), name=f"{name}_mesh")
    fb = cpt.FloatingBody(mesh=mesh, name=name).immersed_part()
    fb.add_translation_dof(name="Heave")
    return fb


def _normalised_error(test, ref):
    return np.abs(test - ref) / np.max(np.abs(ref))


def _assert_close(test, ref, rtol, atol_fraction, label):
    np.testing.assert_allclose(test, ref, rtol=rtol,
                               atol=atol_fraction * np.max(np.abs(ref)),
                               err_msg=label)


def _plot_errors(panels, title, filename):
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4.5))
    m_labels = np.arange(-M, M + 1)
    for ax, (name, err, xlabel, xticks, ylabel, yticks) in zip(np.atleast_1d(axes), panels):
        im = ax.imshow(np.maximum(err, 1e-16), norm=LogNorm(vmin=1e-12, vmax=1.0),
                       cmap="viridis", aspect="auto")
        ax.set_title(f"{name}\nmax error = {err.max():.1e}")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_xticks(range(len(xticks)), xticks, rotation=90 if len(xticks) <= 6 else 0)
        ax.set_yticks(range(len(yticks)), yticks)
        fig.colorbar(im, ax=ax, label="|test - reference| / max|reference|")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, filename), dpi=150)
    plt.close(fig)
    return m_labels


@pytest.mark.parametrize("gamma", [np.pi / 5, -2 * np.pi / 3])
def test_orient_isolatedbody_matches_rotated_mesh(gamma):
    # Reference: BEM of the rotated mesh. Capytaine rotates the DOFs with the body,
    # so they stay body-fixed, which is what orient_isolatedbody assumes.
    unrotated = _properties(_box("box"), N_BETA_MANY)
    rotated_fb = _box("box").rotated_z(gamma)
    rotated_fb.name = "box"
    reference = _properties(rotated_fb, N_BETA_MANY)

    oriented = unrotated.copy(name="box")
    oriented.orient_isolatedbody(0.0, 0.0, gamma)

    D_test, D_ref = oriented.diffraction_transfer_matrix[:, :, 0], reference.diffraction_transfer_matrix[:, :, 0]
    G_test, G_ref = oriented.force_transfer_matrix[:, :, 0], reference.force_transfer_matrix[:, :, 0]
    R_test, R_ref = oriented.radiated_wave_coefficients[:, :, 0], reference.radiated_wave_coefficients[:, :, 0]

    m = [str(v) for v in range(-M, M + 1)]
    dofs = [str(d) for d in reference.radiating_dofs]
    _plot_errors(
        [("Diffraction transfer D", _normalised_error(D_test, D_ref), "incident mode n", m, "scattered mode m", m),
         ("Force transfer G", _normalised_error(G_test, G_ref), "incident mode n", m, "DOF", dofs),
         ("Radiated wave coeffs a_R", _normalised_error(R_test, R_ref), "radiating DOF", dofs, "mode m", m)],
        f"orient_isolatedbody vs rotated mesh, box, gamma = {np.degrees(gamma):.0f} deg, omega = {OMEGA} rad/s",
        f"orient_isolatedbody_error_gamma_{np.degrees(gamma):.0f}deg.png")

    # A, B do not change under rotation with body-fixed DOFs.
    # (BEM itself is rotation invariant only to ~1e-6 of the largest entry.)
    np.testing.assert_allclose(unrotated.added_mass, reference.added_mass, rtol=1e-5,
                               atol=1e-5 * np.abs(reference.added_mass).max())
    _assert_close(D_test, D_ref, ORIENT_RTOL, ORIENT_ATOL_FRACTION, "diffraction transfer matrix")
    _assert_close(G_test, G_ref, ORIENT_RTOL, ORIENT_ATOL_FRACTION, "force transfer matrix")
    _assert_close(R_test, R_ref, ORIENT_RTOL, ORIENT_ATOL_FRACTION, "radiated wave coefficients")


@pytest.mark.parametrize("X_j, Y_j", [(5.5, 1.3), (-4.0, 3.5), (-5.0, -2.0), (3.0, -4.5),
                                      (6.0, 0.0), (-6.0, 0.0), (0.0, 6.0)])
def test_T_matrix_matches_graf_addition_theorem(X_j, Y_j):
    """The outgoing modes of a source body j, re-expanded with GlobalData's T matrix as
    incident modes about a receiver body i, must equal the exact outgoing modes. Layouts
    cover every quadrant and both axes, so a mirrored angle (sign error) cannot pass."""
    from scipy.special import hankel1, jv
    from src.mshydro.globaldata import GlobalData

    class _Body:  # assemble_global_T_matrix only needs each body's fitting radius
        maximum_radial_distance = 1.0

    k_0, M_T, M_check = 1.0, 25, 5
    X_i, Y_i = 0.0, 0.0
    data = GlobalData(isolatedbody_list=[_Body(), _Body()],
                      X_locations=np.array([X_i, X_j]), Y_locations=np.array([Y_i, Y_j]),
                      wavenumbers=np.array([k_0]), num_bodies=2, truncation_order=M_T)
    data.assemble_global_T_matrix()
    T = data.T_global[0, 1, :, :, 0]  # receiver body 0 (i), source body 1 (j)

    # field point near the receiver, in both local coordinate systems
    r_i, theta_i = 2.7, np.pi / 6
    x, y = X_i + r_i * np.cos(theta_i), Y_i + r_i * np.sin(theta_i)
    r_j, theta_j = np.hypot(x - X_j, y - Y_j), np.arctan2(y - Y_j, x - X_j)

    modes = np.arange(-M_T, M_T + 1)
    incident_i = jv(modes, k_0 * r_i) * np.exp(1j * modes * theta_i)
    exact_j = hankel1(modes, k_0 * r_j) * np.exp(1j * modes * theta_j)
    reexpanded_j = T.T @ incident_i  # outgoing mode n of j = sum_m T[m,n] J_m e^{i m theta_i}

    # compare low-order modes only; truncating the sum at M_T limits the high ones
    keep = slice(M_T - M_check, M_T + M_check + 1)
    np.testing.assert_allclose(reexpanded_j[keep], exact_j[keep], rtol=0,
                               atol=1e-4 * np.abs(exact_j[keep]).max())


def test_axisymmetric_single_direction_matches_many_directions():
    single = _properties(_vertical_cylinder("cylinder"), 1)
    many = _properties(_vertical_cylinder("cylinder"), N_BETA_MANY)

    D_test, D_ref = single.diffraction_transfer_matrix[:, :, 0], many.diffraction_transfer_matrix[:, :, 0]
    G_test, G_ref = single.force_transfer_matrix[:, :, 0], many.force_transfer_matrix[:, :, 0]

    m = [str(v) for v in range(-M, M + 1)]
    dofs = [str(d) for d in many.influenced_dofs]
    _plot_errors(
        [("Diffraction transfer D", _normalised_error(D_test, D_ref), "incident mode n", m, "scattered mode m", m),
         ("Force transfer G", _normalised_error(G_test, G_ref), "incident mode n", m, "DOF", dofs)],
        f"1 incident direction vs {N_BETA_MANY}, heaving vertical cylinder, omega = {OMEGA} rad/s",
        "axisymmetric_D_G_error.png")

    _assert_close(D_test, D_ref, AXISYM_RTOL, AXISYM_ATOL_FRACTION, "diffraction transfer matrix")
    _assert_close(G_test, G_ref, AXISYM_RTOL, AXISYM_ATOL_FRACTION, "force transfer matrix")


def test_compute_all_potentials_matches_capytaine_compute_potential():
    """compute_all_potentials reuses one Green function matrix per frequency. Guard against a
    Capytaine change by comparing with Capytaine's own compute_potential, result by result."""
    from src.mshydro.isolatedbody import IsolatedBodySolver

    hull = cpt.mesh_parallelepiped(size=(4.0, 2.0, 3.0), center=(0.5, 0.3, 0.0),
                                   resolution=(8, 4, 6)).immersed_part()
    fb = cpt.FloatingBody(mesh=hull, lid_mesh=hull.generate_lid(z=-0.05), name="box")
    fb.center_of_mass = np.zeros(3)
    fb.rotation_center = np.zeros(3)
    fb.add_translation_dof(name="Surge")
    fb.add_translation_dof(name="Heave")

    omegas = np.array([0.8, 1.5])
    betas = np.array([0.0, 2.0])
    solver = IsolatedBodySolver(N_theta=20, N_h=15)
    results, _ = solver.solve_LPF_problems_for_unique_body(fb, omegas, betas, water_depth=WATER_DEPTH)
    potentials = solver.compute_all_potentials(fb, results, 20, 15)

    r_0 = solver.get_max_radial_dim(fb.mesh)
    theta, z = np.meshgrid(np.linspace(0, 2 * np.pi, 20), IsolatedBodySolver.compute_z_vals(15, WATER_DEPTH), indexing="ij")
    points = np.column_stack([(r_0 * np.cos(theta)).ravel(), (r_0 * np.sin(theta)).ravel(), z.ravel()])
    assert len(potentials) == len(results) == len(omegas) * (len(betas) + 2)
    for res, phi in zip(results, potentials):
        expected = cpt.BEMSolver().compute_potential(points, res).reshape(20, 15)
        np.testing.assert_allclose(phi, expected, rtol=1e-10, atol=1e-12 * np.abs(expected).max())


@pytest.mark.parametrize("save", [False, True])
def test_compute_isolated_properties_respects_save_flag(save, tmp_path, monkeypatch):
    """A newly generated body is written to the cache only when save_isolatedbodies=True."""
    from src.mshydro.isolatedbody import IsolatedBodySolver
    monkeypatch.chdir(tmp_path)  # the cache folder is relative to the working directory
    solver = IsolatedBodySolver(N_beta=1, N_theta=12, N_h=8, truncation_order=2,
                                use_saved_isolatedbodies=False, save_isolatedbodies=save)
    solver.compute_isolated_properties([_vertical_cylinder("cylinder")], np.array([OMEGA]),
                                       water_depth=WATER_DEPTH)
    cache_files = list((tmp_path / "CACHED_IsolatedBody_Objects").glob("*.joblib"))
    assert len(cache_files) == (1 if save else 0)


def test_assemble_global_D_matrix_zeroes_noise_level_entries():
    """Entries of D below 1e-8 x its largest entry (per body and frequency) are zeroed in D_global,
    and the isolated bodies' own matrices are left untouched."""
    from src.mshydro.globaldata import GlobalData

    K, n_omega = 5, 2
    D = np.zeros((K, K, n_omega), dtype=complex)
    D[:, :, 0] = np.diag([1e-20, 1e-12, 2e-3, 1e-9, 1e-14])  # low frequency: tiny d_0 and noise above it
    D[:, :, 1] = np.diag([0.1, 0.3, 0.5, 0.3, 0.1])

    class _Body:
        diffraction_transfer_matrix = D

    data = GlobalData(isolatedbody_list=[_Body(), _Body()])
    data.assemble_global_D_matrix()
    assert data.D_global.shape == (2, 1, K, K, n_omega)
    np.testing.assert_array_equal(np.diag(data.D_global[0, 0, :, :, 0]), [0, 0, 2e-3, 1e-9, 0])  # threshold 2e-11
    np.testing.assert_array_equal(data.D_global[1, 0, :, :, 1], D[:, :, 1])
    assert D[0, 0, 0] == 1e-20  # original not modified

    data.assemble_global_D_matrix(relative_tolerance=None)
    np.testing.assert_array_equal(data.D_global[0, 0], D)


# Two RM5 flaps in an off-axis layout with different orientations, in oblique waves: the multiple
# scattering result (NMS) must match a full BEM solution of the pair. This exercises Graf's addition
# theorem in T for a direction that is not along an axis, and orient_isolatedbody for a non-axisymmetric
# body, together. With the old sign of T, or with the rotation applied the wrong way, the errors below
# grow to 0.5-34 % (checked when this test was written); with the correct code they are <= 0.2 %.
RM5_PAIR_TOLERANCE = 5e-3  # max |NMS - BEM| / max |BEM| for each coefficient


@pytest.mark.parametrize("X_2, Y_2, rotation_2, beta", [
    (100.0, 100.0, np.pi / 45, 0.0),        # diagonal neighbour, slightly rotated, head-on waves
    (60.0, 30.0, np.pi / 9, np.pi / 8),     # close, partly behind, rotated 20 deg, oblique waves
], ids=["far_diagonal_4deg", "close_oblique_20deg"])
def test_rm5_pair_nms_matches_bem(X_2, Y_2, rotation_2, beta):
    import src.mshydro as msh
    sys.path.insert(0, os.path.join(os.path.dirname(TEST_DIR), "pubs"))
    from WEC_floatingbody_objects import RM5_floatingbody

    cpt.FloatingBody.show = lambda self, *args, **kwargs: None  # the RM5 constructor may try to plot
    base = RM5_floatingbody(mesh_size_factor=0.6)  # coarse mesh: ~860 panels, roll only
    # at this mesh size the automatic lid is empty (3 m thick flap), so add a finer one
    base.lid_mesh = base.mesh.generate_lid(z=-1e-2, faces_max_radius=0.6)

    X = np.array([0.0, X_2])
    Y = np.array([0.0, Y_2])
    gamma = np.array([np.pi / 2, np.pi / 2 + rotation_2])  # pi/2 is the orientation used in the case studies
    omegas = np.array([0.6, 1.0])
    betas = np.array([beta])

    def solve(solver):
        bodies = [base.copy(name=f"floatingbody{i}") for i in range(2)]
        coefficients, _, _ = solver.compute_hydrodynamic_coefficients(bodies, X, Y, gamma, omegas, betas,
                                                                      water_depth=100.0, rho=1025.0, g=9.81)
        return coefficients

    bem = solve(msh.CapytaineSolver())
    nms = solve(msh.InteractionSolver(truncation_order=6, N_beta=16, N_theta=60, N_h=60,
                                      use_saved_isolatedbodies=False, save_isolatedbodies=False))

    names = ["added_mass", "radiation_damping", "excitation_force"]
    errors = {}
    for name in names:
        # DOF names differ between the two solvers but are in the same order, so compare positionally
        test, ref = nms[name].values, bem[name].transpose(*nms[name].dims).values
        errors[name] = np.abs(test - ref).max() / np.abs(ref).max()

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(names, [errors[name] for name in names], color="tab:blue")
    ax.axhline(RM5_PAIR_TOLERANCE, color="tab:red", linestyle="--", label="tolerance")
    ax.set_yscale("log")
    ax.set_ylabel("max |NMS - BEM| / max |BEM|")
    ax.set_title(f"Two RM5: WEC 2 at ({X_2:.0f}, {Y_2:.0f}) m rotated {np.degrees(rotation_2):.0f} deg, "
                 f"beta = {np.degrees(beta):.1f} deg", fontsize=9)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"rm5_pair_nms_vs_bem_{X_2:.0f}_{Y_2:.0f}.png"), dpi=150)
    plt.close(fig)

    for name in names:
        assert errors[name] < RM5_PAIR_TOLERANCE, f"{name}: NMS vs BEM error {errors[name]:.2e}"
