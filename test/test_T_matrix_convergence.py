"""The transformation matrix T (Graf's addition theorem) built by GlobalData.assemble_global_T_matrix converges
to the exact outgoing waves as the truncation order M increases.

T maps the outgoing (scattered or radiated) cylindrical wave modes of a source body j to incident wave modes
about a receiver body i. With the conventions of the code:

    incident modes about body i:  [Psi_I_i]_n  = J_n(k r_i) e^{i n theta_i}
    outgoing modes about body j:  [Psi_DR_j]_m = H_m(k r_j) e^{i m theta_j}
    T_global[i, j][n, m] maps outgoing mode m of body j to incident mode n of body i, so
    Psi_DR_j = T_global[i, j]^T Psi_I_i     at any point closer to body i than L_ij.

The test picks a field point near body i, evaluates the low-order outgoing modes of body j exactly in body j's
coordinates, and compares them with T^T Psi_I evaluated in body i's coordinates, for M = M_CHECK, ..., M_MAX.
Body j is placed in every quadrant and on both axes, since a wrong sign in the angle or in the order of the
Hankel function only shows up for some directions. The error must
  - decrease with every increase in M (the sum over incident modes converges, it does not settle on a wrong value),
  - be below FINAL_TOLERANCE at M_MAX.
The errors are plotted against M and saved to test/figs/T_matrix_convergence.png.

Run with:  python -m pytest test/test_T_matrix_convergence.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.special import hankel1, jv

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(TEST_DIR, "figs")  # every figure made by the tests is saved here
os.makedirs(FIG_DIR, exist_ok=True)
sys.path.insert(0, os.path.dirname(TEST_DIR))
from src.mshydro.globaldata import GlobalData  # noqa: E402

WAVENUMBERS = np.array([0.5, 1.0, 2.0])  # [1/m], assembled together to also check the frequency axis of T_global
M_CHECK = 3                              # outgoing modes -M_CHECK..M_CHECK of body j are checked
M_VALUES = np.arange(M_CHECK, 41)        # truncation orders of T
FINAL_TOLERANCE = 1e-9                   # max relative error at the largest M
R_I, THETA_I = 2.7, np.pi / 6            # field point in body i's coordinates (body i at the origin)

LAYOUTS = {  # location of source body j
    "up-right": (5.5, 1.3),
    "up-left": (-4.0, 3.5),
    "down-left": (-5.0, -2.0),
    "down-right": (3.0, -4.5),
    "+x axis": (6.0, 0.0),
    "-x axis": (-6.0, 0.0),
    "+y axis": (0.0, 6.0),
    "-y axis": (0.0, -6.0),
}


class _Body:  # assemble_global_T_matrix only needs each body's fitting radius
    maximum_radial_distance = 1.0


def _T_from_mshydro(X_j, Y_j, M):
    """T_global[i, j] for receiver body i at the origin and source body j at (X_j, Y_j): (2M+1, 2M+1, N_k)."""
    data = GlobalData(isolatedbody_list=[_Body(), _Body()],
                      X_locations=np.array([0.0, X_j]), Y_locations=np.array([0.0, Y_j]),
                      wavenumbers=WAVENUMBERS, num_bodies=2, truncation_order=M)
    data.assemble_global_T_matrix()
    return data.T_global[0, 1]


def _errors_vs_M(X_j, Y_j):
    """Max relative error over the checked outgoing modes, shape (len(M_VALUES), len(WAVENUMBERS))."""
    assert R_I < np.hypot(X_j, Y_j), "Graf's theorem needs the field point closer to body i than to body j"
    x, y = R_I * np.cos(THETA_I), R_I * np.sin(THETA_I)
    r_j, theta_j = np.hypot(x - X_j, y - Y_j), np.arctan2(y - Y_j, x - X_j)
    m_check = np.arange(-M_CHECK, M_CHECK + 1)

    errors = np.zeros((len(M_VALUES), len(WAVENUMBERS)))
    for i_M, M in enumerate(M_VALUES):
        T = _T_from_mshydro(X_j, Y_j, M)
        n = np.arange(-M, M + 1)
        for i_k, k in enumerate(WAVENUMBERS):
            exact = hankel1(m_check, k * r_j) * np.exp(1j * m_check * theta_j)
            incident = jv(n, k * R_I) * np.exp(1j * n * THETA_I)
            approx = (T[:, :, i_k].T @ incident)[M - M_CHECK:M + M_CHECK + 1]
            errors[i_M, i_k] = np.max(np.abs(approx - exact)) / np.max(np.abs(exact))
    return errors


@pytest.fixture(scope="module")
def errors():
    return {label: _errors_vs_M(*location) for label, location in LAYOUTS.items()}


@pytest.mark.parametrize("layout", LAYOUTS)
def test_T_converges_as_M_increases(errors, layout):
    e = errors[layout]
    assert np.all(np.isfinite(e))
    for i_k, k in enumerate(WAVENUMBERS):
        increases = np.flatnonzero(np.diff(e[:, i_k]) > 0)
        assert increases.size == 0, (f"k = {k}: error grows from M = {M_VALUES[increases[0]]} "
                                     f"to M = {M_VALUES[increases[0] + 1]}: {e[:, i_k]}")
        assert e[-1, i_k] < FINAL_TOLERANCE, f"k = {k}: error {e[-1, i_k]:.1e} at M = {M_VALUES[-1]}"


def test_T_is_transposed_graf_matrix():
    """At a fixed M, T_global[i, j] equals the transpose of the paper's T_ij in its corrected form,
    [T_ij]_mn = H_{m-n}(k L_ij) e^{i(m-n) alpha_ij}, alpha_ij = atan2(Y_i - Y_j, X_i - X_j)."""
    M = 6
    m = np.arange(-M, M + 1)[:, None]
    n = np.arange(-M, M + 1)[None, :]
    for X_j, Y_j in LAYOUTS.values():
        T = _T_from_mshydro(X_j, Y_j, M)
        L, alpha = np.hypot(X_j, Y_j), np.arctan2(-Y_j, -X_j)
        for i_k, k in enumerate(WAVENUMBERS):
            reference = hankel1(m - n, k * L) * np.exp(1j * (m - n) * alpha)
            np.testing.assert_allclose(T[:, :, i_k], reference.T, rtol=1e-12, atol=0)


def test_plot_T_convergence(errors):
    fig, axes = plt.subplots(1, len(WAVENUMBERS), figsize=(4.5 * len(WAVENUMBERS), 4), sharey=True,
                             layout="constrained")
    for i_k, (ax, k) in enumerate(zip(axes, WAVENUMBERS)):
        for label, e in errors.items():
            ax.semilogy(M_VALUES, e[:, i_k], marker="o", markersize=3, label=label)
        ax.axhline(FINAL_TOLERANCE, color="k", linestyle="--", linewidth=1)
        ax.set_title(f"k = {k} 1/m")
        ax.set_xlabel("truncation order M")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel(f"max relative error, modes |m| <= {M_CHECK}")
    axes[-1].legend(title="body j", fontsize=8)
    fig.suptitle(f"Convergence of $T^T \\Psi_I$ to the outgoing waves of body j (field point r_i = {R_I} m)")
    path = os.path.join(FIG_DIR, "T_matrix_convergence.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    assert os.path.getsize(path) > 0
