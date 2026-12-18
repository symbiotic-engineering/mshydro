"""The isolated body properties (the fit of each body's diffracted and radiated waves on a cylinder around it)
converge as the fitting settings are refined, and so do the hydrodynamic coefficients of an array built from them.

Each setting is refined on its own, with the others at their converged values, and compared with a converged
reference run of the same NMS solver (not with BEM: against BEM the differences stop decreasing at the level of
the evanescent waves that NMS leaves out, which hides the convergence of the fit):

    truncation order M                   (N_beta = 2M + 3 so the fit is always determined)
    points on the cylinder N_theta = N_h
    incident wave directions N_beta      (the fit is underdetermined, and wrong, below 2M + 1)

The body is a horizontal cylinder (not axisymmetric) in surge, heave and pitch; the array is two of them, the
second rotated, in two wave directions. The differences are plotted in test/figs/isolatedbody_convergence.png.

Run with:  python -m pytest test/test_isolatedbody_convergence.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from helpers import COEFFICIENTS, FIG_DIR, horizontal_cylinder, nms_solver, relative_errors, solve

X, Y, GAMMA = [0.0, 35.0], [0.0, 15.0], [0.0, 0.3]
BETAS = [0.0, np.pi / 3]
M_REF, N_BETA_REF, N_THETA_REF = 10, 25, 100

SWEEPS = {  # setting -> (values, solver settings for each value, reference solver settings)
    "M": ([1, 2, 3, 4, 6, 8],
          lambda M: dict(M=M, N_beta=2 * M + 3, N_theta=N_THETA_REF),
          dict(M=M_REF, N_beta=N_BETA_REF, N_theta=N_THETA_REF)),
    "N_theta = N_h": ([8, 12, 20, 35, 60],
                      lambda N: dict(M=M_REF, N_beta=N_BETA_REF, N_theta=N),
                      dict(M=M_REF, N_beta=N_BETA_REF, N_theta=N_THETA_REF)),
    "N_beta (M = 6)": ([5, 9, 13, 17, 25],
                       lambda N_beta: dict(M=6, N_beta=N_beta, N_theta=N_THETA_REF),
                       dict(M=6, N_beta=41, N_theta=N_THETA_REF)),
}
# max difference from the reference allowed at the finest value of each setting (about 10x what was found)
FINEST_TOLERANCE = {"M": 1e-9, "N_theta = N_h": 2e-3, "N_beta (M = 6)": 1e-11}


@pytest.fixture(scope="module")
def differences():
    """setting -> array (len(values), len(COEFFICIENTS)) of max |coefficient - reference| / max |reference|"""
    body = horizontal_cylinder(("Surge", "Heave", "Pitch"))
    result = {}
    for setting, (values, settings_for, reference_settings) in SWEEPS.items():
        reference = solve(nms_solver(**reference_settings), [body, body], X, Y, GAMMA, BETAS)
        result[setting] = np.array([
            [relative_errors(solve(nms_solver(**settings_for(value)), [body, body], X, Y, GAMMA, BETAS),
                             reference)[name] for name in COEFFICIENTS]
            for value in values])
    return result


@pytest.mark.parametrize("setting", ["M", "N_theta = N_h"])
def test_coefficients_converge(differences, setting):
    d = differences[setting]
    values = SWEEPS[setting][0]
    for i_name, name in enumerate(COEFFICIENTS):
        increases = np.flatnonzero(np.diff(d[:, i_name]) > 0)
        assert increases.size == 0, (f"{name}: difference grows from {setting} = {values[increases[0]]} to "
                                     f"{values[increases[0] + 1]}: {d[:, i_name]}")
        assert d[-1, i_name] < FINEST_TOLERANCE[setting], f"{name}: {d[-1, i_name]:.1e} at {setting} = {values[-1]}"


def test_N_beta_needs_2M_plus_1_directions(differences):
    setting = "N_beta (M = 6)"
    d = differences[setting]
    N_betas = np.array(SWEEPS[setting][0])
    M = 6
    assert np.all(d[N_betas < 2 * M + 1 - 4] > 1e-1), "too few directions should give a wrong fit"
    assert np.all(d[N_betas >= 2 * M + 1] < 1e-6), "2M + 1 directions or more should give the converged fit"
    assert np.all(d[-1] < FINEST_TOLERANCE[setting])


def test_plot_isolatedbody_convergence(differences):
    fig, axes = plt.subplots(1, len(SWEEPS), figsize=(4.5 * len(SWEEPS), 4), sharey=True, layout="constrained")
    for ax, (setting, d) in zip(axes, differences.items()):
        for i_name, name in enumerate(COEFFICIENTS):
            ax.semilogy(SWEEPS[setting][0], d[:, i_name], marker="o", label=name.replace("_", " "))
        ax.set_xlabel(setting)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("max |coefficient - reference| / max |reference|")
    axes[0].legend(fontsize=8)
    fig.suptitle("Convergence of NMS with the isolated body fitting settings (2 horizontal cylinders)")
    path = os.path.join(FIG_DIR, "isolatedbody_convergence.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    assert os.path.getsize(path) > 0
