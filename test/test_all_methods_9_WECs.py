"""Every method in the method-selection diagram, used to model a 3 by 3 array of WECs 500 m apart
at the 20 wave frequencies of the case studies in pubs.

    UA, and NMS or IMS with every combination of the plane wave approximation (PWA),
    interaction distance cut-off (IDCA, 600 m) and many-body expansion (MBEA, pairs): 17 methods.

Besides running, each method must be consistent with the others:
  - iterative (IMS) and noniterative (NMS) versions of a method agree, since they solve the same equations
  - PWA and MBEA stay close to the same method without that approximation, and IDCA stays close to NMS
  - each approximation changes the result (so its setting is really used)
  - UA has no interaction between WECs

The WEC is a heaving cylinder with a coarse mesh, so the single-body BEM solve is quick.

The hydrodynamic coefficients of all methods are plotted with pubs/case_study_functions.py and saved in
test/figs (Added_Mass, Radiation_Damping, Real_ and Imag_Excitation_Force, all ending in _all_methods_9_WECs.png).
Errors_all_methods_9_WECs.png shows the mean NRMSE of the coefficients and the percent error in power of each
method relative to NMS, with the same definitions as in pubs (sea state 0, passive controller).
Computation_Times_all_methods_9_WECs.png compares the median computation time of each method, split into stages.

Run with:  python -m pytest test/test_all_methods_9_WECs.py
"""
import itertools
import logging
import os
import shutil
import sys
from pathlib import Path

import capytaine as cpt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(TEST_DIR)
FIG_DIR = os.path.join(TEST_DIR, "figs")  # every figure made by the tests is saved here
os.makedirs(FIG_DIR, exist_ok=True)
sys.path.insert(0, os.path.join(ROOT_DIR, "pubs"))
sys.path.insert(0, ROOT_DIR)
from src.mshydro import InteractionSolver  # noqa: E402
with plt.rc_context():  # importing the pubs code changes the fonts: keep that out of the other tests' figures
    import case_study_functions as functs  # noqa: E402
    import case_study_parameters as params  # noqa: E402
    PUBS_STYLE = {key: plt.rcParams[key] for key in ("font.family", "mathtext.fontset")}
from plot_info import color_list, colors, marker_list, plot_info_per_method  # noqa: E402

logging.getLogger("capytaine").setLevel(logging.ERROR)

N_WECS = 9
N_ROWS = 3
SEP_DIS = 500.0           # [m]
CUT_OFF_DISTANCE = 600.0  # [m] keeps nearest neighbours (500 m) but not diagonal ones (707 m)
MBE_MAX_ORDER = 2
IMS_PERCENT_CONVERGENCE = 1e-1  # [%] IMS stops when an order of scattering changes the waves by less than this
OMEGAS = params.omegas    # [rad/s] same 20 frequencies as the case studies
BETAS = params.betas      # [rad]
SEA_STATE_INDEX = 0
CONTROLLER = "passive"
FIGURE_LABEL = "all_methods_9_WECs"
NUM_TIMED_REPS = 5  # each method is also run once before, untimed (warm-up)
# InteractionSolver runtime labels -> names in the figure
STAGES = {"solve all isolated body problems": "Load isolated bodies",
          "assemble global data": "Assemble global data",
          "solve all interaction problems": "Solve interaction problems",
          "assemble hydrodynamic coefficients": "Assemble coefficients"}
COEFFICIENTS = ("added_mass", "radiation_damping", "excitation_force")

# Largest allowed difference, normalised by the largest entry of the reference. IMS_TOL is the convergence
# tolerance itself (1e-5 found when the test was written); the others are about twice the differences
# found (PWA 4e-5, MBEA 2e-2, IDCA 1e-1).
IMS_TOL = IMS_PERCENT_CONVERGENCE / 100
PWA_TOL = 1e-4
MBEA_TOL = 5e-2
IDCA_TOL = 0.2


def _name(scheme, PWA, IDCA, MBEA):
    return "+".join([scheme] + [label for label, used in (("PWA", PWA), ("IDCA", IDCA), ("MBEA", MBEA)) if used])


# name -> InteractionSolver settings
METHODS = {"UA": dict(multiple_scattering_method="iterative", maximum_scattering_order=0, cut_off_distance=1e-3)}
for scheme, PWA, IDCA, MBEA in itertools.product(("NMS", "IMS"), (False, True), (False, True), (False, True)):
    METHODS[_name(scheme, PWA, IDCA, MBEA)] = dict(
        multiple_scattering_method="noniterative" if scheme == "NMS" else "iterative",
        maximum_scattering_order=100,
        percent_convergence_between_iterations=IMS_PERCENT_CONVERGENCE,
        waveform="plane" if PWA else "cylindrical",
        cut_off_distance=CUT_OFF_DISTANCE if IDCA else None,
        MBE_max_order=MBE_MAX_ORDER if MBEA else None)


@pytest.fixture(scope="module")
def solve(tmp_path_factory):
    """Function returning one output of a method: its hydrodynamic "coefficients", the total average "power" of
    the array [W] or its "runtimes" [s]. The calculations are only done the first time a method is requested."""
    mesh = cpt.mesh_vertical_cylinder(length=8.0, radius=5.0, center=(0, 0, 0), resolution=(4, 24, 6), name="cylinder")
    body = cpt.FloatingBody(mesh=mesh, name="cylinder").immersed_part()
    body.center_of_mass = np.zeros(3)
    body.rotation_center = np.zeros(3)
    body.add_translation_dof(name="Heave")
    body.hydrostatics = body.compute_hydrostatics(rho=params.rho, g=params.g)
    body.hydrostatics["inertia"] = body.hydrostatics["disp_mass"]  # as for the RM3 in pubs
    bodies = [body.copy(name=f"WEC{i}") for i in range(N_WECS)]
    X, Y = functs.generate_grid(SEP_DIS, N_WECS, N_ROWS)
    results = {}

    def _solve(method, output="coefficients"):
        if method not in results:
            solver = InteractionSolver(truncation_order=4, N_beta=1, N_theta=40, N_h=40, z_axisymmetry=True,
                                       use_saved_isolatedbodies=True, save_isolatedbodies=True, **METHODS[method])
            _, total_power, coefficients, _, _ = functs.compute_power(
                solver, X, Y, np.zeros(N_WECS), bodies, params.sea_states[SEA_STATE_INDEX], CONTROLLER,
                num_reps=1 + NUM_TIMED_REPS)
            results[method] = {"coefficients": coefficients, "power": total_power,
                               "runtimes": {label: np.array(times[1:]) for label, times in solver.runtimes.items()}}
        return results[method][output]

    # The isolated body cache and the random phases are read from and written to the working directory:
    # use a temporary one
    start_dir = os.getcwd()
    work_dir = tmp_path_factory.mktemp("all_methods")
    shutil.copy(os.path.join(ROOT_DIR, "pubs", "random_phases.npy"), work_dir)
    os.chdir(work_dir)
    yield _solve
    os.chdir(start_dir)


def _difference(coefficients, reference):
    return max(np.abs(coefficients[name].values - reference[name].values).max() / np.abs(reference[name].values).max()
               for name in COEFFICIENTS)


def test_all_methods_are_covered():
    assert len(METHODS) == 17


@pytest.mark.parametrize("method", METHODS)
def test_method_models_9_WECs(solve, method):
    coefficients = solve(method)
    assert coefficients.added_mass.shape == (len(OMEGAS), N_WECS, N_WECS)
    assert coefficients.radiation_damping.shape == (len(OMEGAS), N_WECS, N_WECS)
    assert coefficients.excitation_force.shape == (len(OMEGAS), len(BETAS), N_WECS)
    for name in COEFFICIENTS:
        assert np.all(np.isfinite(coefficients[name].values)), name
    # every WEC is excited and damps its own motion
    assert np.all(np.abs(coefficients.excitation_force.values) > 0)
    assert np.all(np.diagonal(coefficients.radiation_damping.values, axis1=1, axis2=2) > 0)


@pytest.mark.parametrize("method", [m for m in METHODS if m.startswith("IMS")])
def test_iterative_matches_noniterative(solve, method):
    assert _difference(solve(method), solve(method.replace("IMS", "NMS"))) < IMS_TOL


@pytest.mark.parametrize("method, approximation, tolerance", [
    (method, approximation, tolerance)
    for method in METHODS
    for approximation, tolerance in (("PWA", PWA_TOL), ("IDCA", IDCA_TOL), ("MBEA", MBEA_TOL))
    if approximation in method.split("+")])
def test_approximation_is_close_but_not_identical(solve, method, approximation, tolerance):
    without = method.replace("+" + approximation, "")
    difference = _difference(solve(method), solve(without))
    assert difference < tolerance
    assert difference > 1e-9, f"{approximation} had no effect"


def test_UA_has_no_interaction(solve):
    coefficients = solve("UA")
    off_diagonal = ~np.eye(N_WECS, dtype=bool)
    for name in ("added_mass", "radiation_damping"):
        values = coefficients[name].values
        assert np.all(values[:, off_diagonal] == 0)
        own = np.diagonal(values, axis1=1, axis2=2)
        np.testing.assert_allclose(own, own[:, :1]*np.ones(N_WECS), rtol=1e-12)  # identical WECs
    # the incident wave only changes phase from WEC to WEC
    amplitude = np.abs(coefficients.excitation_force.values)
    np.testing.assert_allclose(amplitude, amplitude[:, :, :1]*np.ones(N_WECS), rtol=1e-12)
    # and the methods with interactions do differ from it
    assert _difference(coefficients, solve("NMS")) > 1e-3


def test_plot_hydrodynamic_coefficients(solve, monkeypatch):
    methods = list(METHODS)
    # pubs/plot_info.py only has styles for the methods used in the paper: give the others one
    for i, method in enumerate(methods):
        if method not in functs.plot_info_per_method:
            monkeypatch.setitem(functs.plot_info_per_method, method,
                                {"marker": marker_list[(i + i//len(color_list)) % len(marker_list)],
                                 "color": color_list[i % len(color_list)]})
    styles = {(functs.plot_info_per_method[m]["marker"], functs.plot_info_per_method[m]["color"]) for m in methods}
    assert len(styles) == len(methods)  # no two methods look the same
    monkeypatch.setattr(functs, "save_folder", Path(FIG_DIR))
    names = [f"{quantity}_{FIGURE_LABEL}.png" for quantity in
             ("Added_Mass", "Radiation_Damping", "Real_Excitation_Force", "Imag_Excitation_Force")]
    for name in names:
        (Path(FIG_DIR) / name).unlink(missing_ok=True)
    with plt.rc_context(PUBS_STYLE):
        functs.plot_hydrodynamic_coefficients(methods, [solve(method) for method in methods],
                                              save_figs=True, save_figs_label=FIGURE_LABEL,
                                              save_format="png", save_dpi=100)
    plt.close("all")
    for name in names:
        assert (Path(FIG_DIR) / name).stat().st_size > 0


@plt.rc_context(PUBS_STYLE)
def test_plot_errors(solve):
    """Mean NRMSE of the hydrodynamic coefficients and percent error in power, relative to NMS."""
    methods = list(METHODS)
    coefficient_errors = functs.compute_hydrodynamic_coefficient_error(methods, [solve(m) for m in methods], "NMS")
    power_errors = functs.compute_power_error(methods, [solve(m, "power") for m in methods], "NMS")
    approximate = [m for m in methods if m != "NMS"]
    mean_NRMSEs = [np.mean(list(coefficient_errors[m].values())) for m in approximate]
    percent_power_errors = [power_errors[m] for m in approximate]
    assert np.all(np.isfinite(mean_NRMSEs + percent_power_errors))

    fig, axes = plt.subplots(1, 2, figsize=(11, 6), sharey=True, layout="constrained")
    rows = np.arange(len(approximate))
    for ax, errors, label in zip(axes, (mean_NRMSEs, percent_power_errors), ("Mean NRMSE [%]", "Percent error in power [%]")):
        for scheme in ("UA", "NMS", "IMS"):
            in_scheme = [i for i, m in enumerate(approximate) if m.split("+")[0] == scheme]
            style = plot_info_per_method[scheme]
            ax.plot(np.array(errors)[in_scheme], rows[in_scheme], linestyle="", marker=style["marker"], markersize=9,
                    color=style["color"], label={"UA": "Uncoupled", "NMS": "Noniterative", "IMS": "Iterative"}[scheme])
        for row, error in zip(rows, errors):
            ax.annotate(f"{error:.2g}", (error, row), xytext=(9, 0), textcoords="offset points", va="center", fontsize=11)
        ax.set_xscale("log")
        ax.set_xlim(min(errors)/3, max(errors)*6)  # room for the value labels
        ax.set_xlabel(label, fontsize=14)
        ax.grid(True, linestyle="-", alpha=0.3)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(rows, approximate, fontsize=12)
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=3, frameon=False, fontsize=12)
    path = Path(FIG_DIR) / f"Errors_{FIGURE_LABEL}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    assert path.stat().st_size > 0


@plt.rc_context(PUBS_STYLE)
def test_plot_computation_times(solve):
    """Median computation time of each method, split into stages. Only checks that every stage was timed:
    the times depend on the computer, so no method is required to be faster than another."""
    methods = list(METHODS)
    total_label = "compute hydrodynamic coefficients"
    for method in methods:
        for label in (total_label, *STAGES):
            times = solve(method, "runtimes")[label]
            assert len(times) == NUM_TIMED_REPS and np.all(times > 0)

    # Show the run with the median total time, so that its stages add up to the labelled total
    totals = {method: solve(method, "runtimes")[total_label] for method in methods}
    median_run = {method: np.argsort(times)[NUM_TIMED_REPS//2] for method, times in totals.items()}

    fig, ax = plt.subplots(figsize=(11, 6.5), layout="constrained")
    rows = np.arange(len(methods))
    left = np.zeros(len(methods))
    for (label, name), color in zip(STAGES.items(), ("medium_gray", "orange", "blue", "green")):
        times = np.array([solve(method, "runtimes")[label][median_run[method]] for method in methods])
        ax.barh(rows, times, left=left, height=0.65, color=colors[color], edgecolor="white", label=name)
        left += times
    for row, end, method in zip(rows, left, methods):
        ax.annotate(f"{totals[method][median_run[method]]:.2f}", (end, row), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=11)
    ax.set_yticks(rows, methods, fontsize=12)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.1*max(left))
    ax.set_xlabel(f"Computation time [s] (median of {NUM_TIMED_REPS} runs)", fontsize=14)
    ax.grid(True, axis="x", linestyle="-", alpha=0.3)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.legend(loc="outside upper center", ncols=len(STAGES), frameon=False, fontsize=12)
    path = Path(FIG_DIR) / f"Computation_Times_{FIGURE_LABEL}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    assert path.stat().st_size > 0
