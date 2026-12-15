"""Generate the isolated body properties of each WEC, and save how long it took.

The properties are saved in CACHED_IsolatedBody_Objects, where generate_data.py and the notebooks load
them from. Each WEC is solved num_warmup_reps + num_reps times and every runtime is saved in the data
folder; accuracy_runtime_vs_num_WECs_and_sep_dis.ipynb loads them and prints the averages.

Run from the pubs folder:  python -u generate_isolated_body_properties.py
"""
import sys
sys.path.append("..")
import src.mshydro as msh
import case_study_parameters as params
import case_study_functions as functs

# WECs to generate ('RM3', 'RM5', 'CorPower')
list_of_WEC_types = ['RM3', 'RM5']

# Number of timed repetitions, and warm-up repetitions run before them (the first Capytaine run is
# slower). All runtimes are saved, warm-up first; the notebook leaves the warm-up out of the average.
num_reps = 5
num_warmup_reps = 1

show_WEC_mesh = False


def generate_and_save_isolated_body_properties(WEC_type, num_reps, num_warmup_reps=1, show_WEC_mesh=False):
    """Solve, time and cache the isolated body properties of one WEC for all frequencies in params.omegas.

    The runtime covers the whole calculation (BEM solve, potentials, fitted wave coefficients, D and G)
    but not generating the mesh."""
    WEC_floatingbody, mesh_size_factor, N_th, N_beta, M = params.get_convergence_params(WEC_type)

    # Generate FloatingBody object
    floatingbody = WEC_floatingbody(mesh_size_factor=mesh_size_factor, rho=params.rho, g=params.g)
    if show_WEC_mesh:
        floatingbody.show_matplotlib()

    isolatedbodysolver = msh.IsolatedBodySolver(N_beta=N_beta,
                                                N_theta=N_th,
                                                N_h=N_th,
                                                truncation_order=M,
                                                use_saved_isolatedbodies=False,  # always recompute, so it is timed
                                                save_isolatedbodies=True,
                                                z_axisymmetry=(N_beta == 1))

    file_name = functs.isolated_body_runtimes_file_name(WEC_type, num_reps, num_warmup_reps)
    total_reps = num_warmup_reps + num_reps
    for rep in range(total_reps):
        with isolatedbodysolver.tracker.monitor(functs.isolated_body_runtime_label):
            isolatedbody_list = isolatedbodysolver.compute_isolated_properties([floatingbody],
                                                                               params.omegas,
                                                                               water_depth=params.h,
                                                                               rho=params.rho,
                                                                               g=params.g)
        runtimes = isolatedbodysolver.tracker.runtimes
        print(f"{WEC_type} repetition {rep + 1} of {total_reps}: {runtimes[functs.isolated_body_runtime_label][-1]:.1f} s")
        functs.save_isolated_body_runtimes(file_name, runtimes, num_warmup_reps)  # saved after every repetition

    print(f"Saved runtimes to {file_name}")
    return isolatedbody_list


if __name__ == "__main__":
    for WEC_type in list_of_WEC_types:
        generate_and_save_isolated_body_properties(WEC_type, num_reps, num_warmup_reps, show_WEC_mesh)
    print("Done")
