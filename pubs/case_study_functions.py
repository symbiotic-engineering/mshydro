import numpy as np
import capytaine as cpt
import matplotlib.pyplot as plt
import gmsh, pygmsh
from capytaine.io.meshio import load_from_meshio
import xarray as xr
import sys
sys.path.append("..")
from src.mshydro.defaultvalues import _default_environment_settings
from WEC_floatingbody_objects import RM3_floatingbody, RM5_floatingbody, CorPower_floatingbody
from plot_info import colors, marker_list, color_list, plot_info_per_method
import src.mshydro as msh
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'
import case_study_parameters as params
import scipy as scipy
from pathlib import Path
import h5py


save_folder = Path("figs")

def save_dict_to_hdf5(dic, filename):
    with h5py.File(filename, "w") as h5file:
        recursively_save_dict_to_group(h5file, "/", dic)


def recursively_save_dict_to_group(h5file, path, dic):
    for key, value in dic.items():
        key_str = str(key)
        item_path = f"{path}/{key_str}"
        if isinstance(value, dict):
            recursively_save_dict_to_group(h5file, item_path, value)
        else:
            h5file.create_dataset(item_path, data=value)


def load_hdf5_to_dict(filename):
    with h5py.File(filename, "r") as h5file:
        return recursively_load_dict_from_group(h5file, "/")


def recursively_load_dict_from_group(h5file, path):
    result = {}
    for key, item in h5file[path].items():
        if isinstance(item, h5py.Group):
            result[key] = recursively_load_dict_from_group(
                h5file, f"{path}/{key}"
            )
        else:
            result[key] = item[()]  # Convert dataset back to numpy array
    return result



def Bretschneider_spectrum_fun(omegas, parameters):
    T_p = parameters["T_p"]
    H_s = parameters["H_s"] 
    omega_p = (2*np.pi) / T_p
    frac1 = (5/16)
    frac2 = (omega_p**4)/(omegas**5)
    fracexp = (-5*omega_p**4)/(4*omegas**4)
    S_vec = frac1 * frac2 * H_s**2 * np.exp(fracexp)
    return S_vec

def generate_spectrum(spectrum_fun,
                      spectrum_parameters,
                      omega_0,
                      N_omega,
                      show_spectrum):
    omega_end = omega_0 + (N_omega * omega_0)
    omegas = np.arange(omega_0, omega_end,omega_0) 
    S_vec = spectrum_fun(omegas, spectrum_parameters)
    if show_spectrum:
        omegas_fine = np.linspace(np.min(omegas)*0.1,np.max(omegas), 1000)
        S_vec_fine = spectrum_fun(omegas_fine, spectrum_parameters)

        fig, ax = plt.subplots(figsize=(5, 4), layout='constrained')
        ax.plot(omegas_fine,
            S_vec_fine,
            marker='',
            linestyle='-',
            linewidth=2,
            color=colors["royal_blue"],
            label="Spectrum")
        ax.plot(omegas,
            S_vec,
            marker='o',
            markersize=5,
            linestyle='',
            color=colors["pure_black"],
            label="Points Sampled")
        if spectrum_fun is Bretschneider_spectrum_fun:
            title_string = "Bretschneider Spectrum"
            T_p = spectrum_parameters["T_p"]
            omega_p = (2*np.pi) / T_p
            ax.axvline(x=omega_p, color=colors['medium_gray'], linestyle='--', linewidth=1.5, label=f'Peak Frequency \n $\omega_\mathrm{{p}}={np.round(omega_p,2)}$ rad/s')
        
        ax.set_xlabel("Frequency $\omega$ [rad/s]",fontsize=12)
        ax.set_ylabel("Power Spectral Density $S(\omega)$ [m$^2$/s]",fontsize=12)
        ax.set_xlim([np.min(omegas_fine), np.max(omegas_fine)])
        ax.set_ylim([0, 1.1*np.max(S_vec_fine)])
        ax.legend(fontsize=10, frameon=False, loc="best")
        ax.set_title(title_string,fontsize=12)
        save_path = save_folder / "Bretschneider_Spectrum.pdf"
        fig.savefig(save_path, format='pdf', dpi=300, bbox_inches='tight')


    return omegas, S_vec

def generate_wave_amplitudes(S_vec,omegas):
    omega_0 = np.abs(omegas[1]-omegas[0])
    a_vec = np.sqrt(2*S_vec*omega_0)
    return a_vec

def generate_random_phase(num_phases, save, reuse):
    if reuse:
        random_phases = np.load('random_phases.npy')
    else:
        random_phases = np.random.uniform(0, 2 * np.pi, num_phases)
    if save:
        np.save('random_phases.npy', random_phases)
    return random_phases

def intrinsic_impedance(omega, M_mat, A_mat, B_mat, C_mat):
    Z_mat = (1/(1j*omega)) * (-omega**2 * (M_mat + A_mat) + 1j*omega*B_mat + C_mat)
    return Z_mat

def optimal_pto_impedance(Z_mat, A_iso, B_iso, M_mat, C_mat, omega_dom, max_idx, controller):

    if controller=="complex conjugate":
        Z_pto_mat = np.conj(Z_mat)

    elif controller=="passive":
        Z_pto_mat = np.zeros_like(Z_mat,dtype=complex)
        # print(f"B_iso: {B_iso}")
        # print(f"M_mat: {M_mat}")
        for i in range(len(Z_mat[:,0])):
            B_pto = np.sqrt(B_iso[i][i,0,max_idx]**2 + (omega_dom*(M_mat[i,i] + A_iso[i][i,0,max_idx])-C_mat[i,i]/omega_dom)**2)
            Z_pto_mat[i,i] = B_pto    
    return Z_pto_mat

def optimal_WEC_velocity(Z_mat,Z_pto_mat,f_hat_ex_vec,a_n,psi_n):
    v_hat_vec = np.linalg.inv(Z_mat+Z_pto_mat) @ (a_n * f_hat_ex_vec * np.exp(1j*psi_n))
    return v_hat_vec

def optimal_average_mechanical_power(Z_pto_mat, v_hat_vec):
    p_bar_vec = (1/2) * np.real(Z_pto_mat) @ np.abs(v_hat_vec)**2
    return p_bar_vec

def compute_all_average_mechanical_powers(omegas,
                                           a_vec,
                                           psi_vec,
                                           M_mat,
                                           C_mat,
                                           A_array,
                                           B_array,
                                           f_hat_ex_array,
                                           A_iso,
                                           B_iso,
                                           omega_dominant,
                                           max_idx,
                                           controller="passive"):


    
    Q = len(M_mat[:,0])
    N_omega = len(omegas)
    P_bar_mat = np.zeros((Q,N_omega))
    
    
    for n, omega in enumerate(omegas):
        a_n = a_vec[n]
        psi_n = psi_vec[n]
        A_mat = A_array[n,:,:].T
        B_mat = B_array[n,:,:].T
        f_hat_ex_vec = f_hat_ex_array[n,0,:]

        A_mat = A_mat.reshape((Q, Q))
        B_mat = B_mat.reshape((Q, Q))

        Z_mat = intrinsic_impedance(omega, M_mat, A_mat, B_mat, C_mat)
        Z_pto_mat = optimal_pto_impedance(Z_mat, A_iso, B_iso, M_mat, C_mat, omega_dominant, max_idx, controller)
        v_hat_vec = optimal_WEC_velocity(Z_mat,Z_pto_mat,f_hat_ex_vec,a_n,psi_n)
        p_bar_vec = optimal_average_mechanical_power(Z_pto_mat, v_hat_vec)
        P_bar_mat[:,n] = p_bar_vec
    
    p_bar_total = np.sum(P_bar_mat)

    return P_bar_mat, p_bar_total


# Main compute function
def compute_power(hydrodynamic_solver,
                  X_vec,
                  Y_vec,
                  gamma_vec,
                  floatingbody_list,
                  sea_state_parameters,
                  controller,
                  num_reps,
                  omega_0=params.omega_0,
                  N_omega=params.N_omega,
                  betas=params.betas,
                  g=params.g,
                  h=params.h,
                  rho=params.rho): 
    
    omegas, S_vec = generate_spectrum(
                      spectrum_fun=Bretschneider_spectrum_fun,
                      spectrum_parameters=sea_state_parameters,
                      omega_0=omega_0,
                      N_omega=N_omega,
                      show_spectrum=False)
    
    a_vec = generate_wave_amplitudes(S_vec,omegas)

    # Index that largest amplitude occurs
    max_idx = np.array(a_vec).argmax()
    omega_dominant = omegas[max_idx]

    psi_vec = generate_random_phase(N_omega, save=True, reuse=True)

    # all runtimes tracked in hydrodynamic_solver
    for rep in range(num_reps):
        hydrodynamic_coefficients, globaldata, results = hydrodynamic_solver.compute_hydrodynamic_coefficients(floatingbody_list, X_vec, Y_vec, gamma_vec, omegas, betas, water_depth=h, rho=rho, g=g)



    cpt_solver = msh.CapytaineSolver()
    stiffness_list, displaced_mass_list = cpt_solver.compute_hydrostatics(floatingbody_list,
                                rho=rho,
                                g=g)

    stiffness_list_diag = [stiffness.values for stiffness in stiffness_list]
    C_mat = scipy.linalg.block_diag(*stiffness_list_diag)
    M_mat = scipy.linalg.block_diag(*displaced_mass_list) # assuming heave only
    A_array = hydrodynamic_coefficients.added_mass.values 
    B_array = hydrodynamic_coefficients.radiation_damping.values
    f_hat_ex_array = hydrodynamic_coefficients.excitation_force.values

    # print(f"globaldata: {globaldata}")
    # print(f"globaldata.A_global: {globaldata.A_global}")

    # Isolated radiation coeffs
    if globaldata is not None:
        A_iso = globaldata.A_global
        B_iso = globaldata.B_global
    else:
        hydrodynamic_solver_temp = msh.InteractionSolver() # use default NMS, but only use isolated A and B. Note, should not use if timing BEM.
        _, globaldata_temp, _ = hydrodynamic_solver_temp.compute_hydrodynamic_coefficients(floatingbody_list, X_vec, Y_vec, gamma_vec, omegas, betas, water_depth=h, rho=rho, g=g)   
        A_iso = globaldata_temp.A_global
        B_iso = globaldata_temp.B_global


    P_bar_mat, p_bar_total = compute_all_average_mechanical_powers(omegas,
                                           a_vec,
                                           psi_vec,
                                           M_mat,
                                           C_mat,
                                           A_array,
                                           B_array,
                                           f_hat_ex_array,
                                           A_iso,
                                           B_iso,
                                           omega_dominant,
                                           max_idx,
                                           controller=controller)

    return P_bar_mat, p_bar_total, hydrodynamic_coefficients, hydrodynamic_solver, results  






def generate_grid(sep_dis, N_WECs, N_rows, floatingbody_list=None, show_plot=False):

    N_columns = np.ceil(N_WECs/N_rows)
    x_vals = np.arange(0,N_columns) * sep_dis
    y_vals = np.arange(0,N_rows) * sep_dis
    X_grid, Y_grid = np.meshgrid(x_vals,y_vals)
    X_vals = X_grid.T.flatten()[:N_WECs]
    Y_vals = Y_grid.T.flatten()[:N_WECs]
    if show_plot:
        if floatingbody_list is not None:
            rad_list = []
            for floatingbody in floatingbody_list:
                vert_mat = floatingbody.mesh.vertices
                radial_dis_list = []
                for i in range(len(vert_mat[:,0])):
                    vec = vert_mat[i,0:2]
                    radial_dis_list.append(np.linalg.norm(vec))
                rad_list.append(np.max(radial_dis_list))
        else:
            rad_list = np.ones(N_WECs)*sep_dis/5

        fig, ax = plt.subplots(figsize=(5, 4), layout='constrained')
        for i in range(N_WECs):
            circle = plt.Circle((X_vals[i],Y_vals[i]), rad_list[i], color=colors["pure_black"], fill=False, linewidth=2)
            ax.add_patch(circle)
            ax.set_aspect('equal', adjustable='datalim')    
            ax.autoscale_view()
            ax.set_xlabel("$X$ distance [m]",fontsize=20)
            ax.set_ylabel("$Y$ distance [m]",fontsize=20)
            ax.set_title("Array Layout",fontsize=20)

    return X_vals, Y_vals




translational_dofs = ["heave", "surge", "sway"]
rotational_dofs = ["roll", "pitch", "yaw"]


def added_mass_units(inf_dof,rad_dof):
    if any(dof in inf_dof.lower() for dof in translational_dofs):
        #translational influenced dof
        if any(dof in rad_dof.lower() for dof in translational_dofs):
            #translational radiating dof
            units_string = ' [kN$\mathrm{s}^2$/m]'
        elif any(dof in rad_dof.lower() for dof in rotational_dofs):
            #rotational radiating dof
            units_string = ' [kN$\mathrm{s}^2$]'
        else:
            #unifentified dof
            units_string = ' '

    elif any(dof in inf_dof.lower() for dof in rotational_dofs):
        #rotatinal influenced dof
        if any(dof in rad_dof.lower() for dof in translational_dofs):
            #translational radiating dof
            units_string = ' [kN$\mathrm{s}^2$]'
        elif any(dof in rad_dof.lower() for dof in rotational_dofs):
            #rotational radiating dof
            units_string = ' [kNm$\mathrm{s}^2$]'
        else:
            #unifentified dof
            units_string = ' '
    else:
        #unifentified dof
        units_string = ' '
    return units_string


def radiation_damping_units(inf_dof,rad_dof):
    if any(dof in inf_dof.lower() for dof in translational_dofs):
        #translational influenced dof
        if any(dof in rad_dof.lower() for dof in translational_dofs):
            #translational radiating dof
            units_string = ' [kNs/m]'
        elif any(dof in rad_dof.lower() for dof in rotational_dofs):
            #rotational radiating dof
            units_string = ' [kNs]'
        else:
            #unifentified dof
            units_string = ' '

    elif any(dof in inf_dof.lower() for dof in rotational_dofs):
        #rotatinal influenced dof
        if any(dof in rad_dof.lower() for dof in translational_dofs):
            #translational radiating dof
            units_string = ' [kNs]'
        elif any(dof in rad_dof.lower() for dof in rotational_dofs):
            #rotational radiating dof
            units_string = ' [kNms]'
        else:
            #unifentified dof
            units_string = ' '
    else:
        #unifentified dof
        units_string = ' '
    return units_string


def excitation_force_units(inf_dof):
    if any(dof in inf_dof.lower() for dof in translational_dofs):
        #translational influenced dof
        units_string = ' [kN/m]'

    elif any(dof in inf_dof.lower() for dof in rotational_dofs):
        #rotatinal influenced dof
        units_string = ' [kN]'
    return units_string


def plot_hydrodynamic_coefficients(list_of_methods,
                                   list_of_data,
                                   save_figs=False,
                                   save_figs_label=None,
                                   start_ind=0,
                                   save_format='pdf',
                                   save_dpi=300):

    dof_list = list(list_of_data[0].influenced_dof.values)
    omegas = list_of_data[0].omega.values
    num_methods = len(list_of_data)
    Q = len(dof_list)
    betas = list_of_data[0].wave_direction.values
    N_beta = len(betas)
    l_width_max = 3
    m_size_max = 6
    l_width_min = 0.5
    m_size_min = 2
    l_width_vec = np.linspace(l_width_max,l_width_min,num_methods)
    m_size_vec = np.linspace(m_size_max,m_size_min,num_methods)
    lab_size = 12
    leg_size = 18
    l_width_scale = 0 # how much to decrease line width for each method
    m_size_scale = 0 # how much to decrease marker size for each method
    # start_ind = 2 # what index to start plots at

    


    # Added mass figure
    fig_added_mass, ax = plt.subplots(Q, Q, figsize=(2.5*Q,2.5*Q), sharex=True, sharey=True)
    for k in range(num_methods):
        dof_list = list(list_of_data[k].influenced_dof.values)
        for i_inf, inf_dof in enumerate(dof_list):
            for i_rad, rad_dof in enumerate(dof_list):

                A_string = ' $A_{' + str(i_inf+1) + str(i_rad+1) + '}$'
                units_string = added_mass_units(inf_dof,rad_dof)
            
                A_data = list_of_data[k].added_mass.sel(radiating_dof=rad_dof,
                                                        influenced_dof=inf_dof).values
                ax[i_inf, i_rad].plot(omegas[start_ind:],
                            A_data[start_ind:]/1000,
                                marker=plot_info_per_method[list_of_methods[k]]['marker'],
                                linestyle='-',
                                color=plot_info_per_method[list_of_methods[k]]['color'],
                                label=list_of_methods[k],
                                linewidth=l_width_vec[k],
                                markersize=m_size_vec[k],
                                zorder= k)

                ax[i_inf,i_rad].set_ylabel(A_string + units_string, fontsize=lab_size)
                if i_inf==Q-1:
                    ax[i_inf,i_rad].set_xlabel('Frequency [rad/s]', fontsize=lab_size)
    ax[0,0].set_xlim([np.min(omegas), np.max(omegas)]) # shared by all subplots (slow if set for each one)
    plt.tight_layout()
    handles, labels = [], []
    for axis in ax.flatten():
        for h, l in zip(*axis.get_legend_handles_labels()):
            if l not in labels:  # Avoid duplicate entries
                handles.append(h)
                labels.append(l)

    fig_added_mass.legend(
        handles, 
        labels, 
        loc='center left', 
        bbox_to_anchor=(1.01, 0.5), 
        borderaxespad=0, 
        frameon=False,
        fontsize=leg_size  
    )

    # Radiation damping figure
    fig_damping, ax = plt.subplots(Q, Q, figsize=(2.5*Q,2.5*Q), sharex=True, sharey=True)
    for k in range(num_methods):
        dof_list = list(list_of_data[k].influenced_dof.values)
        for i_inf, inf_dof in enumerate(dof_list):
            for i_rad, rad_dof in enumerate(dof_list):
                B_string = ' $B_{' + str(i_inf+1) + str(i_rad+1) + '}$'
                units_string = radiation_damping_units(inf_dof,rad_dof)

                B_data = list_of_data[k].radiation_damping.sel(radiating_dof=rad_dof,
                                                        influenced_dof=inf_dof).values
                ax[i_inf, i_rad].plot(omegas[start_ind:],
                            B_data[start_ind:]/1000,
                                marker=plot_info_per_method[list_of_methods[k]]['marker'],
                                linestyle='-',
                                color=plot_info_per_method[list_of_methods[k]]['color'],
                                label=list_of_methods[k],
                                linewidth=l_width_vec[k],
                                markersize=m_size_vec[k],
                                zorder= k)

                ax[i_inf,i_rad].set_ylabel(B_string + units_string, fontsize=lab_size)
                if i_inf==Q-1:
                    ax[i_inf,i_rad].set_xlabel('Frequency [rad/s]', fontsize=lab_size)
    ax[0,0].set_xlim([np.min(omegas), np.max(omegas)]) # shared by all subplots (slow if set for each one)
    plt.tight_layout()
    handles, labels = [], []
    for axis in ax.flatten():
        for h, l in zip(*axis.get_legend_handles_labels()):
            if l not in labels:  # Avoid duplicate entries
                handles.append(h)
                labels.append(l)

    fig_damping.legend(
        handles, 
        labels, 
        loc='center left', 
        bbox_to_anchor=(1.01, 0.5), 
        borderaxespad=0, 
        frameon=False,
        fontsize=leg_size  
    )

    # Excitation force figures
    fig_re, ax_re = plt.subplots(Q, N_beta, figsize=(2.5*N_beta,2.5*Q), sharex=True, sharey=True)
    fig_im, ax_im = plt.subplots(Q, N_beta, figsize=(2.5*N_beta,2.5*Q), sharex=True, sharey=True)
    if N_beta==1:
        ax_re=ax_re[:,None]
        ax_im=ax_im[:,None]

    for k in range(num_methods): 
        dof_list = list(list_of_data[k].influenced_dof.values)   
        for i_inf, inf_dof in enumerate(dof_list):
            for i_beta, beta in enumerate(betas):
                F_Re_string = ' $\mathrm{Re}(f_{\mathrm{ex},' + str(i_inf+1) + '})$'
                F_Im_string = ' $\mathrm{Im}(f_{\mathrm{ex},' + str(i_inf+1) + '})$'
                units_string = excitation_force_units(inf_dof)
            
                F_data = list_of_data[k].excitation_force.sel(wave_direction=beta,
                                                        influenced_dof=inf_dof).values
                ax_re[i_inf, i_beta].plot(omegas[start_ind:],
                            np.real(F_data[start_ind:]/1000),
                                marker=plot_info_per_method[list_of_methods[k]]['marker'],
                                linestyle='-',
                                color=plot_info_per_method[list_of_methods[k]]['color'],
                                label=list_of_methods[k],
                                linewidth=l_width_vec[k],
                                markersize=m_size_vec[k],
                                zorder= k)
                ax_im[i_inf, i_beta].plot(omegas[start_ind:],
                            np.imag(F_data[start_ind:]/1000),
                                marker=plot_info_per_method[list_of_methods[k]]['marker'],
                                linestyle='-',
                                color=plot_info_per_method[list_of_methods[k]]['color'],
                                label=list_of_methods[k],
                                linewidth=l_width_vec[k],
                                markersize=m_size_vec[k],
                                zorder= k)

                ax_re[i_inf,i_beta].set_ylabel(F_Re_string + units_string, fontsize=lab_size)
                ax_im[i_inf,i_beta].set_ylabel(F_Im_string + units_string, fontsize=lab_size)
                if i_inf==Q-1:
                    ax_re[i_inf,i_beta].set_xlabel('Frequency [rad/s]', fontsize=lab_size)
                    ax_im[i_inf,i_beta].set_xlabel('Frequency [rad/s]', fontsize=lab_size)
                if i_inf==0:
                    ax_re[i_inf,i_beta].set_title(f'$\\beta$={np.round(beta,2)} [rad]', fontsize=lab_size)
                    ax_im[i_inf,i_beta].set_title(f'$\\beta$={np.round(beta,2)} [rad]', fontsize=lab_size)
    ax_re[0,0].set_xlim([np.min(omegas), np.max(omegas)]) # shared by all subplots
    ax_im[0,0].set_xlim([np.min(omegas), np.max(omegas)])
    # plt.tight_layout()
    handles, labels = [], []
    for axis in ax.flatten():
        for h, l in zip(*axis.get_legend_handles_labels()):
            if l not in labels:  # Avoid duplicate entries
                handles.append(h)
                labels.append(l)

    fig_re.legend(
        handles, 
        labels, 
        loc='center left', 
        bbox_to_anchor=(1.01, 0.5), 
        borderaxespad=0, 
        frameon=False,
        fontsize=leg_size  
    )

    fig_im.legend(
        handles, 
        labels, 
        loc='center left', 
        bbox_to_anchor=(1.01, 0.5), 
        borderaxespad=0, 
        frameon=False,
        fontsize=leg_size  
    )
    
    if save_figs:
        if save_figs_label is None:
            save_figs_label = "_"
        if 'BEM' in list_of_methods:
            save_figs_label = save_figs_label+'_BEM_validation'

        fig_re.savefig(save_folder / f"Real_Excitation_Force_{save_figs_label}.{save_format}", format=save_format, dpi=save_dpi, bbox_inches='tight')
        fig_im.savefig(save_folder / f"Imag_Excitation_Force_{save_figs_label}.{save_format}", format=save_format, dpi=save_dpi, bbox_inches='tight')
        fig_added_mass.savefig(save_folder / f"Added_Mass_{save_figs_label}.{save_format}", format=save_format, dpi=save_dpi, bbox_inches='tight')
        fig_damping.savefig(save_folder / f"Radiation_Damping_{save_figs_label}.{save_format}", format=save_format, dpi=save_dpi, bbox_inches='tight')





def compute_NRMSE(y_true, y_pred, normalization='mean of abs'):

    y_t = np.asarray(y_true).ravel()
    y_p = np.asarray(y_pred).ravel()
    
    rmse = np.sqrt(np.mean((y_t - y_p) ** 2))
    
    # Determine Normalization Factor 
    if normalization == 'range':
        denom = y_t.max() - y_t.min()
    elif normalization == 'std':
        denom = np.std(y_t)
    elif normalization == 'mean':
        denom = np.abs(np.mean(y_t))
    elif normalization == 'mean of abs':
        denom = np.mean(np.abs(y_t))
        
    return rmse / denom

def compute_error(y_true, y_pred, method='NRMSE'):
    if method=="NRMSE":
        return compute_NRMSE(y_true, y_pred)


# # BEM paper's way with seperated F_ex
# def compute_hydrodynamic_coefficient_error(list_of_methods, list_of_data, ground_truth_method):

#     gt_index = list_of_methods.index(ground_truth_method)
#     A_data_gt = list_of_data[gt_index].added_mass.values
#     B_data_gt = list_of_data[gt_index].radiation_damping.values
#     F_ex_data_gt = list_of_data[gt_index].excitation_force.values
#     F_ex_real_data_gt = np.real(F_ex_data_gt)
#     F_ex_imag_data_gt = np.imag(F_ex_data_gt)

#     N_omega = A_data_gt.shape[0]
#     N_rad = A_data_gt.shape[1]
#     N_inf = A_data_gt.shape[2]
#     N_beta = F_ex_data_gt.shape[1]


#     hydrodynamic_coefficient_errors = {}

#     for m, method in enumerate(list_of_methods):
#         if method!=ground_truth_method:

#             A_data = list_of_data[m].added_mass.values
#             B_data = list_of_data[m].radiation_damping.values
#             F_ex_data = list_of_data[m].excitation_force.values
#             F_ex_real_data = np.real(F_ex_data)
#             F_ex_imag_data = np.imag(F_ex_data)


#             NRMSE_A = np.zeros((N_rad,N_inf))
#             NRMSE_B = np.zeros((N_rad,N_inf))
#             NRMSE_F_ex_real = np.zeros((N_beta,N_inf))
#             NRMSE_F_ex_imag = np.zeros((N_beta,N_inf))
#             for i in range(N_inf):
#                 for r in range(N_rad):
#                     NRMSE_A[r,i]=compute_error(A_data_gt[:,r,i], A_data[:,r,i])
#                     NRMSE_B[r,i]=compute_error(B_data_gt[:,r,i], B_data[:,r,i])
#                 for b in range(N_beta):
#                     NRMSE_F_ex_real[b,i]=compute_error(F_ex_real_data_gt[:,b,i],F_ex_real_data[:,b,i])
#                     NRMSE_F_ex_imag[b,i]=compute_error(F_ex_imag_data_gt[:,b,i],F_ex_imag_data[:,b,i])


#             RMS_A = rms(NRMSE_A.flatten())
#             RMS_B = rms(NRMSE_B.flatten())
#             RMS_F_ex_real = rms(NRMSE_F_ex_real.flatten())
#             RMS_F_ex_imag = rms(NRMSE_F_ex_imag.flatten())
#             # RMS_A = np.mean(NRMSE_A.flatten())
#             # RMS_B = np.mean(NRMSE_B.flatten())
#             # RMS_F_ex_real = np.mean(NRMSE_F_ex_real.flatten())
#             # RMS_F_ex_imag = np.mean(NRMSE_F_ex_imag.flatten())

#             error_dict = {"RMS added_mass":RMS_A,
#                         "RMS radiation_damping":RMS_B,
#                         "RMS excitation_force_real":RMS_F_ex_real,
#                         "RMS excitation_force_imag":RMS_F_ex_imag}
            
#             hydrodynamic_coefficient_errors[method]=error_dict

#     return hydrodynamic_coefficient_errors


# BEM paper's way
# def compute_hydrodynamic_coefficient_error(list_of_methods, list_of_data, ground_truth_method):

#     gt_index = list_of_methods.index(ground_truth_method)
#     A_data_gt = list_of_data[gt_index].added_mass.values
#     B_data_gt = list_of_data[gt_index].radiation_damping.values
#     F_ex_data_gt = list_of_data[gt_index].excitation_force.values
#     F_ex_real_data_gt = np.real(F_ex_data_gt)
#     F_ex_imag_data_gt = np.imag(F_ex_data_gt)

#     N_omega = A_data_gt.shape[0]
#     N_rad = A_data_gt.shape[1]
#     N_inf = A_data_gt.shape[2]
#     N_beta = F_ex_data_gt.shape[1]


#     hydrodynamic_coefficient_errors = {}

#     for m, method in enumerate(list_of_methods):
#         if method!=ground_truth_method:

#             A_data = list_of_data[m].added_mass.values
#             B_data = list_of_data[m].radiation_damping.values
#             F_ex_data = list_of_data[m].excitation_force.values
#             F_ex_real_data = np.real(F_ex_data)
#             F_ex_imag_data = np.imag(F_ex_data)


#             NRMSE_A = np.zeros((N_rad,N_inf))
#             NRMSE_B = np.zeros((N_rad,N_inf))
#             NRMSE_F_ex = np.zeros((N_beta,N_inf))
#             for i in range(N_inf):
#                 for r in range(N_rad):
#                     NRMSE_A[r,i]=compute_error(A_data_gt[:,r,i], A_data[:,r,i])
#                     NRMSE_B[r,i]=compute_error(B_data_gt[:,r,i], B_data[:,r,i])
#                 for b in range(N_beta):
#                     NRMSE_F_ex[b,i]=compute_error(np.vstack((F_ex_real_data_gt[:,b,i],F_ex_imag_data_gt[:,b,i])),
#                                                   np.vstack((F_ex_real_data[:,b,i],F_ex_imag_data[:,b,i])))


#             RMS_A = np.mean(NRMSE_A.flatten())
#             RMS_B = np.mean(NRMSE_B.flatten())
#             RMS_F_ex = np.mean(NRMSE_F_ex.flatten())

#             error_dict = {"RMS added_mass":RMS_A,
#                         "RMS radiation_damping":RMS_B,
#                         "RMS excitation_force":RMS_F_ex}
            
#             hydrodynamic_coefficient_errors[method]=error_dict

#     return hydrodynamic_coefficient_errors


#My way
def compute_hydrodynamic_coefficient_error(list_of_methods, list_of_data, ground_truth_method):

    gt_index = list_of_methods.index(ground_truth_method)
    A_data_gt = list_of_data[gt_index].added_mass.values.flatten()
    B_data_gt = list_of_data[gt_index].radiation_damping.values.flatten()
    F_ex_data_gt = list_of_data[gt_index].excitation_force.values.flatten()
    F_ex_real_data_gt = np.real(F_ex_data_gt)
    F_ex_imag_data_gt = np.imag(F_ex_data_gt)


    hydrodynamic_coefficient_errors = {}

    for m, method in enumerate(list_of_methods):
        if method!=ground_truth_method:

            A_data = list_of_data[m].added_mass.values.flatten()
            B_data = list_of_data[m].radiation_damping.values.flatten()
            F_ex_data = list_of_data[m].excitation_force.values.flatten()
            F_ex_real_data = np.real(F_ex_data)
            F_ex_imag_data = np.imag(F_ex_data)

            # convert to %
            A_error = compute_error(A_data_gt, A_data)*100
            B_error = compute_error(B_data_gt, B_data)*100
            F_ex_real_error = compute_error(F_ex_real_data_gt, F_ex_real_data)*100
            F_ex_imag_error = compute_error(F_ex_imag_data_gt, F_ex_imag_data)*100

            error_dict = {"added_mass":A_error,
                        "radiation_damping":B_error,
                        "real_excitation_force":F_ex_real_error,
                        "imag_excitation_force":F_ex_imag_error}
            
            hydrodynamic_coefficient_errors[method]=error_dict

    return hydrodynamic_coefficient_errors


def rms(arr):
    return np.sqrt(np.mean(np.square(arr)))

# def plot_hydrodynamic_coefficients_error(list_of_methods,
#                                          ground_truth_method,
#                                          hydrodynamic_coefficient_errors,
#                                          save_fig=False,
#                                          save_fig_label=None):
#     value_labels = ['Added\nMass',
#                     'Radiation\nDamping',
#                     'Excitation\nForce']
#     num_values = len(value_labels)
#     num_methods = len(hydrodynamic_coefficient_errors)

#     x = np.arange(num_values)  # Base x-locations for the 4 values: [0, 1, 2, 3]
#     total_group_width = 0.8    # Total width allocated for all bars at one x-location
#     bar_width = total_group_width / num_methods

#     fig, ax = plt.subplots(figsize=(2.5*8,5))
#     m = 0
#     max_val = 0
#     for index, method in enumerate(list_of_methods):
#         if ground_truth_method!=method:
#             # Calculate starting offset for each method's series
#             offset = (m - num_methods / 2) * bar_width + bar_width / 2
#             max_val = np.max(np.append(np.array(list(hydrodynamic_coefficient_errors[method].values())),max_val))
#             rects = ax.bar(
#                 x + offset, 
#                 hydrodynamic_coefficient_errors[method].values(), 
#                 width=bar_width, 
#                 label=method,
#                 edgecolor='black',
#                 facecolor=plot_info_per_method[method]['color'],
#                 linewidth=0.5
#             )
#             m += 1
#             # ax.bar_label(rects, fmt='%.2f', padding=3, fontsize=10, rotation=0)


#     ax.set_ylabel('RMS [$\%$]', fontsize=24)
#     # ax.set_yscale('symlog', linthresh=0.1)
#     ax.grid(axis='y', linestyle='-', alpha=0.5)
#     ax.set_axisbelow(True)

#     ax.set_xticks(x)
#     ax.set_xticklabels(value_labels, fontsize=24)
#     ax.tick_params(axis='y', labelsize=18)
#     ax.set_ylim(0, max_val*1.15)

#     handles, labels = [], []
#     axis = ax
#     for h, l in zip(*axis.get_legend_handles_labels()):
#         if l not in labels:  # Avoid duplicate entries
#             handles.append(h)
#             labels.append(l)

#     ax.legend(
#         handles, 
#         labels, 
#         loc='center left', 
#         bbox_to_anchor=(1.02, 0.5), 
#         borderaxespad=0, 
#         frameon=False,
#         fontsize=20 
#     )

#     plt.tight_layout()

#     if save_fig:
#             if save_fig_label is None:
#                 save_fig_label = "_"
#             if 'BEM' in list_of_methods:
#                 save_fig_label = save_fig_label+'_BEM_validation'
#             fig.savefig(save_folder / f"Hydrodynamic_Coefficient_Errors_{save_fig_label}.pdf", format='pdf', dpi=300, bbox_inches='tight')
            
def plot_hydrodynamic_coefficients_error(list_of_methods,
                                         ground_truth_method,
                                         hydrodynamic_coefficient_errors,
                                         save_fig=False,
                                         save_fig_label=None):
    value_labels = ['Added\nMass',
                    'Radiation\nDamping',
                    'Excitation\nForce (real)',
                    'Excitation\nForce (imag)']
    num_values = len(value_labels)
    num_methods = len(hydrodynamic_coefficient_errors)

    x = np.arange(num_values)  # Base x-locations for the 4 values: [0, 1, 2, 3]
    total_group_width = 0.8    # Total width allocated for all bars at one x-location
    bar_width = total_group_width / num_methods

    fig, ax = plt.subplots(figsize=(2.5*8,5))
    m = 0
    max_val = 0
    for index, method in enumerate(list_of_methods):
        if ground_truth_method!=method:
            # Calculate starting offset for each method's series
            offset = (m - num_methods / 2) * bar_width + bar_width / 2
            errors = np.array(list(hydrodynamic_coefficient_errors[method].values()))
            errors[~np.isfinite(errors)] = 1e10
            max_val = np.max(np.append(errors,max_val))
            rects = ax.bar(
                x + offset, 
                hydrodynamic_coefficient_errors[method].values(), 
                width=bar_width, 
                label=method,
                edgecolor='black',
                facecolor=plot_info_per_method[method]['color'],
                linewidth=0.5
            )
            m += 1
            # ax.bar_label(rects, fmt='%.2f', padding=3, fontsize=10, rotation=0)


    ax.set_ylabel('NRMSE', fontsize=24)
    # ax.set_yscale('symlog', linthresh=0.001)
    ax.grid(axis='y', linestyle='-', alpha=0.5)
    ax.set_axisbelow(True)

    ax.set_xticks(x)
    ax.set_xticklabels(value_labels, fontsize=24)
    ax.tick_params(axis='y', labelsize=18)
    # ax.set_ylim(0, max_val*1.15)

    handles, labels = [], []
    axis = ax
    for h, l in zip(*axis.get_legend_handles_labels()):
        if l not in labels:  # Avoid duplicate entries
            handles.append(h)
            labels.append(l)

    ax.legend(
        handles, 
        labels, 
        loc='center left', 
        bbox_to_anchor=(1.02, 0.5), 
        borderaxespad=0, 
        frameon=False,
        fontsize=20 
    )

    plt.tight_layout()

    if save_fig:
            if save_fig_label is None:
                save_fig_label = "_"
            if 'BEM' in list_of_methods:
                save_fig_label = save_fig_label+'_BEM_validation'
            fig.savefig(save_folder / f"Hydrodynamic_Coefficient_Errors_{save_fig_label}.pdf", format='pdf', dpi=300, bbox_inches='tight')
            



def compute_power_error(list_of_methods,list_of_p_bar_total,ground_truth_method):
    power_errors = {}

    gt_index = list_of_methods.index(ground_truth_method)
    gt_p_bar_total = list_of_p_bar_total[gt_index]    

    for m, method in enumerate(list_of_methods):
        if method!=ground_truth_method:
            approx_p_bar_total = list_of_p_bar_total[m]
            error = 100*np.abs(gt_p_bar_total-approx_p_bar_total)/gt_p_bar_total
            power_errors[method]=error
    return power_errors

def build_hydrodynamic_solver(method, truncation_order, N_beta, N_theta, N_h):
    """Solver for one method in params.InteractionSolver_settings ('BEM' gives a CapytaineSolver)."""
    if method == "BEM":
        # Use Capytaine
        hydrodynamic_solver = msh.CapytaineSolver()
    else:
        # Use multiple scattering
        MS_params = params.InteractionSolver_settings[method]

        waveform=MS_params['waveform']
        multiple_scattering_method=MS_params['multiple_scattering_method']
        maximum_scattering_order=MS_params['maximum_scattering_order']
        percent_convergence_between_iterations=MS_params['percent_convergence_between_iterations']
        cut_off_distance=MS_params['cut_off_distance']
        percent_decay_before_cut_off=MS_params['percent_decay_before_cut_off']
        MBE_max_order=MS_params['MBE_max_order']
        matrix_product_method=MS_params['matrix_product_method']
        linear_solve_method=MS_params['linear_solve_method']
        if "linear_solve_GMRES_settings" in MS_params:
            linear_solve_GMRES_settings=MS_params["linear_solve_GMRES_settings"]
        else:
            linear_solve_GMRES_settings=msh.defaultvalues._default_matrix_settings["GMRES_settings"]

        hydrodynamic_solver = msh.InteractionSolver(waveform=waveform,
                                    multiple_scattering_method=multiple_scattering_method,
                                    maximum_scattering_order=maximum_scattering_order,
                                    percent_convergence_between_iterations=percent_convergence_between_iterations,
                                    cut_off_distance=cut_off_distance,
                                    percent_decay_before_cut_off=percent_decay_before_cut_off,
                                    truncation_order=truncation_order,
                                    MBE_max_order=MBE_max_order,
                                    N_beta=N_beta,
                                    N_theta=N_theta,
                                    N_h=N_h,
                                    matrix_product_method=matrix_product_method,
                                    linear_solve_method=linear_solve_method,
                                    linear_solve_GMRES_settings=linear_solve_GMRES_settings,
                                    use_saved_isolatedbodies=True,
                                    save_isolatedbodies=True,
                                    z_axisymmetry=False,
                                    n_jobs=1,
                                    n_threads=None)
    return hydrodynamic_solver


def WEC_array_calculations(WEC_type,
                           sep_dis,
                           N_rows,
                           sea_state_index,
                           list_of_methods,
                           ground_truth_method,
                           controller,
                           num_reps=1,
                           N_WECs=None,
                           show_WEC_mesh=False,
                           show_array_layout=False,
                           show_hydrodynamic_coefficients=False,
                           save_hydrodynamic_coefficients=False,
                           show_hydrodynamic_coefficients_error=False,
                           save_hydrodynamic_coefficients_error=False):

    fig_label = WEC_type + f"_sep_dis_{sep_dis}_N_rows_{N_rows}_sea_state_{sea_state_index}"

    # Fixed parameters
    omegas = params.omegas # wave frequencies [rad/s]
    betas = params.betas # wave directions [rad]
    water_depth = params.h # sea depth [m]
    rho = params.rho # fluid density [kg/m^3]
    g = params.g # acceleration due to gravity [m/s^2]

    # set params that depend on WEC type
    WEC_floatingbody, mesh_size_factor, N_th, N_beta, M = params.get_convergence_params(WEC_type)

    # set H_s and T_p
    sea_state_parameters = params.sea_states[sea_state_index]

    # Generate FloatingBody object
    floatingbody = WEC_floatingbody(mesh_size_factor=mesh_size_factor, rho=rho, g=g)
    if show_WEC_mesh:
        floatingbody.show_matplotlib()

    # Set seperation distance in meters
    vert_mat = floatingbody.mesh.vertices
    radial_dis_list = []
    for i in range(len(vert_mat[:,0])):
        vec = vert_mat[i,0:1]
        radial_dis_list.append(np.linalg.norm(vec))
    WEC_radius = np.max(radial_dis_list)
    WEC_diameter = 2*WEC_radius
    sep_dis_diameters = sep_dis/WEC_diameter # [m]

    # Generate array layout
    if N_WECs is None:
        N_WECs = int(N_rows**2)
    floatingbody_list = []
    for i in range(N_WECs):
        floatingbody_list.append(floatingbody.copy(name=f"floatingbody{i}"))

    X_vec, Y_vec = generate_grid(sep_dis,
                                        N_WECs,
                                        N_rows,
                                        floatingbody_list=floatingbody_list,
                                        show_plot=show_array_layout)
    if WEC_type=='RM5':
        gamma_vec = np.pi/2*np.ones_like(X_vec)
    else:
        gamma_vec = np.zeros_like(X_vec)

    # MS settings
    truncation_order = M
    N_beta = N_beta
    N_theta = N_th
    N_h = N_th

    # Lists of data, where each element is associated with a method
    list_of_hydrodynamic_coefficients = []
    list_of_P_bar_mat = []
    list_of_p_bar_total = []
    list_of_solvers =[]
    list_of_results = []

    for method in list_of_methods:
        print(method)

        hydrodynamic_solver = build_hydrodynamic_solver(method, truncation_order, N_beta, N_theta, N_h)
        
        # Compute power production
        P_bar_mat, p_bar_total, hydrodynamic_coefficients, hydrodynamic_solver, results = compute_power(hydrodynamic_solver,
                        X_vec,
                        Y_vec,
                        gamma_vec,
                        floatingbody_list,
                        sea_state_parameters,
                        controller,
                        num_reps,
                        omega_0=params.omega_0,
                        N_omega=params.N_omega,
                        betas=params.betas,
                        g=params.g,
                        h=params.h,
                        rho=params.rho)

        list_of_P_bar_mat.append(P_bar_mat)
        list_of_p_bar_total.append(p_bar_total)
        list_of_hydrodynamic_coefficients.append(hydrodynamic_coefficients)
        list_of_solvers.append(hydrodynamic_solver)
        list_of_results.append(results)

    if show_hydrodynamic_coefficients and not save_hydrodynamic_coefficients:
        plot_hydrodynamic_coefficients(list_of_methods,
                                    list_of_hydrodynamic_coefficients,
                                    save_figs=False)
    if save_hydrodynamic_coefficients:
        plot_hydrodynamic_coefficients(list_of_methods,
                                            list_of_hydrodynamic_coefficients,
                                            save_figs=True,
                                            save_figs_label=fig_label)

    list_of_data = list_of_hydrodynamic_coefficients
    hydrodynamic_coefficient_errors = compute_hydrodynamic_coefficient_error(list_of_methods, list_of_data, ground_truth_method)

    if show_hydrodynamic_coefficients_error and not save_hydrodynamic_coefficients_error:
        plot_hydrodynamic_coefficients_error(list_of_methods,
                                        ground_truth_method,
                                        hydrodynamic_coefficient_errors,
                                        save_fig=False)
    if save_hydrodynamic_coefficients_error:
            plot_hydrodynamic_coefficients_error(list_of_methods,
                                            ground_truth_method,
                                            hydrodynamic_coefficient_errors,
                                            save_fig=True,
                                            save_fig_label=fig_label)

    power_errors = compute_power_error(list_of_methods,list_of_p_bar_total,ground_truth_method)

    H_s = sea_state_parameters["H_s"]
    T_e = sea_state_parameters["T_p"]*0.858

    max_theoretical_power = (rho*g**2)/(64*np.pi)*H_s**2*T_e
 
    
    return list_of_hydrodynamic_coefficients, list_of_P_bar_mat, list_of_p_bar_total, list_of_solvers, hydrodynamic_coefficient_errors, power_errors, sep_dis_diameters, list_of_results, max_theoretical_power


def compute_hydrodynamic_coefficients_only(WEC_type,
                           sep_dis,
                           N_rows,
                           sea_state_index,
                           list_of_methods,
                           N_WECs=None,
                           show_WEC_mesh=False,
                           show_array_layout=False):

    fig_label = WEC_type + f"_sep_dis_{sep_dis}_N_rows_{N_rows}_sea_state_{sea_state_index}"

    # Fixed parameters
    omegas = params.omegas # wave frequencies [rad/s]
    betas = params.betas # wave directions [rad]
    water_depth = params.h # sea depth [m]
    rho = params.rho # fluid density [kg/m^3]
    g = params.g # acceleration due to gravity [m/s^2]

    # set params that depend on WEC type
    WEC_floatingbody, mesh_size_factor, N_th, N_beta, M = params.get_convergence_params(WEC_type)

    # set H_s and T_p
    sea_state_parameters = params.sea_states[sea_state_index]

    # Generate FloatingBody object
    floatingbody = WEC_floatingbody(mesh_size_factor=mesh_size_factor, rho=rho, g=g)
    if show_WEC_mesh:
        floatingbody.show_matplotlib()

    # Set seperation distance in meters
    vert_mat = floatingbody.mesh.vertices
    radial_dis_list = []
    for i in range(len(vert_mat[:,0])):
        vec = vert_mat[i,0:1]
        radial_dis_list.append(np.linalg.norm(vec))
    WEC_radius = np.max(radial_dis_list)
    WEC_diameter = 2*WEC_radius
    sep_dis_diameters = sep_dis/WEC_diameter # [m]

    # Generate array layout
    if N_WECs is None:
        N_WECs = int(N_rows**2)
    floatingbody_list = []
    for i in range(N_WECs):
        floatingbody_list.append(floatingbody.copy(name=f"floatingbody{i}"))

    X_vec, Y_vec = generate_grid(sep_dis,
                                        N_WECs,
                                        N_rows,
                                        floatingbody_list=floatingbody_list,
                                        show_plot=show_array_layout)
    if WEC_type=='RM5':
        gamma_vec = np.pi/2*np.ones_like(X_vec)
    else:
        gamma_vec = np.zeros_like(X_vec)

    # MS settings
    truncation_order = M
    N_beta = N_beta
    N_theta = N_th
    N_h = N_th

    # Lists of data, where each element is associated with a method
    list_of_hydrodynamic_coefficients = []
    list_of_solvers =[]
    list_of_results = []

    for method in list_of_methods:

        if method == "BEM":
            # Use Capytaine
            hydrodynamic_solver = msh.CapytaineSolver()
        else:
            # Use multiple scattering
            MS_params = params.InteractionSolver_settings[method]

            waveform=MS_params['waveform']
            multiple_scattering_method=MS_params['multiple_scattering_method']
            maximum_scattering_order=MS_params['maximum_scattering_order']
            percent_convergence_between_iterations=MS_params['percent_convergence_between_iterations']
            cut_off_distance=MS_params['cut_off_distance']
            percent_decay_before_cut_off=MS_params['percent_decay_before_cut_off']
            MBE_max_order=MS_params['MBE_max_order']
            matrix_product_method=MS_params['matrix_product_method']

            hydrodynamic_solver = msh.InteractionSolver(waveform=waveform,
                                        multiple_scattering_method=multiple_scattering_method,
                                        maximum_scattering_order=maximum_scattering_order,
                                        percent_convergence_between_iterations=percent_convergence_between_iterations,
                                        cut_off_distance=cut_off_distance,
                                        percent_decay_before_cut_off=percent_decay_before_cut_off,
                                        truncation_order=truncation_order,
                                        MBE_max_order=MBE_max_order,
                                        N_beta=N_beta,
                                        N_theta=N_theta,
                                        N_h=N_h,
                                        matrix_product_method=matrix_product_method,
                                        use_saved_isolatedbodies=True,
                                        save_isolatedbodies=True,
                                        z_axisymmetry=False,
                                        n_jobs=1,
                                        n_threads=None)
        
        hydrodynamic_coefficients, globaldata, results = hydrodynamic_solver.compute_hydrodynamic_coefficients(floatingbody_list, X_vec, Y_vec, gamma_vec, omegas, betas, water_depth=water_depth, rho=rho, g=g)
        list_of_hydrodynamic_coefficients.append(hydrodynamic_coefficients)
        list_of_solvers.append(hydrodynamic_solver)
        list_of_results.append(results)

        
    return list_of_hydrodynamic_coefficients, list_of_solvers, list_of_results



def IMS_inspection(WEC_type,
                    sep_dis,
                    N_rows,
                    N_WECs=None,
                    show_WEC_mesh=False,
                    show_array_layout=False):

    # Fixed parameters
    omegas = params.omegas # wave frequencies [rad/s]
    betas = params.betas # wave directions [rad]
    water_depth = params.h # sea depth [m]
    rho = params.rho # fluid density [kg/m^3]
    g = params.g # acceleration due to gravity [m/s^2]

    # set params that depend on WEC type
    WEC_floatingbody, mesh_size_factor, N_th, N_beta, M = params.get_convergence_params(WEC_type)

    # Generate FloatingBody object
    floatingbody = WEC_floatingbody(mesh_size_factor=mesh_size_factor, rho=rho, g=g)
    if show_WEC_mesh:
        floatingbody.show_matplotlib()

    # Set seperation distance in meters
    vert_mat = floatingbody.mesh.vertices
    radial_dis_list = []
    for i in range(len(vert_mat[:,0])):
        vec = vert_mat[i,0:1]
        radial_dis_list.append(np.linalg.norm(vec))
    WEC_radius = np.max(radial_dis_list)
    WEC_diameter = 2*WEC_radius

    # Generate array layout
    if N_WECs is None:
        N_WECs = int(N_rows**2)
    floatingbody_list = []
    for i in range(N_WECs):
        floatingbody_list.append(floatingbody.copy(name=f"floatingbody{i}"))

    X_vec, Y_vec = generate_grid(sep_dis,
                                        N_WECs,
                                        N_rows,
                                        floatingbody_list=floatingbody_list,
                                        show_plot=show_array_layout)
    if WEC_type=='RM5':
        gamma_vec = np.pi/2*np.ones_like(X_vec)
    else:
        gamma_vec = np.zeros_like(X_vec)

    # MS settings
    truncation_order = M
    N_beta = N_beta
    N_theta = N_th
    N_h = N_th

    method = "IMS"
    MS_params = params.InteractionSolver_settings[method]

    waveform=MS_params['waveform']
    multiple_scattering_method=MS_params['multiple_scattering_method']
    maximum_scattering_order=MS_params['maximum_scattering_order']
    percent_convergence_between_iterations=MS_params['percent_convergence_between_iterations']
    cut_off_distance=MS_params['cut_off_distance']
    percent_decay_before_cut_off=MS_params['percent_decay_before_cut_off']
    MBE_max_order=MS_params['MBE_max_order']
    matrix_product_method=MS_params['matrix_product_method']
    linear_solve_method=MS_params['linear_solve_method']
    if "linear_solve_GMRES_settings" in MS_params:
        linear_solve_GMRES_settings=MS_params["linear_solve_GMRES_settings"]
    else:
        linear_solve_GMRES_settings=msh.defaultvalues._default_matrix_settings["GMRES_settings"]

    hydrodynamic_solver = msh.InteractionSolver(waveform=waveform,
                                multiple_scattering_method=multiple_scattering_method,
                                maximum_scattering_order=maximum_scattering_order,
                                percent_convergence_between_iterations=percent_convergence_between_iterations,
                                cut_off_distance=cut_off_distance,
                                percent_decay_before_cut_off=percent_decay_before_cut_off,
                                truncation_order=truncation_order,
                                MBE_max_order=MBE_max_order,
                                N_beta=N_beta,
                                N_theta=N_theta,
                                N_h=N_h,
                                matrix_product_method=matrix_product_method,
                                linear_solve_method=linear_solve_method,
                                linear_solve_GMRES_settings=linear_solve_GMRES_settings,
                                use_saved_isolatedbodies=True,
                                save_isolatedbodies=True,
                                z_axisymmetry=False,
                                n_jobs=1,
                                n_threads=None)
    

    N = len(floatingbody_list)
    h = water_depth

    # Solve isolated body problems
    ibs = msh.IsolatedBodySolver(N_beta=N_beta,
                            N_theta=N_theta,
                            N_h=N_h,
                            truncation_order=M,
                            z_axisymmetry=False)
    
    isolatedbody_list = ibs.compute_isolated_properties(floatingbody_list,
                                                        omegas,
                                                        water_depth=water_depth,
                                                        rho=rho,
                                                        g=g)  
    
    oriented_isolatedbody_list = ibs.orient_isolatedbody_list(isolatedbody_list, X_vec, Y_vec, gamma_vec)


    k_0_vec = np.array([ibs.get_k_0(h=h,omega=omega,g=g) for omega in omegas])

    
    globaldata = msh.GlobalData(isolatedbody_list=oriented_isolatedbody_list,
                    X_locations=X_vec,
                    Y_locations=Y_vec,
                    orientation_angles=gamma_vec,
                    wave_frequencies=omegas,
                    wavenumbers=k_0_vec,
                    wave_directions=betas,
                    num_bodies=N,
                    truncation_order=M)  

    globaldata.assemble_all_global_data(waveform=waveform,
                                    cut_off_distance=cut_off_distance,
                                    percent_decay_before_cut_off=percent_decay_before_cut_off)
    return globaldata




















    return hydrodynamic_coefficients, globaldata, results


# ---------------------------------------------------------------------------------------------
# Raw data for the accuracy/runtime study: generate_data.py saves every runtime and every
# method's hydrodynamic coefficients for each WEC farm; power and errors are computed afterwards
# (accuracy_runtime_vs_num_WECs_and_sep_dis.ipynb), so they can be recomputed for any sea state
# or controller without rerunning the hydrodynamics.
# ---------------------------------------------------------------------------------------------

# folder (inside pubs) where the raw-data h5 files are saved and loaded
raw_data_folder = Path("data")


def raw_data_file_name(WEC_type, N_max, num_sep_dis, num_reps, num_warmup_reps, study=None):
    """study: optional name of a separate study (e.g. "NMS_vs_BEM"), so its files do not mix with the main one."""
    name = WEC_type if study is None else f"{study}_{WEC_type}"
    return str(raw_data_folder / f"raw_data_for_{name}_N_max_{N_max}_num_sep_dis_{num_sep_dis}_num_reps_{num_reps}_num_warmup_{num_warmup_reps}.h5")


def farm_key(N_WECs, sep_index):
    return f"N_{int(N_WECs)}_sep_index_{int(sep_index)}"


def farm_is_saved(file_name, key):
    if not Path(file_name).is_file():
        return False
    with h5py.File(file_name, "r") as h5file:
        return f"farms/{key}" in h5file


def save_raw_data_settings(file_name, settings):
    """Create the file (and its folder, if needed) and write the study settings once."""
    Path(file_name).parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(file_name, "a") as h5file:
        if "settings" in h5file:
            del h5file["settings"]
        group = h5file.create_group("settings")
        for name, value in settings.items():
            if isinstance(value, (list, tuple)) and len(value) and isinstance(value[0], str):
                value = np.array(value, dtype=h5py.string_dtype())
            elif isinstance(value, str):
                value = np.array(value, dtype=h5py.string_dtype())
            group.create_dataset(name, data=value)


def save_farm_to_hdf5(file_name, key, farm_dict):
    """Write one farm's data as /farms/<key>; written after every farm so a crash loses at most one farm."""
    with h5py.File(file_name, "a") as h5file:
        if f"farms/{key}" in h5file:
            del h5file[f"farms/{key}"]
        recursively_save_dict_to_group(h5file, f"/farms/{key}", farm_dict)


def generate_farm_raw_data(WEC_type, sep_dis, N_rows, N_WECs, list_of_methods,
                           num_reps, num_warmup_reps=1):
    """Hydrodynamic coefficients and all runtimes of every method for one WEC farm.

    Each method computes the hydrodynamic coefficients num_warmup_reps + num_reps times; every
    runtime is kept (including the warm-up ones, which come first), so the statistic used for the
    computation time can be chosen later. Also stores what the power calculation needs
    (mass and stiffness matrices and the isolated added mass and damping of each WEC)."""
    omegas = params.omegas
    betas = params.betas
    water_depth = params.h
    rho = params.rho
    g = params.g

    WEC_floatingbody, mesh_size_factor, N_th, N_beta, M = params.get_convergence_params(WEC_type)
    floatingbody = WEC_floatingbody(mesh_size_factor=mesh_size_factor, rho=rho, g=g)
    floatingbody_list = [floatingbody.copy(name=f"floatingbody{i}") for i in range(N_WECs)]
    X_vec, Y_vec = generate_grid(sep_dis, N_WECs, N_rows, floatingbody_list=floatingbody_list, show_plot=False)
    if WEC_type == 'RM5':
        gamma_vec = np.pi/2*np.ones_like(X_vec)
    else:
        gamma_vec = np.zeros_like(X_vec)

    # mass and stiffness (as in compute_power)
    stiffness_list, displaced_mass_list = msh.CapytaineSolver().compute_hydrostatics(floatingbody_list, rho=rho, g=g)
    C_mat = scipy.linalg.block_diag(*[stiffness.values for stiffness in stiffness_list])
    M_mat = scipy.linalg.block_diag(*displaced_mass_list)  # assuming heave only

    farm = {"N_WECs": N_WECs, "sep_dis": sep_dis, "X": X_vec, "Y": Y_vec, "gamma": gamma_vec,
            "omegas": np.asarray(omegas), "M_mat": M_mat, "C_mat": C_mat, "methods": {}}

    A_iso, B_iso = None, None
    for method in list_of_methods:
        print(method)
        hydrodynamic_solver = build_hydrodynamic_solver(method, M, N_beta, N_th, N_th)
        for rep in range(num_warmup_reps + num_reps):
            hydrodynamic_coefficients, globaldata, results = hydrodynamic_solver.compute_hydrodynamic_coefficients(
                floatingbody_list, X_vec, Y_vec, gamma_vec, omegas, betas, water_depth=water_depth, rho=rho, g=g)

        method_dict = {
            "added_mass": hydrodynamic_coefficients.added_mass.values,                # (omega, radiating_dof, influenced_dof)
            "radiation_damping": hydrodynamic_coefficients.radiation_damping.values,  # (omega, radiating_dof, influenced_dof)
            "excitation_force": hydrodynamic_coefficients.excitation_force.values,    # (omega, wave_direction, influenced_dof)
            # every runtime recorded by the solver, one array per stage label (length num_warmup_reps + num_reps)
            "runtimes": {label.replace("/", "|"): np.array(times) for label, times in hydrodynamic_solver.tracker.runtimes.items()},
        }
        if results is not None and len(results) and hasattr(results[0], "scattering_order"):
            method_dict["scattering_order"] = np.array([result.scattering_order if result.scattering_order is not None else -1
                                                        for result in results])
        farm["methods"][method] = method_dict

        if A_iso is None and globaldata is not None and getattr(globaldata, "A_global", None) is not None:
            A_iso, B_iso = globaldata.A_global, globaldata.B_global

    if A_iso is None:  # no method returned global data: use the default NMS solver for the isolated A and B
        _, globaldata_temp, _ = msh.InteractionSolver().compute_hydrodynamic_coefficients(
            floatingbody_list, X_vec, Y_vec, gamma_vec, omegas, betas, water_depth=water_depth, rho=rho, g=g)
        A_iso, B_iso = globaldata_temp.A_global, globaldata_temp.B_global

    # isolated added mass and damping of WEC i in its own (heave) DOF, the only entries the passive controller uses
    farm["A_iso_diag"] = np.array([A_iso[i][i, 0, :] for i in range(N_WECs)])  # (N_WECs, N_omega)
    farm["B_iso_diag"] = np.array([B_iso[i][i, 0, :] for i in range(N_WECs)])
    return farm


def load_raw_farm(h5file, key):
    return recursively_load_dict_from_group(h5file, f"/farms/{key}")


def compute_power_from_raw_farm(farm, method, sea_state_index, controller):
    """Total average power (and per-WEC/per-frequency power) of one method for one saved farm."""
    sea_state_parameters = params.sea_states[sea_state_index]
    omegas, S_vec = generate_spectrum(spectrum_fun=Bretschneider_spectrum_fun,
                                      spectrum_parameters=sea_state_parameters,
                                      omega_0=params.omega_0, N_omega=params.N_omega, show_spectrum=False)
    if not np.allclose(omegas, farm["omegas"]):
        raise ValueError("The saved frequencies do not match the frequencies of the sea-state spectrum.")
    a_vec = generate_wave_amplitudes(S_vec, omegas)
    max_idx = np.array(a_vec).argmax()
    psi_vec = generate_random_phase(params.N_omega, save=False, reuse=True)

    # rebuild the isolated A and B in the form optimal_pto_impedance indexes: A_iso[i][i, 0, omega]
    N_WECs = int(farm["N_WECs"])
    A_iso = np.zeros((N_WECs, N_WECs, 1, len(omegas)))
    B_iso = np.zeros((N_WECs, N_WECs, 1, len(omegas)))
    for i in range(N_WECs):
        A_iso[i, i, 0, :] = farm["A_iso_diag"][i]
        B_iso[i, i, 0, :] = farm["B_iso_diag"][i]

    data = farm["methods"][method]
    return compute_all_average_mechanical_powers(omegas, a_vec, psi_vec, farm["M_mat"], farm["C_mat"],
                                                 data["added_mass"], data["radiation_damping"], data["excitation_force"],
                                                 A_iso, B_iso, omegas[max_idx], max_idx, controller=controller)


def _hydrodynamic_coefficient_error_from_arrays(gt, approx):
    """Same error measure as compute_hydrodynamic_coefficient_error (mean of the four NRMSEs, in %)."""
    F_gt, F = gt["excitation_force"].flatten(), approx["excitation_force"].flatten()
    errors = [compute_error(gt["added_mass"].flatten(), approx["added_mass"].flatten()),
              compute_error(gt["radiation_damping"].flatten(), approx["radiation_damping"].flatten()),
              compute_error(np.real(F_gt), np.real(F)),
              compute_error(np.imag(F_gt), np.imag(F))]
    return 100*np.mean(errors)


def summarize_raw_data(file_name, list_of_methods, ground_truth_method, sea_state_index, controller,
                       runtime_statistic="median", runtime_label="compute hydrodynamic coefficients",
                       drop_warmup=True):
    """Turn a raw-data file into the dictionary the plotting cells use:
    data[method][label] arrays of shape (num_sep_dis, num_WECs) for
    "Computation Time [s]", "Percent Error [$\\%$]" and "Power Error [$\\%$]",
    plus "all runtimes" (num_sep_dis, num_WECs, num_reps) and, for IMS, "scattering_order".
    "isolated body runtimes" (same shape) is the part of each runtime spent identifying, loading and
    saving the isolated bodies; it is included in "all runtimes" and is about the same for every method.

    runtime_statistic: "median", "mean" or "min" of the timed repetitions."""
    labels = ["Computation Time [s]", "Percent Error [$\\%$]", "Power Error [$\\%$]"]
    statistic = {"median": np.median, "mean": np.mean, "min": np.min}[runtime_statistic]
    with h5py.File(file_name, "r") as h5file:
        settings = recursively_load_dict_from_group(h5file, "/settings")
        sep_dis_list = settings["sep_dis_list"]
        N_WECs_list = settings["N_WECs_list"]
        num_reps = int(settings["num_reps"])
        num_warmup = int(settings["num_warmup_reps"]) if drop_warmup else 0
        num_sep, num_N = len(sep_dis_list), len(N_WECs_list)

        data = {}
        for method in list_of_methods:
            data[method] = {label: np.zeros((num_sep, num_N)) for label in labels}  # zeros like the old files (ground truth error = 0)
            data[method]["all runtimes"] = np.full((num_sep, num_N, num_reps + int(settings["num_warmup_reps"]) - num_warmup), np.nan)
            data[method]["isolated body runtimes"] = np.full_like(data[method]["all runtimes"], np.nan)
            if method == "IMS":
                data[method]["scattering_order"] = np.zeros((num_sep, num_N))

        for n, N_WECs in enumerate(N_WECs_list):
            for s in range(num_sep):
                key = farm_key(N_WECs, s)
                if f"farms/{key}" not in h5file:
                    continue  # farm not generated (yet): left as zeros
                farm = load_raw_farm(h5file, key)
                p_bar_total = {method: compute_power_from_raw_farm(farm, method, sea_state_index, controller)[1]
                               for method in list_of_methods}
                gt = farm["methods"][ground_truth_method]
                for method in list_of_methods:
                    runtimes = np.asarray(farm["methods"][method]["runtimes"][runtime_label])[num_warmup:]
                    data[method]["all runtimes"][s, n, :] = runtimes
                    isolated_runtimes = farm["methods"][method]["runtimes"].get("solve all isolated body problems")
                    if isolated_runtimes is not None:  # not recorded for BEM
                        data[method]["isolated body runtimes"][s, n, :] = isolated_runtimes[num_warmup:]
                    data[method][labels[0]][s, n] = statistic(runtimes)
                    if method != ground_truth_method:
                        data[method][labels[1]][s, n] = _hydrodynamic_coefficient_error_from_arrays(gt, farm["methods"][method])
                        data[method][labels[2]][s, n] = 100*np.abs(p_bar_total[ground_truth_method] - p_bar_total[method])/p_bar_total[ground_truth_method]
                    if method == "IMS" and "scattering_order" in farm["methods"][method]:
                        data[method]["scattering_order"][s, n] = np.max(farm["methods"][method]["scattering_order"])
    return data, settings


# ---------------------------------------------------------------------------------------------
# Summary of a raw-data file: small enough for git (the raw files are not), and all the plots need.
# ---------------------------------------------------------------------------------------------

def summary_file_name(WEC_type, N_max, num_sep_dis, num_reps, num_warmup_reps, sea_state_index, controller, study=None):
    name = WEC_type if study is None else f"{study}_{WEC_type}"
    return str(raw_data_folder / (f"summary_for_{name}_N_max_{N_max}_num_sep_dis_{num_sep_dis}_num_reps_{num_reps}"
                                  f"_num_warmup_{num_warmup_reps}_sea_state_{sea_state_index}_{controller.replace(' ', '_')}.h5"))


def save_summary(raw_file, summary_file, list_of_methods, ground_truth_method, sea_state_index, controller):
    """Compute the errors from a raw-data file and save them with every total runtime (warm-up included)."""
    data, settings = summarize_raw_data(raw_file, list_of_methods, ground_truth_method,
                                        sea_state_index, controller, drop_warmup=False)
    for method in list_of_methods:
        del data[method]["Computation Time [s]"]  # recomputed by load_summary with the chosen statistic
    save_dict_to_hdf5({"data": data,
                       "settings": {name: settings[name] for name in
                                    ["num_reps", "num_warmup_reps", "sep_dis_list", "N_WECs_list", "omegas"]}},
                      summary_file)


def load_summary(summary_file, list_of_methods, runtime_statistic="median"):
    """Same dictionary as summarize_raw_data (warm-up runtimes dropped), read from a summary file."""
    statistic = {"median": np.median, "mean": np.mean, "min": np.min}[runtime_statistic]
    summary = load_hdf5_to_dict(summary_file)
    num_warmup = int(summary["settings"]["num_warmup_reps"])
    data = {}
    for method in list_of_methods:
        data[method] = summary["data"][method]
        runtimes = data[method]["all runtimes"][:, :, num_warmup:]
        data[method]["all runtimes"] = runtimes
        data[method]["isolated body runtimes"] = data[method]["isolated body runtimes"][:, :, num_warmup:]
        data[method]["Computation Time [s]"] = np.nan_to_num(statistic(runtimes, axis=2), nan=0.0)  # zeros for missing farms
    num_missing = int(np.isnan(data[list_of_methods[0]]["all runtimes"][:, :, 0]).sum())
    if num_missing:
        print(f"Warning: {num_missing} WEC farms are missing from {summary_file} (shown as zeros)")
    return data


def load_or_build_summary(raw_file, summary_file, list_of_methods, ground_truth_method,
                          sea_state_index, controller, runtime_statistic="median"):
    """Load a summary, first (re)building it from the raw data if it is missing or older than the raw data.
    Returns None if neither file exists."""
    raw_path, summary_path = Path(raw_file), Path(summary_file)
    if raw_path.is_file() and (not summary_path.is_file() or raw_path.stat().st_mtime > summary_path.stat().st_mtime):
        print(f"Computing power and errors from {raw_file}")
        save_summary(raw_file, summary_file, list_of_methods, ground_truth_method, sea_state_index, controller)
    if not summary_path.is_file():
        return None
    print(f"Loaded {summary_file}")
    return load_summary(summary_file, list_of_methods, runtime_statistic=runtime_statistic)


# ---------------------------------------------------------------------------------------------
# Runtimes of generating the isolated body properties (generate_isolated_body_properties.py)
# ---------------------------------------------------------------------------------------------

isolated_body_runtime_label = "compute isolated body properties"  # the whole calculation; other labels are its stages


def isolated_body_runtimes_file_name(WEC_type, num_reps, num_warmup_reps):
    return str(raw_data_folder / f"isolated_body_runtimes_for_{WEC_type}_num_reps_{num_reps}_num_warmup_{num_warmup_reps}.h5")


def save_isolated_body_runtimes(file_name, runtimes, num_warmup_reps):
    """Save every runtime of every stage label (one array each, warm-up repetitions first)."""
    Path(file_name).parent.mkdir(parents=True, exist_ok=True)
    save_dict_to_hdf5({"num_warmup_reps": num_warmup_reps,
                       "runtimes": {label.replace("/", "|"): np.array(times) for label, times in runtimes.items()}},
                      file_name)


def load_isolated_body_runtimes(file_name):
    """Runtimes of the timed repetitions (warm-up dropped) as {stage label: array}."""
    saved = load_hdf5_to_dict(file_name)
    num_warmup = int(saved["num_warmup_reps"])
    return {label: times[num_warmup:] for label, times in saved["runtimes"].items()}
