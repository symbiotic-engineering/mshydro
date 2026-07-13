import numpy as np
import capytaine as cpt
import matplotlib.pyplot as plt
import gmsh, pygmsh
from capytaine.io.meshio import load_from_meshio
import xarray as xr
import sys
sys.path.append("..")
from src.WecArrayModels.defaultvalues import _default_environment_settings
from WEC_floatingbody_objects import RM3_floatingbody, RM5_floatingbody, CorPower_floatingbody
from plot_info import colors, marker_list, color_list
import src.WecArrayModels as wam
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'
import case_study_parameters as params
import scipy as scipy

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

def optimal_pto_impedance(Z_mat):
    Z_pto_mat = np.conj(Z_mat)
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
                                           f_hat_ex_array):
    
    Q = len(M_mat[:,0])
    N_omega = len(omegas)
    P_bar_mat = np.zeros((Q,N_omega))
    
    for n, omega in enumerate(omegas):
        a_n = a_vec[n]
        psi_n = psi_vec[n]
        A_mat = A_array[n,:,:].T
        B_mat = B_array[n,:,:].T
        f_hat_ex_vec = f_hat_ex_array[n,0,:]

        Z_mat = intrinsic_impedance(omega, M_mat, A_mat, B_mat, C_mat)
        Z_pto_mat = optimal_pto_impedance(Z_mat)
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

    psi_vec = generate_random_phase(N_omega, save=True, reuse=True)

    hydrodynamic_coefficients, globaldata, results = hydrodynamic_solver.compute_hydrodynamic_coefficients(floatingbody_list, X_vec, Y_vec, gamma_vec, omegas, betas, water_depth=h, rho=rho, g=g)
    
    cpt_solver = wam.CapytaineSolver()
    stiffness_list, displaced_mass_list = cpt_solver.compute_hydrostatics(floatingbody_list,
                                rho=rho,
                                g=g)

    stiffness_list_diag = [stiffness.values for stiffness in stiffness_list]
    C_mat = scipy.linalg.block_diag(*stiffness_list_diag)
    M_mat = scipy.linalg.block_diag(*displaced_mass_list) # assuming heave only
    A_array = hydrodynamic_coefficients.added_mass.values 
    B_array = hydrodynamic_coefficients.radiation_damping.values
    f_hat_ex_array = hydrodynamic_coefficients.excitation_force.values

    P_bar_mat, p_bar_total = compute_all_average_mechanical_powers(omegas,
                                           a_vec,
                                           psi_vec,
                                           M_mat,
                                           C_mat,
                                           A_array,
                                           B_array,
                                           f_hat_ex_array)

    return P_bar_mat, p_bar_total, hydrodynamic_coefficients   






def generate_grid(sep_dis, N_WECs, N_rows, floatingbody_list=None, show_plot=False):
    N_columns = np.ceil(N_WECs/N_rows)
    x_vals = np.arange(0,N_columns) * sep_dis
    y_vals = np.arange(0,N_rows) * sep_dis
    X_grid, Y_grid = np.meshgrid(x_vals,y_vals)
    X_vals = X_grid.flatten()[:N_WECs]
    Y_vals = Y_grid.flatten()[:N_WECs]
    if show_plot:
        if floatingbody_list is not None:
            rad_list = []
            for floatingbody in floatingbody_list:
                vert_mat = floatingbody.mesh.vertices
                radial_dis_list = []
                for i in range(len(vert_mat[:,0])):
                    vec = vert_mat[i,:]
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
save_folder = "figs"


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
        units_string = ' [kN]'

    elif any(dof in inf_dof.lower() for dof in rotational_dofs):
        #rotatinal influenced dof
        units_string = ' [kNm]'
    return units_string


def plot_hydrodynamic_coefficients(list_of_methods, list_of_data, start_ind=0):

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
    leg_size = 8
    l_width_scale = 0 # how much to decrease line width for each method
    m_size_scale = 0 # how much to decrease marker size for each method
    # start_ind = 2 # what index to start plots at

    


    # Added mass figure
    fig, ax = plt.subplots(Q, Q, figsize=(2.5*Q,2.5*Q), sharex=True, sharey=True)
    for i_inf, inf_dof in enumerate(dof_list):
        for i_rad, rad_dof in enumerate(dof_list):
            A_string = ' $A_{' + str(i_inf+1) + str(i_rad+1) + '}$'
            units_string = added_mass_units(inf_dof,rad_dof)

            for k in range(num_methods):
                A_data = list_of_data[k].added_mass.sel(radiating_dof=rad_dof,
                                                        influenced_dof=inf_dof).values
                ax[i_inf, i_rad].plot(omegas[start_ind:],
                            A_data[start_ind:]/1000,
                                marker=marker_list[k],
                                linestyle='-',
                                color=color_list[k],
                                label=list_of_methods[k],
                                linewidth=l_width_vec[k],
                                markersize=m_size_vec[k],
                                zorder= k)

            ax[i_inf,i_rad].set_xlim([np.min(omegas), np.max(omegas)])
            ax[i_inf,i_rad].set_ylabel(A_string + units_string, fontsize=lab_size)
            if i_inf==Q-1:
                ax[i_inf,i_rad].set_xlabel('Frequency [rad/s]', fontsize=lab_size)
    plt.tight_layout()
    handles, labels = [], []
    for axis in ax.flatten():
        for h, l in zip(*axis.get_legend_handles_labels()):
            if l not in labels:  # Avoid duplicate entries
                handles.append(h)
                labels.append(l)
    fig.legend(handles, labels, loc='center left', bbox_to_anchor=(1.01, 0.5), borderaxespad=0, frameon=False)
    fig.savefig(save_folder + "\Added_Mass.pdf", format='pdf', dpi=300, bbox_inches='tight')


    # Radiation damping figure
    fig, ax = plt.subplots(Q, Q, figsize=(2.5*Q,2.5*Q), sharex=True, sharey=True)
    for i_inf, inf_dof in enumerate(dof_list):
        for i_rad, rad_dof in enumerate(dof_list):
            B_string = ' $B_{' + str(i_inf+1) + str(i_rad+1) + '}$'
            units_string = radiation_damping_units(inf_dof,rad_dof)

            for k in range(num_methods):
                B_data = list_of_data[k].radiation_damping.sel(radiating_dof=rad_dof,
                                                        influenced_dof=inf_dof).values
                ax[i_inf, i_rad].plot(omegas[start_ind:],
                            B_data[start_ind:]/1000,
                                marker=marker_list[k],
                                linestyle='-',
                                color=color_list[k],
                                label=list_of_methods[k],
                                linewidth=l_width_vec[k],
                                markersize=m_size_vec[k],
                                zorder= k)

            ax[i_inf,i_rad].set_xlim([np.min(omegas), np.max(omegas)])
            ax[i_inf,i_rad].set_ylabel(B_string + units_string, fontsize=lab_size)
            if i_inf==Q-1:
                ax[i_inf,i_rad].set_xlabel('Frequency [rad/s]', fontsize=lab_size)
    plt.tight_layout()
    handles, labels = [], []
    for axis in ax.flatten():
        for h, l in zip(*axis.get_legend_handles_labels()):
            if l not in labels:  # Avoid duplicate entries
                handles.append(h)
                labels.append(l)
    fig.legend(handles, labels, loc='center left', bbox_to_anchor=(1.01, 0.5), borderaxespad=0, frameon=False)
    fig.savefig(save_folder + "\Radiation_Damping.pdf", format='pdf', dpi=300, bbox_inches='tight')


    # Excitation force figures
    fig_re, ax_re = plt.subplots(Q, N_beta, figsize=(2.5*N_beta,2.5*Q), sharex=True, sharey=True)
    fig_im, ax_im = plt.subplots(Q, N_beta, figsize=(2.5*N_beta,2.5*Q), sharex=True, sharey=True)
    if N_beta==1:
        ax_re=ax_re[:,None]
        ax_im=ax_im[:,None]
    for i_inf, inf_dof in enumerate(dof_list):
        for i_beta, beta in enumerate(betas):
            F_Re_string = ' $\mathrm{Re}(F_{\mathrm{ex},' + str(i_inf+1) + '})$'
            F_Im_string = ' $\mathrm{Im}(F_{\mathrm{ex},' + str(i_inf+1) + '})$'
            units_string = excitation_force_units(inf_dof)

            for k in range(num_methods):
                F_data = list_of_data[k].excitation_force.sel(wave_direction=beta,
                                                        influenced_dof=inf_dof).values
                ax_re[i_inf, i_beta].plot(omegas[start_ind:],
                            np.real(F_data[start_ind:]/1000),
                                marker=marker_list[k],
                                linestyle='-',
                                color=color_list[k],
                                label=list_of_methods[k],
                                linewidth=l_width_vec[k],
                                markersize=m_size_vec[k],
                                zorder= k)
                ax_im[i_inf, i_beta].plot(omegas[start_ind:],
                            np.imag(F_data[start_ind:]/1000),
                                marker=marker_list[k],
                                linestyle='-',
                                color=color_list[k],
                                label=list_of_methods[k],
                                linewidth=l_width_vec[k],
                                markersize=m_size_vec[k],
                                zorder= k)

            ax_re[i_inf,i_beta].set_xlim([np.min(omegas), np.max(omegas)])
            ax_im[i_inf,i_beta].set_xlim([np.min(omegas), np.max(omegas)])
            ax_re[i_inf,i_beta].set_ylabel(F_Re_string + units_string, fontsize=lab_size)
            ax_im[i_inf,i_beta].set_ylabel(F_Im_string + units_string, fontsize=lab_size)
            if i_inf==Q-1:
                ax_re[i_inf,i_beta].set_xlabel('Frequency [rad/s]', fontsize=lab_size)
                ax_im[i_inf,i_beta].set_xlabel('Frequency [rad/s]', fontsize=lab_size)
            if i_inf==0:
                ax_re[i_inf,i_beta].set_title(f'$\\beta$={np.round(beta,2)} [rad]', fontsize=lab_size)
                ax_im[i_inf,i_beta].set_title(f'$\\beta$={np.round(beta,2)} [rad]', fontsize=lab_size)
    plt.tight_layout()
    handles, labels = [], []
    for axis in ax_re.flatten():
        for h, l in zip(*axis.get_legend_handles_labels()):
            if l not in labels:  # Avoid duplicate entries
                handles.append(h)
                labels.append(l)
    fig_re.legend(handles, labels, loc='center left', bbox_to_anchor=(1.01, 0.5), borderaxespad=0, frameon=False)
    fig_im.legend(handles, labels, loc='center left', bbox_to_anchor=(1.01, 0.5), borderaxespad=0, frameon=False)
    fig_re.savefig(save_folder + "\Real_Excitation_Force.pdf", format='pdf', dpi=300, bbox_inches='tight')
    fig_im.savefig(save_folder + "\Imag_Excitation_Force.pdf", format='pdf', dpi=300, bbox_inches='tight')
