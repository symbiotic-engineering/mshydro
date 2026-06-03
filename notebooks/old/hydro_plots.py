import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib import rcParams
plt.rcParams['font.family'] = 'serif'
plt.rcParams['text.usetex'] = True


current_dir = Path.cwd()
save_path = current_dir.parent / "figures"

# Colors from https://lospec.com/palette-list/colorblind-16
colors = {
    "pure_black": "#000000",
    "dark_gray": "#252525",
    "medium_gray": "#676767",
    "pure_white": "#ffffff",
    "midnight_navy": "#171723",
    "deep_teal": "#004949",
    "cyan_teal": "#009999",
    "bright_green": "#22cf22",
    "deep_purple": "#490092",
    "royal_blue": "#006ddb",
    "lavender": "#b66dff",
    "hot_pink": "#ff6db6",
    "crimson_red": "#920000",
    "burnt_orange": "#8f4e00",
    "vivid_orange": "#db6d00",
    "soft_yellow": "#ffdf4d",
    "mid_green" : "#117a35",
    "blue" : "#0072B2",
    "orange" : "#E69F00",
    "green" : "#009E73" 
}


marker_list = ['o', 's', 'D', '^', 'v', '<', '>', 'x', 'h', 'p', '*']
color_list = [colors["deep_purple"],
              colors["crimson_red"],
              colors["mid_green"], 
              colors["vivid_orange"],
              colors["royal_blue"],               
              colors["deep_teal"],
              colors["lavender"],
              colors["burnt_orange"],
              colors["cyan_teal"],
              colors["hot_pink"],
              colors["bright_green"]]

def plot_hydrodynamic_coefficinets(list_of_methods, list_of_data, start_ind):
    num_omega = len(list_of_data[0])
    omega_vec = [list_of_data[0][index]['omega'] for index in range(num_omega)]
    num_methods = len(list_of_data)
    Q = len(list_of_data[0][0]['F_ex'])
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
    for i in range(Q):
        for j in range(Q):
            A_string = ' $A_{' + str(i+1) + str(j+1) + '}$'
            for k in range(num_methods):
                A_data = np.array([list_of_data[k][index]['A'] for index in range(len(omega_vec))])
                ax[i, j].plot(omega_vec[start_ind:],
                            A_data[start_ind:,i, j]/1000,
                                marker=marker_list[k],
                                linestyle='-',
                                color=color_list[k],
                                label=list_of_methods[k] + A_string,
                                linewidth=l_width_vec[k],
                                markersize=m_size_vec[k],
                                zorder= k)
            ax[i, j].legend(loc='best', fontsize=leg_size, frameon=False)
            ax[i,j].set_xlim([np.min(omega_vec), np.max(omega_vec)])
            if j==0:
                ax[i,j].set_ylabel('Added Mass [kN/m$\mathrm{s}^2$]', fontsize=lab_size)            
            if i==Q-1:
                ax[i,j].set_xlabel('Frequency [rad/s]', fontsize=lab_size)
    fig.savefig(save_path / "Added_Mass.pdf", format='pdf', dpi=300, bbox_inches='tight')




    # Radiation damping figure
    fig, ax = plt.subplots(Q, Q, figsize=(2.5*Q,2.5*Q), sharex=True, sharey=True)
    for i in range(Q):
        for j in range(Q):
            B_string = ' $B_{' + str(i+1) + str(j+1) + '}$'
            for k in range(num_methods):
                B_data = np.array([list_of_data[k][index]['B'] for index in range(len(omega_vec))])
                ax[i, j].plot(omega_vec[start_ind:],
                            B_data[start_ind:,i, j]/1000,
                                marker=marker_list[k],
                                linestyle='-',
                                color=color_list[k],
                                label=list_of_methods[k] + B_string,
                                linewidth=l_width_vec[k],
                                markersize=m_size_vec[k],
                                zorder= k)

            ax[i, j].legend(loc='best', fontsize=leg_size, frameon=False)
            ax[i,j].set_xlim([np.min(omega_vec), np.max(omega_vec)])
            if j==0:
                ax[i,j].set_ylabel('Damping [kN/ms]', fontsize=lab_size)            
            if i==Q-1:
                ax[i,j].set_xlabel('Frequency [rad/s]', fontsize=lab_size)
    fig.savefig(save_path / "Radiation_Damping.pdf", format='pdf', dpi=300, bbox_inches='tight')



    # Excitation force figure
    fig, ax = plt.subplots(Q, 2, figsize=(5,2.5*Q), sharex=True, sharey=True)
    for i in range(Q):    
        F_Re_string = ' $\mathrm{Re}(F_{\mathrm{ex},' + str(i+1) + '})$'
        F_Im_string = ' $\mathrm{Im}(F_{\mathrm{ex},' + str(i+1) + '})$'
        for k in range(num_methods):
            F_ex_data = np.array([list_of_data[k][index]['F_ex'] for index in range(len(omega_vec))])
            ax[i, 0].plot(omega_vec[start_ind:],
                        np.real(F_ex_data[start_ind:, i])/1000,
                            marker=marker_list[k],
                            linestyle='-',
                            color=color_list[k],
                            label=list_of_methods[k] + F_Re_string,
                            linewidth=l_width_vec[k],
                            markersize=m_size_vec[k],
                            zorder=k)
            ax[i, 1].plot(omega_vec[start_ind:],
                        np.imag(F_ex_data[start_ind:, i])/1000,
                            marker=marker_list[k],
                            linestyle='-',
                            color=color_list[k],
                            label=list_of_methods[k] + F_Im_string,
                            linewidth=l_width_vec[k],
                            markersize=m_size_vec[k],
                            zorder=k)
        ax[i, 0].legend(loc='best', fontsize=0.9*leg_size, frameon=False)
        ax[i, 0].set_xlim([np.min(omega_vec), np.max(omega_vec)])
        ax[i, 0].set_ylabel('Excitation Force [kN/m]', fontsize=lab_size)  
        ax[i, 1].legend(loc='best', fontsize=0.9*leg_size, frameon=False)
        ax[i, 1].set_xlim([np.min(omega_vec), np.max(omega_vec)])        
        if i==Q-1:
            ax[i,0].set_xlabel('Frequency [rad/s]', fontsize=lab_size)
            ax[i,1].set_xlabel('Frequency [rad/s]', fontsize=lab_size)
    fig.savefig(save_path / "Excitation_Force.pdf", format='pdf', dpi=300, bbox_inches='tight')



def max_min_mean(operator, argument):
    if operator == 'max':
        output = np.max(argument, axis=0)
    elif operator == 'min':
        output = np.min(argument, axis=0)
    elif operator == 'mean':
        output = np.mean(argument, axis=0)
    return output


def plot_error(gt_method, list_of_methods, list_of_data, operator, start_ind):

    lab_size = 14

    # function inputs gt_method, list_of_methods, list_of_data, operator, start_ind
    gt_index = list_of_methods.index(gt_method)
    gt_data = list_of_data[gt_index] 
    Q = len(list_of_data[0][0]['F_ex'])
    operator_options = ['max','min','mean']
    operator_names = ['Maximum', 'Minimum', 'Average']
    o_index = operator_options.index(operator)

    # remove ground truth 
    list_of_approx_methods = [m for i, m in enumerate(list_of_methods) if i != gt_index]
    list_of_approx_data = [d for i, d in enumerate(list_of_data) if i != gt_index]

    # get omega_vec
    num_omega = len(list_of_data[0])
    omega_vec = [list_of_data[0][index]['omega'] for index in range(num_omega)]
    all_error_data = []
    coeffs = ['A', 'B', 'F_ex']
    for k in range(len(list_of_approx_methods)): # loop over method types

        # Compute percent error
        error_data = []
        for i in range(len(coeffs)): #loop over type of hydro coeff
            coeff = coeffs[i]
            approx_data = np.array([list_of_approx_data[k][index][coeff] for index in range(len(omega_vec))])
            true_data = np.array([gt_data[index][coeff] for index in range(len(omega_vec))])
            if coeff=='F_ex':
                p_error_real = np.abs(100 * (np.real(approx_data[start_ind:,:,:]) - np.real(true_data[start_ind:,:,:]))/np.real(true_data[start_ind:,:,:]))
                p_error_imag = np.abs(100 * (np.imag(approx_data[start_ind:,:,:]) - np.imag(true_data[start_ind:,:,:]))/np.imag(true_data[start_ind:,:,:]))
                error_data.append(max_min_mean(operator, p_error_real))
                error_data.append(max_min_mean(operator, p_error_imag))                         
            else:
                p_error = np.abs(100 * (approx_data[start_ind:,:,:] - true_data[start_ind:,:,:])/true_data[start_ind:,:,:])
                data = max_min_mean(operator, p_error)
                error_data.append(data)

        # Plot percent error
        fig, ax = plt.subplots(1, 4, figsize=(2.5*(2*2+2),2.5*2), sharex=False, sharey=False)
        global_vmax = max([np.max(d) for d in error_data])
        global_vmin = 0 
        for i in range(len(coeffs)): #loop over type of hydro coeff
            if coeff == "F_ex":        
                im = ax[i].imshow(error_data[i],
                                    cmap='Reds',
                                    interpolation='nearest',
                                    vmin=global_vmin, 
                                    vmax=global_vmax)
                im = ax[i+1].imshow(error_data[i+1],
                                    cmap='Reds',
                                    interpolation='nearest',
                                    vmin=global_vmin, 
                                    vmax=global_vmax)
            else:
                im = ax[i].imshow(error_data[i],
                                    cmap='Reds',
                                    interpolation='nearest',
                                    vmin=global_vmin, 
                                    vmax=global_vmax)

        for a in ax:
            a.set_xticks([])
            a.set_yticks([])

        ax[0].set_title('Added Mass Matrix', fontsize=lab_size)
        ax[1].set_title('Damping Matrix', fontsize=lab_size)
        ax[2].set_title('Real Excitation Force', fontsize=lab_size)
        ax[3].set_title('Imaginary Excitation Force', fontsize=lab_size)
        cbar = fig.colorbar(im)
        cbar.set_label(list_of_approx_methods[k] + ' ' + operator_names[o_index] + ' Percent Error [\%]', fontsize=lab_size)
        fig_name = list_of_approx_methods[k] + '_' + operator_names[o_index] + '_Percent_Error.pdf'
        fig.savefig(save_path / fig_name, format='pdf', dpi=300, bbox_inches='tight')