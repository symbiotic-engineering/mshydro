import sys
print(sys.executable)

import numpy as np
import capytaine as cpt
import matplotlib.pyplot as plt
import gmsh, pygmsh
from capytaine.io.meshio import load_from_meshio
import xarray as xr
from pathlib import Path
import sys
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))
from src.WecArrayModels.defaultvalues import _default_environment_settings
from WEC_floatingbody_objects import RM3_floatingbody, RM5_floatingbody, CorPower_floatingbody
from plot_info import colors, marker_list, color_list

# Convergence of hydrodynamic coefficnets of individual WECs with panel
# count. Here the hydrodynaimc coefficnets are taken as a proxy for the
# actual isolated body properties (some of which consist of hydrodynamic
# coeffcinets, while others are computed based on these). This is a way
# to isolate affects of panel count on the computation of isolated body
# properties. In other notebooks, we will study convergence of isolated
# body properties with other hyperparamewters.

##################################### Inputs ##############################

# wave frequencies [rad/s]
num_omegas = 1
omegas = np.linspace(0.3, 1.5, num_omegas) # [rad/s]
omegas = np.array([3.0])

# wave directions [rad]
betas = np.array([0.0])

# sea depth [m]
water_depth = 100.0

# fluid density [kg/m^3]
rho = 1000.0

# acceleration due to gravity [m/s^2]
g = 9.81

# Panels
n_meshs = 20
mesh_size_factors = np.linspace(0.3,0.15,n_meshs)

# WEC type
WEC_type = 'RM3'

exclude_excitation_force = False

##############################################################################
def converge_mesh(fun,
                  mesh_size_factors,
                  omegas,
                  betas,
                  water_depth,
                  rho,
                  g):

    added_masses = []
    radiation_dampings = []
    excitation_forces = []
    Froude_Krylov_forces = []
    diffraction_forces = []
    n_panels = []

    for mesh_size_factor in  mesh_size_factors:
        print(f"mesh_size_factor:{mesh_size_factor}")
        fb = fun(mesh_size_factor=mesh_size_factor)
        n_panels.append(fb.mesh.nb_faces)
        input_dict = {"omega":omegas,
                            "wave_direction":betas,
                            "radiating_dof":list(fb.dofs.keys()),
                            "water_depth":water_depth,
                            "rho":rho,
                            "g":g}
        test_matrix = xr.Dataset(coords=input_dict)
        hydrodynamic_coefficients = cpt.BEMSolver().fill_dataset(test_matrix, fb)
        hydrodynamic_coefficients.excitation_force.values = np.conj(hydrodynamic_coefficients.excitation_force.values) # use exp(+i omega t) instead of exp(-i omega t)
        
        added_masses.append(hydrodynamic_coefficients.added_mass.values[0,0,0])
        radiation_dampings.append(hydrodynamic_coefficients.radiation_damping.values[0,0,0])
        excitation_forces.append(hydrodynamic_coefficients.excitation_force.values[0,0,0])
        Froude_Krylov_forces.append(hydrodynamic_coefficients.Froude_Krylov_force.values[0,0,0])
        diffraction_forces.append(hydrodynamic_coefficients.diffraction_force.values[0,0,0])
    return n_panels, added_masses, radiation_dampings, excitation_forces, Froude_Krylov_forces, diffraction_forces


def percent_error(y):
    y_ref = y[-1]
    p_error = 100 * (y-y_ref)/y_ref
    return p_error

if WEC_type=='RM3':
    WEC_floatingbody=RM3_floatingbody
elif WEC_type=='RM5':
    WEC_floatingbody=RM5_floatingbody
elif WEC_type=='CorPower':
    WEC_floatingbody=CorPower_floatingbody


n_panels, added_masses, radiation_dampings, excitation_forces, Froude_Krylov_forces, diffraction_forces = converge_mesh(WEC_floatingbody,
                  mesh_size_factors,
                  omegas,
                  betas,
                  water_depth,
                  rho,
                  g)

plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'
p_conv = 2 # [%]


if exclude_excitation_force == False:
    values = [added_masses, radiation_dampings, np.real(excitation_forces), np.imag(excitation_forces)]
    value_names = ["Added Mass", "Radiation Damping", "Excitation Force (real)", "Excitation Force (imag)"]
else:
    values = [added_masses, radiation_dampings]
    value_names = ["Added Mass", "Radiation Damping"]


percent_error_vals = {}

fig, ax = plt.subplots(figsize=(5, 4), layout='constrained')

ax.axhline(0,color='black')
ax.axhline(p_conv,color='grey',linestyle='--',linewidth=1)
ax.axhline(-p_conv,color='grey',linestyle='--',linewidth=1)

for i, value in enumerate(values):
    percent_error_val = percent_error(value)
    percent_error_vals[value_names[i]]= percent_error_val
    ax.plot(n_panels,
            percent_error_val,
            marker=marker_list[i],
            linestyle='-',
            color=color_list[i],
            label=value_names[i])

ax.set_xscale('log')
ax.set_xlabel("Number of Panels",fontsize=20)
ax.set_ylabel("Percent Error[%]",fontsize=20)
ax.set_xlim([np.min(n_panels), np.max(n_panels)])
ax.set_ylim([-5, 5])
ax.legend(fontsize=11, frameon=False, loc="best")
# ax.grid(True)

convergence_conclusions = {}
for key, values in percent_error_vals.items():
    for i, val in enumerate(values):
        if np.all(np.abs(values[i:])<p_conv):
            index = int(np.where(values==val)[0][0])
            convergence_conclusions[key]={'face radius':mesh_size_factors[index]
                                         ,'number of panels':n_panels[index]}
            break 
min_face_radius = np.max(mesh_size_factors)
max_n_panels = np.min(n_panels)
for key, value in convergence_conclusions.items():
    min_face_radius=np.min([value['face radius'],min_face_radius])
    max_n_panels=np.max([value['number of panels'],max_n_panels])
print(f"Need faces_max_radius<{np.round(min_face_radius,2)} and num_panels>{max_n_panels} to \nacheive {p_conv}% convergence of all hydrodyanamic coefficnets \nat omega={omegas[0]}rad/s.")


file_path = f"Convergence_of_{WEC_type}_WEC_need_faces_max_radius_{np.round(min_face_radius,2)}_num_panels_{max_n_panels}.pdf"

fig.savefig(file_path, format='pdf', dpi=600)



