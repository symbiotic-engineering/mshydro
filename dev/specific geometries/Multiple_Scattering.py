import numpy as np
from scipy.special import hankel1e 
from scipy.special import hankel2e 
from scipy.special import ive as besselie 
from scipy.special import kve as besselke 
import xarray as xr
from scipy import optimize
import capytaine as cpt
import pandas as pd
import time
# import os
# os.environ["OMP_NUM_THREADS"] = "12"
from threadpoolctl import threadpool_info # type: ignore
# from joblib import Parallel, delayed # type: ignore
import hashlib
import json
import pickle
import os
import matplotlib.pyplot as plt
import scipy.sparse as sp
import scipy.linalg as la
from scipy.linalg import lu_factor, lu_solve
from scipy.sparse import csr_matrix




########################################## FIND HYDRODYNAMIC COEFFICIENTS FOR ARRAY ###################################################

def get_hydrodynamic_coefficients(geometry, DOF, X, Y, gamma, h, omega, beta, M, MS_version, max_s, perc_conv,
                                   save_isolated_props=False, use_saved_isolated_props=False, reuse_LU=False, CSR=False):

    g = 9.81
    N = len(DOF[:,0]) # number of bodies
    Q_j = np.sum(DOF == 1, axis=1) # number of DOF (the value of the element) for each body (the number of the column)
    Q = int(np.sum(Q_j)) # total number of DOF of entire array
    Q_j = int(Q_j[0])

    a_R_qj_i, D_i, G_i, a_j, b_j, num_panels = isolated_body_problem_with_cache(geometry, DOF, X, Y, gamma, h, omega, beta, M, g, N, Q_j, Q,
                           save_isolated_props, use_saved_isolated_props)
    
    # print(f"Radiated wave coefficients: {a_R_qj_i}")
    # print(f"Diffraction transfer matrix: {D_i}")
    # print(f"Force transfer matrix: {G_i}")
    # print(f"Added mass matrix: {a_j}")
    # print(f"Damping matrix: {b_j}")


    # a_R_qj_global, D_global, G_i_global, A_j, B_j, num_panels = isolated_body_problem(geometry, DOF, X, Y, gamma, h, omega, beta, M, g, N, Q_j, Q)
    start_time = time.time()
    F_ex_global, A_global, B_global, max_order_s_diff, max_order_s_rad_vec = interaction_problem(a_R_qj_i, D_i, G_i, a_j, b_j, X, Y, beta, h, g, omega, N, M, Q, Q_j, MS_version, max_s, perc_conv, reuse_LU, CSR)
    end_time = time.time()
    # print('Solve interaction problem', end_time-start_time)
    return F_ex_global, A_global, B_global, num_panels, max_order_s_diff, max_order_s_rad_vec


########################################### ISOLATED BODY PROBLEMS ####################################################################

def isolated_body_problem(geometry, DOF, X, Y, gamma, h, omega, beta, M, g, N, Q_j, Q): 

    # N_theta = 100
    # N_h = 100 
    N_theta = 60
    N_h = 60
    k_0 = get_k_0(h,g,omega)
    mesh, isolated_body, num_panels = get_isolated_body_and_mesh(geometry, DOF, show_body=False)
    a_j, b_j, a_R_qj_i = get_isolated_radiation_properties(geometry, isolated_body, omega, N, M, Q, Q_j, k_0, h, g, N_theta, N_h)
    G_i, D_i = get_force_and_diffraction_transfer_matrices(mesh, isolated_body, geometry, N, M,
     Q_j, h, k_0, omega, g, N_theta, N_h, DOF, z_axisymmetry=False)
    return a_R_qj_i, D_i, G_i, a_j, b_j, num_panels 


########################################### INTERACTION PROBLEM #######################################################################

def interaction_problem(a_R_qj_i, D_i, G_i, a_j, b_j, X, Y, beta, h, g, omega, N, M, Q, Q_i, MS_version, max_s, perc_conv, reuse_LU, CSR):

    k_0 = get_k_0(h,g,omega)
    a_R_qj_global = get_a_R_qj_global(a_R_qj_i, N, M, Q, Q_i)
    G_i_global, D_global = get_G_i_global_and_D_global(D_i, G_i, N, M, Q_i)

    # np.set_printoptions(precision=15, suppress=False)
    # print(f'G_i_global: {G_i_global}')

    A_j, B_j = get_A_j_and_B_j(a_j, b_j, Q_i, N)
    a_P_global = get_ambient_incident_wave_coeffs(N, M, beta, k_0, X, Y)
    T_global = get_global_transformation_matrix(X, Y, k_0, N, M)

    np.set_printoptions(precision=15, suppress=False)
    print(f'T_global: {T_global}')




    a_A_qj_global = get_global_radiated_wave_coeffs(a_R_qj_global, T_global, N, M, Q, Q_i)
    
    D_global_times_T_global = get_D_global_times_T_global(D_global, T_global, N, M, CSR)

    max_order_s_diff = 0
    max_order_s_rad_vec = 0

    if MS_version == 'noniterative':
        lu, piv = get_LU_decomp(D_global_times_T_global, N, M)
        a_D_vec = get_diffracted_wave_coeffs_for_ex_force_NMS(lu, piv, D_global, a_P_global, N, M)
        # np.set_printoptions(precision=15, suppress=False)
        # print(f'Diffracted wave coeffs: {np.abs(a_D_vec)}')
        F_ex_global = get_excitation_force_vector_NMS(T_global, a_P_global, a_D_vec, G_i_global, Q, Q_i, N, M)
        a_D_qj_global = get_diffracted_wave_coeffs_for_rad_force_NMS(lu, piv, D_global_times_T_global, D_global, a_A_qj_global, N, M, Q, reuse_LU)
        # print(f'Diffracted wave coeffs from rad: {a_D_qj_global}')
        A_global, B_global = get_added_mass_and_damping_matrices_NMS(a_A_qj_global, T_global, a_D_qj_global,
                                                                      G_i_global, A_j, B_j, omega, N, M, Q, Q_i)
    elif MS_version == 'iterative':
        # max_s = 10 # Maximum order of scattering
        F_ex_global, max_order_s_diff = get_excitation_force_vector_IMS(D_global_times_T_global, D_global, a_P_global, T_global, G_i_global, Q, Q_i, N, M, max_s, perc_conv, CSR)
        A_global, B_global, max_order_s_rad_vec = get_added_mass_and_damping_matrices_IMS(D_global_times_T_global, a_A_qj_global, A_j, B_j, omega, Q_i, Q,
                                                                      N, M, D_global, T_global, G_i_global, max_s, perc_conv, CSR)
    return F_ex_global, A_global, B_global, max_order_s_diff, max_order_s_rad_vec


########################################### GENERAL FUNCTIONS #########################################################################


def compute_signature(geometry, DOF, h, omega, M):

    # Assume all WECs have same DOF
    DOF = DOF[0,:]
    # Convert geometry dict and DOF to JSON-safe formats
    safe_geometry = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in geometry.items()}
    safe_DOF = DOF.tolist() if isinstance(DOF, np.ndarray) else DOF

    data = {
        'geometry': safe_geometry,
        'DOF': safe_DOF,
        'h': h,
        'omega': omega,
        'M': M
    }
    json_data = json.dumps(data, sort_keys=True)
    return hashlib.md5(json_data.encode('utf-8')).hexdigest()



CACHE_DIR = "isolated_props_cache"
os.makedirs(CACHE_DIR, exist_ok=True)

def save_results(signature, results):
    filepath = os.path.join(CACHE_DIR, f"{signature}.pkl")
    with open(filepath, "wb") as f:
        pickle.dump(results, f)

def load_results(signature):
    filepath = os.path.join(CACHE_DIR, f"{signature}.pkl")
    if os.path.exists(filepath):
        with open(filepath, "rb") as f:
            return pickle.load(f)
    return None



def isolated_body_problem_with_cache(geometry, DOF, X, Y, gamma, h, omega, beta, M, g, N, Q_j, Q,
                           save_isolated_props, use_saved_isolated_props):
    
    # Compute unique signature
    signature = compute_signature(geometry, DOF, h, omega, M)

    # If user wants to use saved and exists
    if use_saved_isolated_props:
        cached = load_results(signature)
        if cached is not None:
            print("Loaded cached isolated body properties.")
            return cached['a_R_qj_i'], cached['D_i'], cached['G_i'], \
                   cached['a_j'], cached['b_j'], cached['num_panels']
        else:
            # If not already saved, compute normally 
            print('No cached isolated body properties. Computing isolated body properties.')
            a_R_qj_i, D_i, G_i, a_j, b_j, num_panels = isolated_body_problem(geometry, DOF, X, Y, gamma, h, omega, beta, M, g, N, Q_j, Q)
    else:
        # If do not want to use saved, compute normally
        print('Computing isolated body properties.')
        a_R_qj_i, D_i, G_i, a_j, b_j, num_panels = isolated_body_problem(geometry, DOF, X, Y, gamma, h, omega, beta, M, g, N, Q_j, Q)


    # Save if requested
    if save_isolated_props:
        results = {
            'a_R_qj_i': a_R_qj_i,
            'D_i': D_i,
            'G_i': G_i,
            'a_j': a_j,
            'b_j': b_j,
            'num_panels': num_panels
        }
        save_results(signature, results)
        print("Isolated body properties saved.")
    else:
        print("Isolated body properties not saved.")
    

    return a_R_qj_i, D_i, G_i, a_j, b_j, num_panels



def get_k_0(h,g,omega):

    #Finite depth
    def dispersion_relation(k_0):
        return k_0 * np.tanh(k_0*h)- (omega**2/g)
    k_0 = optimize.newton(dispersion_relation, x0=1e-3, tol=1e-10) 

    # Infinite depth
    # k_0 = omega**2/g
    print(f'omega {omega}, h {h}, g {g}')
    return k_0

def get_isolated_body_and_mesh(geometry, DOF, show_body):  

    # Generating mesh (https://github.com/capytaine/capytaine/blob/master/capytaine/meshes/predefined/cylinders.py)
    if geometry['shape'] == 'vertical_cylinder':
        center = geometry['center']
        length = geometry['length']
        radius = geometry['radius']
        faces_max_radius = geometry['faces_max_radius']
        mesh = cpt.meshes.predefined.mesh_vertical_cylinder(
            radius=radius,
            center=center, 
            length=length, 
            faces_max_radius = faces_max_radius
            ).immersed_part()
    elif geometry['shape'] == 'horizontal_cylinder':
        center = geometry['center']
        length = geometry['length']
        radius = geometry['radius']
        faces_max_radius = geometry['faces_max_radius']
        mesh = cpt.meshes.predefined.mesh_horizontal_cylinder(
            radius=radius,
            center=center, 
            length=length, 
            faces_max_radius = faces_max_radius
            ).immersed_part()
    elif geometry['shape'] == 'sphere':
        center = geometry['center']
        radius = geometry['radius']
        faces_max_radius = geometry['faces_max_radius']
        mesh = cpt.meshes.predefined.mesh_sphere(
            radius=radius,
            center=center, 
            faces_max_radius = faces_max_radius
            ).immersed_part()

    num_panels = len(mesh.faces)

    lid_mesh = mesh.generate_lid(z=-1e-3, faces_max_radius=faces_max_radius)
    # print("Lid mesh exists:", lid_mesh is not None and len(lid_mesh.faces) > 0)
    isolated_body = cpt.FloatingBody(mesh=mesh,lid_mesh=lid_mesh)
    # isolated_body = cpt.FloatingBody(mesh=mesh)

    # print('')

    if DOF[0,0] == 1:
        isolated_body.add_translation_dof(name='Surge')
    if DOF[0,1] == 1:
        isolated_body.add_translation_dof(name='Sway')
    if DOF[0,2] == 1:
        isolated_body.add_translation_dof(name='Heave')
    if DOF[0,3] == 1:
        isolated_body.add_rotation_dof(name='Roll')
    if DOF[0,4] == 1:
        isolated_body.add_rotation_dof(name='Pitch')
    if DOF[0,5] == 1:
        isolated_body.add_rotation_dof(name='Yaw')

    # isolated_body = isolated_body.immersed_part()
    if show_body == True:
        isolated_body.show_matplotlib()
    return mesh, isolated_body, num_panels
    


def get_isolated_radiation_properties(geometry, isolated_body, omega, N, M, Q, Q_j, k_0, h, g, N_theta, N_h):

    problems = [
    cpt.RadiationProblem(body=isolated_body, radiating_dof=dof, omega=omega, water_depth=h)
    for dof in isolated_body.dofs
    ] 
    solver = cpt.BEMSolver()
    start_time = time.time()
    results = solver.solve_all(problems) # solve all radiation problems for isolated_body
    data = cpt.assemble_dataset(results)
    end_time = time.time()
    # print('Solve rad prob',end_time-start_time)
    # Added mass and radiation damping   
    a_j = data['added_mass'].values
    b_j = data['radiation_damping'].values
    
    # Cylindrical surface method for radiated wave coeffs
    # Probe potential
    if geometry['shape'] == 'vertical_cylinder':
        max_radial_dim = geometry['radius']
    elif geometry['shape'] == 'horizontal_cylinder':
        max_radial_dim = np.sqrt((geometry['radius'])**2 + (geometry['length']/2)**2)
    elif geometry['shape'] == 'sphere':
        max_radial_dim = geometry['radius']
    
    # r_0 = max_radial_dim + 2*geometry['faces_max_radius'] # Add slightly more than panel size!
    r_0 = max_radial_dim*1.1 # Add slightly more than panel size!
    
    potential_points = np.zeros((N_theta, N_h, Q_j), dtype=np.complex128)
    theta_vals = np.linspace(0, 2*np.pi, N_theta)
    cos_spacing_args = np.linspace(0, np.pi/2, N_h)
    z_vals = h * (np.cos(cos_spacing_args) - 1) # cosine spacing

    start_time = time.time()
    # Slow
    # point_coordinates = np.zeros((N_theta*N_h,3))
    # l = -1
    # for i in range (N_theta):
    #     for j in range (N_h):
    #         l = l + 1
    #         point_coordinates[l,:] = [r_0 * np.cos(theta_vals[i]), r_0 * np.sin(theta_vals[i]), z_vals[j]]

    theta_grid, z_grid = np.meshgrid(theta_vals, z_vals, indexing='ij')  
    x = r_0 * np.cos(theta_grid)
    y = r_0 * np.sin(theta_grid)
    z = z_grid
    point_coordinates = np.column_stack([x.ravel(), y.ravel(), z.ravel()])    
    
    # Slow
    # for k in range (Q_j): # for each DOF
    #     single_rad_result = results[k] 
    #     print(threadpool_info())
    #     potential_points_list = solver.compute_potential(point_coordinates,single_rad_result)
    #     potential_points[:,:,k] = potential_points_list.reshape((N_theta,N_h)).conj() # Complex conjugate since interaction thery uses e^(i omega t) convention but Captytaine used e^(-i omega t)!!!
    
    all_potentials = [solver.compute_potential(point_coordinates, res) for res in results]
    potential_points = np.conj(1 * np.array(all_potentials).reshape(Q_j, N_theta, N_h).transpose(1, 2, 0))# Complex conjugate since interaction thery uses e^(i omega t) convention but Captytaine used e^(-i omega t)!!!
    # Also, Do Not multiple by i * omega since Capytaine computes rad prob for unit amplitude displacement, not velocity (Nemoh) !
    
    
    end_time = time.time()
    # print('Compute potential',end_time-start_time)

    # Integrate
    start_time = time.time()

    Theta_vals, Z_vals = np.meshgrid(theta_vals, z_vals, indexing='ij') 
    m_vals = np.arange(-M,M+1)
    a_R_qj_i = np.zeros((2*M+1,Q_j),dtype=np.complex128)    

    # part1 = - (1j/(2*np.pi))
    part1 =   (1j/(2*np.pi))
    part2 = (omega/g)
    part3 = (2*np.cosh(k_0*h)/(h*(1+(np.sinh(2*k_0*h)/(2*k_0*h)))))
    part6 = np.cosh(k_0 * (h + Z_vals))
    
    for i in range(2*M+1):
        m = m_vals[i]
        part4 = (1/(hankel2e(m, k_0*r_0) * np.exp(-1j * k_0*r_0)))
        # part5 = np.exp(-1j*m*Theta_vals) 
        part5 = np.exp(-1j*m*Theta_vals)
        for q in range(Q_j):
            Integrand = (  
                part1 
                * part2 
                * part3 
                * part4 
                * potential_points[:, :, q] 
                * part5 
                * part6 
                )
            int_z = np.trapz(Integrand, z_vals, axis=1)
            # fft_result = np.fft.fft(int_z)/N_theta
            # a_R_qj_i[i, q] = fft_result[0]

            a_R_qj_i[i, q] = np.trapz(int_z, theta_vals) # all radiated wave coeffs for WEC i
    end_time = time.time()
    # print('Solve rad prob via integral',end_time-start_time)
    return a_j, b_j, a_R_qj_i

def get_A_j_and_B_j(a_j, b_j, Q_j, N):
    A_j = np.zeros((Q_j,Q_j,N),np.complex128)
    B_j = np.zeros((Q_j,Q_j,N),np.complex128)
    for i in range(N): # assume each WEC is identical
        A_j[:,:,i] = a_j[0]
        B_j[:,:,i] = b_j[0]
    return A_j, B_j

def get_a_R_qj_global(a_R_qj_i, N, M, Q, Q_j):
    a_R_qj_global = np.zeros((2*M+1,Q),dtype=np.complex128)
    for i in range(N): #assume all WECs the same
        a_R_qj_global[:,Q_j*i:Q_j*(i+1)] = a_R_qj_i
    return a_R_qj_global 

def get_sign(number):
    if number > 0:
        return 1
    elif number < 0:
        return -1
    else:  # number is 0
        return 0
    

def get_force_and_diffraction_transfer_matrices(mesh, isolated_body, geometry, N, M, Q_j, h, k_0, omega, g, N_theta, N_h, DOF, z_axisymmetry):
    
    a=1
    if z_axisymmetry == True:
        num_beta = 1
    elif z_axisymmetry == False:
        num_beta = int(np.round((2*M+1)*1.5)) # at least 2M+1 different wave directions 
        num_beta = 40
    num_beta = 10

    beta_vals = np.linspace(0, 2*np.pi, num_beta)
    # Cylindrical surface method for scattered wave coeffs
    if geometry['shape'] == 'vertical_cylinder':
        max_radial_dim = geometry['radius']
    elif geometry['shape'] == 'horizontal_cylinder':
        max_radial_dim = np.sqrt((geometry['radius'])**2 + (geometry['length']/2)**2)
    elif geometry['shape'] == 'sphere':
        max_radial_dim = geometry['radius']
    # r_0 = max_radial_dim + 2*geometry['faces_max_radius'] # Add slightly more than panel size!
    r_0 = max_radial_dim*1.1 # Add slightly more than panel size!

    potential_points = np.zeros((N_theta, N_h, num_beta), dtype=np.complex128)
    theta_vals = np.linspace(0, 2*np.pi, N_theta)
    cos_spacing_args = np.linspace(0, np.pi/2, N_h)
    z_vals = h * (np.cos(cos_spacing_args) - 1) # cosine spacing
    F_ex_beta = np.zeros((Q_j, num_beta),dtype=np.complex128)

    problems = [
            cpt.DiffractionProblem(body=isolated_body, wave_direction=beta, omega=omega, water_depth=h) for beta in beta_vals
            ] # diffraction
    solver = cpt.BEMSolver()

    start_time = time.time()
    results = solver.solve_all(problems, keep_details=True) # solve all radiation problems for isolated_body
    end_time = time.time()
    # print('Solve all dif prob',end_time-start_time)

    data = cpt.assemble_dataset(results)
    F_ex_per_beta = data['excitation_force'].values.conj() # Complex conjugate since interaction thery uses e^(i omega t) convention but Captytaine used e^(-i omega t)!!!

    # Slow
    # point_coordinates = np.zeros((N_theta*N_h,3))
    # l = -1
    # for i in range (N_theta):
    #     for j in range (N_h):
    #         l = l + 1
    #         point_coordinates[l,:] = [r_0 * np.cos(theta_vals[i]), r_0 * np.sin(theta_vals[i]), z_vals[j]]

    theta_grid, z_grid = np.meshgrid(theta_vals, z_vals, indexing='ij')  
    x = r_0 * np.cos(theta_grid)
    y = r_0 * np.sin(theta_grid)
    z = z_grid
    point_coordinates = np.column_stack([x.ravel(), y.ravel(), z.ravel()])


    start_time = time.time()
    # Doing it in parallel is somehow the same speed
    # def compute_potential_for_beta(k):
    #     single_result = results[k]
    #     potential = solver.compute_potential(point_coordinates, single_result)
    #     return potential.reshape((N_theta, N_h))
    # all_potentials = Parallel(n_jobs=-1, verbose=10)(
    #     delayed(compute_potential_for_beta)(k) for k in range(num_beta)
    # ) 
    # potential_points = np.stack(all_potentials, axis=-1)

    # print(F_ex_per_beta)
    # print(np.shape(F_ex_per_beta))
    # F_ex_beta = np.squeeze(F_ex_per_beta, axis=-1)
    F_ex_beta = F_ex_per_beta.reshape(num_beta, Q_j).T
    all_potentials = [solver.compute_potential(point_coordinates, res) for res in results]
    potential_points = np.array(all_potentials).reshape(num_beta, N_theta, N_h).transpose(1, 2, 0).conj()# Complex conjugate since interaction thery uses e^(i omega t) convention but Captytaine used e^(-i omega t)!!!
    
    end_time = time.time()
    # print('Compute potnetial for diff probs',end_time-start_time)

    m_vals = np.arange(-M,M+1)
    start_time = time.time()
    # Integrate
    Theta_vals, Z_vals = np.meshgrid(theta_vals, z_vals, indexing='ij')
    a_D_beta = np.zeros((2*M+1,num_beta),dtype=np.complex128)

    # part1 = - (1j/(2*np.pi)) 
    part1 =  (1j/(2*np.pi))
    part2 = (omega/g)
    part3 = (2*np.cosh(k_0*h)/(h*(1+(np.sinh(2*k_0*h)/(2*k_0*h)))))
    part6 = np.cosh(k_0 * (h + Z_vals))

    for i in range(2*M+1):
        m = m_vals[i]
        part4 = (1/(hankel2e(m, k_0*r_0) * np.exp(-1j * k_0*r_0))) 
        part5 = np.exp(-1j*m*Theta_vals) 
        for k in range(num_beta):
            Integrand = (  
                part1
                * part2 
                * part3 
                * part4 
                * potential_points[:, :, k] 
                * part5 
                * part6 
                )
            int_z = np.trapz(Integrand, z_vals, axis=1)
            a_D_beta[i, k] = np.trapz(int_z, theta_vals)
    end_time = time.time()
    # print('Solve dif prob via integral',end_time-start_time)

    if z_axisymmetry == False:


        # Get incident wave coefficients (assume all WECs are the same)
        # Slow
        # a_P_beta = np.zeros((2*M+1,num_beta),dtype=np.complex128)
        # for i in range (num_beta):
        #     a_P_i = np.zeros((2*M+1,1),dtype=np.complex128)
        #     for ii in range(2*M+1):
        #         m = m_vals[ii]
        #         beta = beta_vals[i]
        #         a_P_beta[ii,i] = a*np.exp(-1j*(beta+np.pi/2)*m)

        m_vals = np.arange(-M, M+1)[:, None]  # shape (2M+1, 1)
        beta_vals = beta_vals[None, :]        # shape (1, num_beta)
        a_P_beta = a * np.exp(-1j * (beta_vals + np.pi/2) * m_vals)  # shape (2M+1, num_beta)

        # Slow
        # Get force transfer matrices
        # G_i = np.zeros((Q_j,2*M+1),dtype=np.complex128)
        # for k in range(Q_j):
        #     G_i[k,:], residuals, rank, s = np.linalg.lstsq(a_P_beta.T, F_ex_beta[k,:],rcond=None)
        # print('Force Transfer Matrix:')
        # print(pd.DataFrame(np.imag(G_i)))

        A_pinv = np.linalg.pinv(a_P_beta.T)  # shape: (2M+1, num_beta)
        G_i = F_ex_beta @ A_pinv.T           # shape: (Q_j, 2M+1)

        # Slow
        # Get global diffraction transfer matrix
        # D_i = np.zeros((2*M+1,2*M+1),dtype=np.complex128)
        # for k in range(2*M+1):
        #     D_i[k,:], residuals, rank, s = np.linalg.lstsq(a_P_beta.T, a_D_beta[k,:],rcond=None)
        # print('Diffraction Transfer Matrix:')
        # print(pd.DataFrame(np.imag(D_i)))

        # A_pinv = np.linalg.pinv(a_P_beta.T)       # (2M+1, num_beta) this was already computed
        D_i = a_D_beta @ A_pinv.T                 # (2M+1, 2M+1)

    elif z_axisymmetry == True:
        
        G_i = np.zeros((Q_j,2*M+1),dtype=np.complex128)

        dof_num = 0

        if DOF[0,0] == 1: # Surge
            for k in range(2*M+1):
                m = m_vals[k]
                if m == 1:
                    G_i[dof_num,k] = 1 * (1j/2) * F_ex_beta[dof_num,0]
                if m == -1:
                    G_i[dof_num,k] = -1 * (1j/2) * F_ex_beta[dof_num,0]
            dof_num = dof_num + 1

        if DOF[0,1] == 1: # Sway
            for k in range(2*M+1):
                m = m_vals[k]
                if m == 1 or m == -1:
                    G_i[dof_num,k] = (-1/2) * F_ex_beta[dof_num,0]
            dof_num = dof_num + 1

        if DOF[0,2] == 1: # Heave
            for k in range(2*M+1):
                m = m_vals[k]
                if m == 0:
                    G_i[dof_num,k] = F_ex_beta[dof_num,0]
            dof_num = dof_num + 1

        if DOF[0,3] == 1: # Roll
            for k in range(2*M+1):
                m = m_vals[k]
                if m == 1 or m == -1:
                    G_i[dof_num,k] = (1/2) * F_ex_beta[dof_num,0]
            dof_num = dof_num + 1

        if DOF[0,4] == 1: # Pitch
            for k in range(2*M+1):
                m = m_vals[k]
                if m == 1:
                    G_i[dof_num,k] = 1 * (1j/2) * F_ex_beta[dof_num,0]
                if m == -1:
                    G_i[dof_num,k] = -1 * (1j/2) * F_ex_beta[dof_num,0]
            dof_num = dof_num + 1

        # Yaw (forces are always zero due to symmetry)

        # Slow
        # print('Sym Force Transfer Matrix:')
        # print(pd.DataFrame(np.imag(G_i)))
        # D_i = np.zeros((2*M+1,2*M+1),dtype=np.complex128)
        # for k in range(2*M+1):
        #     m = m_vals[k]
        #     D_i[k,k] = np.exp(-1j*m*np.pi/2)*a_D_beta[k,0]
        # print('Sym Diffraction Transfer Matrix:')
        # print(pd.DataFrame(np.imag(D_i)))


        diag_values = np.exp(-1j * m_vals * np.pi / 2) * a_D_beta[:, 0]
        D_i = np.diag(diag_values) 

    # print('G_i',G_i.shape)  
    
    return G_i, D_i


def zero_small_entries_np(A, tol=1e-8):

    A = A.copy()
    A[np.abs(A) < tol] = 0
    return A




def get_G_i_global_and_D_global(D_i, G_i, N, M, Q_j):

    G_i_global = np.zeros((Q_j,2*M+1,N),dtype=np.complex128) # These are N force transfer matrices.
    for i in range(N):
        G_i_global[:,:,i] = G_i    
    
    D_global =  np.zeros((N*(2*M+1),N*(2*M+1)),dtype=np.complex64) 
    for i in range (N):
        D_global[(2*M+1)*i:(2*M+1)*(i+1), (2*M+1)*i:(2*M+1)*(i+1)] = D_i

    return G_i_global, D_global

# Slow
# def get_ambient_incident_wave_coeffs(N, M, beta, k_0, X, Y):
#     a=1
#     a_P_global = np.zeros((N*(2*M+1),1),dtype=np.complex128)
#     for i in range (N):
#         a_P_i = np.zeros((2*M+1,1),dtype=np.complex128)
#         m_vec = np.arange(-M,M+1)
#         for ii in range(2*M+1):
#             m = m_vec[ii]
#             a_P_i[ii] = a*np.exp(-1j*k_0*(X[i]*np.cos(beta)+Y[i]*np.sin(beta)))*np.exp(-1j*(beta+np.pi/2)*m)
#         a_P_global[i*(2*M+1):(i+1)*(2*M+1)] = a_P_i
#     return a_P_global 

def get_ambient_incident_wave_coeffs(N, M, beta, k_0, X, Y):
    a = 1
    m_vec = np.arange(-M, M+1)  # shape (2M+1,)
    
    # Reshape for broadcasting
    m_vec = m_vec[None, :]               # (1, 2M+1)
    X = X[:, None]                       # (N, 1)
    Y = Y[:, None]                       # (N, 1)

    # Compute terms
    spatial_phase = np.exp(-1j * k_0 * (X * np.cos(beta) + Y * np.sin(beta)))  # (N, 1)
    harmonic_phase = np.exp(-1j * (beta + np.pi/2) * m_vec)                    # (1, 2M+1)

    # Combine and flatten
    a_P_global = a * spatial_phase * harmonic_phase  # shape (N, 2M+1)
    return a_P_global.reshape(N*(2*M+1), 1)


# Slow
# def get_global_transformation_matrix(X, Y, k_0, N, M): 
#     T_global =  np.zeros((N*(2*M+1),N*(2*M+1)),dtype=np.complex128) 
#     m_vals = np.arange(-M,M+1)
#     n_vals = np.arange(-M,M+1)
#     for i in range (N):
#         for j in range(N):
#             if i != j: # all block diagonals are zero matrices
#                 L_ij = np.sqrt((X[i]-X[j])**2 + (Y[i]-Y[j])**2)
#                 alpha_ij = np.arctan2(Y[i]-Y[j],X[i]-X[j])       
#                 T_ij = np.zeros((2*M+1,2*M+1),dtype=np.complex128)
#                 for l in range(2*M+1):                               
#                     for k in range(2*M+1):
#                         m = m_vals[l]
#                         n = n_vals[k]
#                         T_ij[l,k] = hankel2e(m-n, k_0*L_ij) * np.exp(1j * k_0*L_ij) * np.exp(1j*(m-n)*alpha_ij)
#                 T_global[(2*M+1)*i:(2*M+1)*(i+1), (2*M+1)*j:(2*M+1)*(j+1)] = T_ij.T
#     return T_global

def get_global_transformation_matrix(X, Y, k_0, N, M):
    size = N * (2*M+1)
    T_global = np.zeros((size, size), dtype=np.complex128)
    m_vals = np.arange(-M, M+1)

    print(f'k_0 {k_0}')
    
    m_mat = m_vals[:, None]     # (2M+1, 1)
    n_mat = m_vals[None, :]     # (1, 2M+1)
    diff_mat = m_mat - n_mat    # (2M+1, 2M+1)
    
    for i in range(N):
        for j in range(N):
            if i != j:
                L_ij = np.sqrt((X[i] - X[j])**2 + (Y[i] - Y[j])**2)
                alpha_ij = np.arctan2(Y[i] - Y[j], X[i] - X[j])
                
                # Compute T_ij with broadcasting
                T_ij = hankel2e(diff_mat, k_0 * L_ij) \
                     * np.exp(-1j * k_0 * L_ij) \
                     * np.exp(-1j * diff_mat * alpha_ij)
                
                # Assign transposed block
                T_global[(2*M+1)*i:(2*M+1)*(i+1),
                         (2*M+1)*j:(2*M+1)*(j+1)] = T_ij.T
    return T_global



def get_global_radiated_wave_coeffs(a_R_qj_global, T_global, N, M, Q, Q_i):

    a_A_qj_global = np.zeros((N*(2*M+1),Q),dtype=np.complex128) # This is also something new I am defining. Each column cooresponds to a DOF the array. Each column is used in the matrix solve equation.
    for i in range(N): # WEC that waves are incident to
        for q in range(Q):
            j = int(np.floor(q/Q_i)) # WEC that is moving
            if i == j:
                a_A_qj_global[(2*M+1)*i:(2*M+1)*(i+1),q] = np.zeros_like(a_R_qj_global[:,q])
            else:
                a_A_qj_global[(2*M+1)*i:(2*M+1)*(i+1),q] = T_global[(2*M+1)*i:(2*M+1)*(i+1), (2*M+1)*j:(2*M+1)*(j+1)] @ a_R_qj_global[:,q]
    return a_A_qj_global




def get_diffracted_wave_coeffs_for_ex_force_NMS(lu, piv, D_global, a_P_global, N, M):

    a_D_vec = lu_solve((lu, piv), D_global @ a_P_global)
    # a_D_vec = np.linalg.solve(np.eye(N*(2*M+1)) - (D_global_times_T_global), D_global @ a_P_global)


    # A = np.eye(N*(2*M+1)) - (D_global @ T_global)
    # fig, ax = plt.subplots(figsize=(5,5))
    # # Plot sparsity pattern
    # ax.spy(A, markersize=5)
    # ax.set_title("Sparsity pattern of A")
    # ax.set_xlabel("Columns")
    # ax.set_ylabel("Rows")
    # fig.savefig("sparsity_pattern.jpg", dpi=300, bbox_inches="tight")

    # n, m = A.shape
    # if n != m:
    #     raise ValueError("Matrix is not square, density check assumes square system.")

    # # Count nonzeros
    # if sp.issparse(A):
    #     nnz = A.nnz
    # else:
    #     nnz = np.count_nonzero(A)

    # # Compute density
    # density = nnz / (n * n)

    # print(f"Matrix size: {n} x {n}")
    # print(f"Nonzeros: {nnz}")
    # print(f"Density: {density:.6f} ({density*100:.4f} %)")

    # # Simple recommendation
    # if density < 0.01:   # < 1%
    #     print("→ Very sparse (<1% nonzeros): try sparse LU (splu).")
    # else:
    #     print("→ Not very sparse: dense LU may be competitive.")

    return a_D_vec


def get_excitation_force_vector_NMS(T_global, a_P_global, a_D_vec, G_i_global, Q, Q_i, N, M):

    F_ex_global = np.zeros((Q,1), dtype=np.complex128)
    for i in range(N):
        F_ex_global[i*Q_i:(i+1)*Q_i] = G_i_global[:,:,i] @ (a_P_global[i*(2*M+1):(i+1)*(2*M+1)] + T_global[(2*M+1)*i:(2*M+1)*(i+1),:] @ a_D_vec)
    return F_ex_global


def get_diffracted_wave_coeffs_for_rad_force_NMS(lu, piv, D_global_times_T_global, D_global, a_A_qj_global, N, M, Q, reuse_LU):

    a_D_qj_global = np.zeros((N*(2*M+1), Q), dtype=np.complex128)
    
    if reuse_LU:
        for q in range(Q):
            a_D_qj_global[:,q] = lu_solve((lu, piv), D_global @ a_A_qj_global[:,q]) 
        return a_D_qj_global 
    else:    
        for q in range(Q):
            lu, piv = get_LU_decomp(D_global_times_T_global, N, M)
            a_D_qj_global[:,q] = lu_solve((lu, piv), D_global @ a_A_qj_global[:,q])
    
    np.set_printoptions(precision=15, suppress=False)
    # print(f'Diffracted wave coeffs from rad: {np.abs(a_D_qj_global)}')
            
    return a_D_qj_global 


# What it should be
def get_added_mass_and_damping_matrices_NMS(a_A_qj_global, T_global, a_D_qj_global, G_i_global, A_j, B_j, omega, N, M, Q, Q_i):

    F_R_global = np.zeros((Q,Q), dtype=np.complex128)
    for i in range(N): # influenced
        for q in range(Q): # due to DOF
            a_I_i_qj =  (a_A_qj_global[(2*M+1)*i:(2*M+1)*(i+1),q] + T_global[(2*M+1)*i:(2*M+1)*(i+1),:] @ a_D_qj_global[:,q])
            j = int(np.floor(q/Q_i)) # WEC that is moving
            qj = q - Q_i * j # DOF number of WEC j that q is
            if i != j:
                F_R_i_qj = G_i_global[:,:,i] @ a_I_i_qj # force on WEC i due to motion qj
            elif i == j:
                F_R_i_qj = (omega**2 * A_j[:,qj,j] - 1j * omega * B_j[:,qj,j]) + G_i_global[:,:,i] @ a_I_i_qj # force on WEC i due to motion qj
            F_R_global[Q_i*i:Q_i*(i+1),q] = F_R_i_qj 

    A_global = (1/omega**2) * np.real(F_R_global) # Added mass matrix for array
    B_global = (-1/omega) * np.imag(F_R_global) # Radiation damping matrix for array
    return A_global, B_global

    # # Contribution from scattered waves
    # a_I_i_qj =  a_A_qj_global + T_global @ a_D_qj_global
    # F_R_scatter = G_i_global @ a_I_i_qj

    # # Contributions from radiating in isolation
    # A_j_global = np.zeros((Q,Q), dtype=np.complex128)
    # B_j_global = np.zeros((Q,Q), dtype=np.complex128)
    # for i in range(N):
    #     A_j_global[Q_i*i:Q_i*(i+1),Q_i*i:Q_i*(i+1)] = A_j[:,:,i]
    #     B_j_global[Q_i*i:Q_i*(i+1),Q_i*i:Q_i*(i+1)] = B_j[:,:,i]

    # F_R_isolated = omega**2 * A_j_global - 1j * omega * B_j_global 

    # F_R_global = F_R_scatter + F_R_isolated

    # A_global = (1/omega**2) * np.real(F_R_global) # Added mass matrix for array
    # B_global = (-1/omega) * np.imag(F_R_global) # Radiation damping matrix for array
    # return A_global, B_global






# What kinda worked, but made no sense (I had to switch the real and imaginary parts of F_R)
# def get_added_mass_and_damping_matrices(a_A_qj_global, T_global, a_D_qj_global, G_i_global, A_j, B_j, omega, N, M, Q, Q_i):

#     # print('G_i_global',G_i_global.shape)
#     # print('A_j', A_j.shape)
#     # print('B_j', B_j.shape)

#     F_R_global = np.zeros((Q,Q), dtype=np.complex128)
#     for i in range(N): # influenced
#         for q in range(Q): # due to DOF
#             a_I_i_qj =  (a_A_qj_global[(2*M+1)*i:(2*M+1)*(i+1),q] + T_global[(2*M+1)*i:(2*M+1)*(i+1),:] @ a_D_qj_global[:,q])
#             j = int(np.floor(q/Q_i)) # WEC that is moving
#             qj = q - Q_i * j # DOF number of WEC j that q is

#             # print('i',i)
#             # print('j',j)
#             # print('qj',qj)
#             if i != j:
#                 F_R_i_qj = G_i_global[:,:,i] @ a_I_i_qj # force on WEC i due to motion qj
#             elif i == j:
#                 F_R_i_qj = (1j * omega**2 * A_j[:,qj,j] - omega * B_j[:,qj,j]) + G_i_global[:,:,i] @ a_I_i_qj # force on WEC i due to motion qj
#             F_R_global[Q_i*i:Q_i*(i+1),q] = F_R_i_qj 

#     A_global = (1/omega**2) * np.imag(F_R_global) # Added mass matrix for array
#     B_global = (-1/omega) * np.real(F_R_global) # Radiation damping matrix for array
#     return A_global, B_global


    # print('a_A_qj_global',a_A_qj_global[(2*M+1)*i:(2*M+1)*(i+1),q].shape)
    # print('T_global',T_global[(2*M+1)*i:(2*M+1)*(i+1),:].shape)
    # print('a_D_qj_global',a_D_qj_global[:,q].shape)







def zero_out(array):
    tolerance=1e10
    A = array
    bool_array = np.abs(A)<tolerance
    A[bool_array]=0
    return A



def get_D_global_times_T_global(D_global, T_global, N, M, CSR): # avoid repeating computations

    if CSR:
        D_global = zero_out(D_global)
        T_global = zero_out(T_global)
        # print(T_global)
        D_global = csr_matrix(D_global)
        T_global = csr_matrix(T_global)
        D_global_times_T_global = D_global @ T_global
        D_global_times_T_global = D_global_times_T_global.toarray()

    else:
        D_global_times_T_global = np.zeros((N*(2*M+1),N*(2*M+1)), dtype=np.complex128)
        for i in range(N):
            for j in range(N):
                if i != j:  # avoid multiplying unecessarily by zero matrices
                    D_global_times_T_global[i*(2*M+1):(i+1)*(2*M+1), j*(2*M+1):(j+1)*(2*M+1)] = D_global[i*(2*M+1):(i+1)*(2*M+1),i*(2*M+1):(i+1)*(2*M+1)] @ T_global[i*(2*M+1):(i+1)*(2*M+1),j*(2*M+1):(j+1)*(2*M+1)] 

    
    
    # plt.figure(figsize=(5,5))
    # plt.spy(zero_small_entries_np(D_global_times_T_global), markersize=2)
    # plt.title("Sparsity pattern of A")
    # plt.show()


    # D_global_times_T_global = zero_small_entries_np(D_global_times_T_global) 
    # A = D_global_times_T_global 

    # density = np.count_nonzero(A) / A.size
    # sparsity = 1 - density

    # print(f"Density:  {density*100:.3f}%")
    # print(f"Sparsity: {sparsity*100:.3f}%")
    
    
    return D_global_times_T_global


def get_LU_decomp(D_global_times_T_global, N, M):
    lu, piv = lu_factor(np.eye(N*(2*M+1)) - (D_global_times_T_global))
    return lu, piv




def get_excitation_force_vector_IMS(D_global_times_T_global, D_global, a_P_global, T_global, G_i_global, Q, Q_i, N, M, max_s, perc_conv, CSR):

    # s=0 scattered coeffs
    a_D_global_all_orders = np.zeros((N*(2*M+1),max_s), dtype=np.complex128)
    a_I_global_all_orders = np.zeros((N*(2*M+1),max_s), dtype=np.complex128)
    a_I_total_global = np.zeros((N*(2*M+1),1), dtype=np.complex128)
    a_I_total_global = a_P_global
    a_I_global_all_orders[:,0] = np.squeeze(a_I_total_global)
    for i in range(N): # avoid multiplying unecessarily by zero matrices
        a_D_global_all_orders[i*(2*M+1):(i+1)*(2*M+1),0] = D_global[i*(2*M+1):(i+1)*(2*M+1),i*(2*M+1):(i+1)*(2*M+1)] @ a_P_global[i*(2*M+1):(i+1)*(2*M+1),0] 

    # s>0 scattered coeffs
    s = 1 # order of scattering
    c = 100 # percent convergence
    a_D_global_new = np.zeros((N*(2*M+1),1), dtype=np.complex128)
    while s <= max_s-1 and c >= perc_conv:
        a_D_global_new[:,0] = D_global_times_T_global @ a_D_global_all_orders[:, s-1]
        a_D_global_all_orders[:,s] = a_D_global_new[:,0]
        # print('Norm of diffracted coeffs:',np.linalg.norm(a_D_global_new[:,0]))
        # for i in range(N):
            # print((a_I_total_global[i*(2*M+1):(i+1)*(2*M+1),0] + T_global[i*(2*M+1):(i+1)*(2*M+1),i*(2*M+1):(i+1)*(2*M+1)] @ a_D_global_new[i*(2*M+1):(i+1)*(2*M+1),:]).shape)
            # print((T_global[i*(2*M+1):(i+1)*(2*M+1),i*(2*M+1):(i+1)*(2*M+1)] @ a_D_global_new[i*(2*M+1):(i+1)*(2*M+1),:]).shape)
            # print(a_I_total_global[i*(2*M+1):(i+1)*(2*M+1),:].shape)
            # print('Addition: ',  np.linalg.norm(T_global @ a_D_global_new))
            # a_I_total_global[i*(2*M+1):(i+1)*(2*M+1),:] = (a_I_total_global[i*(2*M+1):(i+1)*(2*M+1),:] + T_global[i*(2*M+1):(i+1)*(2*M+1),i*(2*M+1):(i+1)*(2*M+1)] @ a_D_global_new[i*(2*M+1):(i+1)*(2*M+1),:])       
        # print(a_D_global_new.shape)
        # print(a_D_global_all_orders[:, s-1].shape)
        # print((a_D_global_all_orders[:, s-1].reshape(-1,1)).shape)
        
        a_I_total_global = (a_I_total_global + T_global @ a_D_global_all_orders[:, s-1].reshape(-1,1))  
        # print(a_I_total_global.shape) 
        
        # print(a_I_total_global.shape)
        # print('Norm of incident coeffs:',np.linalg.norm(a_I_total_global))
        a_I_global_all_orders[:,s] = np.squeeze(a_I_total_global)

        # Compute convergence
        c = 100 * np.linalg.norm(a_I_global_all_orders[:,s-1]-a_I_global_all_orders[:,s])/np.linalg.norm(a_I_global_all_orders[:,s])
        # print('c',c)

        # print('after')
        s = s + 1

        # a_D_global_new = D_global @ T_global @ a_D_global_all_orders[:,-1].reshape(-1, 1) # Takes a_D from previous order and converts to column vector with same number of rows
        # a_D_global_all_orders = np.hstack((a_D_global_all_orders, a_D_global_new))

    max_order_s_diff = s
    
    # Find total wave coefficients incident to each WEC
    # a_I_total_global = np.zeros((N*(2*M+1),1), dtype=np.complex128)
    # for i in range(N):
    #     a_I_total_global[i*(2*M+1):(i+1)*(2*M+1),0] = a_P_global[i*(2*M+1):(i+1)*(2*M+1),0] + np.sum(T_global[i*(2*M+1):(i+1)*(2*M+1),i*(2*M+1):(i+1)*(2*M+1)] @ a_D_global_all_orders[i*(2*M+1):(i+1)*(2*M+1),:], axis=1) # sum all diffracted waves from all orders with incident wave
        
    # print(a_I_global_all_orders)

    # Plot convergence of order of scattering
    # s_orders = np.arange(0, int(max_s-1), dtype=int)
    # Percent_Dif = np.zeros(len(s_orders))
    # # print(Percent_Dif.shape)
    # for s in s_orders:
    #     # print(np.linalg.norm(a_I_global_all_orders[:,s]))
    #     Percent_Dif[s] = 100 * np.linalg.norm(a_I_global_all_orders[:,s+1]-a_I_global_all_orders[:,s])/np.linalg.norm(a_I_global_all_orders[:,s])
        # Percent_Dif[s] = np.linalg.norm(a_I_global_all_orders[:,s])
                                          
    # print('Percent_Dif',Percent_Dif[0])


    # fig, ax = plt.subplots(figsize=(4,3))
    # ax.plot(s_orders+2,Percent_Dif, marker='o', color='black', linewidth=2, markersize=5, label='Incident Wave Coefficient')
    # ax.set_xlabel('Order of Scattering', fontsize=16)
    # ax.set_ylabel('Percent Change [$\%$]', fontsize=16)
    # ax.set_yscale('log')
    # ax.set_title('Diffraction Problem', fontsize=16)
    # ax.axhline(y=5, color='red', linestyle='--', linewidth=1, label='5$\%$')
    # ax.legend(loc='best',fontsize=12,frameon=False)
    # fig.savefig("Convergence of Order of Scattering.jpg", format='jpeg', dpi=300, bbox_inches='tight')


    # print(a_I_total_global.shape)
    # i=1
    # print((G_i_global[:,:,i] @ a_I_total_global[i*(2*M+1):(i+1)*(2*M+1),:]).shape)



    F_ex_global = np.zeros((Q,1), dtype=np.complex128)
    for i in range(N):
        F_ex_global[i*Q_i:(i+1)*Q_i] = G_i_global[:,:,i] @ a_I_total_global[i*(2*M+1):(i+1)*(2*M+1),:]

    

    return F_ex_global, max_order_s_diff










def get_added_mass_and_damping_matrices_IMS(D_global_times_T_global, a_A_qj_global, A_j, B_j, omega, Q_i, Q, N, M, D_global, T_global, G_i_global, max_s, perc_conv, CSR):

    a_I_total_global = np.zeros((N*(2*M+1),Q), dtype=np.complex128)
    max_order_s_rad_vec = np.zeros(Q)

    for j in range(Q):
        a_I_total_global_q_j_all_orders = np.zeros((N*(2*M+1),max_s), dtype=np.complex128)
        a_I_total_global_q_j = np.zeros((N*(2*M+1),1), dtype=np.complex128)
        a_I_total_global_q_j = a_A_qj_global[:,j].reshape(-1,1)
        # print('size a_I_total_global_q_j',a_I_total_global_q_j.shape)

        # s=0 scattered coeffs
        a_D_global_all_orders = np.zeros((N*(2*M+1),max_s), dtype=np.complex128)
        for i in range(N):
            a_D_global_all_orders[i*(2*M+1):(i+1)*(2*M+1),0] = D_global[i*(2*M+1):(i+1)*(2*M+1),i*(2*M+1):(i+1)*(2*M+1)] @ a_A_qj_global[i*(2*M+1):(i+1)*(2*M+1),j]

        

        # s>0 scattered coeffs
        s = 1 # order of scattering
        c = 100 # percent converge
        a_D_global_new = np.zeros((N*(2*M+1),1), dtype=np.complex128)
        while s <= max_s-1 and c >= perc_conv:
            a_D_global_new[:,0] = D_global_times_T_global @ a_D_global_all_orders[:,s-1]
            a_D_global_all_orders[:,s] = a_D_global_new[:,0]

            # print('size T_global @ a_D_global_new', (T_global @ a_D_global_new).shape)

            a_I_total_global_q_j = (a_I_total_global_q_j + T_global @ a_D_global_all_orders[:,s-1].reshape(-1,1))  
            a_I_total_global_q_j_all_orders[:,s] = np.squeeze(a_I_total_global_q_j)

            c = 100 * np.linalg.norm(a_I_total_global_q_j_all_orders[:,s-1]-a_I_total_global_q_j_all_orders[:,s])/np.linalg.norm(a_I_total_global_q_j_all_orders[:,s])
            # print('c',c)
            s = s + 1

            # a_D_global_new = D_global @ T_global @ a_D_global_all_orders[:,-1].reshape(-1, 1) # Takes a_D from previous order and converts to column vector with same number of rows
            # a_D_global_all_orders = np.hstack((a_D_global_all_orders, a_D_global_new))

        max_order_s_rad_vec[j] = s



        # # Plot convergence of order of scattering
        # s_orders = np.arange(0, int(max_s-1), dtype=int)
        # Percent_Dif = np.zeros(len(s_orders))
        # # print(Percent_Dif.shape)
        # for s in s_orders:
        #     # print(np.linalg.norm(a_I_global_all_orders[:,s]))
        #     Percent_Dif[s] = 100 * np.linalg.norm(a_I_total_global_q_j_all_orders[:,s+1]-a_I_total_global_q_j_all_orders[:,s])/np.linalg.norm(a_I_total_global_q_j_all_orders[:,s])
        #     # Percent_Dif[s] = np.linalg.norm(a_I_global_all_orders[:,s])
                                            
        # # print('Percent_Dif',Percent_Dif[0])


        # fig, ax = plt.subplots(figsize=(4,3))
        # ax.plot(s_orders+2,Percent_Dif, marker='o', color='black', linewidth=2, markersize=5, label='Incident Wave Coefficient')
        # ax.set_xlabel('Order of Scattering', fontsize=16)
        # ax.set_ylabel('Percent Change [$\%$]', fontsize=16)
        # ax.set_title('Radiation Problem', fontsize=16)
        # ax.set_yscale('log')
        # ax.axhline(y=5, color='red', linestyle='--', linewidth=1, label='5$\%$')
        # ax.legend(loc='best',fontsize=12,frameon=False)

        a_I_total_global[:,j] = np.squeeze(a_I_total_global_q_j)





        
        # Find total wave coefficients incident to each WEC
        # for i in range(N):
        #     # print(a_A_qj_global[i*(2*M+1):(i+1)*(2*M+1),j].reshape(-1).shape)
        #     # print(np.sum(T_global[i*(2*M+1):(i+1)*(2*M+1),i*(2*M+1):(i+1)*(2*M+1)] @ a_D_global_all_orders[i*(2*M+1):(i+1)*(2*M+1),:], axis=1).shape)
        #     a_I_total_global[i*(2*M+1):(i+1)*(2*M+1),j] = a_A_qj_global[i*(2*M+1):(i+1)*(2*M+1),j].reshape(-1) + np.sum(T_global[i*(2*M+1):(i+1)*(2*M+1),i*(2*M+1):(i+1)*(2*M+1)] @ a_D_global_all_orders[i*(2*M+1):(i+1)*(2*M+1),:], axis=1) # sum all diffracted waves from all orders with incident wave

        # # Find scattered wave coefficients at each order of scattering
        # a_D_global_all_orders = D_global @ a_A_qj_global[:,j].reshape(-1, 1)
        # s = 0 # order of scattering
        # while s <= max_s:
        #     a_D_global_new = D_global @ T_global @ a_D_global_all_orders[:,-1].reshape(-1, 1) # Takes a_D from previous order and converts to column vector with same number of rows
        #     a_D_global_all_orders = np.hstack((a_D_global_all_orders, a_D_global_new))
        #     s = s + 1
        
        # # Find total wave coefficients incident to each WEC
        # a_I_total_global[:,j] = a_A_qj_global[:,j] + np.sum(T_global @ a_D_global_all_orders, axis=1) # sum all diffracted waves from all orders with incident wave


    # # Contribution from scattered waves
    # F_R_scatter = np.zeros((Q,1), dtype=np.complex128)
    # for i in range(N):
    #     F_R_scatter[i*Q_i:(i+1)*Q_i,:] = G_i_global[i*Q_i:(i+1)*Q_i, i*(2*M+1):(i+1)*(2*M+1)] @ a_I_total_global[i*(2*M+1):(i+1)*(2*M+1),:]

    # Contributions from radiating in isolation
    # A_j_global = np.zeros((Q,Q), dtype=np.complex128)
    # B_j_global = np.zeros((Q,Q), dtype=np.complex128)
    # for i in range(N):
    #     A_j_global[Q_i*i:Q_i*(i+1),Q_i*i:Q_i*(i+1)] = A_j[:,:,i]
    #     B_j_global[Q_i*i:Q_i*(i+1),Q_i*i:Q_i*(i+1)] = B_j[:,:,i]

    # F_R_isolated = omega**2 * A_j_global - 1j * omega * B_j_global 

    # F_R_global = F_R_scatter + F_R_isolated

    # A_global = (1/omega**2) * np.real(F_R_global) # Added mass matrix for array
    # B_global = (-1/omega) * np.imag(F_R_global) # Radiation damping matrix for array   


    # return A_global, B_global

    # print('DONE')
    F_R_global = np.zeros((Q,Q), dtype=np.complex128)
    for i in range(N): # influenced
        for q in range(Q): # due to DOF
            j = int(np.floor(q/Q_i)) # WEC that is moving
            qj = q - Q_i * j # DOF number of WEC j that q is
            if i != j:
                F_R_i_qj = G_i_global[:,:,i] @ a_I_total_global[i*(2*M+1):(i+1)*(2*M+1),q] # force on WEC i due to motion qj
            elif i == j:
                F_R_i_qj = (omega**2 * A_j[:,qj,j] - 1j * omega * B_j[:,qj,j]) + G_i_global[:,:,i] @ a_I_total_global[i*(2*M+1):(i+1)*(2*M+1),q] # force on WEC i due to motion qj
            F_R_global[Q_i*i:Q_i*(i+1),q] = F_R_i_qj 

    A_global = (1/omega**2) * np.real(F_R_global) # Added mass matrix for array
    B_global = (-1/omega) * np.imag(F_R_global) # Radiation damping matrix for array
    return A_global, B_global, max_order_s_rad_vec








        


    
    



    



