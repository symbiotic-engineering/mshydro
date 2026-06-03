import numpy as np
from scipy.special import hankel2e 
from scipy import optimize
import capytaine as cpt
import time
import hashlib
import json
import pickle
import os
from scipy.linalg import lu_factor, lu_solve
from scipy.sparse import csr_matrix
import matplotlib.pyplot as plt
from matplotlib import rcParams
plt.rcParams['font.family'] = 'serif'
plt.rcParams['text.usetex'] = True







def get_max_radial_dim(mesh, scale=1.1):
    points = np.array(mesh.vertices)
    max_radial_dim = np.max(np.sqrt(points[:, 0]**2 + points[:, 1]**2))            
    r_0 = max_radial_dim*scale # Add slightly more than panel size!
    return r_0

def H2eEnvelope(k0Lij):
    return np.sqrt(2/(np.pi*k0Lij))




def get_isolated_radiation_properties(isolated_body, omega, M, k_0, h, g, N_theta, N_h):

    Q_j = len(isolated_body.dofs)

    problems = [
    cpt.RadiationProblem(body=isolated_body, radiating_dof=dof, omega=omega, water_depth=h)
    for dof in isolated_body.dofs
    ] 
    solver = cpt.BEMSolver()
    # start_time = time.time()
    results = solver.solve_all(problems) # solve all radiation problems for isolated_body
    data = cpt.assemble_dataset(results)
    # end_time = time.time()

    # Added mass and radiation damping   
    a_j = data['added_mass'].values
    b_j = data['radiation_damping'].values
    
    # Cylindrical surface method for radiated wave coeffs
    # Probe potential
    r_0 = get_max_radial_dim(isolated_body.mesh, scale=1.1)

    start_time = time.time()
    
    potential_points = np.zeros((N_theta, N_h, Q_j), dtype=np.complex128)
    theta_vals = np.linspace(0, 2*np.pi, N_theta)
    cos_spacing_args = np.linspace(0, np.pi/2, N_h)
    z_vals = h * (np.cos(cos_spacing_args) - 1) # cosine spacing


    theta_grid, z_grid = np.meshgrid(theta_vals, z_vals, indexing='ij')  
    x = r_0 * np.cos(theta_grid)
    y = r_0 * np.sin(theta_grid)
    z = z_grid
    point_coordinates = np.column_stack([x.ravel(), y.ravel(), z.ravel()])    

    all_potentials = [solver.compute_potential(point_coordinates, res) for res in results]
    potential_points = np.conj(1 * np.array(all_potentials).reshape(Q_j, N_theta, N_h).transpose(1, 2, 0))# Complex conjugate since interaction thery uses e^(i omega t) convention but Captytaine used e^(-i omega t)!!!
    # Also, Do Not multiple by i * omega since Capytaine computes rad prob for unit amplitude displacement, not velocity (Nemoh) !
    
    
    end_time = time.time()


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
    return a_j, b_j, a_R_qj_i











def get_force_and_diffraction_transfer_matrices(isolated_body, M, h, k_0, omega, g, N_theta, N_h, num_beta, z_axisymmetry):

    Q_j = len(isolated_body.dofs)
    
    a=1

    beta_vals = np.linspace(0, 2*np.pi, num_beta)
    # Cylindrical surface method for scattered wave coeffs
    r_0 = get_max_radial_dim(isolated_body.mesh, scale=1.1)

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

    # F_ex_beta = np.squeeze(F_ex_per_beta, axis=-1)
    F_ex_beta = F_ex_per_beta.reshape(num_beta, Q_j).T
    all_potentials = [solver.compute_potential(point_coordinates, res) for res in results]
    potential_points = np.array(all_potentials).reshape(num_beta, N_theta, N_h).transpose(1, 2, 0).conj()# Complex conjugate since interaction thery uses e^(i omega t) convention but Captytaine used e^(-i omega t)!!!
    
    end_time = time.time()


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
    # print(f"a_D_beta: {a_D_beta}")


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

        A_pinv = np.linalg.pinv(a_P_beta.T)  # shape: (2M+1, num_beta)
        G_i = F_ex_beta @ A_pinv.T           # shape: (Q_j, 2M+1)


        # A_pinv = np.linalg.pinv(a_P_beta.T)       # (2M+1, num_beta) this was already computed
        D_i = a_D_beta @ A_pinv.T                # (2M+1, 2M+1)

        # print(f"a_P_beta: {a_P_beta}")
        # print(f"F_ex_beta: {F_ex_beta}")

    elif z_axisymmetry == True:
        print('TBD')
        
        
    
    return G_i, D_i



def get_k_0(h,g,omega):

    #Finite depth
    def dispersion_relation(k_0):
        return k_0 * np.tanh(k_0*h)- (omega**2/g)
    k_0 = optimize.newton(dispersion_relation, x0=1e-3, tol=1e-10) 

    # Infinite depth
    # k_0 = omega**2/g

    return k_0

def props_match(props1, props2):
    # Ensure they have the same number of attributes
    if len(props1) != len(props2):
        return False
    
    for a, b in zip(props1, props2):
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            # Use numpy's specific equality check for arrays
            if not np.array_equal(a, b):
                return False
        else:
            # Standard comparison for strings/lists
            if a != b:
                return False
    return True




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



def get_global_transformation_matrix(X, Y, k_0, N, M, cut_off_distance=None, max_radial_dim_list=None, percent_decay=None):
    size = N * (2*M+1)
    T_global = np.zeros((size, size), dtype=np.complex128)
    m_vals = np.arange(-M, M+1)

    
    m_mat = m_vals[:, None]     # (2M+1, 1)
    n_mat = m_vals[None, :]     # (1, 2M+1)
    diff_mat = m_mat - n_mat    # (2M+1, 2M+1)
    
    for i in range(N): # influneced
        for j in range(N): # scattering or radiating from
            if i != j:
                L_ij = np.sqrt((X[i] - X[j])**2 + (Y[i] - Y[j])**2)
                alpha_ij = np.arctan2(Y[i] - Y[j], X[i] - X[j])

                if max_radial_dim_list!=None:
                    cut_off_distance = 2/(np.pi*k_0 * (percent_decay * H2eEnvelope(max_radial_dim_list[j]*k_0)/100)**2)

                if cut_off_distance is None or L_ij<cut_off_distance:
                    # Compute T_ij with broadcasting
                    T_ij = hankel2e(diff_mat, k_0 * L_ij) \
                        * np.exp(-1j * k_0 * L_ij) \
                        * np.exp(1j * diff_mat * alpha_ij)
                else:
                    # print('Ignoring coupling between WEC ' + str(i) + ' and WEC ' + str(j))
                    T_ij = np.zeros_like(diff_mat)                
                
                # Assign transposed block
                T_global[(2*M+1)*i:(2*M+1)*(i+1),
                         (2*M+1)*j:(2*M+1)*(j+1)] = T_ij.T
    return T_global

def get_global_radiated_wave_coeffs(a_R_qj_global, T_global, N, M, Q, Q_i_list):

    a_A_qj_global = []
    for i in range(N): # influenced WEC
        for n in range(N): # moving WEC 
            num_dofs_of_wec_n = len(a_R_qj_global[n][0,:])
            a_A_qj_global.append(np.zeros((N*(2*M+1), num_dofs_of_wec_n),dtype=np.complex128))
            for q_n in range(num_dofs_of_wec_n):  #dof num of WEC n    
                if i != n: # otherwise, column of zeros
                    a_A_qj_global[n][(2*M+1)*i:(2*M+1)*(i+1),q_n] = T_global[(2*M+1)*i:(2*M+1)*(i+1), (2*M+1)*n:(2*M+1)*(n+1)] @ a_R_qj_global[n][:,q_n]
    return a_A_qj_global   

    # for i in range(N): # WEC that waves are incident to
    #     for q in range(Q):
    #         j = int(np.floor(q/Q_i_list[i])) # WEC that is moving
    #         if i == j:
    #             a_A_qj_global[(2*M+1)*i:(2*M+1)*(i+1),q] = np.zeros_like(a_R_qj_global[:,q])
    #         else:
    #             a_A_qj_global[(2*M+1)*i:(2*M+1)*(i+1),q] = T_global[(2*M+1)*i:(2*M+1)*(i+1), (2*M+1)*j:(2*M+1)*(j+1)] @ a_R_qj_global[:,q]
    # return a_A_qj_global


def zero_out(array):
    tolerance=np.max(array)*0.0001 # 0.01%
    A = array
    bool_array = np.abs(A)<tolerance
    A[bool_array]=0
    return A


def get_D_global_times_T_global(D_global, T_global, N, M, CSR): # avoid repeating computations

    if CSR:
        D_global = zero_out(D_global)
        T_global = zero_out(T_global)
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
    
    return D_global_times_T_global

def get_LU_decomp_DT(D_global_times_T_global, N, M):
    lu, piv = lu_factor(np.eye(N*(2*M+1)) - (D_global_times_T_global))
    return lu, piv

def get_diffracted_wave_coeffs_for_ex_force_NMS(lu, piv, D_global, a_P_global, N, M):

    a_D_vec = lu_solve((lu, piv), D_global @ a_P_global)

    return a_D_vec

def get_excitation_force_vector_NMS(T_global, a_P_global, a_D_vec, G_global, Q, Q_i_list, N, M):

    F_ex_global = np.zeros((Q,1), dtype=np.complex128)
    prev_index = 0
    for i in range(N): 
        Q_i = Q_i_list[i]
        F_ex_global[prev_index:prev_index+Q_i,:] = G_global[prev_index:prev_index+Q_i,:] @ (a_P_global[i*(2*M+1):(i+1)*(2*M+1)] + T_global[(2*M+1)*i:(2*M+1)*(i+1),:] @ a_D_vec)
        prev_index = prev_index + Q_i
    # Q_i = Q_i_list[0]
    # for i in range(N):
    #     F_ex_global[i*Q_i:(i+1)*Q_i] = G_global[i,:] @ (a_P_global[i*(2*M+1):(i+1)*(2*M+1)] + T_global[(2*M+1)*i:(2*M+1)*(i+1),:] @ a_D_vec)
    return F_ex_global


def get_diffracted_wave_coeffs_for_rad_force_NMS(lu, piv, D_global_times_T_global, D_global, a_A_qj_global, N, M, Q, reuse_LU):

    a_D_qj_global = []
    
    if reuse_LU:
        for n in range(N):
            a_D_qj_global.append(lu_solve((lu, piv), D_global @ a_A_qj_global[n]))
    # else:    
    #     for n in range(N):
    #         for q_n in range(len(a_A_qj_global[n][0,:])):
    #             lu, piv = get_LU_decomp(D_global_times_T_global, N, M)
    #             a_D_qj_global[n][:,q_n] = lu_solve((lu, piv), D_global @ a_A_qj_global[n][:,q_n])
            
    return a_D_qj_global 


def get_added_mass_and_damping_matrices_NMS(a_A_qj_global, T_global, a_D_qj_global, G_global, A_j, B_j, omega, N, M, Q, Q_i_list):



    F_R_global = np.zeros((Q,Q), dtype=np.complex128)
    col = 0   
    for n in range(N): # moving wec
        for q_n in range(Q_i_list[n]): # dof of moving WEC n
            row = 0
            for i in range(N): # influenced wec           

                a_I_i_qj =  a_A_qj_global[n][(2*M+1)*i:(2*M+1)*(i+1),q_n] + T_global[(2*M+1)*i:(2*M+1)*(i+1),:] @ a_D_qj_global[n][:,q_n]

    
                for q_i in range(Q_i_list[i]): # dof of moving WEC n  

                    if i != n:
                        F_R_global[row, col] = (G_global[row, :] @ a_I_i_qj).flatten()
                    elif i == n:
                        F_R_global[row, col] = (omega**2 * A_j[row, col] - 1j * omega * B_j[row, col]) + (G_global[row, :] @ a_I_i_qj).flatten() 
                    
                    row += 1
            col += 1

    A_global = (1/omega**2) * np.real(F_R_global) # Added mass matrix for array
    B_global = (-1/omega) * np.imag(F_R_global) # Radiation damping matrix for array
    return A_global, B_global





def get_added_mass_and_damping_matrices_IMS(D_global_times_T_global, a_A_qj_global, A_j, B_j, omega, Q_i_list, Q, N, M, D_global, T_global, G_global, max_s, perc_conv, CSR):

    a_I_total_global = []
    max_order_s_rad_vec = np.zeros(Q)

    dof_count = 0

    for j in range(N):
        a_I_total_global_q_j_all_orders = np.zeros((N*(2*M+1),max_s), dtype=np.complex128)
        a_I_total_global_q_j = np.zeros((N*(2*M+1),1), dtype=np.complex128)
        for q_j in range(Q_i_list[j]):  
            a_I_total_global.append(np.zeros((N*(2*M+1),Q_i_list[j]), dtype=np.complex128))      

            a_I_total_global_q_j = a_A_qj_global[j][:,q_j].reshape(-1,1)
            # a_I_total_global_q_j_all_orders[:,0] = np.squeeze(a_I_total_global_q_j)

            # s=0 scattered coeffs
            a_D_global_all_orders = np.zeros((N*(2*M+1),max_s), dtype=np.complex128)
            for i in range(N):
                a_D_global_all_orders[i*(2*M+1):(i+1)*(2*M+1),0] = D_global[i*(2*M+1):(i+1)*(2*M+1),i*(2*M+1):(i+1)*(2*M+1)] @ a_A_qj_global[j][i*(2*M+1):(i+1)*(2*M+1),q_j]

            # s>0 scattered coeffs
            s = 1 # order of scattering
            c = 100 # percent converge
            a_D_global_new = np.zeros((N*(2*M+1),1), dtype=np.complex128)
            while s <= max_s-1 and c >= perc_conv:
                a_D_global_new[:,0] = D_global_times_T_global @ a_D_global_all_orders[:,s-1]
                a_D_global_all_orders[:,s] = a_D_global_new[:,0]

                a_I_total_global_q_j = (a_I_total_global_q_j + T_global @ a_D_global_all_orders[:,s-1].reshape(-1,1))  
                a_I_total_global_q_j_all_orders[:,s] = np.squeeze(a_I_total_global_q_j)

                c = 100 * np.linalg.norm(a_I_total_global_q_j_all_orders[:,s-1]-a_I_total_global_q_j_all_orders[:,s])/np.linalg.norm(a_I_total_global_q_j_all_orders[:,s])
                s = s + 1

            max_order_s_rad_vec[dof_count] = s
            a_I_total_global[j][:,q_j] = np.squeeze(a_I_total_global_q_j)
            dof_count = dof_count + 1

    # F_R_global = np.zeros((Q,Q), dtype=np.complex128)
    # for i in range(N): # influenced
    #     for q in range(Q): # due to DOF
    #         j = int(np.floor(q/Q_i)) # WEC that is moving
    #         qj = q - Q_i * j # DOF number of WEC j that q is
    #         if i != j:
    #             F_R_i_qj = G_i_global[:,:,i] @ a_I_total_global[i*(2*M+1):(i+1)*(2*M+1),q] # force on WEC i due to motion qj
    #         elif i == j:
    #             F_R_i_qj = (omega**2 * A_j[:,qj,j] - 1j * omega * B_j[:,qj,j]) + G_i_global[:,:,i] @ a_I_total_global[i*(2*M+1):(i+1)*(2*M+1),q] # force on WEC i due to motion qj
    #         F_R_global[Q_i*i:Q_i*(i+1),q] = F_R_i_qj 


    # F_R_global = np.zeros((Q,Q), dtype=np.complex128)
    # for i in range(N): # influenced wec
    #     col_num = 0
    #     for n in range(N): # moving wec
    #         for q_n in range(len(a_A_qj_global[n][0,:])):
    #             a_I_i_qj =  a_I_total_global[n][(2*M+1)*i:(2*M+1)*(i+1),q_n]
    #             if i != n:
    #                 F_R_global[:,col_num] = (G_global @ a_I_i_qj).flatten()
    #             elif i == n:
    #                 F_R_global[:,col_num] = (omega**2 * A_j[:, col_num] - 1j * omega * B_j[:, col_num]) + (G_global @ a_I_i_qj).flatten() 
    #             col_num = col_num + 1

    F_R_global = np.zeros((Q,Q), dtype=np.complex128)
    col = 0   
    for n in range(N): # moving wec
        for q_n in range(Q_i_list[n]): # dof of moving WEC n
            row = 0
            for i in range(N): # influenced wec           

                a_I_i_qj =  a_I_total_global[n][(2*M+1)*i:(2*M+1)*(i+1),q_n]

    
                for q_i in range(Q_i_list[i]): # dof of moving WEC n  

                    if i != n:
                        F_R_global[row, col] = (G_global[row, :] @ a_I_i_qj).flatten()
                    elif i == n:
                        F_R_global[row, col] = (omega**2 * A_j[row, col] - 1j * omega * B_j[row, col]) + (G_global[row, :] @ a_I_i_qj).flatten() 
                    
                    row += 1
            col += 1

    A_global = (1/omega**2) * np.real(F_R_global) # Added mass matrix for array
    B_global = (-1/omega) * np.imag(F_R_global) # Radiation damping matrix for array

    A_global = (1/omega**2) * np.real(F_R_global) # Added mass matrix for array
    B_global = (-1/omega) * np.imag(F_R_global) # Radiation damping matrix for array
    return A_global, B_global, max_order_s_rad_vec






def get_excitation_force_vector_IMS(D_global_times_T_global, D_global, a_P_global, T_global, G_global, Q, Q_i_list, N, M, max_s, perc_conv, CSR):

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
        
        a_I_total_global = (a_I_total_global + T_global @ a_D_global_all_orders[:, s-1].reshape(-1,1))  

        a_I_global_all_orders[:,s] = np.squeeze(a_I_total_global)

        # Compute convergence
        c = 100 * np.linalg.norm(a_I_global_all_orders[:,s-1]-a_I_global_all_orders[:,s])/np.linalg.norm(a_I_global_all_orders[:,s])

        s = s + 1

    max_order_s_diff = s 

    F_ex_global = np.zeros((Q,1), dtype=np.complex128)
    prev_index = 0
    for n in range(N): 
        Q_i = Q_i_list[n]
        F_ex_global[prev_index:prev_index+Q_i] = G_global[prev_index:prev_index+Q_i,:] @ a_I_total_global[n*(2*M+1):(n+1)*(2*M+1),:]  
        prev_index = prev_index + Q_i 

    return F_ex_global, max_order_s_diff


def compute_signature(data):
    clean_data = make_serializable(data)
    json_data = json.dumps(clean_data, sort_keys=True)
    return hashlib.md5(json_data.encode('utf-8')).hexdigest()

def make_serializable(obj):
    """Recursively convert objects into JSON-compatible formats."""
    if isinstance(obj, dict):
        return {k: make_serializable(k) for k in sorted(obj.items())}
    elif isinstance(obj, (list, tuple, np.ndarray)):
        return [make_serializable(x) for x in obj]
    elif isinstance(obj, (np.float32, np.float64, float)):
        # Rounding prevents precision issues from creating different hashes
        return round(float(obj), 10) 
    elif isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    return obj

CACHE_DIR_rad = "isolated_rad_props_cache"
CACHE_DIR_dif = "isolated_dif_props_cache"
os.makedirs(CACHE_DIR_rad, exist_ok=True)
os.makedirs(CACHE_DIR_dif, exist_ok=True)

def save_results(signature, results, CACHE_DIR):
    filepath = os.path.join(CACHE_DIR, f"{signature}.pkl")
    with open(filepath, "wb") as f:
        pickle.dump(results, f)

def load_results(signature, CACHE_DIR):
    filepath = os.path.join(CACHE_DIR, f"{signature}.pkl")
    if os.path.exists(filepath):
        with open(filepath, "rb") as f:
            return pickle.load(f)
    return None


################################### PWA ################################
def get_L_ij_and_alpha_ij(X, Y, N):
    L_ij_mat = np.zeros((N,N))
    alpha_ij_mat = np.zeros((N,N))
    for i in range(N):
        for j in range(N):
            if i != j:
                L_ij_mat[i,j] = np.sqrt((X[i] - X[j])**2 + (Y[i] - Y[j])**2)
                alpha_ij_mat[i,j] = np.arctan2(Y[i] - Y[j], X[i] - X[j])

    return L_ij_mat, alpha_ij_mat


def e_ij(M, alpha_ij):
    m_vals = np.arange(-M,M+1)
    e_ij_vec = np.exp(-1j * (alpha_ij + np.pi/2) * m_vals)
    return e_ij_vec

def E_i(i, N, M, alpha_ij_mat):
    E_i_mat = np.zeros((2*M+1,N-1), dtype=np.complex128)
    j_ex_i = 0 # index that goes from 0 to N-1 and skips i=j case
    for j in range(N):
        if i!=j:        
            E_i_mat[:,j_ex_i] = e_ij(M, alpha_ij_mat[i,j])
            j_ex_i += 1    

    return E_i_mat

def get_E_global(N, M, alpha_ij_mat):
    E_global_mat = np.zeros((N*(2*M+1),N*(N-1)), dtype=np.complex128)
    for i in range(N):
        E_global_mat[(2*M+1)*i:(2*M+1)*(i+1),(N-1)*i:(N-1)*(i+1)] = E_i(i, N, M, alpha_ij_mat)
    return E_global_mat

def H2e(order, arg):
    return hankel2e(order, arg) * np.exp(-1j * arg)


def h_ki(k_0, M, L_ki, alpha_ki):
    m_vals = np.arange(-M,M+1)
    h_ki_vec = H2e(m_vals, k_0*L_ki) * np.exp(1j*m_vals*alpha_ki)
    return h_ki_vec

def d_ki(k_0, M, L_ki, alpha_ki, D_i):
    d_ki_vec = h_ki(k_0, M, L_ki, alpha_ki) @ D_i
    return d_ki_vec

def R_k_times_D_k_P(k, k_0, M, L_ij_mat, alpha_ij_mat, D_global, cut_off_distance=None, max_radial_dim_list=None, percent_decay=None):
    N = len(L_ij_mat[:,0])
    R_k_times_D_k_P_mat = np.zeros(((N-1),N*(2*M+1)), dtype=np.complex128)
    i_ex_k = 0 # index that goes from 0 to N-1 and skips i=k case
    L_ki_mat = L_ij_mat
    alpha_ki_mat = alpha_ij_mat
    for i in range(N):
        if i!=k:
            D_i = D_global[(2*M+1)*i:(2*M+1)*(i+1),(2*M+1)*i:(2*M+1)*(i+1)]

            if max_radial_dim_list is not None:
                    cut_off_distance = 2/(np.pi*k_0 * (percent_decay * H2eEnvelope(max_radial_dim_list[i]*k_0)/100)**2)

            if cut_off_distance is None or L_ki_mat[k,i]<cut_off_distance: # account for interaction
                d_ki_vec = d_ki(k_0, M, L_ki_mat[k,i], alpha_ki_mat[k,i], D_i) 
            else: # ignore interaction
                # print('Ignoring coupling between WEC ' + str(k) + ' and WEC ' + str(i))
                d_ki_vec = np.zeros(2*M+1) 

            R_k_times_D_k_P_mat[i_ex_k:(i_ex_k+1),i*(2*M+1):(i+1)*(2*M+1)] = d_ki_vec
            i_ex_k += 1

    return R_k_times_D_k_P_mat

def get_D_P_global(k_0, M, L_ij_mat, alpha_ij_mat, D_global, cut_off_distance=None, max_radial_dim_list=None, percent_decay=None):
    N = len(L_ij_mat[:,0])
    D_P_global_mat = np.zeros((N*(N-1),N*(2*M+1)), dtype=np.complex128)
    for k in range(N):
        D_P_global_mat[k*(N-1):(k+1)*(N-1),:] = R_k_times_D_k_P(k, k_0, M, L_ij_mat, alpha_ij_mat, D_global, cut_off_distance, max_radial_dim_list, percent_decay)

    return D_P_global_mat

def get_D_P_global_times_E_global(E_global_mat, D_P_global_mat, CSR):

    if CSR:
        E_global_mat = zero_out(E_global_mat)
        D_P_global_mat = zero_out(D_P_global_mat)
        E_global_mat = csr_matrix(E_global_mat)
        D_P_global_mat = csr_matrix(D_P_global_mat)
        D_P_global_times_E_global_mat = D_P_global_mat @ E_global_mat
        D_P_global_times_E_global_mat = D_P_global_times_E_global_mat.toarray()

    else:
        D_P_global_times_E_global_mat = D_P_global_mat @ E_global_mat
        
    return D_P_global_times_E_global_mat

def get_LU_decomp_D_P_E(get_D_P_global_times_E_global_mat, N):
    lu, piv = lu_factor(np.eye(N*(N-1)) - (get_D_P_global_times_E_global_mat))
    return lu, piv

def get_PWA_incident_coeffs_for_ex_force_NMS(lu, piv, D_P_global, a_P_global, E_global_mat):

    a_P_PWA = lu_solve((lu, piv), D_P_global @ a_P_global)
    a_I_PWA = E_global_mat @ a_P_PWA
    return a_I_PWA

def get_PWA_incident_coeffs_for_rad_force_NMS(lu, piv, D_P_global, a_A_qj_global, N, E_global_mat):

    a_I_qj_PWA = []

    for n in range(N):
        a_P_qj_PWA = lu_solve((lu, piv), D_P_global @ a_A_qj_global[n])
        a_I_qj_PWA.append(E_global_mat @ a_P_qj_PWA)
            
    return a_I_qj_PWA 


def get_added_mass_and_damping_matrices_NMS_PWA(a_A_qj_global, a_I_qj_PWA, G_global, A_j, B_j, omega, N, M, Q, Q_i_list):



    F_R_global = np.zeros((Q,Q), dtype=np.complex128)
    col = 0   
    for n in range(N): # moving wec
        for q_n in range(Q_i_list[n]): # dof of moving WEC n
            row = 0
            for i in range(N): # influenced wec           

                a_I_i_qj =  a_A_qj_global[n][(2*M+1)*i:(2*M+1)*(i+1),q_n] + a_I_qj_PWA[n][(2*M+1)*i:(2*M+1)*(i+1),q_n]

    
                for q_i in range(Q_i_list[i]): # dof of moving WEC n  

                    if i != n:
                        F_R_global[row, col] = (G_global[row, :] @ a_I_i_qj).flatten()
                    elif i == n:
                        F_R_global[row, col] = (omega**2 * A_j[row, col] - 1j * omega * B_j[row, col]) + (G_global[row, :] @ a_I_i_qj).flatten() 
                    
                    row += 1
            col += 1

    A_global = (1/omega**2) * np.real(F_R_global) # Added mass matrix for array
    B_global = (-1/omega) * np.imag(F_R_global) # Radiation damping matrix for array
    return A_global, B_global

def get_excitation_force_vector_NMS_PWA(a_I_PWA, a_P_global, G_global, Q, Q_i_list, N, M):

    F_ex_global = np.zeros((Q,1), dtype=np.complex128)
    prev_index = 0
    for i in range(N): 
        Q_i = Q_i_list[i]
        F_ex_global[prev_index:prev_index+Q_i,:] = G_global[prev_index:prev_index+Q_i,:] @ (a_P_global[i*(2*M+1):(i+1)*(2*M+1)] + a_I_PWA[i*(2*M+1):(i+1)*(2*M+1)])
        prev_index = prev_index + Q_i
    return F_ex_global


def get_added_mass_and_damping_matrices_IMS_PWA(D_P_global_times_E_global_mat, a_A_qj_global, A_j, B_j, omega, Q_i_list, Q, N, M, D_P_global_mat, E_global_mat, G_global, max_s, perc_conv, CSR):

    a_I_total_global = []
    max_order_s_rad_vec = np.zeros(Q)

    dof_count = 0

    for j in range(N):
        a_I_total_global_q_j_all_orders = np.zeros((N*(2*M+1),max_s), dtype=np.complex128)
        a_I_total_global_q_j = np.zeros((N*(2*M+1),1), dtype=np.complex128)
        for q_j in range(Q_i_list[j]):  
            a_I_total_global.append(np.zeros((N*(2*M+1),Q_i_list[j]), dtype=np.complex128))      

            a_I_total_global_q_j = a_A_qj_global[j][:,q_j].reshape(-1,1)
            a_I_total_global_q_j_all_orders[:,0] = np.squeeze(a_I_total_global_q_j)

            # s=0 scattered coeffs
            a_P_global_all_orders = np.zeros((N*(N-1),max_s), dtype=np.complex128)
            a_P_global_all_orders[:,0] = D_P_global_mat @ a_A_qj_global[j][:,q_j]

            # s>0 scattered coeffs
            s = 1 # order of scattering
            c = 100 # percent converge
            a_P_global_new = np.zeros((N*(N-1),1), dtype=np.complex128)
            while s <= max_s-1 and c >= perc_conv:
                a_P_global_new[:,0] = D_P_global_times_E_global_mat @ a_P_global_all_orders[:,s-1]
                a_P_global_all_orders[:,s] = a_P_global_new[:,0]

                a_I_total_global_q_j = (a_I_total_global_q_j + E_global_mat @ a_P_global_all_orders[:,s-1].reshape(-1,1))  
                a_I_total_global_q_j_all_orders[:,s] = np.squeeze(a_I_total_global_q_j)
                c = 100 * np.linalg.norm(a_I_total_global_q_j_all_orders[:,s-1]-a_I_total_global_q_j_all_orders[:,s])/np.linalg.norm(a_I_total_global_q_j_all_orders[:,s])
                s = s + 1

            max_order_s_rad_vec[dof_count] = s
            a_I_total_global[j][:,q_j] = np.squeeze(a_I_total_global_q_j)
            dof_count = dof_count + 1


    F_R_global = np.zeros((Q,Q), dtype=np.complex128)
    col = 0   
    for n in range(N): # moving wec
        for q_n in range(Q_i_list[n]): # dof of moving WEC n
            row = 0
            for i in range(N): # influenced wec           

                a_I_i_qj =  a_I_total_global[n][(2*M+1)*i:(2*M+1)*(i+1),q_n]

    
                for q_i in range(Q_i_list[i]): # dof of moving WEC n  

                    if i != n:
                        F_R_global[row, col] = (G_global[row, :] @ a_I_i_qj).flatten()
                    elif i == n:
                        F_R_global[row, col] = (omega**2 * A_j[row, col] - 1j * omega * B_j[row, col]) + (G_global[row, :] @ a_I_i_qj).flatten() 
                    
                    row += 1
            col += 1

    A_global = (1/omega**2) * np.real(F_R_global) # Added mass matrix for array
    B_global = (-1/omega) * np.imag(F_R_global) # Radiation damping matrix for array

    A_global = (1/omega**2) * np.real(F_R_global) # Added mass matrix for array
    B_global = (-1/omega) * np.imag(F_R_global) # Radiation damping matrix for array
    return A_global, B_global, max_order_s_rad_vec


def get_excitation_force_vector_IMS_PWA(D_P_global_times_E_global_mat, D_P_global_mat, E_global_mat, a_P_global, G_global, Q, Q_i_list, N, M, max_s, perc_conv, CSR):

    # s=0 scattered coeffs
    a_P_global_all_orders = np.zeros((N*(N-1),max_s), dtype=np.complex128)
    a_I_global_all_orders = np.zeros((N*(2*M+1),max_s), dtype=np.complex128)
    a_I_total_global = np.zeros((N*(2*M+1),1), dtype=np.complex128)
    a_I_total_global = a_P_global
    a_I_global_all_orders[:,0] = np.squeeze(a_I_total_global)

    a_P_global_all_orders[:,0] = np.squeeze(D_P_global_mat @ a_P_global) 

    # s>0 scattered coeffs
    s = 1 # order of scattering
    c = 100 # percent convergence
    a_P_global_new = np.zeros((N*(N-1),1), dtype=np.complex128)
    while s <= max_s-1 and c >= perc_conv:
        a_P_global_new[:,0] = D_P_global_times_E_global_mat @ a_P_global_all_orders[:, s-1]
        a_P_global_all_orders[:,s] = a_P_global_new[:,0]
        
        a_I_total_global = (a_I_total_global + E_global_mat @ a_P_global_all_orders[:,s-1].reshape(-1,1))  

        a_I_global_all_orders[:,s] = np.squeeze(a_I_total_global)

        # Compute convergence
        c = 100 * np.linalg.norm(a_I_global_all_orders[:,s-1]-a_I_global_all_orders[:,s])/np.linalg.norm(a_I_global_all_orders[:,s])

        s = s + 1

    max_order_s_diff = s 

    F_ex_global = np.zeros((Q,1), dtype=np.complex128)
    prev_index = 0
    for n in range(N): 
        Q_i = Q_i_list[n]
        F_ex_global[prev_index:prev_index+Q_i] = G_global[prev_index:prev_index+Q_i,:] @ a_I_total_global[n*(2*M+1):(n+1)*(2*M+1),:]  
        prev_index = prev_index + Q_i 

    return F_ex_global, max_order_s_diff

# Sove functions (turn into methods of interaction solver and make them parallelizable)
import src.WecArrayModels as wam
def MS_solve(fluidenvironment, arraylayout, arraymesh, bodyproperties, isolated_body_settings, settings):
    # Define isolated body problem
    isolatedbodyproblem = wam.IsolatedBodyProblem(bodyproperties,arraymesh,fluidenvironment)
    isolatedbodyproblem.create_unique_bodies()
    isolatedbodysolver = wam.IsolatedBodySolver()
    # Radiation and diffraction characteristics
    M = isolated_body_settings['M']
    N_theta = isolated_body_settings['N_theta']
    N_h = isolated_body_settings['N_h']
    N_beta = isolated_body_settings['N_beta']
    z_axisymmetry = isolated_body_settings['z_axisymmetry']
    rad_chars = isolatedbodysolver.RadiationSolve(isolatedbodyproblem, M, N_theta, N_h, save_isolated_props = True, use_saved_isolated_props = True)
    dif_chars = isolatedbodysolver.DiffractionSolve(isolatedbodyproblem, M, N_theta, N_h, N_beta, z_axisymmetry, save_isolated_props = True, use_saved_isolated_props = True)
    iso_body_runtime = isolatedbodysolver.runtimes
    # Create isolated body properties
    isolatedbodyproperties = wam.IsolatedBodyProperties(isolatedbodyproblem, rad_chars, dif_chars)
    interactionproblem = wam.InteractionProblem(arraylayout,fluidenvironment,isolatedbodyproperties,bodyproperties,arraymesh)
    interactionproblem.get_global_matrices()
    # NMS
    interactionsolver = wam.InteractionSolver()
    A_MS, B_MS, max_order_s_rad_vec = interactionsolver.RadiationSolve(interactionproblem,settings)
    F_ex_MS, max_order_s_diff_vec = interactionsolver.DiffractionSolve(interactionproblem,settings)
    MS_runtime = interactionsolver.runtimes
    MS_total_runtime = MS_runtime['RadiationSolve'] + MS_runtime['DiffractionSolve'] +  iso_body_runtime['RadiationSolve'] + iso_body_runtime['DiffractionSolve']
    return A_MS, B_MS, F_ex_MS, MS_total_runtime, max_order_s_rad_vec, max_order_s_diff_vec


# Grid generating function

def grid_layout(sep_dis, 
                num_rows, 
                num_cols, 
                num_WECs=None, 
                fill_first="column", 
                rot_angle=0.0, 
                X_translate=0.0, 
                Y_translate=0.0,
                radii=None,
                plot=False):
    
    # determine number of WECs if not specified
    if num_WECs==None:
        num_WECs = num_rows*num_cols

    # first WEC always initiated at origin. To change this, just set nonzero x_translate or y_translate
    [X_mesh, Y_mesh] = np.meshgrid(np.arange(0,num_cols)*sep_dis,np.arange(0,num_rows)*sep_dis)

    # combine
    if fill_first=="row":
        X_Y = np.vstack((X_mesh.flatten(),Y_mesh.flatten())) 
    elif fill_first=="column":
        X_Y = np.vstack((X_mesh.T.flatten(),Y_mesh.T.flatten())) 

    # compute rotation matrix
    rot_mat = [[np.cos(rot_angle), -np.sin(rot_angle)],[np.sin(rot_angle), np.cos(rot_angle)]]

    # rotate array
    X_Y_rot = rot_mat @ X_Y

    # translate array
    X_tran = X_Y_rot[0,:] + X_translate
    Y_tran = X_Y_rot[1,:] + Y_translate

    # truncate array
    X = X_tran[:num_WECs]
    Y = Y_tran[:num_WECs]

    # plot centers
    if plot:
        fig, ax = plt.subplots()
        if radii is None:            
            ax.scatter(X, Y, color='black',s=20)
        else:
            for i in range(num_WECs):
                circle = plt.Circle((X[i], Y[i]), radii[i], color='black', fill=False, linewidth=1.5)
                ax.add_patch(circle)
            ax.scatter(X, Y, color='black',s=2)


        ax.set_xlabel("X Distance [m]",fontsize=16)
        ax.set_ylabel("Y Distance [m]",fontsize=16)
        ax.axis('equal')

    # automatically check that bodies are not overlapping

    return X, Y
    