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
    # print('Solve rad prob',end_time-start_time)
    # Added mass and radiation damping   
    a_j = data['added_mass'].values
    b_j = data['radiation_damping'].values
    
    # Cylindrical surface method for radiated wave coeffs
    # Probe potential
    points = np.array(isolated_body.mesh.vertices)
    max_radial_dim = np.max(np.sqrt(points[:, 0]**2 + points[:, 1]**2))
    
    r_0 = max_radial_dim*1.1 # Add slightly more than panel size!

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
    print('Compute potential',end_time-start_time)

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











def get_force_and_diffraction_transfer_matrices(isolated_body, M, h, k_0, omega, g, N_theta, N_h, num_beta, z_axisymmetry):

    Q_j = len(isolated_body.dofs)
    
    a=1

    beta_vals = np.linspace(0, 2*np.pi, num_beta)
    # Cylindrical surface method for scattered wave coeffs
    points = np.array(isolated_body.mesh.vertices)
    max_radial_dim = np.max(np.sqrt(points[:, 0]**2 + points[:, 1]**2))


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