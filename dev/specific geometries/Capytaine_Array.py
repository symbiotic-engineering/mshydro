import numpy as np
from scipy.special import hankel1 # replace with exponential scaled version
from scipy.special import hankel2 # replace with exponential scaled version
from scipy.special import iv as besseli # replace with exponential scaled version
from scipy.special import kv as besselk # replace with exponential scaled version
import xarray as xr
from scipy import optimize
import capytaine as cpt
import time

######################################## MAIN FUNCTION ####################################################

# This only works for vertical cylinders

def get_hydrodynamic_coefficients_CPT(X,Y,beta,omega,h,geometry,DOF):
    bodies = make_bodies(X,Y,geometry,DOF)
    F_ex_vec, K_mat, M_mat, A_mat, B_mat = run(bodies,beta,omega,h,time_data = False,wave_field=False)
    return F_ex_vec, K_mat, M_mat, A_mat, B_mat

####################################### OTHER FUNCTIONS #####################################################

def make_body(X,Y,geometry,DOF):    # creates one WEC body
    # Generating mesh (https://github.com/capytaine/capytaine/blob/master/capytaine/meshes/predefined/cylinders.py)
    if geometry['shape'] == 'vertical_cylinder':
        isolated_center = geometry['center']
        center = (X,Y,isolated_center[2])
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
        isolated_center = geometry['center']
        center = (X,Y,isolated_center[2])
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
        isolated_center = geometry['center']
        center = (X,Y,isolated_center[2])
        radius = geometry['radius']
        faces_max_radius = geometry['faces_max_radius']
        mesh = cpt.meshes.predefined.mesh_sphere(
            radius=radius,
            center=center, 
            faces_max_radius = faces_max_radius
            ).immersed_part()

    lid_mesh = mesh.generate_lid(z=-1e-3, faces_max_radius=faces_max_radius)
    print("Lid mesh exists:", lid_mesh is not None and len(lid_mesh.faces) > 0)
    body = cpt.FloatingBody(mesh=mesh,lid_mesh=lid_mesh)
    # body = cpt.FloatingBody(mesh=mesh)


    body.active_dofs = []  
    
    if DOF[0,0] == 1:
        body.add_translation_dof(name='Surge')
        body.active_dofs.append('Surge')
    if DOF[0,1] == 1:
        body.add_translation_dof(name='Sway')
        body.active_dofs.append('Sway')
    if DOF[0,2] == 1:
        body.add_translation_dof(name='Heave')
        body.active_dofs.append('Heave')
    if DOF[0,3] == 1:
        body.add_rotation_dof(name='Roll')
        body.active_dofs.append('Roll')
    if DOF[0,4] == 1:
        body.add_rotation_dof(name='Pitch')
        body.active_dofs.append('Pitch')
    if DOF[0,5] == 1:
        body.add_rotation_dof(name='Yaw')
        body.active_dofs.append('Yaw')

    # if DOF[0,0] == 1:
    #     body.add_translation_dof(name='Surge')
    # if DOF[0,1] == 1:
    #     body.add_translation_dof(name='Sway')
    # if DOF[0,2] == 1:
    #     body.add_translation_dof(name='Heave')
    # if DOF[0,3] == 1:
    #     body.add_rotation_dof(name='Roll')
    # if DOF[0,4] == 1:
    #     body.add_rotation_dof(name='Pitch')
    # if DOF[0,5] == 1:
    #     body.add_rotation_dof(name='Yaw')
    # body.show_matplotlib()
    # plt.show()    
    body.name = f'{X}_{Y}'
    body.home = np.array([X, Y, 0])
    body.center_of_mass = (X, Y, 0) #should change this later
    body.rotation_center=(X,Y,0)
    body.radius = geometry['radius']
    return body

def make_bodies(X,Y,geometry,DOF): # Initializes the WEC Array, creates the bodies
    # X  ->  array of wec x locations
    # Y  ->  array of wec y locations
    # r_f_vec     ->  array of float radii
    # h_f_vec     ->  array iof float draft heights
    bodies = [make_body(X,Y,geometry,DOF) for X,Y in zip(X,Y)]
    return bodies

def run(bodies,beta,omega,h,time_data = False,wave_field=False):
    # bodies    ->  list of the wec floating bodies
    # beta      ->  wave direction
    # omega     ->  wave frequency
    # time_data ->  switch for outputting time data
    start_time = time.time()
    #wec_array = capy.FloatingBody.join_bodies(*bodies)  # join bodies to build array using advice from Mathieu, capy issue #457
    wec_array = bodies[0]
    for ii in range(len(bodies)-1):
        wec_array+=bodies[ii+1]
    end_time = time.time()
    if time_data:  # prints time info if switched on
        print(f'Array set up time: {end_time-start_time}')
   
    # Hydrostatics - gets hydrostatic stiffness and mass
    start_time = time.time()
    hydrostatics = {body:body.compute_hydrostatics() for body in bodies}                # solves hydrostatics problem (no waves)
    K = {body:np.array(hydrostatics[body]["hydrostatic_stiffness"]) for body in bodies} # hydrostatic stiffness
    M = {body:np.array(hydrostatics[body]["inertia_matrix"]) for body in bodies}        # mass
    end_time = time.time()
    if time_data:  # prints time info if switched on
        print(f'Hydrostatics time: {end_time-start_time}')

    # Solve radiation problems, and diffraction problem
    # start_time = time.time()
    
    # engine = cpt.HierarchicalToeplitzMatrixEngine(ACA_distance = 7*bodies[0].radius,ACA_tol = 1e-2,matrix_cache_size=2) # at least seven radius, the good
    
    #engine = capy.BasicMatrixEngine() # the bad

    #engine = capy.HierarchicalToeplitzMatrixEngine(ACA_distance = 30,ACA_tol = 1e-1,matrix_cache_size=2) # the ugly
    
    # solver = cpt.BEMSolver(engine = engine)    # creates the solver using the defined engine
    solver = cpt.BEMSolver()
    
    # # select DOFs
    # if len(bodies) > 1: # if an array of more than 1
    #     dofs = {body:f'{body.name}__Heave' for body in bodies}  # add the dofs of all wecs
    # else:
    #     dofs = {body:'Heave' for body in bodies}                # just do heave if only 1 wec

    if len(bodies) > 1:
        dofs = {
            body: [f"{body.name}__{dof}" for dof in body.active_dofs]
            for body in bodies
        }
    else:
        dofs = {
            body: body.active_dofs[:]  # just the names directly
            for body in bodies
        }   
   
        
    # create problems and solve
    # rad_prob = [cpt.RadiationProblem(body=wec_array,omega=omega,radiating_dof=dofs[body],water_depth=h) for body in bodies]  # radiation
    rad_prob = [
    cpt.RadiationProblem(
        body=wec_array,
        omega=omega,
        radiating_dof=dof,
        water_depth=h
    )
    for body, dof_list in dofs.items()
    for dof in dof_list
    ]

    rad_result = solver.solve_all(rad_prob,keep_details=(True))
    diff_prob = cpt.DiffractionProblem(body=wec_array, wave_direction=beta, omega=omega, water_depth=h)                       # diffraction
    diff_result = solver.solve(diff_prob,keep_details=(True))
    
    # Get the important stuff
    dataset = cpt.assemble_dataset(rad_result + [diff_result])






    # Flatten all DOFs into one global list
    all_dofs = [(body, dof) for body, dof_list in dofs.items() for dof in dof_list]
    Q = len(all_dofs)

    # External force vector (Q,1)
    F_ex_vec = np.array([
        (dataset['diffraction_force'].sel(influenced_dof=dof) +
        dataset['Froude_Krylov_force'].sel(influenced_dof=dof)).values
        for _, dof in all_dofs
    ]).reshape(Q, 1).conj()

    # Added mass (Q,Q)
    A_mat = np.array([
        [dataset['added_mass'].sel(influenced_dof=inf_dof, radiating_dof=rad_dof).values.squeeze()
        for _, rad_dof in all_dofs]
        for _, inf_dof in all_dofs
    ])

    # Radiation damping (Q,Q)
    B_mat = np.array([
        [dataset['radiation_damping'].sel(influenced_dof=inf_dof, radiating_dof=rad_dof).values.squeeze()
        for _, rad_dof in all_dofs]
        for _, inf_dof in all_dofs
    ])


    # Hydrostatics → diagonal block matrices
    K_mat = np.zeros((Q, Q))
    M_mat = np.zeros((Q, Q))

    for q, (body, dof) in enumerate(all_dofs):
        # find index of this DOF in the body's dof list
        idx = dofs[body].index(dof)
        K_mat[q, q] = K[body][idx, idx]
        M_mat[q, q] = M[body][idx, idx]






#     A = {effected:{effecting:np.array(dataset['added_mass'].sel(radiating_dof = dofs[effecting], influenced_dof = dofs[effected])) for effecting in bodies} for effected in bodies} # added mass
#     B = {effected:{effecting:np.array(dataset['radiation_damping'].sel(radiating_dof = dofs[effecting], influenced_dof = dofs[effected])) for effecting in bodies} for effected in bodies} # damping
#     diff_F = {body:np.array(dataset['diffraction_force'].sel(influenced_dof = dofs[body])) for body in bodies}  # diffraction force
#     FK_F =  {body:np.array(dataset['Froude_Krylov_force'].sel(influenced_dof = dofs[body])) for body in bodies} # froude-krylov force
#     F = {body:diff_F[body] + FK_F[body] for body in bodies} # total force  
    
    
    
#     # end_time = time.time()
#     if time_data:  # prints time info if switched on - where the bulk of time is spent
#         print(f'Hydro terms time:  {end_time-start_time}')
#     if wave_field: return A,B,K,F,M,rad_result,diff_result

# # Added to this function
#     F_ex_vec = np.array([F[body][0] for body in bodies]).conj() # Complex conjugate since interaction thery uses e^(i omega t) convention but Captytaine used e^(-i omega t)!!! 
#     K_vec = np.array([K[body][0][0] for body in bodies])
#     K_mat = np.diag(K_vec.transpose())
#     M_vec = np.array([M[body][0][0] for body in bodies])
#     M_mat = np.diag(M_vec.transpose())
#     A_mat = np.array([[A[effected][effecting][0] for effecting in bodies] for effected in bodies])
#     B_mat = np.array([[B[effected][effecting][0] for effecting in bodies] for effected in bodies])

    return F_ex_vec, K_mat, M_mat, A_mat, B_mat