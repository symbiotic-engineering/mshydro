import joblib 
import hashlib
import os
from scipy import optimize
import copy
import numpy as np
from .defaultvalues import (_default_environment_settings,
                            _default_isolated_body_solver_settings,
                            _default_interaction_solver_settings,
                            _default_matrix_settings)
import capytaine as cpt
import xarray as xr
from .floatingbodyfunctions import FloatingBodyFunctions
from .besselfunctions import BesselFunctions
from .matrixoperations import MatrixOperations
from .runtimetracker import RuntimeTracker

folder_path = "CACHED_IsolatedBody_Objects"

class IsolatedBody:
    def __init__(self, *,
                    diffraction_transfer_matrix=None,
                    force_transfer_matrix=None,
                    potential_transfer_matrix=None,
                    added_mass=None,
                    radiation_damping=None,
                    hydrostatic_stiffness=None,
                    disp_mass=None,
                    radiated_wave_coefficients=None,
                    wave_frequencies=None,
                    wavenumbers=None,
                    water_depth=None,
                    radiating_dofs=None,
                    influenced_dofs=None,
                    floatingbody=None,
                    X_location=None,
                    Y_location=None,
                    orientation_angle=None,
                    maximum_radial_distance=None,
                    name=None
                    ):
        
        # instance variables
        self.diffraction_transfer_matrix = diffraction_transfer_matrix
        self.force_transfer_matrix = force_transfer_matrix
        self.potential_transfer_matrix = potential_transfer_matrix
        self.added_mass = added_mass
        self.radiation_damping = radiation_damping
        self.hydrostatic_stiffness = hydrostatic_stiffness
        self.disp_mass = disp_mass
        self.radiated_wave_coefficients = radiated_wave_coefficients
        self.wave_frequencies = wave_frequencies
        self.wavenumbers=wavenumbers
        self.water_depth = water_depth
        self.radiating_dofs = radiating_dofs
        self.influenced_dofs = influenced_dofs
        self.floatingbody = floatingbody
        self.X_location = X_location
        self.Y_location = Y_location
        self.orientation_angle = orientation_angle
        self.maximum_radial_distance = maximum_radial_distance
        self.name = name

    def __repr__(self):
        return (f"IsolatedBody(\n"
                f"  name={self.name},\n"
                f"  frequencies={len(self.wave_frequencies)},\n"
                f"  radiating_dofs={self.radiating_dofs},\n"
                f")")
    
    def copy(self, name=None):
        new_isolatedbody = copy.deepcopy(self)
        if name is None:
            new_isolatedbody.name = f"copy_of_{self.name}"
        else:
            new_isolatedbody.name = name
        return new_isolatedbody
    



    

    def generate_signature(
        self,
        *,
        omegas=None,
        water_depth=None,
        rho=None,
        g=None,
        N_beta=None,
        N_theta=None,
        N_h=None,
        z_axisymmetry=False,
        truncation_order=None,
        precision=6,
    ):
        fb = self.floatingbody

        # 1. Hash DOFs deterministically
        dof_hashes = []
        for dof_name in sorted(fb.dofs.keys()):
            dof_hashes.append(_hash_array(fb.dofs[dof_name], precision=precision))
        dof_print = "".join(dof_hashes)

        # 2. Hash Vertices
        vertices_print = _hash_array(fb.mesh.vertices, precision=precision)

        # 2b. Hash lid vertices (the lid changes the BEM solution; "nolid" if there is none)
        lid_mesh = getattr(fb, "lid_mesh", None)
        if lid_mesh is None or lid_mesh.nb_faces == 0:
            lid_print = "nolid"
        else:
            lid_print = _hash_array(lid_mesh.vertices, precision=precision)

        # 3. Hash Omegas
        omegas_print = _hash_array(omegas, precision=precision)

        if z_axisymmetry:
            N_beta = 1

        # 4. Construct unique signature string with explicit float formatting where applicable
        unique_string = (
            f"{vertices_print}_{lid_print}_{dof_print}_{omegas_print}_"
            f"{float(water_depth) if water_depth is not None else None}_"
            f"{float(rho) if rho is not None else None}_"
            f"{float(g) if g is not None else None}_"
            f"{N_beta}_{N_theta}_{N_h}_{truncation_order}"
        )

        return hashlib.md5(unique_string.encode("utf-8")).hexdigest()














    # def generate_signature(self, *,
    #                        omegas=None,
    #                        water_depth=None,
    #                        rho=None,
    #                        g=None,
    #                        N_beta=None,
    #                        N_theta=None,
    #                        N_h=None,
    #                        z_axisymmetry=False,
    #                        truncation_order=None):
        
    #     dof_prints = []
    #     fb = self.floatingbody
    #     for dof_name in fb.dofs.keys():
    #         dof_mat = fb.dofs[dof_name]
    #         dof_prints.append(hashlib.md5(dof_mat.tobytes()).hexdigest())
    #     dof_print = "".join(dof_prints)
    #     vertices_print = hashlib.md5(fb.mesh.vertices.tobytes()).hexdigest()
    #     omegas_print = hashlib.md5(omegas.tobytes()).hexdigest()
    #     if z_axisymmetry:
    #         N_beta=1
    #     unique_string = f"{vertices_print}_{dof_print}_{omegas_print}_{water_depth}_{rho}_{g}_{N_beta}_{N_theta}_{N_h}_{truncation_order}"
    #     signature = hashlib.md5(unique_string.encode('utf-8')).hexdigest()
    #     return signature

    def save_by_signature(self, folder_path, signature):
        os.makedirs(folder_path, exist_ok=True)
        file_path = os.path.join(folder_path, f"isolatedbody_{signature}.joblib")
        joblib.dump(self, file_path)
        print(f"Saved cache to: {file_path}")


    @staticmethod
    def load_by_signature(folder_path, signature):
        file_path = os.path.join(folder_path, f"isolatedbody_{signature}.joblib")
        if os.path.exists(file_path):
            print(f"Loading saved cache: {file_path}")
            return joblib.load(file_path)
        return None


    
    def generate_maximum_radial_distance(self, scale=1.1):

        isolatedbodysolver = IsolatedBodySolver()
        self.maximum_radial_distance = isolatedbodysolver.get_max_radial_dim(self.floatingbody.mesh, scale)


    def orient_isolatedbody(self, X, Y, gamma): # not tested yet
        self.X_location = X
        self.Y_location = Y
        self.orientation_angle = gamma # CCW rotation looking in negative z axis direction

        M = (len(self.diffraction_transfer_matrix[:,0])-1)/2
        m_vals = np.arange(-M, M+1)

        m_mat = m_vals[:, None, None]     # (2M+1, 1, 1)
        n_mat = m_vals[None, :, None]     # (1, 2M+1, 1)
        diff_mat = m_mat - n_mat    # (2M+1, 2M+1, 1)

        # Rotate diffraction transfer matrix 
        self.diffraction_transfer_matrix = np.exp(-1j * gamma * diff_mat) * self.diffraction_transfer_matrix # element-wise product
        
        # Rotate force transfer matrix 
        self.force_transfer_matrix = np.exp(1j * gamma * n_mat) * self.force_transfer_matrix

        # Rotate radiated wave 
        self.radiated_wave_coefficients = np.exp(-1j * gamma * m_mat) * self.radiated_wave_coefficients

    def append_name_to_dofs(self):
        radiating_dofs = self.radiating_dofs
        name = self.name
       
        new_dofs = []
        for dof in radiating_dofs:
            new_dofs.append(name + '_' +  dof)
        self.radiating_dofs = new_dofs
        self.influneced_dofs = new_dofs
       


    def generate_name(self, name=None):
        if name==None:
            self.name=self.floatingbody.name
        else:
            self.name=name


    def generate_hydrodynamic_properties(self, omegas,
                                        N_beta=_default_isolated_body_solver_settings["N_beta"],
                                        N_theta=_default_isolated_body_solver_settings["N_theta"],
                                        N_h=_default_isolated_body_solver_settings["N_h"],
                                        z_axisymmetry=_default_isolated_body_solver_settings["z_axisymmetry"],
                                        truncation_order=_default_isolated_body_solver_settings["truncation_order"],
                                        water_depth=_default_environment_settings["water_depth"],
                                        rho=_default_environment_settings["rho"],
                                        g=_default_environment_settings["g"],
                                        use_saved_isolatedbodies=_default_isolated_body_solver_settings["use_saved_isolatedbodies"],
                                        save_isolatedbodies=_default_isolated_body_solver_settings["save_isolatedbodies"],
                                        tracker=None):
        # tracker: RuntimeTracker that records the time of each stage below (a new one if None)
        tracker = tracker or RuntimeTracker()

        h=water_depth
        M=truncation_order

        if z_axisymmetry:
            N_beta=1

        # specify wave directions
        betas = np.linspace(0, 2*np.pi, N_beta+1)[:-1] # do not include both zero and 2pi

        isolatedbodysolver = IsolatedBodySolver(N_beta=N_beta,
                                                N_theta=N_theta,
                                                N_h=N_h,
                                                z_axisymmetry=z_axisymmetry,
                                                truncation_order=truncation_order,
                                                use_saved_isolatedbodies=use_saved_isolatedbodies,
                                                save_isolatedbodies=save_isolatedbodies,
                                                tracker=tracker)

        with tracker.monitor("isolated: BEM solve (Capytaine solve_all)"):
            results, isolated_hydrodynamic_coefficients = isolatedbodysolver.solve_LPF_problems_for_unique_body(self.floatingbody,
                                                                                                                omegas,
                                                                                                                betas,
                                                                                                                water_depth=water_depth,
                                                                                                                rho=rho,
                                                                                                                g=g)
        with tracker.monitor("isolated: potentials on fitting cylinder"):
            list_of_potentials = isolatedbodysolver.compute_all_potentials(self.floatingbody,
                                                                           results,
                                                                           N_theta,
                                                                           N_h)

        with tracker.monitor("isolated: fit wave coefficients"):
            wave_coefficient_vector_list = isolatedbodysolver.compute_wave_coefficient_vectors(results,
                                                                                               list_of_potentials,
                                                                                               N_theta,
                                                                                               N_h,
                                                                                               M)

        with tracker.monitor("isolated: assemble arrays and D, G"):
            self._assemble_isolated_arrays(isolatedbodysolver, results, isolated_hydrodynamic_coefficients,
                                           wave_coefficient_vector_list, omegas, betas, N_beta, M, h)

    def _assemble_isolated_arrays(self, isolatedbodysolver, results, isolated_hydrodynamic_coefficients,
                                  wave_coefficient_vector_list, omegas, betas, N_beta, M, h):
        # Assemble arrays of data
        influenced_dofs = np.array(isolated_hydrodynamic_coefficients.influenced_dof.values)
        radiating_dofs = np.array(isolated_hydrodynamic_coefficients.radiating_dof.values)

        F_ex_array = np.zeros((len(influenced_dofs), N_beta, len(omegas)),dtype=np.complex128)
        a_D_array = np.zeros((2*M+1, N_beta, len(omegas)),dtype=np.complex128)
        A_array = np.zeros((len(influenced_dofs), len(radiating_dofs), len(omegas)),dtype=np.float64)
        B_array = np.zeros((len(influenced_dofs), len(radiating_dofs), len(omegas)),dtype=np.float64)
        a_R_array = np.zeros((2*M+1, len(radiating_dofs), len(omegas)),dtype=np.complex128)        
        
        for result, wave_coefficient_vector in zip(results, wave_coefficient_vector_list):
            if isinstance(result, cpt.bem.problems_and_results.DiffractionResult): # diffraction result
                omega_index = np.where(result.omega == omegas)[0][0]
                beta_index = np.where(result.wave_direction == betas)[0][0]
                F_ex_array[:,beta_index,omega_index] = np.array(isolated_hydrodynamic_coefficients.excitation_force.sel(omega=result.omega, wave_direction=result.wave_direction).values)
                a_D_array[:,beta_index,omega_index] = wave_coefficient_vector
        
            elif isinstance(result, cpt.bem.problems_and_results.RadiationResult):
                omega_index = np.where(result.omega == omegas)[0][0]
                rad_dof_index = np.where(result.radiating_dof == radiating_dofs)[0][0]
                A_array[:,rad_dof_index,omega_index] = isolated_hydrodynamic_coefficients.added_mass.sel(omega=result.omega,radiating_dof=result.radiating_dof).values
                B_array[:,rad_dof_index,omega_index] = isolated_hydrodynamic_coefficients.radiation_damping.sel(omega=result.omega,radiating_dof=result.radiating_dof).values
                a_R_array[:,rad_dof_index,omega_index] = wave_coefficient_vector

        # Compute matrices
        G_array = np.zeros((len(influenced_dofs), 2*M+1, len(omegas)),dtype=np.complex128)
        D_array = np.zeros((2*M+1, 2*M+1, len(omegas)),dtype=np.complex128)
      
        for omega_index, omega in enumerate(omegas):
            G_mat, D_mat = isolatedbodysolver.compute_diffraction_characteristics(
                                                        F_ex_array[:,:,omega_index],
                                                        a_D_array[:,:,omega_index],
                                                        omega, betas, M)           
            G_array[:,:,omega_index] = G_mat
            D_array[:,:,omega_index] = D_mat


        all_wavenumbers = [result.wavenumber for result in results]
        all_omegas = [result.omega for result in results]
        wavenumbers = []
        for omega in omegas:
            omega_index = np.where(omega == np.array(all_omegas))[0][0]
            wavenumbers.append(all_wavenumbers[omega_index])

        self.diffraction_transfer_matrix = D_array
        self.force_transfer_matrix = G_array
        self.potential_transfer_matrix = None
        self.added_mass = A_array
        self.radiation_damping = B_array
        self.radiated_wave_coefficients = a_R_array 
        self.wave_frequencies = omegas
        self.wavenumbers = np.array(wavenumbers)
        self.water_depth = h, # assume same depth for all results for this body
        self.radiating_dofs = radiating_dofs
        self.influenced_dofs = influenced_dofs



class IsolatedBodySolver:

    def __init__(self, *, 
                 N_beta=_default_isolated_body_solver_settings["N_beta"],
                 N_theta=_default_isolated_body_solver_settings["N_theta"],
                 N_h=_default_isolated_body_solver_settings["N_h"],
                 truncation_order=_default_isolated_body_solver_settings["truncation_order"],
                 use_saved_isolatedbodies=_default_isolated_body_solver_settings["use_saved_isolatedbodies"],
                 save_isolatedbodies=_default_isolated_body_solver_settings["save_isolatedbodies"],
                 z_axisymmetry=_default_isolated_body_solver_settings["z_axisymmetry"],
                 tracker=None):

        # instance variables
        self.tracker = tracker or RuntimeTracker() # records the time of each stage of compute_isolated_properties
        self.N_beta = N_beta # number of wave directions to probe a body with
        self.N_theta = N_theta # number of points in theta direction that the velocity potential is sampled at
        self.N_h = N_h # number of points in z direction (vertical) that the velocity potential is sampled at
        self.truncation_order = truncation_order # truncation order of infinite series representation of radiated/scattered potential (typically denoted as M)
        self.use_saved_isolatedbodies = use_saved_isolatedbodies
        self.save_isolatedbodies = save_isolatedbodies 
        self.z_axisymmetry = z_axisymmetry # list of True or False of the same length as floatingbody_list




    def compute_isolated_properties(self, 
                                    floatingbody_list,
                                    omegas,
                                    water_depth=_default_environment_settings["water_depth"],
                                    rho=_default_environment_settings["rho"],
                                    g=_default_environment_settings["g"]):
        
        N_bodies = len(floatingbody_list)
        N_beta=self.N_beta
        if isinstance(N_beta, (int, np.integer)):
            N_beta_list = [int(N_beta)] * N_bodies
        elif len(N_beta)==N_bodies:
            N_beta_list=N_beta
        else:
            raise IndexError("N_beta must be a list of length len(floatingbody_list) or a int.")
        N_theta=self.N_theta
        if isinstance(N_theta, int):
            N_theta_list = [N_theta] * N_bodies
        elif len(N_theta)==N_bodies:
            N_theta_list=N_theta
        else:
            raise IndexError("N_theta must be a list of length len(floatingbody_list) or a int.")
        N_h=self.N_h
        if isinstance(N_h, int):
            N_h_list = [N_h] * N_bodies
        elif len(N_h)==N_bodies:
            N_h_list=N_h
        else:
            raise IndexError("N_h must be a list of length len(floatingbody_list) or a int.")
        z_axisymmetry=self.z_axisymmetry
        if isinstance(z_axisymmetry, bool):
            z_axisymmetry_list = [z_axisymmetry] * N_bodies
        elif len(z_axisymmetry)==N_bodies:
            z_axisymmetry_list=z_axisymmetry
        else:
            raise IndexError("z_axisymmetry must be a list of length len(floatingbody_list) or a bool.")       


        truncation_order=self.truncation_order 
        h=water_depth

        tracker = self.tracker
        with tracker.monitor("isolated: identify unique bodies"):
            unique_floatingbody_list, N_beta_list, N_theta_list, N_h_list, z_axisymmetry_list = FloatingBodyFunctions.identify_unique_floatingbodies(
                                                                                            floatingbody_list=floatingbody_list,
                                                                                            N_beta_list=N_beta_list,
                                                                                            N_theta_list=N_theta_list,
                                                                                            N_h_list=N_h_list,
                                                                                            z_axisymmetry_list=z_axisymmetry_list)
           
        unique_isolatedbody_list = []
        for floatingbody, N_beta, N_theta, N_h, z_axisymmetry in zip(unique_floatingbody_list, N_beta_list, N_theta_list, N_h_list, z_axisymmetry_list):
            isolatedbody = IsolatedBody(floatingbody=floatingbody)
            with tracker.monitor("isolated: cache signature"):
                sig = isolatedbody.generate_signature(omegas=omegas,
                                            water_depth=h,
                                            rho=rho,
                                            g=g,
                                            N_beta=N_beta,
                                            N_theta=N_theta,
                                            N_h=N_h,
                                            z_axisymmetry=z_axisymmetry,
                                            truncation_order=truncation_order)

            if self.use_saved_isolatedbodies:
                with tracker.monitor("isolated: load cache"):
                    generated_isolatedbody = isolatedbody.load_by_signature(folder_path, sig)

            else:
                generated_isolatedbody = None

            if generated_isolatedbody is None:
                generated_isolatedbody = isolatedbody
                with tracker.monitor("isolated: generate hydrodynamic properties (total)"):
                    generated_isolatedbody.generate_hydrodynamic_properties(omegas,
                                                N_beta=N_beta,
                                                N_theta=N_theta,
                                                N_h=N_h,
                                                z_axisymmetry=z_axisymmetry,
                                                truncation_order=truncation_order,
                                                water_depth=water_depth,
                                                rho=rho,
                                                g=g,
                                                tracker=tracker)

                if self.save_isolatedbodies: # only write newly computed bodies (a loaded one is already in the cache)
                    with tracker.monitor("isolated: save cache"):
                        generated_isolatedbody.save_by_signature(folder_path, sig)

            generated_isolatedbody.generate_name()
            unique_isolatedbody_list.append(generated_isolatedbody)

        with tracker.monitor("isolated: match bodies to unique bodies"):
            isolatedbody_list = self.generate_all_isolated_bodies(floatingbody_list, unique_isolatedbody_list)

        return isolatedbody_list
    

    # create isolated body objects for every floatingbody in the array (not just unique ones)
    def generate_all_isolated_bodies(self, floatingbody_list, unique_isolatedbody_list):
        isolatedbody_list = []
        for floatingbody in floatingbody_list:
            for unique_isolatedbody in unique_isolatedbody_list:
                if FloatingBodyFunctions.bodies_are_equal(floatingbody, unique_isolatedbody.floatingbody):
                    isolatedbody_list.append(unique_isolatedbody)
        return isolatedbody_list
    
    
    def solve_LPF_problems_for_unique_body(self,
                                           floatingbody,
                                           omegas,
                                           betas,
                                           water_depth=_default_environment_settings["water_depth"],
                                           rho=_default_environment_settings["rho"],
                                           g=_default_environment_settings["g"]):                                                                                        
        h=water_depth
        fb = floatingbody
        # specify rad dofs (assume all dofs are rad dofs)
        rad_dofs = list(fb.dofs.keys())
        # solve all isolated diffraction and radiation problems
        test_matrix = xr.Dataset(coords={"omega":omegas, "wave_direction":betas, "radiating_dof":rad_dofs, "water_depth":h, "rho":rho, "g":g})
        problems = cpt.io.xarray.problems_from_dataset(test_matrix, fb)
        results = cpt.BEMSolver().solve_all(problems, keep_details=True)
        isolated_hydrodynamic_coefficients = cpt.io.xarray.assemble_dataset(results)
        # isolated_hydrodynamic_coefficients.excitation_force.values = np.conj(isolated_hydrodynamic_coefficients.excitation_force.values) # use exp(+i omega t) instead of exp(-i omega t)
        return results, isolated_hydrodynamic_coefficients
    
    
    # compute wave coefficient for a single result
    def get_max_radial_dim(self, mesh, scale=1.1):
        points = np.array(mesh.vertices)
        max_radial_dim = np.max(np.sqrt(points[:, 0]**2 + points[:, 1]**2))            
        r_0 = max_radial_dim*scale # Add slightly more than panel size!
        return r_0
    

    def compute_all_potentials(self, fb, results, N_theta, N_h):
        # Assume all results have the same h! Otherwise, we 
        # cannot do this computations for all results at once :(
        h_from_res = results[0].water_depth
        if h_from_res == np.inf:
            h = _default_environment_settings["water_depth"]
            display(f'Have not implemented infinite depth yet. Using water_depth={h} meters for potential computations.') # type: ignore
        else:
            h = h_from_res        

        # Cylindrical surface method for scattered or radiated wave coeffs
        r_0 = self.get_max_radial_dim(fb.mesh)

        theta_vals = np.linspace(0, 2*np.pi, N_theta)
        z_vals = IsolatedBodySolver.compute_z_vals(N_h, h)

        theta_grid, z_grid = np.meshgrid(theta_vals, z_vals, indexing='ij')  
        x = r_0 * np.cos(theta_grid)
        y = r_0 * np.sin(theta_grid)
        z = z_grid
        point_coordinates = np.column_stack([x.ravel(), y.ravel(), z.ravel()])

        # Do not complex conjugate since interaction theory and Captytaine use e^(-i omega t)!!!
        # This is what cpt.BEMSolver().compute_potential(point_coordinates, res) computes, but the
        # Green function matrix S (points x panels) depends only on the points, the mesh and the
        # wavenumber, so it is built once per frequency and reused for every diffraction and
        # radiation result at that frequency (requires keep_details=True so results keep .sources).
        indices_by_omega = {}
        for index, res in enumerate(results):
            indices_by_omega.setdefault(res.omega, []).append(index)

        green_function = cpt.BEMSolver().green_function
        list_of_potentials = [None] * len(results)
        for indices in indices_by_omega.values():
            first = results[indices[0]]
            S, _ = green_function.evaluate(point_coordinates, first.body.mesh_including_lid,
                                           first.free_surface, first.water_depth,
                                           first.encounter_wavenumber)
            sources = np.column_stack([results[i].sources for i in indices])  # (panels, results at this omega)
            potentials = S @ sources                                          # (points, results at this omega)
            for column, i in enumerate(indices):
                list_of_potentials[i] = potentials[:, column].reshape(N_theta, N_h)
            del S  # keep only one frequency's matrix in memory (~280 MB at 143 x 143 points)
        return list_of_potentials
    

    def compute_wave_coefficient_vector(self, result, potentials, N_theta, N_h, M):

        # get wave number and frequency for the problem
        omega = result.omega
        g = result.g
        h_from_res = result.water_depth
        if h_from_res == np.inf:
            h = 1e10
            display(f'Have not implemented infinite depth yet. Using water_depth={h} meters for potential computations.')# type: ignore
        else:
            h = h_from_res
        k_0 = self.get_k_0(h=h,omega=omega,g=g)
        
        # Cylindrical surface method for scattered or radiated wave coeffs
        r_0 = self.get_max_radial_dim(result.body.mesh)
        
        theta_vals = np.linspace(0, 2*np.pi, N_theta)
        z_vals = IsolatedBodySolver.compute_z_vals(N_h, h)
        m_vals = np.arange(-M,M+1)

        # Integrate
        Theta_vals, Z_vals = np.meshgrid(theta_vals, z_vals, indexing='ij')
        wave_coefficient_vector = np.zeros((2*M+1),dtype=np.complex128)    

        part1 = - (1j/(2*np.pi))
        part2 = (omega/g)
        part3 = (2*np.cosh(k_0*h)/(h*(1+(np.sinh(2*k_0*h)/(2*k_0*h)))))
        part6 = np.cosh(k_0 * (h + Z_vals))

        for i in range(2*M+1):
            m = m_vals[i]
            # part4 = (1/(BesselFunctions.H2e(m, k_0*r_0))) 
            part4 = (1/(BesselFunctions.H1e(m, k_0*r_0))) 
            part5 = np.exp(-1j*m*Theta_vals) 

            Integrand = (  
                part1
                * part2 
                * part3 
                * part4 
                * potentials
                * part5 
                * part6 
                )
            int_z = np.trapezoid(Integrand, z_vals, axis=1)
            wave_coefficient_vector[i] = np.trapezoid(int_z, theta_vals)
        return wave_coefficient_vector


    # compute a list of wave coefficnet vectors for each result corresponding to a single floating body object
    def compute_wave_coefficient_vectors(self, results, list_of_potentials, N_theta, N_h, M):
        wave_coefficient_vector_list = []
        for result, potentials in zip(results, list_of_potentials):
            wave_coefficient_vector_list.append(self.compute_wave_coefficient_vector(result, potentials, N_theta, N_h, M))
        return wave_coefficient_vector_list
    

    # Computing force transfer matrix for single unique body and single frequency
    def compute_diffraction_characteristics(self, F_ex_mat, a_D_mat, omega, betas, M):
        a_P_list = []
        for beta in betas:
            a_P_list.append(np.squeeze(self.compute_plane_wave_coefficients(M, beta)))
        a_P_mat = np.column_stack(a_P_list)

        if len(betas)==1: # assume z_axisymmetry geometry
            F_ex_vec = F_ex_mat.flatten()
            a_P_vec = a_P_mat.flatten()
            a_D_vec = a_D_mat.flatten()
            G = np.zeros((len(F_ex_vec),(2*M+1)), dtype=np.complex128)
            # heave of an axisymmetric body is excited only by the m=0 incident mode
            # (surge/sway/pitch/roll would need the m=+-1 entries instead)
            G[:,M] = F_ex_vec/a_P_vec[M]
            # axisymmetric body: incident mode m scatters only into mode m, so D is diagonal
            D = np.diag(a_D_vec/a_P_vec)
        elif len(betas)>1:
            G = MatrixOperations().linear_solve(A=a_P_mat.T,b=F_ex_mat.T,method="pseudo_inverse").T
            D = MatrixOperations().linear_solve(A=a_P_mat.T,b=a_D_mat.T,method="pseudo_inverse").T
        
        return G, D
  
    def orient_isolatedbody_list(self, isolatedbody_list, X_vec, Y_vec, gamma_vec):
        oriented_isolatedbody_list = []
        for i, isolatedbody in enumerate(isolatedbody_list):
            isolatedbody_copy = isolatedbody.copy(isolatedbody.name + f"_at_(X={X_vec[i]},Y={Y_vec[i]})")
            isolatedbody_copy.generate_maximum_radial_distance() # need this info for cut-off distance
            isolatedbody_copy.orient_isolatedbody(X_vec[i], Y_vec[i], gamma_vec[i])
            isolatedbody_copy.append_name_to_dofs()
            oriented_isolatedbody_list.append(isolatedbody_copy)
        return oriented_isolatedbody_list
        

    @staticmethod
    def get_k_0(h,omega,g=9.81):
        if h != np.inf:
            #Finite depth
            def dispersion_relation(k_0):
                return k_0 * np.tanh(k_0*h)- (omega**2/g)
            k_0 = optimize.newton(dispersion_relation, x0=1e-3, tol=1e-10) 
        else:
            # Infinite depth
            k_0 = omega**2/g
        return k_0
    
    @staticmethod
    def compute_plane_wave_coefficients(M, beta, a=1, k_0=[0], X=[0], Y=[0]):
        # Convert inputs to arrays
        if len(np.shape(beta)) == 0:
            beta = [beta]
        beta = np.asarray(beta)   # Shape: (N_beta,)
        k_0 = np.asarray(k_0)     # Shape: (N_omega,)
        X = np.asarray(X)         # Shape: (N_bodies,)
        Y = np.asarray(Y)         # Shape: (N_bodies,)

        
        m_vec = np.arange(-M, M + 1)  # Shape: (K,) where K = 2M + 1

        # Reshape inputs for 4D broadcasting:
        # X, Y:      (N_bodies, 1, 1, 1)
        # k_0:       (1, 1, N_omega, 1)
        # beta:      (1, 1, 1, N_beta)
        # m_vec:     (1, K, 1, 1)
        X_4d = X[:, None, None, None]
        Y_4d = Y[:, None, None, None]
        k0_4d = k_0[None, None, :, None]
        beta_4d = beta[None, None, None, :]
        m_4d = m_vec[None, :, None, None]

        spatial_phase = np.exp(1j * k0_4d * (X_4d * np.cos(beta_4d) + Y_4d * np.sin(beta_4d)))
        harmonic_phase = np.exp(1j * (-beta_4d + np.pi / 2.0) * m_4d)

        a_P_global = -a * spatial_phase * harmonic_phase  # Shape: (N_bodies, K, N_omega, N_beta)
        return a_P_global

    @staticmethod
    def compute_z_vals(N_h, h):
        cos_spacing_args = np.linspace(np.pi/2, 0, N_h)
        z_vals = h * (np.cos(cos_spacing_args) - 1) # cosine spacing
        return z_vals # ensure z_vals in increasing order


def _hash_array(arr, precision=6):
    """Deterministically hash a NumPy array using raw byte buffer."""
    if arr is None:
        return "None"
    # Ensure standard array format and rounding
    arr_rounded = np.round(np.asarray(arr, dtype=np.float64), decimals=precision)
    arr_contiguous = np.ascontiguousarray(arr_rounded)
    return hashlib.md5(arr_contiguous.tobytes()).hexdigest()