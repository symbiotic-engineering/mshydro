import numpy as np
import capytaine as cpt
import xarray as xr
from .floatingbodyfunctions import FloatingBodyFunctions
from .defaultvalues import (_default_environment_settings,
                            _default_isolated_body_solver_settings,
                            _default_interaction_solver_settings,
                            _default_matrix_settings)
from .runtimetracker import RuntimeTracker


class CapytaineSolver:

    def __init__(self, tracker=None):
         self.tracker = tracker or RuntimeTracker()
    
    @property
    def runtimes(self):
        return self.tracker.runtimes
        
    def compute_hydrodynamic_coefficients(self, floatingbody_list,
                                          X_vec,
                                          Y_vec,
                                          gamma_vec,
                                          omegas,
                                          betas,
                                          water_depth=_default_environment_settings["water_depth"],
                                          rho=_default_environment_settings["rho"],
                                          g=_default_environment_settings["g"]):
        with self.tracker.monitor("compute hydrodynamic coefficients"):
            orient_floatingbody_list = FloatingBodyFunctions.orient_floatingbodies(floatingbody_list, X_vec, Y_vec, gamma_vec)
            combinedfloatingbodies = cpt.FloatingBody.join_bodies(*orient_floatingbody_list)
            combined_dofs_keys = list(combinedfloatingbodies.dofs.keys())
            input_dict = {"omega":omegas,
                        "wave_direction":betas,
                        "radiating_dof":combined_dofs_keys,
                        "water_depth":water_depth,
                        "rho":rho,
                        "g":g}
            test_matrix = xr.Dataset(coords=input_dict)
            hydrodynamic_coefficients = cpt.BEMSolver().fill_dataset(test_matrix, combinedfloatingbodies)
            hydrodynamic_coefficients.excitation_force.values = np.conj(hydrodynamic_coefficients.excitation_force.values) # use exp(+i omega t) instead of exp(-i omega t)
        return hydrodynamic_coefficients, None, None

    def compute_hydrostatics(self, floatingbody_list,
                             rho=_default_environment_settings["rho"],
                             g=_default_environment_settings["g"]):
            with self.tracker.monitor("compute hydrostatics coefficients"):
                stiffness_list = []
                displaced_mass_list = []
                for floatingbody in floatingbody_list:
                    hydrostatics = floatingbody.compute_hydrostatics(rho=rho,g=g)
                    stiffness_list.append(hydrostatics["hydrostatic_stiffness"]) # append stiffness matrix
                    displaced_mass_list.append(hydrostatics["disp_mass"]) # append mass
                return stiffness_list, displaced_mass_list
            

