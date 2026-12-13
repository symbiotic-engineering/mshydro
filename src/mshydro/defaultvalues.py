# Note, these are default params for cpt
# _default_parameters = {'rho': 1000.0, 'g': 9.81, 'omega': 1.0,
#                       'free_surface': 0.0, 'water_depth': np.inf,
#                        'wave_direction': 0.0, 'forward_speed': 0.0}

_default_environment_settings = {'rho': 1000.0,
                                'g': 9.81,
                                'water_depth':1000.0}

_default_isolated_body_solver_settings = {'N_beta':3,
                                'N_theta':30,
                                'N_h':30,
                                'truncation_order':10,
                                'use_saved_isolatedbodies':True,
                                'save_isolatedbodies':False,
                                "z_axisymmetry":False,
                                "n_jobs":1,
                                "n_threads":None}

_default_interaction_solver_settings = {'waveform':'cylindrical',
                                'multiple_scattering_method':'noniterative',
                                'maximum_scattering_order':20,
                                'percent_convergence_between_iterations': 0.01,
                                'cut_off_distance':None,
                                'percent_decay_before_cut_off':None,
                                'MBE_max_order':None,
                                'MBE_max_order':None}

_default_matrix_settings={"linear_solve_method":"LU",
                          "linear_solve_use_last_output":True,
                          "linear_solve_save_input_and_output":True,
                          "matrix_product_method":"dense",
                          "matrix_product_use_last_output":True,
                          "matrix_product_save_input_and_output":True,
                          "GMRES_settings":{
                                "restart": 20,              # scipy.sparse.linalg.gmres
                                "rtol": 1e-5,               # scipy.sparse.linalg.gmres
                                "atol": 0,                  # scipy.sparse.linalg.gmres (0.0 in modern SciPy)
                                "maxiter": None,            # scipy.sparse.linalg.gmres (defaults to N * 10)
                                "drop_tol": 1e-4,           # scipy.sparse.linalg.spilu
                                "fill_factor": 10.0,        # scipy.sparse.linalg.spilu
                                "diag_pivot_thresh": 1.0,   # scipy.sparse.linalg.spilu
                                "precondition":False
                            },
                          "D_times_T_block_size":None,
                          "absolute_tolerance_for_zeroing":1e-10,
                          "relative_tolerance_for_zeroing":1e-2,
                          # entries of each body's diffraction transfer matrix smaller than this fraction of
                          # its largest entry (per frequency) are set to zero; at low frequency the high-order
                          # entries are fitting noise that the Hankel functions in T amplify enormously
                          "D_relative_tolerance_for_zeroing":1e-8,
                          }
