class InteractionProblem:
    def __init__(self, *,
                 G_global=None,
                 dof_list=None,
                 omega=None,
                 wavenumber=None,
                 num_bodies=None,
                 truncation_order=None,
                 MBE_order=None,
                 MBE_body_indices=None):
        
        self.G_global = G_global
        self.dof_list = dof_list
        self.omega = omega
        self.wavenumber = wavenumber
        self.num_bodies = num_bodies
        self.truncation_order = truncation_order
        self.MBE_order = MBE_order
        self.MBE_body_indices = MBE_body_indices

class CylindricalWaveInteractionProblem(InteractionProblem):
    def __init__(self, *, T_global=None, D_global=None, T_global_mask=None, D_global_mask=None, **kwargs):
        super().__init__(**kwargs)
        self.T_global = T_global
        self.D_global = D_global
        self.T_global_mask = T_global_mask
        self.D_global_mask = D_global_mask

class PlaneWaveInteractionProblem(InteractionProblem):
    def __init__(self, *, E_global=None, D_P_global=None, E_global_mask=None, D_P_global_mask=None, **kwargs):
        super().__init__(**kwargs)
        self.E_global = E_global
        self.D_P_global = D_P_global
        self.E_global_mask = E_global_mask
        self.D_P_global_mask = D_P_global_mask

class CylindricalWaveDiffractionInteractionProblem(CylindricalWaveInteractionProblem):
    def __init__(self, *, a_A_I_global=None, beta=None, **kwargs):
        super().__init__(**kwargs)
        self.a_A_I_global = a_A_I_global
        self.beta = beta

class CylindricalWaveRadiationInteractionProblem(CylindricalWaveInteractionProblem):
    def __init__(self, *, a_A_R_global=None, added_mass=None, radiation_damping=None, radiating_dof=None, **kwargs):
        super().__init__(**kwargs)
        self.a_A_R_global = a_A_R_global
        self.added_mass = added_mass
        self.radiation_damping = radiation_damping
        self.radiating_dof = radiating_dof

class PlaneWaveDiffractionInteractionProblem(PlaneWaveInteractionProblem):
    def __init__(self, *, a_A_I_global=None, beta=None, **kwargs):
        super().__init__(**kwargs)
        self.a_A_I_global = a_A_I_global
        self.beta = beta

class PlaneWaveRadiationInteractionProblem(PlaneWaveInteractionProblem):
    def __init__(self, *, a_A_R_global=None, added_mass=None, radiation_damping=None, radiating_dof=None, **kwargs):
        super().__init__(**kwargs)
        self.a_A_R_global = a_A_R_global
        self.added_mass = added_mass
        self.radiation_damping = radiation_damping
        self.radiating_dof = radiating_dof



# results
class InteractionResult:
    def __init__(self, *, interactionproblem=None, force=None, scattering_order=None, scattering_convergence=None):
        self.interactionproblem = interactionproblem
        self.force = force
        self.scattering_order = scattering_order
        self.scattering_convergence = scattering_convergence

class DiffractionInteractionResult:
    pass 

class RadiationInteractionResult:
    pass

class CylindricalWaveInteractionResult(InteractionResult):
    def __init__(self, *, a_D_global=None, **kwargs):
        super().__init__(**kwargs)
        self.a_D_global = a_D_global # diffracted wave coefficient vector

class PlaneWaveInteractionResult(InteractionResult):
    def __init__(self, *, a_P_global=None, **kwargs):
        super().__init__(**kwargs)
        self.a_P_global = a_P_global # vector of unknown complex scalars

class CylindricalWaveDiffractionInteractionResult(CylindricalWaveInteractionResult, DiffractionInteractionResult):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

class CylindricalWaveRadiationInteractionResult(CylindricalWaveInteractionResult, RadiationInteractionResult):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

class PlaneWaveDiffractionInteractionResult(PlaneWaveInteractionResult, DiffractionInteractionResult):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

class PlaneWaveRadiationInteractionResult(PlaneWaveInteractionResult, RadiationInteractionResult):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)