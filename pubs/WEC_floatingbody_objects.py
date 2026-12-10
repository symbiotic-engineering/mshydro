import numpy as np
import capytaine as cpt
import sys
sys.path.append("..")
import matplotlib.pyplot as plt
import gmsh, pygmsh
from capytaine.io.meshio import load_from_meshio
import xarray as xr
from src.mshydro.defaultvalues import _default_environment_settings

# functions that generate floatingbody objects for specific WECs

def _generate_fine_lid(hull_mesh, lid_z, refinement=0.5, near_waterline_depth=2.0):
    # generate_lid keeps only lid panels whose vertices are all inside the waterline,
    # so coarse lid panels leave an uncovered band near the hull. Size lid panels from
    # the hull panels near the waterline (not the whole hull, whose deep panels are
    # larger) and refine them, so the lid follows the waterline closely and still
    # scales with mesh_size_factor.
    near_wl = hull_mesh.faces_centers[:, 2] > lid_z - near_waterline_depth
    hull_radius = np.mean(hull_mesh.faces_radiuses[near_wl])
    return hull_mesh.generate_lid(z=lid_z, faces_max_radius=refinement*hull_radius)

def RM3_floatingbody(mesh_size_factor=0.3,
                     dofs = ["float Heave"],
                     rho=_default_environment_settings["rho"],
                     g=_default_environment_settings["g"],
                     show_plot=False,
                     spar_float_gap=0.5):
    # spar_float_gap: radial clearance between the spar and the float hole [m].
    # Must be > 0 so the spar and float walls do not coincide in the BEM mesh.
    # This is based on WecOptTool LUPA example https://github.com/sandialabs/WecOptTool/blob/main/examples/tutorial_3_LUPA.ipynb
    # RM3 dimensions from https://www.sandia.gov/app/uploads/sites/273/SAND2014-9040-RMP-REPORT.pdf

    # lid_z = -1
    # mesh_shift = 1e-2
    lid_z = -5e-1
    mesh_shift = 1e-2
    
    # float mesh
    r1_float = 20/2  # top radius [m]
    r2_float = 6/2  # bottom radius [m]
    h1_float = 4  # height of cylindrical portion [m]
    h2_float = 1.2 # height of slanted portion [m]
    float_freeboard = 2 # vertical distance above surface (rough approximation) [m] 
    r3_float = 6/2 + spar_float_gap  # hole radius for spar = spar radius + gap [m]
    with pygmsh.occ.Geometry() as geom:
        gmsh.option.setNumber('Mesh.MeshSizeFactor', mesh_size_factor)
        cyl = geom.add_cylinder([0, 0, 0], [0, 0, -h1_float], r1_float)
        cone = geom.add_cone([0, 0, -h1_float], [0, 0, -h2_float], r1_float, r2_float)
        geom.translate(cyl, [0, 0, float_freeboard+mesh_shift])
        geom.translate(cone, [0, 0, float_freeboard+mesh_shift]) 
        tmp = geom.boolean_union([cyl, cone])
        bar = geom.add_cylinder([0, 0, 10], [0,0,-20], r3_float)
        geom.boolean_difference(tmp, bar)
        mesh_float = geom.generate_mesh()

    # lid
    mesh_obj = load_from_meshio(mesh_float, 'float').immersed_part()
    hull_mesh, lid_mesh = mesh_obj.extract_lid()
    lid_mesh = _generate_fine_lid(hull_mesh, lid_z)

    # floating body
    float_fb = cpt.FloatingBody(mesh=hull_mesh, lid_mesh=lid_mesh, name="float")
    float_fb.center_of_mass = np.array([0.0,0.0,0.0])
    float_fb.rotation_center = np.array([0.0,0.0,0.0])
    if "float Heave" in dofs:
        float_fb.add_translation_dof(name='Heave')

    # mesh
    r1_spar = 6/2  # spar radius [m]
    r2_spar = 30/2  # plate radius [m]
    above_spar = 4 # portion of spar above float [m]
    h1_spar = 42 + above_spar # spar height [m] 
    h2_spar =  1 * 0.0254 # plate thickness [m]

    with pygmsh.occ.Geometry() as geom:
        gmsh.option.setNumber('Mesh.MeshSizeFactor', mesh_size_factor)
        spar = geom.add_cylinder([0, 0, 0], [0, 0, -h1_spar], r1_spar)
        plate = geom.add_cylinder([0, 0, -h1_spar], [0, 0, -h2_spar], r2_spar)
        geom.translate(spar, [0, 0, above_spar + float_freeboard + mesh_shift])
        geom.translate(plate, [0, 0, above_spar + float_freeboard + mesh_shift])
        # union so the spar-plate interface is not meshed as internal panels
        geom.boolean_union([spar, plate])
        mesh_spar = geom.generate_mesh()


    # spar_fb = cpt.FloatingBody.from_meshio(mesh_spar, name='spar')
    # lid
    mesh_obj = load_from_meshio(mesh_spar, 'spar').immersed_part()
    hull_mesh, lid_mesh = mesh_obj.extract_lid()
    lid_mesh = _generate_fine_lid(hull_mesh, lid_z)

    # floating body
    spar_fb = cpt.FloatingBody(mesh=hull_mesh, lid_mesh=lid_mesh, name="spar")

    spar_fb.center_of_mass = np.array([0.0,0.0,0.0])
    spar_fb.rotation_center = np.array([0.0,0.0,0.0])
    if "spar Heave" in dofs:
        spar_fb.add_translation_dof(name='Heave')

    # show
    # spar_fb.show_matplotlib

    # interactive, close pop-up image before being able to continue running the notebook
    # spar_fb.show()

    # mass properties float
    float_fb=float_fb.keep_immersed_part()
    float_hs = float_fb.compute_hydrostatics(rho=rho,g=g)
    float_fb.float_hydrostatics = float_hs

    # mass properties spar
    if "spar Heave" in dofs:
        spar_fb=spar_fb.keep_immersed_part()
        spar_fb.spar_hydrostatics = spar_fb.compute_hydrostatics(rho=rho,g=g)    

    # floating body
    RM3_fb = float_fb + spar_fb
    RM3_fb.name = 'RM3'

    # additional DOFs
    # Need to know mass properties of each for rotational dofs
    # RM3_fb.add_translation_dof(name='Surge')
    # RM3_fb.add_rotation_dof(name='Pitch')

    # Calculate hydrostatic stiffness after keeping immersed value
    RM3_fb.center_of_mass = np.array([0.0,0.0,0.0])
    RM3_fb.rotation_center = np.array([0.0,0.0,0.0])
    RM3_fb = RM3_fb.keep_immersed_part()
    RM3_fb.hydrostatics = RM3_fb.compute_hydrostatics(rho=rho,g=g)
    RM3_fb.float_hydrostatics = float_fb.float_hydrostatics

    RM3_fb.hydrostatics["inertia"] = float_hs["disp_mass"]

    if "spar Heave" in dofs:
        RM3_fb.spar_hydrostatics = spar_fb.float_hydrostatics

    if show_plot:
        RM3_fb.show()

    return RM3_fb


def RM5_floatingbody(mesh_size_factor = 0.3,
                     rho=_default_environment_settings["rho"],
                     g=_default_environment_settings["g"],
                     show_plot=False):
    
    # RM5 dimensions from https://www.sandia.gov/app/uploads/sites/273/dlm_uploads/2025/05/RM5-OSWEC-FINAL-NREL-REPORT.pdf
    RM5_width = 29  # [m]
    RM5_height = 19  # [m]
    RM5_thickness = 3  # [m] this is a rough approximation
    kg_per_ton = 907.185
    RM5_mass = (428 + 72)*kg_per_ton # [kg]
    RM5_Ixx = 17328*kg_per_ton # [kg m**2] (about COM)
    RM5_COM = np.array([0.0,0.0,-11.4]) # [m]
    with pygmsh.occ.Geometry() as geom:
        gmsh.option.setNumber('Mesh.MeshSizeFactor', mesh_size_factor)
        flap = geom.add_box(
            [-RM5_width/2, -RM5_thickness/2, 0], 
            [RM5_width, RM5_thickness, RM5_height]
            )
        geom.translate(flap, [0, 0, -RM5_height+1e-2]) 
        mesh_RM5 = geom.generate_mesh()

    # mesh_obj = cpt.meshes.predefined.rectangles.mesh_parallelepiped(
    #     size=(RM5_width, RM5_thickness, RM5_height),
    #     center=(0, 0, -RM5_height/2+1e-2),
    #     faces_max_radius=mesh_size_factor)

    # lid
    mesh_obj = load_from_meshio(mesh_RM5, 'RM5')
    lid_mesh = mesh_obj.generate_lid(z=-1e-2)

    # floating body
    RM5_fb = cpt.FloatingBody(mesh=mesh_obj, lid_mesh=lid_mesh, name="RM5")
    RM5_fb.center_of_mass = RM5_COM
    RM5_fb.rotation_center = np.array([0.0,0.0,-RM5_height])

    RM5_fb.add_rotation_dof(name='Roll')

    RM5_fb=RM5_fb.keep_immersed_part()
    RM5_fb.hydrostatics = RM5_fb.compute_hydrostatics(rho=rho,g=g)
    RM5_fb.hydrostatics["inertia"] = RM5_Ixx + RM5_mass*(RM5_height-np.abs(RM5_COM[2]))**2


    if show_plot:
        RM5_fb.show()

    return RM5_fb


def CorPower_floatingbody(mesh_size_factor=0.3,
                     rho=_default_environment_settings["rho"],
                     g=_default_environment_settings["g"],
                     show_plot=False):
    # This is based on WecOptTool LUPA example https://github.com/sandialabs/WecOptTool/blob/main/examples/tutorial_3_LUPA.ipynb
    # CorPower-like dimensions from https://doi.org/10.36688/ewtec-2025-paper-890

    # mesh
    r1 = 8.4/2  # top radius [m]
    r2 = 2.5/2  # bottom radius [m]
    h1 = 4.5  # height of cylindrical portion [m]
    h2 = 5.1 # height of slanted portion [m]
    h3 = 7.3
    float_freeboard = 2.5 # vertical distance above surface [m] 
    with pygmsh.occ.Geometry() as geom:
        gmsh.option.setNumber('Mesh.MeshSizeFactor', mesh_size_factor)
        cyl = geom.add_cylinder([0, 0, 0], [0, 0, -h1], r1)
        cone = geom.add_cone([0, 0, -h1], [0, 0, -h2], r1, r2)
        cyl2 = geom.add_cylinder([0, 0, -h1-h2], [0, 0, -h3], r2)
        geom.translate(cyl, [0, 0, float_freeboard])
        geom.translate(cone, [0, 0, float_freeboard])
        geom.translate(cyl2, [0, 0, float_freeboard])
        geom.boolean_union([cyl, cone, cyl2])
        mesh_float = geom.generate_mesh()

    # lid
    mesh_obj = load_from_meshio(mesh_float, 'float')
    lid_mesh = mesh_obj.generate_lid(z=-1e-2)

    # floating body
    CorPower_fb = cpt.FloatingBody(mesh=mesh_obj, lid_mesh=lid_mesh, name="CorPower")
    CorPower_fb.center_of_mass = np.array([0.0,0.0,0.0])
    CorPower_fb.rotation_center = np.array([0.0,0.0,0.0])
    CorPower_fb.add_translation_dof(name='Heave')

    # Compute hydrostatics
    CorPower_fb = CorPower_fb.keep_immersed_part()
    CorPower_fb.hydrostatics = CorPower_fb.compute_hydrostatics(rho=rho,g=g)

    if show_plot:
        CorPower_fb.show()

    return CorPower_fb

