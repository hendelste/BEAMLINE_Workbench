"""Cooling FEM and views of the modeled optical element."""
from beamline_core import theme as paint
from dataclasses import asdict
import math
import os
from pathlib import Path
import tempfile
from textwrap import fill

import numpy as np

from .thermal_materials import MaterialReference, SI_TRANSIENT_SPECIFIC_HEAT_J_KG_K, THERMAL_MATERIALS
from .thermal_conduction import _cuboid_heat_potential, _focused_nodes, _power_interval
from .thermal_profile import mechanical_profile
from .thermal_readings import (ALL_END_FACE_READINGS, PEAK_READING,
                               end_face_probe_axes, end_face_probe_positions, end_face_temperatures)


def export_rayui_surface(path, x_mm, z_mm, height_mm):
    """Write a centered RayUI ZX profile from a sag correction on FEM nodes."""
    from scipy.interpolate import RectBivariateSpline

    x_mm, z_mm = (np.asarray(axis, dtype=float) for axis in (x_mm, z_mm))
    for axis in (x_mm, z_mm):
        if (axis.ndim != 1 or axis.size < 2 or not np.isfinite(axis).all()
                or np.any(np.diff(axis) <= 0.)):
            raise ValueError('Surface export requires finite increasing FEM coordinates.')
        if not math.isclose(axis[0], -axis[-1], abs_tol=1.e-8):
            raise ValueError('RayUI ZX profiles require a grid centered on the optic in X and Z.')
    height_mm = np.asarray(height_mm, dtype=float)
    if height_mm.shape != (x_mm.size, z_mm.size) or not np.isfinite(height_mm).all():
        raise ValueError('The FEM optical face has missing or invalid heights.')

    # The reference file uses 150 points per axis. The FEM nodes can be
    # nonuniform, while RayUI requires one constant spacing per axis.
    size = 150
    x, z = (np.linspace(axis[0], axis[-1], size) for axis in (x_mm, z_mm))
    spline = RectBivariateSpline(x_mm, z_mm, height_mm, kx=min(3, x_mm.size-1),
                                ky=min(3, z_mm.size-1), s=0)
    height_nm = spline(x, z)*1.e6
    if not np.isfinite(height_nm).all():
        raise ValueError('Interpolated surface heights must be finite.')
    header = f'{size:8d}{size:8d}{x[1]-x[0]:16.8g}{z[1]-z[0]:16.8g}'
    path = Path(path)
    stream = tempfile.NamedTemporaryFile(mode='w', encoding='ascii', newline='\r\n', dir=path.parent,
                                         prefix='.'+path.name+'.', suffix='.tmp', delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            # RayUI traverses local X from positive to negative, with local Z
            # increasing inside each X row. The profile height is local +Y.
            np.savetxt(stream, height_nm[::-1].ravel(), fmt='%16.8g', header=header, comments='')
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _validate_cooling_inputs(coolant_c, conductivity_W_mK):
    if not -200. <= coolant_c <= 60.:
        raise ValueError('Cooling temperature must be between −200 °C and 60 °C.')
    if conductivity_W_mK is not None and not .1 <= conductivity_W_mK <= 1.e4:
        raise ValueError('The conductivity override must be between 0.1 and 10,000 W/(m·K).')


def _interpolate_with_tails(targets, grid, values, slope_low, slope_high):
    return (np.interp(targets, grid, values)
            + slope_low*np.minimum(targets-grid[0], 0.)
            + slope_high*np.maximum(targets-grid[-1], 0.))


def _property_integral(material, property_curve):
    from scipy.integrate import cumulative_trapezoid

    low, high = material.temperature_range_c
    grid = np.linspace(low, high, max(401, math.ceil((high-low)*20.)+1))
    values = property_curve(grid)
    integral = cumulative_trapezoid(values, grid, initial=0.)
    return grid, integral, values[0], values[-1]


def _temperature_from_potential(potential, coolant_c, material, conductivity_override):
    """Invert the Kirchhoff transform for homogeneous isotropic conduction."""
    if conductivity_override is not None or material.constant_conductivity:
        conductivity = (conductivity_override if conductivity_override is not None
                        else float(material.conductivity(coolant_c)))
        return coolant_c + potential / conductivity
    grid, integral, k_low, k_high = _property_integral(material, material.conductivity)
    reference = _interpolate_with_tails(coolant_c, grid, integral, k_low, k_high)
    return _interpolate_with_tails(potential, integral-reference, grid, 1./k_low, 1./k_high)


def _prepare_thermoelasticity(xx, yy, zz, properties, coolant_c, *, profile=None, mesh_details=None):
    """Prepare a mechanical mesh and reuse the reference stiffness factorization."""
    try:
        from skfem import (MeshTet, Basis, ElementTetP1, ElementVector,
                           BilinearForm, LinearForm, asm)
    except ImportError as error:
        raise RuntimeError('Cooling FEM needs scikit-fem. Install it in this Python environment with: python -m pip install scikit-fem') from error
    from scipy.sparse.linalg import LinearOperator, cg, factorized, spsolve

    mesh=MeshTet.init_tensor(xx,yy,zz)
    if profile is not None and profile.is_tee:
        element_centres = mesh.p[:,mesh.t].mean(axis=1)
        outside = ~profile.contains_section(element_centres[0]*1000.,element_centres[2]*1000.)
        mesh = mesh.remove_elements(np.flatnonzero(outside))
    tb=Basis(mesh,ElementTetP1(),intorder=2)
    nxn,nyn,nzn=len(xx),len(yy),len(zz)
    point_to_index={tuple(np.round(p,12)):i for i,p in enumerate(mesh.p.T)}
    grid_index=np.empty((nzn,nyn,nxn),dtype=int)
    for iz,z in enumerate(zz):
        for iy,y in enumerate(yy):
            for ix,x in enumerate(xx):
                grid_index[iz,iy,ix]=point_to_index.get(tuple(np.round((x,y,z),12)),-1)
    in_body = grid_index>=0
    active_nodes = grid_index[in_body]
    if mesh_details is not None:
        grid_lookup = np.empty(mesh.p.shape[1],dtype=int)
        grid_lookup[active_nodes] = np.flatnonzero(in_body)
        mesh_details['boundary_faces'] = grid_lookup[mesh.facets[:,mesh.boundary_facets()].T]
        mesh_details['in_body'] = in_body
        corners = mesh.p[:,mesh.t]
        a,b,c = (corners[:,i]-corners[:,0] for i in (1,2,3))
        volumes = np.abs(np.sum(a.T*np.cross(b.T,c.T),axis=1))/6.
        mesh_details['volume_weights'] = np.bincount(mesh.t.ravel(),
            weights=np.tile(volumes/4.,4),minlength=mesh.p.shape[1])[active_nodes]
    # Six minimal point constraints remove rigid motion of the isotropic solid.
    young,poisson=properties.young_modulus_GPa*1.e9,properties.poisson_ratio
    reference = properties.young_modulus_reference
    mu=young/(2.*(1.+poisson)); lam=young*poisson/((1.+poisson)*(1.-2.*poisson))
    ub=Basis(mesh,ElementVector(ElementTetP1()),intorder=2)
    @BilinearForm
    def elasticity(u,v,w):
        eu=.5*(u.grad+np.swapaxes(u.grad,0,1)); ev=.5*(v.grad+np.swapaxes(v.grad,0,1))
        du=np.einsum('ii...->...',eu); dv=np.einsum('ii...->...',ev)
        return w.modulus_ratio*(2.*mu*np.einsum('ij...,ij...->...',eu,ev)+lam*du*dv)
    @LinearForm
    def thermal_load(v,w):
        ev=.5*(v.grad+np.swapaxes(v.grad,0,1)); dv=np.einsum('ii...->...',ev)
        return w.modulus_ratio*(3.*lam+2.*mu)*w.eps_th*dv
    ku=asm(elasticity,ub,modulus_ratio=1.)
    coords=mesh.p.T
    def node_at(point): return int(np.argmin(np.sum((coords-np.asarray(point))**2,axis=1)))
    base = xx[in_body[0,0,:]]
    na=node_at((base[0],yy[0],zz[0]))
    nb=node_at((base[-1],yy[0],zz[0]))
    nc=node_at((base[0],yy[-1],zz[0]))
    nd=ub.nodal_dofs
    fixed=np.unique(np.r_[nd[:,na],nd[[1,2],nb],nd[2,nc]])
    free = np.setdiff1d(np.arange(ub.N),fixed)
    reduced = ku.tocsc()[free][:,free].tocsc()
    solve_free = factorized(reduced)
    preconditioner = LinearOperator(reduced.shape,matvec=solve_free,dtype=float)
    strain_model = _property_integral(properties, properties.expansion)
    reference_strain = _interpolate_with_tails(coolant_c,*strain_model)

    def displacement_field(temperature):
        thermal_strain = np.empty(tb.N)
        thermal_strain[tb.nodal_dofs[0,active_nodes]] = (
            _interpolate_with_tails(temperature[in_body],*strain_model)-reference_strain)
        modulus_ratio = 1.
        if reference is not None and np.ptp(temperature[in_body]) > 0.:
            nodal_temperature = np.empty(tb.N)
            nodal_temperature[tb.nodal_dofs[0,active_nodes]] = temperature[in_body]
            quadrature_temperature = tb.interpolate(nodal_temperature)
            modulus_ratio = reference.evaluate(np.clip(quadrature_temperature,
                                                       *reference.temperature_range_c))/properties.young_modulus_GPa
        fu = asm(thermal_load,ub,eps_th=tb.interpolate(thermal_strain),modulus_ratio=modulus_ratio)
        displacement = np.zeros(ub.N)
        if np.ptp(modulus_ratio) == 0.:
            # A uniform rescaling changes stiffness and thermal load equally.
            displacement[free] = solve_free(fu[free]/float(np.mean(modulus_ratio)))
        else:
            stiffness = asm(elasticity,ub,modulus_ratio=modulus_ratio).tocsr()[free][:,free]
            solution, info = cg(stiffness,fu[free],M=preconditioner,rtol=1.e-10,atol=0.)
            displacement[free] = solution if info==0 else spsolve(stiffness,fu[free])
        disp = np.zeros((*grid_index.shape,3))
        disp[in_body] = displacement[ub.nodal_dofs.T[active_nodes]]
        if not np.isfinite(disp).all():
            raise RuntimeError('The thermoelastic FEM returned a non-finite displacement.')
        return disp

    return displacement_field,int(len(coords)),int(mesh.t.shape[1])


def _cooling_fem(item, coolant_c, conductivity_W_mK=None, *, material='Si', notify=None):
    """Steady cuboid heat conduction and 3D thermoelastic FEM."""
    coolant_c = float(coolant_c)
    if conductivity_W_mK is not None:
        conductivity_W_mK = float(conductivity_W_mK)
    _validate_cooling_inputs(coolant_c, conductivity_W_mK)
    properties = THERMAL_MATERIALS[material]
    element = item['element']
    name = element.get('name', 'Optic')
    from scipy.integrate import trapezoid

    if element.get('kind') not in ('mirror','grating','crystal'):
        raise ValueError(f"{element.get('name','Optic')}: cooling is available for mirrors, gratings and crystals.")
    absorbed = np.asarray(item.get('watts',{}).get('absorbed'),dtype=float)
    if absorbed.ndim != 2 or not absorbed.size or not np.isfinite(absorbed).all():
        raise ValueError(f"{element.get('name','Optic')}: no finite absorbed-power map is available; calculate Heatload first.")
    if np.any(absorbed < 0.):
        raise ValueError(f'{name}: absorbed-power cells must be nonnegative.')
    x_edges, y_edges = np.asarray(item['x_edges'],float), np.asarray(item['y_edges'],float)
    # Heatload stores only tiles touched by the beam; those cropped raster edges
    # are not the mechanical optic edges and must never define the cooling span.
    profile,bounds=mechanical_profile(item.get('mechanical_profile'),item.get('optic_bounds_mm'))
    (x0,x1),(y0,y1)=bounds
    width,length=x1-x0,y1-y0
    if (not np.isfinite([x0,x1,y0,y1]).all() or min(width,length) <= 0. or
            absorbed.shape != (len(y_edges)-1,len(x_edges)-1) or
            any(not np.isfinite(edges).all() or np.any(np.diff(edges)<=0.) for edges in (x_edges,y_edges))):
        raise ValueError(f"{element.get('name','Optic')}: invalid full-optic dimensions or Heatload map.")
    tol=max(width,length)*1.e-9
    if x_edges[0] < x0-tol or x_edges[-1] > x1+tol or y_edges[0] < y0-tol or y_edges[-1] > y1+tol:
        raise ValueError(f"{element.get('name','Optic')}: absorbed heatmap lies outside the full RML optic bounds.")
    height = profile.height_mm
    power = float(absorbed.sum())
    if notify: notify(f'{name} · 3D heat conduction', 10.)
    n_length = min(61,max(25,int(math.ceil(length/max(width/4.,.1)))+1))
    if power > 0.:
        width_interval = _power_interval(x_edges, absorbed.sum(axis=0))
        length_interval = _power_interval(y_edges, absorbed.sum(axis=1))
        xx = _focused_nodes((x0,x1),width_interval,13)*1.e-3
        yy = _focused_nodes((y0,y1),length_interval,n_length)*1.e-3
        # Refine the elastic mesh close to the heated optical face.
        layer = np.linspace(1.,0.,13)**2
        zz = (height*(.5-layer))*1.e-3
    else:
        xx = np.linspace(x0,x1,13)*1.e-3
        yy = np.linspace(y0,y1,n_length)*1.e-3
        zz = np.linspace(-height/2.,height/2.,13)*1.e-3
    xm,zm=profile.mesh_interfaces(xx*1000.,zz*1000.)
    xx,zz=xm*1.e-3,zm*1.e-3
    if profile.is_tee:
        from .thermal_scan import TProfileThermalHistory

        # With unit conductivity, the steady temperature rise is the
        # Kirchhoff potential. Heat capacity cancels from the steady modes.
        unit_capacity = MaterialReference('Unit heat capacity',(0.,1.),np.ones_like)
        history = TProfileThermalHistory([item],1.,1.,unit_capacity,0.,grid=(37,193,19),profile=profile)
        state = history.steady(0)
        surface_peak = float(history.surface(state).max())
        potential = history.sampler((xm,yy*1000.,zm))(state)
    else:
        potential, surface_peak = _cuboid_heat_potential(absorbed, x_edges*1.e-3,y_edges*1.e-3,xx,yy,zz)
    converted = _temperature_from_potential(
        np.r_[potential.ravel(),surface_peak],coolant_c,properties,conductivity_W_mK)
    if not np.isfinite(converted).all():
        raise RuntimeError(f'{name}: heat conduction returned a non-finite temperature.')
    peak = float(converted[-1])
    temperature = converted[:-1].reshape(potential.shape)
    from scipy.interpolate import RegularGridInterpolator
    x_mm,y_mm,z_mm = (nodes*1000. for nodes in (xx,yy,zz))
    direction = item.get('meridional_sign')
    probe_positions = end_face_probe_positions(end_face_probe_axes(x_mm,y_mm,z_mm,direction),direction)
    readings = RegularGridInterpolator((z_mm,y_mm,x_mm),temperature)(
        np.array(tuple(probe_positions.values()))[:,::-1])
    extrapolated = properties.extrapolated_intervals(coolant_c, peak)
    if notify: notify(f"{name} · {material} thermoelastic FEM", 55.)

    mesh_details = {} if profile.is_tee else None
    displacement_field, mesh_nodes, mesh_tetrahedra = _prepare_thermoelasticity(
        xx,yy,zz,properties,coolant_c,profile=profile,mesh_details=mesh_details)
    ugrid = displacement_field(temperature)
    if notify: notify(f"{element['name']} · results and field mapping", 95.)

    displacement_um=np.linalg.norm(ugrid,axis=-1)*1.e6
    if mesh_details is None:
        volume_mean = trapezoid(trapezoid(trapezoid(temperature, xx), yy), zz)/(width*length*height*1.e-9)
    else:
        volume_mean = np.average(temperature[mesh_details['in_body']],weights=mesh_details['volume_weights'])
    conductivity = (conductivity_W_mK if conductivity_W_mK is not None
                    else float(properties.conductivity(np.clip(coolant_c,*properties.temperature_range_c))))
    elastic_reference = properties.young_modulus_reference
    elastic_at_coolant = (float(elastic_reference.evaluate(np.clip(coolant_c,*elastic_reference.temperature_range_c)))
                          if elastic_reference is not None else properties.young_modulus_GPa)
    elastic_note = (f'The elastic model uses E(T) with E at the coolant = {elastic_at_coolant:.3g} GPa.'
                    if elastic_reference is not None else
                    f'The elastic model uses constant E = {elastic_at_coolant:g} GPa.')
    if conductivity_W_mK is not None:
        conductivity_note = f'A uniform k = {conductivity:g} W/(m·K) was entered.'
    elif properties.constant_conductivity:
        conductivity_note = f'k is constant at {conductivity:g} W/(m·K) (room-temperature value).'
    else:
        conductivity_note = f'k varies with temperature and is {conductivity:.3g} W/(m·K) at the coolant.'
    return dict(element=element,material=material,material_label=properties.label,
        temperature_c=temperature,displacement_um=displacement_um,
        displacement_m=ugrid,grid_x_mm=xx*1000.,grid_y_mm=yy*1000.,grid_z_mm=zz*1000.,
        absorbed_W=power,peak_temperature_c=peak,
        coolant_c=coolant_c,mean_temperature_c=float(volume_mean),
        max_displacement_um=float(displacement_um.max()),
        cte_range_c=(coolant_c,peak),extrapolated_intervals_c=extrapolated,
        material_data_range_c=properties.temperature_range_c,
        conductivity_W_mK=conductivity,conductivity_override_W_mK=conductivity_W_mK,
        young_modulus_GPa=elastic_at_coolant,poisson_ratio=properties.poisson_ratio,
        young_modulus_model='temperature-dependent' if elastic_reference is not None else 'constant',
        mesh_nodes=mesh_nodes,mesh_tetrahedra=mesh_tetrahedra,profile_kind=profile.kind,
        mechanical_profile=asdict(profile),
        geometry_source='rml' if item.get('mechanical_profile') is None else 'saved_profile',
        end_face_probes_mm=probe_positions,**end_face_temperatures(probe_positions,readings),
        boundary_faces=mesh_details['boundary_faces'] if mesh_details is not None else None,
        model_notes=(f'Steady, homogeneous {"T-profile" if profile.is_tee else "cuboid"} of {properties.label}. '
          'The absorbed power is applied at the optical face. '
          f'Both long {"exposed web" if profile.is_tee else "side"} faces are isothermal at coolant temperature. Other faces are adiabatic. '
          'The peak is evaluated on a finer thermal grid than the displacement. Cooling by thermal radiation is omitted. '
          f'{conductivity_note} {elastic_note} Poisson’s ratio is {properties.poisson_ratio:g}. '
          'Only rigid-body motion is constrained.'))


_FACE_SLICES = tuple(tuple(index if axis == fixed_axis else slice(None) for axis in range(3))
                     for fixed_axis in range(3) for index in (0,-1))


def _surface_triangles(nodes, field):
    """Triangulate the six FEM boundary faces using the same node indexing."""
    triangles = []
    values = []
    for boundary in _FACE_SLICES:
        surface = nodes[boundary]
        scalar = field[boundary]
        for corners in (((0,0),(1,0),(1,1)), ((0,0),(1,1),(0,1))):
            def at(array, i, j):
                return array[i:i+array.shape[0]-1,j:j+array.shape[1]-1]
            triangles.append(np.stack([at(surface,i,j) for i,j in corners],axis=-2).reshape(-1,3,3))
            values.append(np.mean([at(scalar,i,j) for i,j in corners],axis=0).ravel())
    return np.concatenate(triangles), np.concatenate(values)


def _draw_optic(axis, nodes, field, limits, norm, cmap, boundary_faces=None):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    if boundary_faces is None:
        triangles, values = _surface_triangles(nodes,field)
    else:
        triangles = nodes.reshape(-1,3)[boundary_faces]
        values = field.ravel()[boundary_faces].mean(axis=1)
    # One collection gives the renderer a common depth order for all six faces.
    surface = Poly3DCollection(triangles,cmap=cmap,norm=norm,edgecolors='none',
                               linewidths=0,antialiased=False,zsort='average')
    surface.set_array(values)
    axis.add_collection3d(surface)
    for setter, (low, high) in zip((axis.set_xlim,axis.set_ylim,axis.set_zlim),limits):
        setter(low,high)
    span = limits[:,1]-limits[:,0]
    # Preserve physical coordinates and numerical exports. Enlarge only the display.
    display_span = np.maximum(span, span.max()/6.)
    if np.any(display_span > span):
        axis.text2D(.5, .01, 'Short axes enlarged · dimensions in mm', transform=axis.transAxes,
                    ha='center', color=paint.MUTED, fontsize=8)
    axis.set_box_aspect(display_span, zoom=1.09)


def _mark_temperature_scale(axis, norm, result):
    readings = [(float(result[key]),label,color,marker) for key,label,color,marker in (PEAK_READING,*ALL_END_FACE_READINGS)
                if key in result and np.isfinite(result[key])]
    readings.sort(key=lambda reading: reading[0])
    axis._workbench_csv_references = [(label,value) for value,label,_,_ in readings]
    positions = [float(np.clip(norm(value),0.,1.)) for value,*_ in readings]
    # Keep labels readable even when both probes read the same temperature.
    gap = .14
    labels = [min(max(position,.06),.94-gap*(len(positions)-i-1))
              for i,position in enumerate(positions)]
    for i in range(1,len(labels)):
        labels[i] = max(labels[i],labels[i-1]+gap)
    for i,((value,label,color,marker),position,label_y) in enumerate(zip(readings,positions,labels)):
        lane = .25+.25*(i%3)
        axis.plot(lane,position,transform=axis.transAxes,marker=marker,color=color,
                  markeredgecolor='white',markeredgewidth=.9,ms=7,ls='None',zorder=4,clip_on=False)
        axis.plot((1.04,1.42,2.1),(position,position,label_y),transform=axis.transAxes,
                  lw=.9,color=color,clip_on=False)
        axis.annotate(f'{label}\n{value:.3f} °C',xy=(2.1,label_y),xycoords='axes fraction',
                      xytext=(4,0),textcoords='offset points',ha='left',va='center',
                      fontsize=8.5,color=color,annotation_clip=False)


def create_cooling_figure(result, mode='Overview', *, figure=None, material='Si', error=None):
    """Draw the FEM field or the material properties for the selected optic."""
    from matplotlib import cm, colors
    from beamline_core.plot_theme import Figure, map_cmap
    from matplotlib.ticker import MaxNLocator

    temperature_title = 'Temperature field'
    displacement_title = 'Thermoelastic displacement'
    if figure is None:
        figure = Figure(figsize=(13,6.8),dpi=100,facecolor=paint.PANEL)
    else:
        figure.clear()
        figure.set_facecolor(paint.PANEL)
    if mode in ('Material properties', 'Expansion Coefficient'):
        selected_material = result.get('material', material) if result else material
        properties = THERMAL_MATERIALS[selected_material]
        low_c, high_c = properties.temperature_range_c
        temperatures_c = np.linspace(low_c, high_c, 600)
        kelvin_offset = 273.15
        temperatures_k = temperatures_c + kelvin_offset
        figure.suptitle(properties.label, fontsize=14, fontweight='bold', y=.96)
        panels = [('Linear thermal expansion coefficient', 'α [µm/(m·K)]',
                   properties.expansion, 1.e6, paint.BLUE)]
        overview = mode == 'Material properties'
        if overview:
            panels.append(('Thermal conductivity', 'k [W/(m·K)]', properties.conductivity, 1., paint.CYAN))
            layout = figure.add_gridspec(2, 2, left=.10, right=.95, top=.86, bottom=.16,
                                         wspace=.34, hspace=.66)
            axes = [figure.add_subplot(cell) for cell in layout]
        else:
            axes = [figure.add_axes([.10,.22,.84,.57])]
        computed_c = result.get('cte_range_c') if result else None
        limits_c = ((min(low_c, computed_c[0]), max(high_c, computed_c[1]))
                    if computed_c else (low_c, high_c))
        limits_k = tuple(value + kelvin_offset for value in limits_c)
        def style(axis, title, units):
            axis.set(xlim=limits_k, xlabel='Temperature [K]', ylabel=units, title=title)
            axis.ticklabel_format(axis='y', style='plain', useOffset=False)
            axis.grid(True, alpha=.25)

        for column, (axis, (title, units, curve, scale, color)) in enumerate(zip(axes, panels)):
            conductivity = column == 1
            constant = conductivity and properties.constant_conductivity
            values = curve(temperatures_c)*scale
            axis.plot(temperatures_k, values, color=color, lw=2, ls='--' if constant else '-',
                      label='Room-temperature value' if constant else '_nolegend_')
            style(axis, title, units)
            if not conductivity and values.min() < 0 < values.max():
                axis.axhline(0, color=paint.MUTED, lw=.8, zorder=0)
            if computed_c:
                used_low_k, used_high_k = (value + kelvin_offset for value in computed_c)
                axis.axvspan(used_low_k, used_high_k, color='#f3a927', alpha=.28,
                             label=f'FEM range {used_low_k:.2f} to {used_high_k:.2f} K')
                override = result.get('conductivity_override_W_mK')
                if conductivity and override is not None:
                    axis.axhline(override, color=paint.AMBER, ls=':', label=f'FEM override ({override:g})')
                else:
                    extensions = [(limits_c[0],low_c,low_c),(high_c,limits_c[1],high_c)]
                    for extension, (start_c,end_c,endpoint_c) in enumerate(
                            interval for interval in extensions if interval[1]-interval[0] > 1.e-9):
                        axis.plot([start_c+kelvin_offset,end_c+kelvin_offset],
                                  [float(curve(endpoint_c))*scale]*2,'--',color=paint.AMBER,
                                  lw=2,label='Extrapolated' if extension==0 else '_nolegend_')
            handles, _ = axis.get_legend_handles_labels()
            if handles:
                axis.legend(loc='best', frameon=False, fontsize=8)
        if overview:
            elastic_constant = properties.young_modulus_GPa if properties.young_modulus_reference is None else None
            specific_heat_constant = (SI_TRANSIENT_SPECIFIC_HEAT_J_KG_K if selected_material == 'Si' else None)
            for axis, title, units, reference, constant, model_label, color in (
                    (axes[2], "Young's modulus", 'E [GPa]', properties.young_modulus_reference,
                     elastic_constant, 'FEM constant', paint.PURPLE),
                    (axes[3], 'Specific heat capacity', 'cₚ [J/(kg·K)]', properties.specific_heat_reference,
                     specific_heat_constant, 'Previous Si constant', paint.ORANGE)):
                style(axis, title, units)
                if reference is not None:
                    first_c, last_c = reference.temperature_range_c
                    samples_c = np.linspace(first_c, last_c, 400) if first_c < last_c else np.array([first_c])
                    axis.plot(samples_c+kelvin_offset, reference.evaluate(samples_c), color=color,
                              lw=2, marker='o' if first_c == last_c else None, label=reference.label)
                if constant is not None:
                    axis.axhline(constant, color=paint.MUTED, ls='--', label=f'{model_label} ({constant:g})')
                axis.legend(loc='best', frameon=False, fontsize=8)
        source_note = properties.source_note
        if result and result.get('extrapolated_intervals_c'):
            low_k, high_k = low_c + kelvin_offset, high_c + kelvin_offset
            source_note += f' Material data from {low_k:g} to {high_k:g} K. Endpoint values are used outside this range.'
        figure.text(.5,.065,fill(source_note,110),ha='center',va='center',fontsize=8,color=paint.MUTED)
        return figure

    if not result:
        message = fill(error, 50) if error else 'Calculate absorbed power, then run the FEM.'
        figure.text(.5,.52,message,ha='center',va='center',fontsize=10,color=paint.MUTED,wrap=True)
        return figure

    overview = mode not in (temperature_title,displacement_title)
    temperature_field = mode==temperature_title
    panels = [(temperature_title,[.04,.26,.43,.55],[.13,.185,.27,.030]),
              (displacement_title,[.53,.26,.43,.55],[.62,.185,.27,.030])] if overview else [
              (mode,[.055,.22,.65,.60],[.76,.24,.025,.55]) if temperature_field else
              (mode,[.09,.22,.71,.60],[.83,.24,.023,.55])]
    x,y,z = [np.asarray(result[f'grid_{name}_mm'],dtype=float) for name in ('x','y','z')]
    zz,yy,xx = np.meshgrid(z,y,x,indexing='ij')
    nodes = np.stack((xx,yy,zz),axis=-1)
    size = np.array([np.ptp(x),np.ptp(y),np.ptp(z)])
    displacement_mm = np.asarray(result['displacement_m'])*1.e3
    peak_mm = float(np.linalg.norm(displacement_mm,axis=-1).max())
    magnification = min(3000.,max(1.,.12*float(np.min(size))/peak_mm)) if peak_mm else 1.
    moved = nodes+displacement_mm*magnification
    lower = np.minimum(nodes.min(axis=(0,1,2)),moved.min(axis=(0,1,2)))
    upper = np.maximum(nodes.max(axis=(0,1,2)),moved.max(axis=(0,1,2)))
    padding = .025*size
    limits = np.column_stack((lower-padding,upper+padding))
    temperature = result['temperature_c']
    readings = [result[key] for key,*_ in ALL_END_FACE_READINGS if key in result]
    minimum = min(float(np.min(temperature)),*readings) if readings else float(np.min(temperature))
    maximum = max(float(np.max(temperature)),result['peak_temperature_c'],*readings)
    if math.isclose(minimum,maximum,rel_tol=0.,abs_tol=1.e-9):
        minimum,maximum = minimum-.5,maximum+.5
    plots = {
        temperature_title: (nodes,temperature,colors.Normalize(minimum,maximum),
                            'Temperature [°C]'),
        displacement_title: (moved,result['displacement_um'],
                             colors.Normalize(0.,max(result['max_displacement_um'],1.e-12)),
                             'Displacement magnitude |u| [µm]'),
    }
    element = result['element']['name']
    title = (f"{element} · {result.get('material','Si')} · {result['absorbed_W']:.4g} W absorbed · "
             f"{result['peak_temperature_c']:.2f} °C peak · max |u| = {result['max_displacement_um']:.3g} µm")
    figure.suptitle(title,fontsize=13,fontweight='bold',y=.975)
    summary=f'Modeled optic (width × length × height): {size[0]:g} × {size[1]:g} × {size[2]:g} mm'
    if overview:
        summary += ''.join(f' · {label} {result[key]:.2f} °C' for key,label,*_ in ALL_END_FACE_READINGS if key in result)
    if result.get('extrapolated_intervals_c'):
        summary += ' · EXTRAPOLATED MATERIAL PROPERTIES'
    if result['peak_temperature_c']>60.:
        summary += ' · ABOVE 60 °C OPERATING RANGE'
    figure.text(.5,.91,summary,ha='center',fontsize=9,
                color=paint.AMBER if result.get('extrapolated_intervals_c') else paint.MUTED)
    figure.text(.5,.018,fill(result['model_notes'],175),ha='center',va='bottom',fontsize=7.1,color=paint.MUTED)

    for title,position,bar_position in panels:
        axis=figure.add_axes(position,projection='3d')
        axis.set_title(title,pad=10,fontweight='bold')
        geometry, field, norm, label = plots[title]
        cmap = map_cmap()
        faces = result.get('boundary_faces')
        _draw_optic(axis,geometry,field,limits,norm,cmap,faces)
        if faces is None:
            boundary = np.zeros(field.shape,dtype=bool)
            for face in _FACE_SLICES:
                boundary[face] = True
            surface_nodes, surface_values = nodes[boundary], field[boundary]
        else:
            indices = np.unique(faces)
            surface_nodes, surface_values = nodes.reshape(-1,3)[indices], field.ravel()[indices]
        axis._workbench_csv_columns = (
            ('Width [mm]', 'Length [mm]', 'Height [mm]', label),
            (*surface_nodes.T, surface_values))
        if title==temperature_title:
            for key,_,color,marker in ALL_END_FACE_READINGS:
                location = result.get('end_face_probes_mm',{}).get(key)
                if location is not None:
                    axis.plot(*([coordinate] for coordinate in location),marker=marker,color=color,ms=5,ls='None')
        axis.view_init(elev=27.,azim=-53.)
        axis.set_proj_type('ortho')
        axis.set(xlabel='Width [mm]',ylabel='Length [mm]',zlabel='Height [mm]')
        axis.tick_params(labelsize=7,pad=0)
        for coordinate,count in ((axis.xaxis,3),(axis.yaxis,5),(axis.zaxis,3)):
            coordinate.set_major_locator(MaxNLocator(count))
            coordinate.set_pane_color((1.,1.,1.,0.))
        axis.grid(False)
        palette_axis = figure.add_axes(bar_position)
        figure.colorbar(cm.ScalarMappable(norm=norm,cmap=cmap),cax=palette_axis,
                        orientation='horizontal' if overview else 'vertical',label=label,
                        ticklocation='left' if temperature_field else 'auto')
        if temperature_field:
            palette_axis.set_ylabel('')
            palette_axis.set_title(label,fontsize=9,pad=7)
            palette_axis.tick_params(labelsize=8)
            _mark_temperature_scale(palette_axis,norm,result)
        if title==displacement_title:
            factor = f'{magnification:,.0f}' if magnification >= 10. else f'{magnification:.2g}'
            axis.text2D(.5,.98,f'Display deformation ×{factor}',ha='center',
                        transform=axis.transAxes,fontsize=8,color=paint.MUTED)
    return figure
