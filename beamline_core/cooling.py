"""Cooling FEM and views of the modeled optical element."""
import math
from textwrap import fill

import numpy as np

from .thermal_materials import THERMAL_MATERIALS
from .thermal_conduction import _cuboid_heat_potential, _focused_nodes, _power_interval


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


def _prepare_thermoelasticity(xx, yy, zz, properties, coolant_c):
    """Assemble and factor the elastic system for one fixed mechanical mesh."""
    try:
        from skfem import (MeshTet, Basis, ElementTetP1, ElementVector,
                           BilinearForm, LinearForm, asm)
    except ImportError as error:
        raise RuntimeError('Cooling FEM needs scikit-fem. Install it in this Python environment with: python -m pip install scikit-fem') from error
    from scipy.sparse.linalg import factorized

    mesh=MeshTet.init_tensor(xx,yy,zz)
    tb=Basis(mesh,ElementTetP1(),intorder=2)
    nxn,nyn,nzn=len(xx),len(yy),len(zz)
    point_to_index={tuple(np.round(p,12)):i for i,p in enumerate(mesh.p.T)}
    grid_index=np.empty((nzn,nyn,nxn),dtype=int)
    for iz,z in enumerate(zz):
        for iy,y in enumerate(yy):
            for ix,x in enumerate(xx):
                grid_index[iz,iy,ix]=point_to_index[tuple(np.round((x,y,z),12))]
    # Six minimal point constraints remove rigid motion of the isotropic solid.
    young,poisson=properties.young_modulus_GPa*1.e9,properties.poisson_ratio
    mu=young/(2.*(1.+poisson)); lam=young*poisson/((1.+poisson)*(1.-2.*poisson))
    ub=Basis(mesh,ElementVector(ElementTetP1()),intorder=2)
    @BilinearForm
    def elasticity(u,v,w):
        eu=.5*(u.grad+np.swapaxes(u.grad,0,1)); ev=.5*(v.grad+np.swapaxes(v.grad,0,1))
        du=np.einsum('ii...->...',eu); dv=np.einsum('ii...->...',ev)
        return 2.*mu*np.einsum('ij...,ij...->...',eu,ev)+lam*du*dv
    @LinearForm
    def thermal_load(v,w):
        ev=.5*(v.grad+np.swapaxes(v.grad,0,1)); dv=np.einsum('ii...->...',ev)
        return (3.*lam+2.*mu)*w.eps_th*dv
    ku=asm(elasticity,ub)
    coords=mesh.p.T
    def node_at(point): return int(np.argmin(np.sum((coords-np.asarray(point))**2,axis=1)))
    na=node_at((xx[0],yy[0],zz[0]))
    nb=node_at((xx[-1],yy[0],zz[0]))
    nc=node_at((xx[0],yy[-1],zz[0]))
    nd=ub.nodal_dofs
    fixed=np.unique(np.r_[nd[:,na],nd[[1,2],nb],nd[2,nc]])
    free = np.setdiff1d(np.arange(ub.N),fixed)
    reduced = ku.tocsc()[free][:,free].tocsc()
    solve_free = factorized(reduced)
    strain_model = _property_integral(properties, properties.expansion)
    reference_strain = _interpolate_with_tails(coolant_c,*strain_model)

    def displacement_field(temperature):
        thermal_strain = np.empty(tb.N)
        thermal_strain[tb.nodal_dofs[0,grid_index]] = (
            _interpolate_with_tails(temperature,*strain_model)-reference_strain)
        fu = asm(thermal_load,ub,eps_th=tb.interpolate(thermal_strain))
        displacement = np.zeros(ub.N)
        displacement[free] = solve_free(fu[free])
        disp = displacement[ub.nodal_dofs.T][grid_index]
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
    bounds=item.get('optic_bounds_mm')
    try:
        xb,yb=bounds
        if xb is None or yb is None:
            raise ValueError
        x0,x1=map(float,xb); y0,y1=map(float,yb)
    except (TypeError,ValueError):
        raise ValueError(f"{element.get('name','Optic')}: full mechanical width and length are missing from the RML; Cooling FEM cannot safely infer them from the beam footprint.")
    width,length=x1-x0,y1-y0
    if (not np.isfinite([x0,x1,y0,y1]).all() or min(width,length) <= 0. or
            absorbed.shape != (len(y_edges)-1,len(x_edges)-1) or
            any(not np.isfinite(edges).all() or np.any(np.diff(edges)<=0.) for edges in (x_edges,y_edges))):
        raise ValueError(f"{element.get('name','Optic')}: invalid full-optic dimensions or Heatload map.")
    tol=max(width,length)*1.e-9
    if x_edges[0] < x0-tol or x_edges[-1] > x1+tol or y_edges[0] < y0-tol or y_edges[-1] > y1+tol:
        raise ValueError(f"{element.get('name','Optic')}: absorbed heatmap lies outside the full RML optic bounds.")
    height = width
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
    potential, surface_peak = _cuboid_heat_potential(absorbed, x_edges*1.e-3,y_edges*1.e-3,xx,yy,zz)
    converted = _temperature_from_potential(
        np.r_[potential.ravel(),surface_peak],coolant_c,properties,conductivity_W_mK)
    if not np.isfinite(converted).all():
        raise RuntimeError(f'{name}: heat conduction returned a non-finite temperature.')
    peak = float(converted[-1])
    temperature = converted[:-1].reshape(potential.shape)
    extrapolated = properties.extrapolated_intervals(coolant_c, peak)
    if notify: notify(f"{name} · {material} thermoelastic FEM", 55.)

    displacement_field, mesh_nodes, mesh_tetrahedra = _prepare_thermoelasticity(xx,yy,zz,properties,coolant_c)
    ugrid = displacement_field(temperature)
    if notify: notify(f"{element['name']} · results and field mapping", 95.)

    displacement_um=np.linalg.norm(ugrid,axis=-1)*1.e6
    volume_mean = trapezoid(trapezoid(trapezoid(temperature, xx), yy), zz)/(width*length*height*1.e-9)
    conductivity = (conductivity_W_mK if conductivity_W_mK is not None
                    else float(properties.conductivity(np.clip(coolant_c,*properties.temperature_range_c))))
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
        young_modulus_GPa=properties.young_modulus_GPa,poisson_ratio=properties.poisson_ratio,
        mesh_nodes=mesh_nodes,mesh_tetrahedra=mesh_tetrahedra,
        model_notes=(f'Steady, homogeneous cuboid of {properties.label}. Height equals width. The absorbed power is applied at '
          'the optical face. Both long side faces are isothermal at coolant temperature. Other faces are adiabatic. '
          'The peak is evaluated on a finer thermal grid than the displacement. Cooling by thermal radiation is omitted. '
          f'{conductivity_note} The elastic model uses E = {properties.young_modulus_GPa:g} GPa and ν = {properties.poisson_ratio:g}. '
          'Only rigid-body motion is constrained. The cuboid uses the full mechanical RML bounds.'))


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


def _draw_optic(axis, nodes, field, limits, norm, cmap):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    triangles, values = _surface_triangles(nodes,field)
    # One collection gives the renderer a common depth order for all six faces.
    surface = Poly3DCollection(triangles,facecolors=cmap(norm(values)),edgecolors='none',
                               linewidths=0,antialiased=False,zsort='average')
    axis.add_collection3d(surface)
    for setter, (low, high) in zip((axis.set_xlim,axis.set_ylim,axis.set_zlim),limits):
        setter(low,high)
    axis.set_box_aspect(limits[:,1]-limits[:,0],zoom=1.09)


def create_cooling_figure(result, mode='Overview', *, figure=None, material='Si', error=None):
    """Draw the FEM field or the material properties for the selected optic."""
    from matplotlib import cm, colors, colormaps
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    temperature_title = 'Temperature field'
    displacement_title = 'Thermoelastic displacement'
    if figure is None:
        figure = Figure(figsize=(13,6.8),dpi=100,facecolor='white')
    else:
        figure.clear()
        figure.set_facecolor('white')
    if mode in ('Material properties', 'Expansion Coefficient'):
        properties = THERMAL_MATERIALS[result.get('material', material) if result else material]
        low, high = properties.temperature_range_c
        t = np.linspace(low, high, 600)
        figure.suptitle(properties.label, fontsize=14, fontweight='bold', y=.96)
        panels = [('Linear thermal expansion coefficient', 'α [µm/(m·K)]',
                   properties.expansion, 1.e6, '#365fe8')]
        if mode == 'Material properties':
            panels.append(('Thermal conductivity', 'k [W/(m·K)]', properties.conductivity, 1., '#058679'))
        computed = result.get('cte_range_c') if result else None
        x_limits = (min(low, computed[0]),max(high, computed[1])) if computed else (low,high)
        for column, (title, units, curve, scale, color) in enumerate(panels):
            overview = len(panels) == 2
            axis = figure.add_axes([.10+.47*column,.22,.37 if overview else .84,.57])
            conductivity = column == 1
            constant = conductivity and properties.constant_conductivity
            values = curve(t)*scale
            axis.plot(t, values, color=color, lw=2, ls='--' if constant else '-',
                      label='Room-temperature value' if constant else '_nolegend_')
            axis.set(xlim=x_limits, xlabel='Temperature [°C]', ylabel=units, title=title)
            axis.ticklabel_format(axis='y', style='plain', useOffset=False)
            axis.grid(True, alpha=.25)
            if not conductivity and values.min() < 0 < values.max():
                axis.axhline(0, color='#697b8e', lw=.8, zorder=0)
            if computed:
                used_low, used_high = computed
                axis.axvspan(used_low, used_high, color='#f3a927', alpha=.28,
                             label=f'FEM range {used_low:.2f} to {used_high:.2f} °C')
                override = result.get('conductivity_override_W_mK')
                if conductivity and override is not None:
                    axis.axhline(override, color='#a35a19', ls=':', label=f'FEM override ({override:g})')
                else:
                    extensions = [(x_limits[0],low,low),(high,x_limits[1],high)]
                    for extension, (start,end,endpoint) in enumerate(
                            interval for interval in extensions if interval[1]-interval[0] > 1.e-9):
                        axis.plot([start,end],[float(curve(endpoint))*scale]*2,'--',color='#a35a19',
                                  lw=2,label='Extrapolated' if extension==0 else '_nolegend_')
            handles, labels = axis.get_legend_handles_labels()
            if handles:
                axis.legend(loc='best', frameon=False, fontsize=8)
        source_note = properties.source_note
        if result and result.get('extrapolated_intervals_c'):
            source_note += f' Material data from {low:g} to {high:g} °C. Endpoint values are used outside this range.'
        figure.text(.5,.065,fill(source_note,110),ha='center',va='center',fontsize=8,color='#435468')
        return figure

    overview = mode not in (temperature_title,displacement_title)
    panels = [(temperature_title,[.04,.26,.43,.55],[.13,.185,.27,.030]),
              (displacement_title,[.53,.26,.43,.55],[.62,.185,.27,.030])] if overview else [
              (mode,[.09,.22,.71,.60],[.83,.24,.023,.55])]
    if result:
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
        minimum,maximum = float(np.min(temperature)), result['peak_temperature_c']
        plots = {
            temperature_title: (nodes,temperature,colors.Normalize(minimum,max(maximum,minimum+1.e-9)),
                                'turbo','Temperature [°C]'),
            displacement_title: (moved,result['displacement_um'],
                                 colors.Normalize(0.,max(result['max_displacement_um'],1.e-12)),
                                 'viridis','Displacement magnitude |u| [µm]'),
        }
        element = result['element']['name']
        title = (f"{element} · {result.get('material','Si')} · {result['absorbed_W']:.4g} W absorbed · "
                 f"{result['peak_temperature_c']:.2f} °C peak · max |u| = {result['max_displacement_um']:.3g} µm")
        figure.suptitle(title,fontsize=13,fontweight='bold',y=.975)
        summary=f'Modeled optic (width × length × height): {size[0]:g} × {size[1]:g} × {size[2]:g} mm'
        if result.get('extrapolated_intervals_c'):
            summary += ' · EXTRAPOLATED MATERIAL PROPERTIES'
        if result['peak_temperature_c']>60.:
            summary += ' · ABOVE 60 °C OPERATING RANGE'
        figure.text(.5,.91,summary,ha='center',fontsize=9,
                    color='#a35a19' if result.get('extrapolated_intervals_c') else '#435468')
        figure.text(.5,.018,fill(result['model_notes'],175),ha='center',va='bottom',fontsize=7.1,color='#586b82')

    for title,position,bar_position in panels:
        axis=figure.add_axes(position,projection='3d')
        axis.set_title(title,pad=10,fontweight='bold')
        if not result:
            message = fill(error, 50) if error else 'Select a modeled optic to see its FEM result.'
            axis.text2D(.5,.52,message,transform=axis.transAxes,ha='center',va='center')
            axis.set_axis_off()
            continue
        geometry, field, norm, palette, label = plots[title]
        cmap = colormaps[palette]
        _draw_optic(axis,geometry,field,limits,norm,cmap)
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
                        orientation='horizontal' if overview else 'vertical',label=label)
        if title==displacement_title:
            factor = f'{magnification:,.0f}' if magnification >= 10. else f'{magnification:.2g}'
            axis.text2D(.5,.98,f'Display deformation ×{factor}',ha='center',
                        transform=axis.transAxes,fontsize=8,color='#435468')
    return figure
