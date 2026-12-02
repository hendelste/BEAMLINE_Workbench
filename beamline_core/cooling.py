"""Cooling FEM and views of the modeled optical element."""
import math
from textwrap import fill

import numpy as np


def _silicon_expansion_coefficient(temperature_c):
    """NIST silicon CTE fit, valid for 0–600 K; returns 1/K."""
    from scipy.special import erf
    t = np.asarray(temperature_c, dtype=float) + 273.15
    if np.any((t < 0.) | (t > 600.)):
        raise ValueError('The silicon CTE fit is defined from 0 to 600 K.')
    x = np.maximum(t,1.e-12)
    a,b,c,d,e = 1.00500e-5,-5.99688e-6,1.25574e-6,-1.12086e-7,3.63225e-9
    f,g,h = 2.67708e-2,-1.22829e-4,1.62544e-18
    i,j,k,l = 4.72374e2,-3.58796e4,-1.24191e7,1.25972e9
    low = (4.8e-5*x**3 + (a*x**5+b*x**5.5+c*x**6+d*x**6.5+e*x**7)
           *((1.+erf(x-15.))/2.)) *((1.-erf(.2*(x-52.)))/2.)
    middle = (-47.6+f*(x-76.)**2+g*(x-76.)**3+h*(x-76.)**9)
    middle *= ((1.+erf(.2*(x-52.)))/2.)*((1.-erf(.1*(x-200.)))/2.)
    high = (i+j/x+k/x**2+l/x**3)*((1.+erf(.1*(x-200.)))/2.)
    value = (low+middle+high)*1.e-8
    value = np.where(t==0.,0.,value)
    return float(value) if value.ndim == 0 else value


def _cooling_fem(item, coolant_c, conductivity_W_mK=150., *, notify=None):
    """Steady 3D silicon cuboid FEM with isothermal side faces and conservative optical-face heat loads."""
    try:
        from skfem import (MeshTet, Basis, ElementTetP1, ElementVector,
                           BilinearForm, LinearForm, asm, condense, solve)
    except ImportError as error:
        raise RuntimeError('Cooling FEM needs scikit-fem. Install it in this Python environment with: python -m pip install scikit-fem') from error
    from scipy.integrate import cumulative_trapezoid
    from scipy.sparse.linalg import MatrixRankWarning
    import warnings as _warnings

    if not -200. <= float(coolant_c) <= 60.:
        raise ValueError('Cooling temperature must be between −200 °C and 60 °C.')
    conductivity_W_mK=float(conductivity_W_mK)
    if not math.isfinite(conductivity_W_mK) or not .1<=conductivity_W_mK<=1.e4:
        raise ValueError('Effective silicon thermal conductivity must be between 0.1 and 10,000 W/(m K).')
    element = item['element']
    if element.get('kind') not in ('mirror','grating','crystal'):
        raise ValueError(f"{element.get('name','Optic')}: cooling is available for mirrors, gratings and crystals.")
    absorbed = np.asarray(item.get('watts',{}).get('absorbed'),dtype=float)
    if absorbed.ndim != 2 or not absorbed.size or not np.isfinite(absorbed).all():
        raise ValueError(f"{element.get('name','Optic')}: no finite absorbed-power map is available; calculate Heatload first.")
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
            absorbed.shape != (len(y_edges)-1,len(x_edges)-1)):
        raise ValueError(f"{element.get('name','Optic')}: invalid full-optic dimensions or Heatload map.")
    tol=max(width,length)*1.e-9
    if x_edges[0] < x0-tol or x_edges[-1] > x1+tol or y_edges[0] < y0-tol or y_edges[-1] > y1+tol:
        raise ValueError(f"{element.get('name','Optic')}: absorbed heatmap lies outside the full RML optic bounds.")
    height = width
    width_m,length_m,height_m=width*1.e-3,length*1.e-3,height*1.e-3
    power = float(absorbed.sum())
    if power < 0.:
        raise ValueError(f"{element.get('name','Optic')}: absorbed-power map contains a negative total.")
    if notify: notify(f"{element['name']} · 3D thermal FEM", 10.)
    # Resolve the beam footprint while limiting the elastic system to a practical size.
    nx = min(61,max(25,int(math.ceil(length/max(width/4.,1.e-4)))+1))
    ny = nz = 13
    xx=np.linspace(x0*1.e-3,x1*1.e-3,ny)
    yy=np.linspace(y0*1.e-3,y1*1.e-3,nx)
    zz=np.linspace(-height_m/2.,height_m/2.,nz)
    mesh=MeshTet.init_tensor(xx,yy,zz)
    top=mesh.facets_satisfying(lambda p: np.isclose(p[2],height_m/2.,atol=max(height_m*1.e-9,1.e-12)))
    side_tolerance = max(width_m*1.e-9,1.e-12)
    cooled=mesh.facets_satisfying(lambda p:
        np.isclose(p[0],xx[0],rtol=0.,atol=side_tolerance) |
        np.isclose(p[0],xx[-1],rtol=0.,atol=side_tolerance))
    if not len(top) or not len(cooled):
        raise RuntimeError('FEM surface mesh could not identify the optical and cooled faces.')
    xc=.5*(x_edges[:-1]+x_edges[1:]); yc=.5*(y_edges[:-1]+y_edges[1:])
    tb=Basis(mesh,ElementTetP1(),intorder=2)
    # Each heatmap cell already stores integrated watts. Conservatively project
    # every nonzero cell to the four surrounding top-grid vertices. Bilinear
    # weights sum to one, preserve all absorbed watts exactly and avoid losing
    # narrow hotspots between the coarser tetrahedral surface integration points.
    nxn,nyn,nzn=len(xx),len(yy),len(zz)
    point_to_index={tuple(np.round(p,12)):i for i,p in enumerate(mesh.p.T)}
    grid_index=np.empty((nzn,nyn,nxn),dtype=int)
    for iz,z in enumerate(zz):
        for iy,y in enumerate(yy):
            for ix,x in enumerate(xx):
                grid_index[iz,iy,ix]=point_to_index[tuple(np.round((x,y,z),12))]
    nzmap,ixmap=np.nonzero(absorbed>0.)
    cell_watts=absorbed[nzmap,ixmap]
    rhs=np.zeros(tb.N,dtype=float)
    if len(cell_watts):
        x_m=xc[ixmap]*1.e-3; y_m=yc[nzmap]*1.e-3
        ix1=np.clip(np.searchsorted(xx,x_m,side='right'),1,nxn-1); ix0=ix1-1
        iy1=np.clip(np.searchsorted(yy,y_m,side='right'),1,nyn-1); iy0=iy1-1
        wx=np.clip((x_m-xx[ix0])/(xx[ix1]-xx[ix0]),0.,1.)
        wy=np.clip((y_m-yy[iy0])/(yy[iy1]-yy[iy0]),0.,1.)
        scalar_dofs=tb.nodal_dofs[0]
        for ixn, iyn, weight in ((ix0,iy0,(1.-wx)*(1.-wy)),(ix1,iy0,wx*(1.-wy)),
                                 (ix0,iy1,(1.-wx)*wy),(ix1,iy1,wx*wy)):
            np.add.at(rhs,scalar_dofs[grid_index[-1,iyn,ixn]],cell_watts*weight)
    captured=float(rhs.sum())
    if not math.isclose(captured,power,rel_tol=1.e-9,abs_tol=1.e-14):
        raise RuntimeError(f"{element['name']}: FEM source projection did not conserve absorbed power ({captured:g} vs {power:g} W).")
    conductivity=conductivity_W_mK  # Uniform effective value; see the model assumptions.
    @BilinearForm
    def conduction(u,v,w):
        return conductivity*np.sum(u.grad*v.grad,axis=0)
    kt=asm(conduction,tb)
    t_dofs=tb.get_dofs(facets=cooled).all()
    theta=solve(*condense(kt,rhs,D=t_dofs))
    temperature_k=theta+float(coolant_c)+273.15
    if not np.isfinite(temperature_k).all():
        raise RuntimeError('The thermal FEM returned a non-finite temperature.')
    if notify: notify(f"{element['name']} · silicon thermoelastic FEM", 55.)

    # Integrate the temperature-dependent NIST CTE from coolant temperature;
    # multiplying one room-temperature alpha by ΔT would misstate cryogenic strain.
    temperature_c_nodes=temperature_k-273.15
    tref=float(coolant_c); t_lo=min(tref,float(temperature_c_nodes.min()))
    t_hi=max(tref,float(temperature_c_nodes.max()))
    if t_lo < -273.15 or t_hi > 326.85:
        peak=float(temperature_c_nodes.max())
        raise ValueError(f"Computed peak {peak:.1f} °C ({peak+273.15:.1f} K) is outside the 0–600 K silicon CTE fit. Check absorbed power, full optic dimensions, cooling temperature and conductivity.")
    if t_hi-t_lo < 1.e-12:
        thermal_strain=np.zeros_like(temperature_c_nodes)
    else:
        t_grid=np.linspace(t_lo,t_hi,max(101,int((t_hi-t_lo)*20.)+2))
        alpha_grid=_silicon_expansion_coefficient(t_grid)
        strain_grid=cumulative_trapezoid(alpha_grid,t_grid,initial=0.)
        ref_strain=float(np.interp(tref,t_grid,strain_grid))
        thermal_strain=np.interp(temperature_c_nodes,t_grid,strain_grid)-ref_strain

    # Isotropic elastic constants are an orientation-averaged approximation for
    # single-crystal silicon. Six minimal point constraints remove rigid motion only.
    young,poisson=130.e9,.28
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
    eps_th=tb.interpolate(thermal_strain)
    ku=asm(elasticity,ub)
    fu=asm(thermal_load,ub,eps_th=eps_th)
    coords=mesh.p.T
    def node_at(point): return int(np.argmin(np.sum((coords-np.asarray(point))**2,axis=1)))
    na=node_at((xx[0],yy[0],zz[0]))
    nb=node_at((xx[-1],yy[0],zz[0]))
    nc=node_at((xx[0],yy[-1],zz[0]))
    nd=ub.nodal_dofs
    fixed=np.unique(np.r_[nd[:,na],nd[[1,2],nb],nd[2,nc]])
    with _warnings.catch_warnings():
        _warnings.simplefilter('error',MatrixRankWarning)
        displacement=solve(*condense(ku,fu,D=fixed))
    # scikit-fem stores vector DOFs in its own nodal_dofs map; reshape would
    # silently mix x/y/z components and produce a visibly corrugated surface.
    disp=np.asarray(displacement)[ub.nodal_dofs.T]
    if not np.isfinite(disp).all():
        raise RuntimeError('The thermoelastic FEM returned a non-finite displacement.')
    if notify: notify(f"{element['name']} · results and field mapping", 95.)

    # Structured node indexing is retained by MeshTet.init_tensor.
    tgrid=temperature_k[grid_index]-273.15
    ugrid=disp[grid_index]
    displacement_um=np.linalg.norm(ugrid,axis=-1)*1.e6
    return dict(element=element,temperature_c=tgrid,displacement_um=displacement_um,
        displacement_m=ugrid,grid_x_mm=xx*1000.,grid_y_mm=yy*1000.,grid_z_mm=zz*1000.,
        absorbed_W=power,peak_temperature_c=float(temperature_k.max()-273.15),
        coolant_c=tref,mean_temperature_c=float(np.average(temperature_k)-273.15),
        max_displacement_um=float(np.linalg.norm(disp,axis=1).max()*1.e6),
        cte_range_c=(float(temperature_c_nodes.min()),float(temperature_c_nodes.max())),
        conductivity_W_mK=conductivity,young_modulus_GPa=young/1.e9,poisson_ratio=poisson,
        mesh_nodes=int(len(coords)),mesh_tetrahedra=int(mesh.t.shape[1]),
        model_notes=('Steady, homogeneous silicon cuboid; height equals width. The absorbed Heatload map is applied '
          'as conservative cellwise nodal loads on the optical face; the summed absorbed watts are retained. Both long side faces are '
          'ideal isothermal boundaries at coolant temperature; other faces are adiabatic. Thermal conductivity '
          f'is uniform at {conductivity:g} W/(m K). The mechanically free crystal is isotropic (E=130 GPa, ν=0.28); only '
          'six rigid-body modes are constrained. Mounting compliance, coolant convection/flow, anisotropic '
          'elasticity, coating layers, and temperature dependence of conductivity are not resolved. The cuboid span uses the full mechanical RML bounds, not the beam-cropped Heatload raster.'))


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


def create_cooling_figure(result, mode='Overview', *, figure=None):
    """Draw the reference and deformed FEM solid at the same coordinate scale."""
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
    if mode=='Expansion Coefficient':
        axis = figure.add_axes([.10,.17,.85,.67])
        plot_hi = min(326.85,max(60.,result['cte_range_c'][1]+5.)) if result else 60.
        t = np.linspace(-200.,plot_hi,600)
        axis.plot(t,_silicon_expansion_coefficient(t)*1.e6,color='#365fe8',lw=2)
        axis.set(xlim=(-200.,plot_hi),xlabel='Temperature [°C]',ylabel='Linear CTE [µm/(m·K)]',
                 title='Silicon linear thermal expansion coefficient · NIST fit (0–600 K)')
        axis.grid(True,alpha=.25)
        if result:
            low,high = result['cte_range_c']
            axis.axvspan(low,high,color='#f3a927',alpha=.25,label=f'Computed material range {low:.1f}–{high:.1f} °C')
            axis.legend(loc='upper left',frameon=False)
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
        minimum,maximum = float(np.min(temperature)), float(np.max(temperature))
        plots = {
            temperature_title: (nodes,temperature,colors.Normalize(minimum,max(maximum,minimum+1.e-9)),
                                'turbo','Temperature [°C]'),
            displacement_title: (moved,result['displacement_um'],
                                 colors.Normalize(0.,max(result['max_displacement_um'],1.e-12)),
                                 'viridis','Displacement magnitude |u| [µm]'),
        }
        element = result['element']['name']
        title = (f"{element} · {result['absorbed_W']:.4g} W absorbed · "
                 f"{result['peak_temperature_c']:.2f} °C peak · max |u| = {result['max_displacement_um']:.3g} µm")
        if result['peak_temperature_c']>60.:
            title += ' · ABOVE 60 °C OPERATING RANGE'
        figure.suptitle(title,fontsize=13,fontweight='bold',y=.975)
        figure.text(.5,.91,f'Modeled optic (width × length × height): {size[0]:g} × {size[1]:g} × {size[2]:g} mm',
                    ha='center',fontsize=9,color='#435468')
        figure.text(.5,.018,fill(result['model_notes'],175),ha='center',va='bottom',fontsize=7.1,color='#586b82')

    for title,position,bar_position in panels:
        axis=figure.add_axes(position,projection='3d')
        axis.set_title(title,pad=10,fontweight='bold')
        if not result:
            axis.text2D(.5,.52,'Select a modeled optic to see its FEM result.',transform=axis.transAxes,ha='center')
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
