"""Source-frame angular density at a single energy, with a projected entrance opening."""
import numpy as np


class AngleHistogram:
    def __init__(self, origin, basis, centre, axes, opening, outline, half_angle_mrad, *, single_electron=False):
        if outline['kind'] == 'ellipse':
            t = np.linspace(0, 2*np.pi, 257)
            uv = np.column_stack((np.cos(t), np.sin(t)))
        else:
            uv = np.array([[-1,-1],[1,-1],[1,1],[-1,1],[-1,-1]])
        uv = uv * [.5*opening['width_mm'], .5*opening['height_mm']]
        boundary = (centre-origin + uv @ axes[:, :2].T) @ basis
        if np.any(boundary[:, 2] <= 0):
            raise ValueError('Entrance aperture must lie downstream of the source.')
        self.outline = 1e6*np.arctan2(boundary[:, :2], boundary[:, 2:])
        limit = (float(half_angle_mrad)*1000 if half_angle_mrad else
                 max(600., 1.15*np.max(np.abs(self.outline))))
        if not np.isfinite(limit) or limit <= 0:
            raise ValueError('Positive angular range required.')
        self.edges = np.linspace(-limit, limit, 402 if single_electron else 162)
        self.maps = {}
        self.stats = {}

    def add(self, direction, flux, order, accepted):
        angles = 1e6*np.arctan2(direction[:, :2], direction[:, 2:])
        n = len(self.edges)-1
        ij = np.searchsorted(self.edges, angles, side='right')-1
        inside = ((ij >= 0) & (ij < n)).all(axis=1)
        cells = ij[:,1]*n + ij[:,0]
        for h in np.unique(order):
            mask = order == h
            f = flux[mask]
            if not f.sum():
                continue
            a = flux[mask & accepted]
            if h not in self.maps:
                self.maps[h] = np.zeros((2, n, n))
                self.stats[h] = np.zeros(4)
            self.stats[h] += [f.sum(), a.sum(), np.sum(f*f), np.sum(a*a)]
            visible = mask & inside
            for field, sel in enumerate((visible, visible & accepted)):
                self.maps[h][field] += np.bincount(cells[sel], weights=flux[sel],
                                                  minlength=n*n).reshape(n,n)

    def finish(self, arrays):
        if not self.stats:
            raise ValueError('No radiated flux at this source setting.')
        keys = sorted(self.stats)
        arrays.update(angle_orders=np.array(keys), angle_edges=self.edges, angle_outline=self.outline,
                      angle_flux=np.stack([self.maps[h] for h in keys]),
                      angle_stats=np.stack([self.stats[h] for h in keys]))


def angle_data(result, order=None, accepted=False):
    """Use raw integrals for statistics. Smooth only the displayed density."""
    from scipy.ndimage import gaussian_filter
    orders = result['angle_orders']
    pick = np.ones(len(orders), bool) if order is None else orders == order
    if not pick.any():
        raise ValueError(f'H{order} is absent from this calculation.')
    edges = result['angle_edges']
    index = int(accepted)
    hist = result['angle_flux'][pick, index].sum(axis=0)
    stats = result['angle_stats'][pick].sum(axis=0)
    total = stats[index]
    effective = total**2 / stats[index+2] if stats[index+2] else 0.
    if not result.get('metadata', {}).get('harmonic_contributions', {}).get('single_electron'):
        hist = gaussian_filter(hist, 1.25, mode='reflect')
    density = hist/(np.diff(edges)[0]*.001)**2
    return edges, density, stats, effective

def electron_view(result, single):
    if not single or not result or 'ideal_angle_orders' not in result:
        return result
    meta = result['metadata']
    data = {k[6:]:v for k,v in result.items() if k.startswith('ideal_')}
    data['metadata'] = dict(meta, harmonic_contributions=meta['ideal_harmonic_contributions'],
                            angle_comparison=meta.get('ideal_angle_comparison'))
    return data


def angle_figure(result, selection='Overview', accepted=False, scale='log', compare=False):
    from matplotlib.colors import LogNorm, Normalize
    from matplotlib import patheffects
    from .plot_theme import Figure, map_cmap

    md = result['metadata']
    info = md.get('harmonic_contributions')
    if 'angle_orders' not in result or not info:
        fig = Figure(figsize=(9,5), layout='constrained')
        fig.text(.5,.5,md.get('harmonic_note') or 'Select Calculate source to build angular maps.',
                 ha='center', va='center')
        return fig
    if selection == 'Overview':
        strongest = np.argsort(-result['angle_stats'][:,0])[:4]
        orders = sorted(result['angle_orders'][strongest].tolist())
    else:
        orders = [None if selection == 'All' else 0 if selection == 'Below H1' else int(selection[1:])]
    items = [(result, h, info) for h in orders]
    ref = md.get('angle_comparison')
    if compare and ref and orders == [ref['harmonic']]:
        other = {key[4:]:value for key,value in result.items() if key.startswith('alt_angle_')}
        other['metadata'] = dict(harmonic_contributions=ref)
        items.append((other, orders[0], ref))
    cols = min(2,len(items))
    rows = (len(items)+cols-1)//cols
    fig = Figure(figsize=(5.4*cols+1.6,4.7*rows+1.2), layout='constrained')
    axes = fig.subplots(rows,cols,squeeze=False,sharex=True,sharey=True)
    data = [angle_data(r,h,accepted) for r,h,_ in items]
    peak = max(float(density.max()) for _,density,_,_ in data) or 1.
    log = scale.lower() == 'log'
    norm = LogNorm(peak*1e-4,peak) if log else Normalize(0.,peak)
    cmap = map_cmap()
    for ax, (r,h,setting), (edges,density,stats,neff) in zip(axes.flat,items,data):
        label = 'All' if h is None else 'Below H1' if h==0 else f'H{h}'
        if len(items)==2 and ref and compare:
            label += f"  ·  tuned H{setting['harmonic']}  ·  K = {setting['k']:.5f}"
        transmission = 100*stats[1]/stats[0] if stats[0] else 0.
        ax.set_title(f'{label}   |   {transmission:.2f}% through aperture',loc='left',fontsize=10,weight='bold')
        mesh = ax.pcolormesh(edges,edges,density,cmap=cmap,norm=norm,rasterized=True)
        ax.set_facecolor(mesh.cmap(0.))
        ax._workbench_csv_value_label = label+' [ph/s/mrad²]'
        outline = r['angle_outline']
        line, = ax.plot(*outline.T, color='#70eeff',linewidth=1.5,ls='--',label='_aperture')
        line.set_path_effects([patheffects.Stroke(linewidth=3,foreground='#071529'),patheffects.Normal()])
        ax.set(xlim=(edges[0],edges[-1]),ylim=(edges[0],edges[-1]),aspect='equal')
        if ax.get_subplotspec().is_last_row():
            ax.set_xlabel('Horizontal angle [µrad]')
        if ax.get_subplotspec().is_first_col():
            ax.set_ylabel('Vertical angle [µrad]')
        note = f'{stats[int(accepted)]:.3g} ph/s'
        if neff < 100:
            note += '   ·   low N'
        if not density.any():
            note += '   ·   no hits in view'
        ax.text(.03,.04,note,transform=ax.transAxes,color='white',fontsize=9,
                bbox=dict(boxstyle='round,pad=0.28',facecolor='#11152b',alpha=.85,edgecolor='none'))
    for ax in list(axes.flat)[len(items):]:
        ax.set_visible(False)
    fig.colorbar(mesh,ax=list(axes.flat),shrink=.86,pad=.03,label='Photon density [ph/s/mrad²]  ·  0.1% BW')
    opening = info['opening']
    mode = 'Through aperture' if accepted else 'Emitted'
    gap = '' if len(items)==2 and compare and ref else f"   ·   tuned H{info['harmonic']}   ·   K = {info['k']:.5f}"
    beam = 'Single electron' if info.get('single_electron') else 'Real electron beam'
    fig.suptitle(f"{beam}   ·   {md.get('source_name','Undulator')}   ·   {info['energy_ev']:g} eV{gap}   ·   {mode}\n"
                 f"Dashed line · {opening['name']}   {opening['width_mm']:g} × {opening['height_mm']:g} mm"
                 f" at {info['distance_m']:g} m   ·   source-centre projection",fontsize=11,weight='bold')
    return fig
