"""Time-dependent heat conduction and presentation of an energy scan."""
from beamline_core import theme as paint
from dataclasses import dataclass
import math

import numpy as np

from .plot_layout import use_manual_plot_layout
from .thermal_comparison import annotate_comparison_samples
from .thermal_conduction import _focused_nodes, _power_interval, _remap_power
from .thermal_profile import mechanical_profile
from .thermal_readings import ALL_END_FACE_READINGS


TRANSIENT_STAGES = ('Source / scan grid', 'Heatload', 'Transient conduction',
                    'Paired internal traces', 'Finalize / save')
TRANSIENT_VIEWS = ('Hysteresis', 'Scan history', 'Hysteresis difference')
FULL_SCAN_VIEWS = ('Full scan comparison', 'Scan history')
ENERGY_DELTA_VIEW = 'Energy shift · warm minus cold'
TRANSIENT_METRICS = (
    ('temperature','Peak surface temperature','Peak surface temperature [°C]'),
    ('energy_centroid_eV','Energy offset','Energy offset [meV]'),
    ('centroid_x_um','Spot center X','Spot center X [µm]'),
    ('centroid_y_um','Spot center Y','Spot center Y [µm]'),
    ('beamline_flux','Photon flux','Photon flux [ph/s]'),
    ('resolving_power','Resolving power','Resolving power E/ΔE'),
    ('spot_hor_um','Spot width X','Spot width X [µm]'),
    ('spot_ver_um','Spot width Y','Spot width Y [µm]'),
)
BRAGG_LOAD_VIEW = 'Bragg · power & footprints'
BRAGG_TRANSMISSION_VIEW = 'Bragg · transmission'
POWER_FOOTPRINTS_VIEW = 'Power & footprints'
_POWER_FOOTPRINTS_PLOTS = {
    'Absorbed power': ('absorbed_W','Absorbed power [W]'),
    'Footprint centroid': ('footprint_y_mm','Power centroid along optic [mm]'),
    'Footprint length': ('footprint_length_mm','Footprint length [mm]'),
    'Footprint width': ('footprint_width_mm','Footprint width [mm]'),
}
TEMPERATURE_HOTSPOT_VIEW = 'Temperature & hotspot'
_TEMPERATURE_VIEW = 'Temperature'
_HOTSPOT_VIEW = 'Hotspot location'
TRANSIENT_PREVIEW_VIEWS = {
    'Bragg alignment':'Live · Bragg alignment',
    'Heatload':f'Live · {POWER_FOOTPRINTS_VIEW}',
    'Transient conduction':f'Live · {TEMPERATURE_HOTSPOT_VIEW}',
    'Paired internal traces':'Live · Beam comparison',
}
SCAN_DEFAULTS = dict(start_eV=425., stop_eV=1200., cff=2.25, harmonic=1,
                     rate_eV_s=100., hold_s=2., prehold_s=30., step_eV=25.)


def transient_stages(bragg):
    return (TRANSIENT_STAGES[0],'Bragg alignment',*TRANSIENT_STAGES[1:]) if bragg else TRANSIENT_STAGES


@dataclass(frozen=True)
class ScanSnapshot:
    time_s: float
    index: int
    leg: str


def scan_energies(settings):
    start, stop, rate, hold, step = (float(settings[key]) for key in
        ('start_eV','stop_eV','rate_eV_s','hold_s','step_eV'))
    if not all(math.isfinite(v) for v in (start,stop,rate,hold,step)):
        raise ValueError('Enter finite scan parameters.')
    if not (0 < start < stop and rate > 0 and step > 0 and hold >= 0):
        raise ValueError('Use increasing positive energies, positive rate and step, and a nonnegative hold.')
    if not settings.get('bragg'):
        cff=float(settings['cff'])
        if not math.isfinite(cff) or cff<=1.:
            raise ValueError('Use a finite c greater than one.')
    intervals = (stop-start)/step
    if not math.isfinite(intervals) or step < np.spacing(stop):
        raise ValueError('The entered step is too small to represent the energy grid.')
    count = math.ceil(intervals-1.e-12)
    if count>=2_000_000:
        raise ValueError('Scan grid exceeds two million cells. Increase the energy step.')
    if not math.isfinite(2*((stop-start)/rate+hold)):
        raise ValueError('The total scan duration must be finite.')
    return np.linspace(start,stop,max(1,count)+1)


def _hold_offsets(hold, response_time_s):
    if not hold:
        return ()
    window = min(hold,4.*response_time_s) if response_time_s is not None else hold
    return sorted({window*f for f in (.125,.25,.5,1.)} | {hold})


def prehold_duration(settings):
    duration = float(settings.get('prehold_s',0.))
    if not math.isfinite(duration) or duration < 0.:
        raise ValueError('Enter a finite, nonnegative shutter-closed pre-hold.')
    return duration


def _with_prehold(snapshots, settings):
    delay = prehold_duration(settings)
    if delay == 0.:
        return snapshots
    delayed = [ScanSnapshot(s.time_s+delay,s.index,s.leg) for s in snapshots]
    if not math.isfinite(delayed[-1].time_s):
        raise ValueError('The scan duration including pre-hold must be finite.')
    return [ScanSnapshot(0.,0,'Pre-hold'),ScanSnapshot(delay,0,'Pre-hold'),*delayed]


def scan_grid(settings, *, response_time_s=None):
    energies = scan_energies(settings)
    harmonic = float(settings['harmonic'])
    if not math.isfinite(harmonic) or not 1 <= harmonic <= 51 or harmonic % 2 != 1:
        raise ValueError('Choose an odd undulator harmonic from 1 to 51.')
    rate, hold = float(settings['rate_eV_s']), float(settings['hold_s'])
    times = (energies-energies[0])/rate
    duration = times[-1]
    hold_offsets = _hold_offsets(hold,response_time_s)
    last = len(energies)-1
    snapshots = [ScanSnapshot(t,i,'Forward') for i,t in enumerate(times)]
    snapshots.extend(ScanSnapshot(duration+offset,last,'Upper hold') for offset in hold_offsets)
    snapshots.extend(ScanSnapshot(duration+hold+(duration-times[i]),i,'Reverse') for i in range(last,-1,-1))
    snapshots.extend(ScanSnapshot(2*duration+hold+offset,0,'Final hold') for offset in hold_offsets)
    return energies, _with_prehold(snapshots,settings)


def full_scan_points(energies, harmonics, tuning_ranges):
    """Place both harmonic states at the same energy at each changeover."""
    points = [(energies[0], harmonics[0])]
    for left,right,old,new in zip(energies[:-1],energies[1:],harmonics[:-1],harmonics[1:]):
        if old != new:
            low = max(left,tuning_ranges[old][0],tuning_ranges[new][0])
            high = min(right,tuning_ranges[old][1],tuning_ranges[new][1])
            if high < low-1.e-10:
                raise ValueError(f'H{old} and H{new} have no common tuning energy between '
                                 f'{left:g} and {right:g} eV. Include a bridging harmonic or reduce the energy step.')
            change = max(left,high)
            if (change,old) != points[-1]:
                points.append((change,old))
            points.append((change,new))
        if (right,new) != points[-1]:
            points.append((right,new))
    return np.asarray([p[0] for p in points]), np.asarray([p[1] for p in points],dtype=int)


def full_scan_snapshots(energies, harmonics, settings, *, response_time_s=None):
    hold = float(settings['hold_s'])
    offsets = _hold_offsets(hold,response_time_s)
    changes = np.r_[False,harmonics[1:]!=harmonics[:-1]]
    ramp_times = (energies-energies[0])/float(settings['rate_eV_s'])
    if not math.isfinite(ramp_times[-1]+hold*int(changes.sum())):
        raise ValueError('The total scan duration must be finite.')
    snapshots = []
    elapsed_holds = 0.
    for index,(time,change) in enumerate(zip(ramp_times,changes)):
        time += elapsed_holds
        snapshots.append(ScanSnapshot(time,index,'Harmonic change' if change else 'Forward'))
        if change:
            snapshots.extend(ScanSnapshot(time+offset,index,'Harmonic hold') for offset in offsets)
            elapsed_holds += hold
    return _with_prehold(snapshots,settings)


def _heat_node_mass(nodes):
    h = np.diff(nodes)
    return .5*(np.r_[0.,h]+np.r_[h,0.])


def _heat_modes(nodes, cooled=False):
    """Mass-normalized one-dimensional linear elements with lumped mass."""
    from scipy.linalg import eigh_tridiagonal

    h = np.diff(nodes)
    diagonal = np.r_[0.,1./h]+np.r_[1./h,0.]
    mass = _heat_node_mass(nodes)
    start, stop = (1,-1) if cooled else (0,len(nodes))
    active_mass = mass[start:stop]
    off_diagonal = -1./(h[1:-1] if cooled else h)
    inverse_root = 1./np.sqrt(active_mass)
    values, vectors = eigh_tridiagonal(diagonal[start:stop]/active_mass,
                                       off_diagonal*inverse_root[:-1]*inverse_root[1:])
    basis = np.zeros((len(nodes),len(values)))
    basis[start:stop] = inverse_root[:,None]*vectors
    return np.maximum(values,0.), basis


def _mode_value_at(basis, nodes, locations):
    return np.stack([np.interp(locations,nodes,mode) for mode in basis.T],axis=-1)


class CuboidThermalHistory:
    """Heat evolution with fixed-temperature long sides and a moving face load."""
    def __init__(self, maps, conductivity, volumetric_heat_capacity, *, grid=(65,193,23), profile=None):
        optical_bounds = maps[0]['optic_bounds_mm']
        self.profile, self.bounds = mechanical_profile(profile,optical_bounds)
        if any(not np.array_equal(item['optic_bounds_mm'],optical_bounds) for item in maps):
            raise ValueError('The optic dimensions changed during the scan.')
        x_intervals, y_intervals = [], []
        for item in maps:
            load = item['watts']['absorbed']
            if load.sum()>0.:
                x_intervals.append(_power_interval(item['x_edges'],load.sum(axis=0)))
                y_intervals.append(_power_interval(item['y_edges'],load.sum(axis=1)))
        self.footprint_bounds = [np.array([np.min(intervals),np.max(intervals)]) if intervals else dim
                                 for intervals,dim in zip((x_intervals,y_intervals),self.bounds)]
        self.x, self.y = [_focused_nodes(dim,interval,n) for dim,interval,n in
                          zip(self.bounds,self.footprint_bounds,grid)]
        self.z = self.profile.height_mm*(.5-np.linspace(1.,0.,grid[2])**2)
        self.x, self.z = self.profile.mesh_interfaces(self.x,self.z)
        self._build_modes(conductivity,volumetric_heat_capacity)
        self.loads = [self._heat_load(item) for item in maps]

    def _build_modes(self, conductivity, volumetric_heat_capacity):
        (kx,self.vx),(ky,self.vy),(kz,self.vz) = [_heat_modes(nodes*1.e-3,cooled=i==0)
                                                for i,nodes in enumerate((self.x,self.y,self.z))]
        self.rates = conductivity/volumetric_heat_capacity*(kz[:,None,None]+ky[None,:,None]+kx[None,None,:])
        self.surface_gain = self.vz[-1,:,None,None]/(volumetric_heat_capacity*self.rates)

    def _surface_weights(self, item, x_nodes=None):
        def bins(nodes):
            return np.r_[nodes[0],.5*(nodes[:-1]+nodes[1:]),nodes[-1]]
        weights = _remap_power(item['y_edges'],bins(self.y)) @ (
            _remap_power(item['x_edges'],bins(self.x if x_nodes is None else x_nodes)) @ item['watts']['absorbed'].T).T
        if not math.isclose(weights.sum(),item['watts']['absorbed'].sum(),rel_tol=1.e-9,abs_tol=1.e-12):
            raise ValueError('The remapped footprint did not conserve absorbed watts.')
        return weights

    def _heat_load(self, item):
        weights = self._surface_weights(item)
        return self.vy.T @ weights @ self.vx, weights.sum(axis=1)

    def steady(self, index):
        return self.surface_gain*self.loads[index][0]

    def advance(self, state, first, last, dt, *, cancel=None):
        if dt == 0.:
            return state
        # Exact response of each heat mode to linearly interpolated flux.
        h = dt*self.rates
        weight = -np.expm1(-h)
        end = np.where(h<1.e-4,h*(.5-h/6.+h*h/24.),1.-weight/h)
        flux = (weight-end)*self.loads[first][0]+end*self.loads[last][0]
        return np.exp(-h)*state+self.surface_gain*flux

    def surface(self, state):
        modes = np.tensordot(self.vz[-1],state,axes=1)
        return np.maximum(self.vy @ modes @ self.vx.T,0.)

    def sampler(self, coordinates):
        vx,vy,vz = [_mode_value_at(basis,nodes,where) for basis,nodes,where in
                    zip((self.vx,self.vy,self.vz),(self.x,self.y,self.z),coordinates)]
        def sample(state):
            layers = np.tensordot(vz,state,axes=1)
            return np.maximum(vy @ layers @ vx.T,0.)
        return sample


class VariableHeatCapacityHistory(CuboidThermalHistory):
    """Local enthalpy integration with the existing cuboid conduction operator."""

    def __init__(self, maps, conductivity, density, heat_capacity, coolant_c, *,
                 grid=(65,193,23), tolerance_c=.025, profile=None):
        low_c, high_c = heat_capacity.temperature_range_c
        self.temperature_grid = np.linspace(low_c,high_c,math.ceil((high_c-low_c)*10)+1)-coolant_c
        cp = heat_capacity.evaluate(self.temperature_grid+coolant_c)
        if not np.all(np.isfinite(cp) & (cp > 0.)):
            raise ValueError('Specific heat must be finite and positive.')
        self.cp_at_coolant = float(np.interp(0.,self.temperature_grid,cp))
        self.capacity = cp/self.cp_at_coolant
        steps = np.diff(self.temperature_grid)
        energy = np.r_[0.,np.cumsum(.5*(self.capacity[1:]+self.capacity[:-1])*steps)]
        self.enthalpy_grid = energy-self._interpolate_enthalpy(0.,energy)
        self.tolerance_c = tolerance_c
        super().__init__(maps,conductivity,density*self.cp_at_coolant,grid=grid,profile=profile)

    def _build_modes(self, conductivity, volumetric_heat_capacity):
        super()._build_modes(conductivity,volumetric_heat_capacity)
        self._weighted_bases = tuple(_heat_node_mass(nodes*1.e-3)[:,None]*basis
            for nodes,basis in zip((self.x,self.y,self.z),(self.vx,self.vy,self.vz)))
        self._face_source = self.vz[-1,:,None,None]/volumetric_heat_capacity

    def _source_modes(self, index):
        return self._face_source*self.loads[index][0]

    def _interpolate_enthalpy(self, rise, grid):
        return (np.interp(rise,self.temperature_grid,grid)
                + self.capacity[0]*np.minimum(rise-self.temperature_grid[0],0.)
                + self.capacity[-1]*np.maximum(rise-self.temperature_grid[-1],0.))

    def _enthalpy(self, rise):
        return self._interpolate_enthalpy(rise,self.enthalpy_grid)

    def _to_modes(self, values):
        x,y,z = self._weighted_bases
        return np.tensordot(z.T,y.T @ (values @ x),axes=1)

    def _from_modes(self, modes):
        return self.vy @ np.tensordot(self.vz,modes,axes=1) @ self.vx.T

    def steady(self, index):
        return np.maximum(self._from_modes(super().steady(index)),0.)

    def surface(self, state):
        return state[-1]

    def sampler(self, coordinates):
        from scipy.interpolate import RegularGridInterpolator

        x,y,z = (np.clip(where,nodes[0],nodes[-1])
                 for where,nodes in zip(coordinates,(self.x,self.y,self.z)))
        positions = np.stack(np.meshgrid(z,y,x,indexing='ij'),axis=-1)

        def sample(state):
            return RegularGridInterpolator((self.z,self.y,self.x),state)(positions)
        return sample

    def _stage(self, rise, enthalpy_rhs, face_flux, duration, capacity):
        # A constant-capacity implicit solve is diagonal in the existing heat
        # modes. Iterate the local enthalpy correction in physical space.
        rhs = self._to_modes(enthalpy_rhs)+duration*face_flux
        inverse = 1./(capacity+duration*self.rates)
        for _ in range(24):
            correction = self._to_modes(capacity*rise-self._enthalpy(rise))
            updated = self._from_modes((rhs+correction)*inverse)
            if np.max(np.abs(updated-rise)) <= self.tolerance_c*.015:
                return updated
            rise = updated
        return None

    def advance(self, state, first, last, dt, *, cancel=None):
        if dt == 0.:
            return state
        # Two-stage L-stable SDIRK in enthalpy. The embedded first-order
        # estimate controls the step on the temperature scale.
        gamma = 1.-1./math.sqrt(2.)
        initial = self._source_modes(first)
        change = self._source_modes(last)-initial
        rate = float(self.rates.min())
        remaining, step = dt, min(dt,1./rate)
        while remaining > 0.:
            if cancel is not None:
                cancel()
            step = min(remaining,step)
            progress = 1.-remaining/dt
            fraction = step/dt
            enthalpy = self._enthalpy(state)
            predicted_peak = np.max(state)
            capacity = .5*(1.+np.interp(predicted_peak,self.temperature_grid,self.capacity))
            first_stage = self._stage(state,enthalpy,initial+(progress+gamma*fraction)*change,
                                      gamma*step,capacity)
            updated = None
            if first_stage is not None:
                delta = (self._enthalpy(first_stage)-enthalpy)/gamma
                updated = self._stage(first_stage,enthalpy+(1.-gamma)*delta,
                                      initial+(progress+fraction)*change,gamma*step,capacity)
            if updated is not None:
                error = np.max(np.abs(self._enthalpy(updated)-enthalpy-delta))
                error /= max(np.min(self.capacity),min(1.,capacity))
                tolerance = self.tolerance_c*(1.+.08*max(predicted_peak,np.max(updated)))
                if error <= tolerance:
                    state = np.maximum(updated,0.)
                    remaining -= step
                    step *= min(4.,.9*math.sqrt(tolerance/max(error,1.e-30)))
                    continue
                step *= max(.1,.8*math.sqrt(tolerance/error))
            else:
                step *= .5
            if step <= np.spacing(max(dt,1.)):
                raise RuntimeError('Temperature-dependent heat capacity failed to converge.')
        return state


class TProfileThermalHistory(VariableHeatCapacityHistory):
    """Tensor of a discretized T cross-section and the longitudinal heat modes."""

    def _build_modes(self, conductivity, volumetric_heat_capacity):
        from scipy.linalg import eigh

        x,z = self.x*1.e-3,self.z*1.e-3
        nx = len(x)
        # Each active cell contributes its mass and two parallel conductances
        # per axis. The other cells are outside the substrate.
        inside = self.profile.contains_section(
            500.*(x[1:]+x[:-1])[None,:],500.*(z[1:]+z[:-1])[:,None])
        iz,ix = np.nonzero(inside)
        a = iz*nx+ix
        b,c,d = a+1,a+nx,a+nx+1
        dx,dz = np.diff(x)[ix],np.diff(z)[iz]
        n = len(z)*nx
        mass = np.zeros(n)
        stiffness = np.zeros((n,n))
        for node in (a,b,c,d):
            np.add.at(mass,node,.25*dx*dz)
        for left,right,conductance in ((a,b,dz/(2.*dx)),(c,d,dz/(2.*dx)),
                                        (a,c,dx/(2.*dz)),(b,d,dx/(2.*dz))):
            np.add.at(stiffness,(left,left),conductance)
            np.add.at(stiffness,(right,right),conductance)
            np.add.at(stiffness,(left,right),-conductance)
            np.add.at(stiffness,(right,left),-conductance)
        # Only the exposed longitudinal web faces contact coolant.
        web_edges = np.isclose(np.abs(self.x),self.profile.web_width_mm/2.,atol=1.e-8,rtol=0.)
        cooled = web_edges[None,:] & (self.z[:,None]>=self.profile.shoulder_mm-1.e-8)
        active = (mass>0.) & ~cooled.ravel()
        inverse_mass = 1./np.sqrt(mass[active])
        matrix = stiffness[np.ix_(active,active)]*inverse_mass[:,None]*inverse_mass
        cross_rates,vectors = eigh(matrix)
        self._cross = np.zeros((n,len(cross_rates)))
        self._cross[active] = inverse_mass[:,None]*vectors
        y_rates,self.vy = _heat_modes(self.y*1.e-3)
        self._cross_weighted = self._cross*mass[:,None]
        self._y_weighted = self.vy*_heat_node_mass(self.y*1.e-3)[:,None]
        self._face_mask = self.profile.active_face_mask(self.x)
        self._top_basis = self._cross[-nx:][self._face_mask]/volumetric_heat_capacity
        self.rates = conductivity/volumetric_heat_capacity*(y_rates[:,None]+cross_rates)

    def _heat_load(self, item):
        weights = self._surface_weights(item,self.x[self._face_mask])
        return self.vy.T @ weights @ self._top_basis, weights.sum(axis=1)

    def _source_modes(self, index):
        return self.loads[index][0]

    def _to_modes(self, values):
        return self._y_weighted.T @ (values.transpose(1,0,2).reshape(len(self.y),-1) @ self._cross_weighted)

    def _from_modes(self, modes):
        return ((self.vy @ modes) @ self._cross.T).reshape(len(self.y),len(self.z),len(self.x)).transpose(1,0,2)

    def steady(self, index):
        return np.maximum(self._from_modes(self._source_modes(index)/self.rates),0.)


def footprint_summary(item):
    load = item['watts']['absorbed']
    power = float(load.sum())
    profiles = (load.sum(axis=0),load.sum(axis=1))
    edges = (item['x_edges'],item['y_edges'])
    centres = [float(np.average(.5*(edges_ax[1:]+edges_ax[:-1]),weights=weights)) if power>0 else math.nan
               for edges_ax,weights in zip(edges,profiles)]
    intervals = [_power_interval(edges_ax,weights) if power>0 else (math.nan,math.nan)
                 for edges_ax,weights in zip(edges,profiles)]
    widths = [float(np.ptp(interval)) for interval in intervals]
    return dict(absorbed_W=power,footprint_x_mm=centres[0],footprint_y_mm=centres[1],
                footprint_width_mm=widths[0],footprint_length_mm=widths[1],
                footprint_y_low_mm=float(intervals[1][0]),footprint_y_high_mm=float(intervals[1][1]))


def transient_views(result):
    full = result['settings'].get('mode')=='full'
    views = FULL_SCAN_VIEWS if full else TRANSIENT_VIEWS
    optics = result.get('optics',())
    if len(optics)>=2:
        views = (views[0],*(f'Scan history · {optic["name"]}' for optic in optics),*views[2:])
    if full:
        views = (views[0],*(label for _,label,_ in TRANSIENT_METRICS),*views[1:])
    else:
        views = (views[0],'Energy offset',*views[1:])
    views = (*views,ENERGY_DELTA_VIEW)
    rows = result.get('rows',())
    if any(row.get('leg') in ('Forward','Harmonic change') for row in rows):
        views = (*views,POWER_FOOTPRINTS_VIEW,*_POWER_FOOTPRINTS_PLOTS)
    if rows and {'time_s','steady_surface_c','transient_surface_c','hotspot_y_mm'} <= rows[0].keys():
        views = (*views,TEMPERATURE_HOTSPOT_VIEW,_TEMPERATURE_VIEW,_HOTSPOT_VIEW)
    return (*views,BRAGG_LOAD_VIEW,BRAGG_TRANSMISSION_VIEW) if result.get('bragg_optics') else views


def _draw_energy_precision(axis, line, metrics, *, paired=False):
    key = 'energy_delta_ci_meV' if paired else 'energy_centroid_ci_meV'
    if not any(key in entry for entry in metrics):
        return
    halfwidth = np.asarray([entry.get(key,np.nan) for entry in metrics],dtype=float)
    target = np.asarray([entry.get('energy_precision_target_meV',np.nan) for entry in metrics],dtype=float)
    x,y = np.asarray(line.get_xdata()),np.asarray(line.get_ydata())
    valid = np.isfinite(halfwidth) & np.isfinite(y)
    line._workbench_csv_uncertainty = halfwidth
    bars = axis.errorbar(x[valid],y[valid],yerr=halfwidth[valid],fmt='none',
                         ecolor=line.get_color(),elinewidth=.8,alpha=.45,zorder=line.get_zorder()-.1)
    for collection in bars.lines[2]:
        collection._workbench_csv_skip = True
    unresolved = np.isfinite(y) & np.isfinite(target) & (~valid | (halfwidth>target))
    mark = axis.scatter(x[unresolved],y[unresolved],s=22,facecolors='none',
                        edgecolors=line.get_color(),linewidths=.8,zorder=line.get_zorder()+.2)
    mark._workbench_csv_skip = True


def transient_preview_views(frame):
    current = TRANSIENT_PREVIEW_VIEWS[frame['phase']]
    data = zip(TRANSIENT_PREVIEW_VIEWS.values(),
               (frame['bragg_settings'],frame['loads'],frame['temperatures'],frame['traces']))
    return current, *(view for view,values in data if values and view!=current)


def _live_temperatures_by_energy(frame, energies, harmonics):
    optics = frame['temperatures']
    coordinates = frame.get('thermal_energy_eV')
    if coordinates is None:
        # Older checkpoints supply the thermal timeline and the scan settings.
        settings = frame['settings']
        if not {'rate_eV_s','hold_s'} <= settings.keys():
            return None
        path = {snapshot.time_s: energies[snapshot.index]
                for snapshot in full_scan_snapshots(energies,harmonics,settings)}
        coordinates = np.interp(optics[0]['time_s'],list(path),list(path.values()))
        if prehold_duration(settings):
            coordinates[:2] = np.nan
    coordinates = np.asarray(coordinates,dtype=float)
    illuminated = np.isfinite(coordinates)
    return [dict(optic,energy_eV=coordinates[illuminated],
                 rows=[row for row,keep in zip(optic['rows'],illuminated) if keep],
                 harmonics=np.asarray(optic['harmonics'])[illuminated] if optic.get('harmonics') is not None else None)
            for optic in optics]


def create_transient_preview_figure(frame, view, *, figure=None, openings=''):
    """Draw available stage data on the scan grid and leave pending points blank."""
    phase = frame['phase']
    full = frame['settings'].get('mode')=='full'
    scan = 'Full scan' if full else 'Hysteresis scan'
    state = frame.get('state','live').capitalize()
    unit = 'optics' if phase=='Transient conduction' else 'points'
    fig = _bragg_figure(figure,f'{view.split(" · ",1)[-1]} · {scan}',
        f"{state} · {phase} · {frame['completed']}/{frame['total']} {unit}",openings=openings)
    energies = np.asarray(frame['energies'])
    harmonics = np.asarray(frame['harmonics'])
    colors = (paint.CYAN,paint.ORANGE,paint.PURPLE,paint.BLUE,paint.AMBER)
    xlabel = 'Photon energy [eV]'
    extent = energies[0],energies[-1]

    if view == TRANSIENT_PREVIEW_VIEWS['Bragg alignment']:
        axes = fig.subplots(1,3,sharex=True).ravel()
        settings = {row['energy_eV']:row for row in frame['bragg_settings']}
        outside = np.asarray([not settings.get(e,{}).get('half_power_overlap',True) for e in energies])
        for ax,key,scale,label in ((axes[0],'c_factor',1.,'Bragg setting c'),
                (axes[2],'throughput_unpolarized',100.,'M2 × grating [%]')):
            values = scale*np.asarray([settings.get(e,{}).get(key,np.nan) for e in energies])
            (line,) = ax.plot(energies,values,'.-',ms=4,color=colors[0])
            line._workbench_csv_harmonic = harmonics
            if outside.any():
                ax.scatter(energies[outside],values[outside],marker='D',s=13,color=paint.ORANGE,
                           label='Outside common half-power band',zorder=3)
            ax.set_ylabel(label)
        if outside.any():
            axes[0].legend(frameon=False,fontsize=7)
        k = np.asarray(frame['undulator_k'])
        for i,h in enumerate(dict.fromkeys(harmonics)):
            mask = harmonics==h
            (line,) = axes[1].plot(energies[mask],k[mask],'.-',ms=4,color=colors[i%len(colors)],label=f'H{h:g}')
            line._workbench_csv_series = ''
            line._workbench_csv_harmonic = h
        axes[1].set_ylabel('Undulator K')
        axes[1].legend(frameon=False,fontsize=7)
    elif view == TRANSIENT_PREVIEW_VIEWS['Heatload']:
        axes = _power_footprints_panels(fig,energies,frame['loads'],harmonics=harmonics)
    elif view == TRANSIENT_PREVIEW_VIEWS['Transient conduction']:
        optics = frame['temperatures']
        by_energy = _live_temperatures_by_energy(frame,energies,harmonics) if full else None
        if by_energy is not None:
            axes = _temperature_hotspot_panels(fig,by_energy,x_key='energy_eV')
        else:
            axes = _temperature_hotspot_panels(fig,optics)
            xlabel = 'Time [s]'
            times = optics[0]['time_s']
            extent = times[0],times[-1]
    else:
        axes = fig.subplots(2,3,sharex=True).ravel()
        rows = frame['traces']
        if full:
            rows = [row for row in rows if row.get('leg')!='Pre-hold']
        scan_energy = np.asarray([row['energy_eV'] for row in rows])
        x = scan_energy
        if not full:
            xlabel = 'Time [s]'
            x = np.asarray([row['time_s'] for row in rows])
            extent = x[0],x[-1]
        for ax,(key,label) in zip(axes,(('transmission_percent','Transmission [%]'),
                ('energy_centroid_eV','Energy offset [meV]'),('resolving_power','Resolving power E/ΔE'),
                ('beamline_flux','Photon flux [ph/s]'),('centroid_x_um','Spot center X [µm]'),
                ('centroid_y_um','Spot center Y [µm]'))):
            ax.set_ylabel(label)
            for trace,color,style in (('Without Heatload',paint.MUTED,':'),
                                       ('Steady',colors[1],'--'),('Transient',colors[0],'-')):
                samples = [row.get('metrics',{}).get(trace,{}) for row in rows]
                values = np.asarray([sample.get(key,np.nan) for sample in samples],dtype=float)
                if key=='energy_centroid_eV':
                    values = 1000.*(values-scan_energy)
                (line,) = ax.plot(x,values,ls=style,marker='.',ms=4,color=color,label=trace)
                line._workbench_csv_harmonic = [row.get('harmonic') or 0 for row in rows]
                if key=='energy_centroid_eV':
                    _draw_energy_precision(ax,line,samples)
            annotate_comparison_samples(ax,key,
                (metrics for row in rows for metrics in row.get('metrics',{}).values()))
        axes[0].legend(frameon=False,fontsize=7)

    _style_transient_panels(fig,axes,xlabel,extent)
    return fig


def _style_transient_panels(fig,axes,xlabel,extent):
    from matplotlib.ticker import MaxNLocator

    for ax in axes:
        if ax.get_subplotspec().is_last_row():
            ax.set_xlabel(xlabel,fontsize=8)
        ax.yaxis.label.set_size(8)
        ax.tick_params(labelsize=8,colors=paint.MUTED)
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.grid(alpha=.22)
    axes[0].set_xlim(*extent)
    fig.subplots_adjust(left=.085,right=.97,bottom=.12,top=.81,hspace=.38,wspace=.36)


def _power_footprints_panels(fig,energies,optics,view=POWER_FOOTPRINTS_VIEW,*,harmonics=None):
    if view==POWER_FOOTPRINTS_VIEW:
        axes = fig.subplots(2,2,sharex=True).ravel()
        plots = tuple(_POWER_FOOTPRINTS_PLOTS.values())
    else:
        axes = (fig.add_subplot(111),)
        plots = (_POWER_FOOTPRINTS_PLOTS[view],)
    for ax,(_,label) in zip(axes,plots):
        ax.set_ylabel(label)
    centroid = next((ax for ax,(key,_) in zip(axes,plots) if key=='footprint_y_mm'),None)
    colors = (paint.CYAN,paint.ORANGE,paint.PURPLE,paint.BLUE,paint.AMBER)
    for i,optic in enumerate(optics):
        color = colors[i%len(colors)]
        rows = [row or {} for row in optic['rows']]
        for ax,(key,_) in zip(axes,plots):
            (line,) = ax.plot(energies,[row.get(key,np.nan) for row in rows],'.-',ms=4,
                              color=color,label=optic['name'])
            line._workbench_csv_harmonic = harmonics
        if centroid is not None:
            low,high = (np.asarray([row.get(key,np.nan) for row in rows],dtype=float)
                        for key in ('footprint_y_low_mm','footprint_y_high_mm'))
            centroid.fill_between(energies,low,high,
                                  color=color,alpha=.12,label=f'{optic["name"]} · central 90%')
    axes[0].legend(frameon=False,fontsize=7)
    return axes


def _create_saved_power_footprints(result,view,figure,openings):
    rows = result['rows']
    ramp = [i for i,row in enumerate(rows) if row['leg'] in ('Forward','Harmonic change')]
    energies = [rows[i]['energy_eV'] for i in ramp]
    histories = result.get('optics') or (dict(name=result['mirror'],rows=rows),)
    loads = {optic.get('index',optic['name']):
             dict(name=optic['name'],index=optic.get('index',math.inf),rows=[optic['rows'][i] for i in ramp])
             for optic in histories}
    for optic in result.get('bragg_optics',()):
        key = optic.get('index',optic['name'])
        if key not in loads and optic['name'] not in loads:
            loads[key] = dict(name=optic['name'],index=optic.get('index',math.inf),
                              rows=[optic['rows'][optic['series_indices'][i]] for i in ramp])
    scan = 'Full scan' if result['settings'].get('mode')=='full' else 'Hysteresis scan'
    harmonics = [rows[i].get('harmonic',result['settings'].get('harmonic')) or 0 for i in ramp]
    branches = ' / '.join(f'H{h:g}' for h in dict.fromkeys(harmonics) if h>0)
    caption = ' · '.join(filter(None,(branches,f'{len(ramp)} operating points','Saved broadband heatload')))
    fig = _bragg_figure(figure,f'{view} · {scan}',caption,openings=openings)
    axes = _power_footprints_panels(fig,energies,sorted(loads.values(),key=lambda optic:optic['index']),view,
                                    harmonics=harmonics)
    _style_transient_panels(fig,axes,'Photon energy [eV]',(energies[0],energies[-1]))
    if view==POWER_FOOTPRINTS_VIEW or _POWER_FOOTPRINTS_PLOTS[view][0]=='footprint_y_mm':
        fig.text(.085,.04,'Shaded regions contain the central 90% of absorbed power along each optic.',
                 fontsize=8,color=paint.MUTED)
    return fig


def _temperature_curves(optics, states):
    probes = [probe for probe in ALL_END_FACE_READINGS
              if any('steady_'+probe[0] in row for optic in optics for row in optic['rows'])]
    curves = []
    for state,style in states:
        curves.append((state.lower()+'_surface_c',f'{state} peak' if probes else state,style,None,None))
        if probes:
            curves.extend((state.lower()+'_'+key,f'{state} {name}',style,color,marker)
                          for key,name,color,marker in probes)
    return curves


def _plot_thermal_series(ax,optics,curves,*,x_key='time_s'):
    colors = (paint.CYAN,paint.ORANGE,paint.PURPLE,paint.BLUE,paint.AMBER)
    for i,optic in enumerate(optics):
        name,rows = optic['name'],optic['rows']
        for key,label,style,color,marker in curves:
            if not any(key in row for row in rows):
                continue
            (line,) = ax.plot(optic[x_key],[row.get(key,np.nan) for row in rows],
                              color=color if color and len(optics)==1 else colors[i%len(colors)],
                              ls=style,marker=marker,ms=3,markevery=max(1,len(rows)//12),
                              label=f'{name} · {label}' if len(curves)>1 else name)
            line._workbench_csv_harmonic = optic.get('harmonics')


def _temperature_hotspot_panels(fig,optics,view=TEMPERATURE_HOTSPOT_VIEW,*,x_key='time_s'):
    steady = ('Steady','--')
    transient = ('Transient','-')
    hotspot = ('Hotspot along optic [mm]',(('hotspot_y_mm','Hotspot','-',None,None),))
    if view==TEMPERATURE_HOTSPOT_VIEW:
        axes = fig.subplots(1,3,sharex=True).ravel()
        steady_curves = _temperature_curves(optics,(steady,))
        transient_curves = _temperature_curves(optics,(transient,))
        panels = (('Steady temperature [°C]' if len(steady_curves)>1 else 'Steady peak [°C]',steady_curves),
                  ('Transient temperature [°C]' if len(transient_curves)>1 else 'Transient peak [°C]',transient_curves),hotspot)
    else:
        axes = (fig.add_subplot(111),)
        curves = _temperature_curves(optics,(steady,transient)) if view==_TEMPERATURE_VIEW else ()
        panels = (('Temperature [°C]' if len(curves)>2 else 'Peak surface temperature [°C]',curves),) if curves else (hotspot,)
    for ax,(ylabel,curves) in zip(axes,panels):
        ax.set_ylabel(ylabel)
        _plot_thermal_series(ax,optics,curves,x_key=x_key)
        if len(curves)>1 or ax is axes[0]:
            ax.legend(frameon=False,fontsize=7,ncol=2 if view==_TEMPERATURE_VIEW else 1)
    return axes


def _create_saved_temperature_hotspot(result,view,figure,openings):
    rows = result['rows']
    time = [row['time_s'] for row in rows]
    histories = result.get('optics') or (dict(name=result['mirror'],rows=rows),)
    harmonics = [row.get('harmonic',result['settings'].get('harmonic')) or 0 for row in rows]
    optics = [dict(name=optic['name'],rows=optic['rows'],time_s=time,harmonics=harmonics) for optic in histories]
    scan = 'Full scan' if result['settings'].get('mode')=='full' else 'Hysteresis scan'
    fig = _bragg_figure(figure,f'{view} · {scan}',f'{len(time)} time samples · Saved thermal history',openings=openings)
    axes = _temperature_hotspot_panels(fig,optics,view)
    _style_transient_panels(fig,axes,'Time [s]',(time[0],time[-1]))
    return fig


def _bragg_figure(figure,title,caption,*,openings=''):
    from beamline_core.plot_theme import Figure

    fig = Figure(figsize=(12,7.3)) if figure is None else figure
    fig.clear()
    use_manual_plot_layout(fig)
    fig.set_facecolor(paint.PANEL)
    fig.text(.09,.965,title,fontsize=17,weight='bold',color=paint.INK,va='top')
    fig.text(.09,.905,' · '.join(filter(None,(caption,openings))),fontsize=9,color=paint.MUTED)
    return fig


def create_bragg_point_figure(bragg, *, figure=None, openings=''):
    from beamline_core.plot_theme import map_cmap

    setting=bragg['setting']
    fig=_bragg_figure(figure,'Multilayer PGM · absorbed-power footprints',
        f"{setting['energy_eV']:g} eV · c = {setting['c_factor']:.4f} · M2 grazing angle {setting['theta_deg']:.3f}° · "
        f"Grating grazing incidence {setting['alpha_deg']:.3f}°",openings=openings)
    axes=fig.subplots(1,len(bragg['optics']),squeeze=False).ravel()
    fig.subplots_adjust(left=.085,right=.93,bottom=.15,top=.81,wspace=.50)
    for ax,optic in zip(axes,bragg['optics']):
        image=ax.pcolormesh(optic['x_edges_mm'],optic['y_edges_mm'],optic['density_W_mm2'],
                            cmap=map_cmap(),shading='flat')
        ax.set(title=f"{optic['name']} · {optic['absorbed_W']:.2f} W",xlabel='Local width [mm]',
               ylabel='Local length [mm]')
        length=optic['footprint_length_mm']
        width=optic['footprint_width_mm']
        if math.isfinite(length) and length>0. and width>0.:
            low,high=optic['footprint_y_low_mm'],optic['footprint_y_high_mm']
            ax.set_ylim(max(optic['y_edges_mm'][0],low-.35*length),min(optic['y_edges_mm'][-1],high+.35*length))
            xlim=np.clip(optic['footprint_x_mm']+np.array([-2.,2.])*width,
                         optic['x_edges_mm'][0],optic['x_edges_mm'][-1])
            ax.set_xlim(xlim)
            ax.scatter(optic['footprint_x_mm'],optic['footprint_y_mm'],marker='+',s=75,color='#8ef2f3',lw=1.5)
        bar=fig.colorbar(image,ax=ax,pad=.03)
        bar.set_label('Absorbed power density [W/mm²]',fontsize=8)
    footer='Broadband load on the nominal optics. The cross marks the absorbed-power centroid.'
    if any(optic.get('smoothed') for optic in bragg['optics']):
        footer+=' Display uses the Power maps smoothing.'
    fig.text(.085,.04,footer,fontsize=8,color=paint.MUTED)
    if not setting.get('half_power_overlap',True):
        fig.text(.09,.87,'No common half-power band · c maximizes the combined M2 and grating efficiency.',
                 color=paint.AMBER,fontsize=8.5)
    return fig


def create_bragg_scan_figure(result, *, figure=None, openings=''):
    rows=[(i,row) for i,row in enumerate(result['rows']) if row['leg'] in ('Forward','Harmonic change')]
    energies=np.array([row['energy_eV'] for _,row in rows])
    selected=[row.get('harmonic') or 0 for _,row in rows]
    settings=result['bragg_settings']
    orders=settings[0]
    full=result['settings'].get('mode')=='full'
    harmonics=' / '.join(f"H{h:g}" for h in dict.fromkeys(row['harmonic'] for _,row in rows))
    fig=_bragg_figure(figure,'Multilayer PGM · Bragg alignment and heat load',
        f"{'Full scan' if full else 'Hysteresis scan'} · {harmonics} · Broadband load on nominal optics · "
        f"Bragg order {orders['bragg_order']} · Grating order {orders['grating_order']}",openings=openings)
    panels=fig.subplots(2,2,sharex=True)
    fig.subplots_adjust(left=.105,right=.965,bottom=.125,top=.835,wspace=.27,hspace=.38)
    c_ax,power_ax,*footprint_axes=panels.ravel()
    c_ax.plot([point['energy_eV'] for point in settings],[point['c_factor'] for point in settings],
              '-o',color=paint.BLUE,ms=4)
    outside=[point for point in settings if not point.get('half_power_overlap',True)]
    if outside:
        c_ax.scatter([point['energy_eV'] for point in outside],[point['c_factor'] for point in outside],
                     marker='D',s=30,facecolor='#f4ae59',edgecolor=paint.AMBER,zorder=4,
                     label='Outside common half-power band')
        c_ax.legend(frameon=False,fontsize=7.5,loc='lower right')
    c_ax.set(title='Automatic Bragg setting',ylabel='Fixed-focus factor c')
    power_ax.set(title='Absorbed broadband power',ylabel='Power [W]')
    for ax,optic,color in zip(footprint_axes,result['bragg_optics'],(paint.CYAN,paint.ORANGE)):
        loads=[optic['rows'][optic['series_indices'][i]] for i,_ in rows]
        (power,) = power_ax.plot(energies,[load['absorbed_W'] for load in loads],'-o',ms=4,color=color,label=optic['name'])
        power._workbench_csv_harmonic = selected
        low=[load['footprint_y_low_mm'] for load in loads]
        high=[load['footprint_y_high_mm'] for load in loads]
        ax.fill_between(energies,low,high,color=color,alpha=.19,label='Central 90% of absorbed power')
        (centroid,) = ax.plot(energies,[load['footprint_y_mm'] for load in loads],'-o',ms=4,color=color,label='Power centroid')
        centroid._workbench_csv_harmonic = selected
        ax.set(title=optic['name']+' · footprint',ylabel='Local length [mm]',xlabel='Photon energy [eV]')
        ax.legend(loc='best',frameon=False,fontsize=7.5)
    power_ax.legend(frameon=False,fontsize=8)
    switches=[(row['energy_eV'],row['harmonic']) for _,row in rows if row['leg']=='Harmonic change']
    for ax in panels.ravel():
        ax.set_facecolor(paint.PANEL)
        ax.grid(alpha=.22)
        ax.tick_params(labelsize=8,colors=paint.MUTED)
        ax.title.set_size(10)
        ax.xaxis.label.set_size(9)
        ax.yaxis.label.set_size(9)
        for spine in ax.spines.values():
            spine.set_color(paint.EDGE)
        for energy,harmonic in switches:
            ax.axvline(energy,color='#57778b',ls=':',lw=.8)
            if ax is c_ax:
                ax.annotate(f'H{harmonic:g}',xy=(energy,1),xycoords=('data','axes fraction'),
                            xytext=(3,-3),textcoords='offset points',va='top',fontsize=8)
    footer='The footprint interval is projected along each optic.'
    if switches:
        footer+=' Both source harmonics are shown at the changeover.'
    fig.text(.09,.035,footer,fontsize=8,color=paint.MUTED)
    return fig


def create_bragg_transmission_figure(result, *, figure=None, openings=''):
    rows=[row for row in result['rows'] if row['leg'] in ('Forward','Harmonic change')]
    energies=np.array([row['energy_eV'] for row in rows])
    harmonics=[row.get('harmonic') or 0 for row in rows]
    settings=result['bragg_settings']
    tuning_energy=np.array([point['energy_eV'] for point in settings])
    outside=np.array([not point.get('half_power_overlap',True) for point in settings])
    outside_rows=np.isin(energies,tuning_energy[outside])
    fig=_bragg_figure(figure,'Multilayer PGM · transmission to the sample',
        'Internal tracer · broadband source · transmission relative to photons emitted in the simulated band',openings=openings)
    panels=fig.subplots(2,2,sharex=True)
    fig.subplots_adjust(left=.105,right=.965,bottom=.115,top=.835,wspace=.31,hspace=.32)
    c_ax,efficiency_ax,transmission_ax,flux_ax=panels.ravel()
    for ax,key,factor,title,label in ((c_ax,'c_factor',1.,'Automatic Bragg setting','Fixed-focus factor c'),
            (efficiency_ax,'throughput_unpolarized',100.,'M2 × grating at nominal energy','Combined efficiency [%]')):
        values=factor*np.array([point[key] for point in settings])
        ax.plot(tuning_energy,values,color=paint.BLUE,lw=1.5)
        ax.scatter(tuning_energy[outside],values[outside],marker='D',s=23,facecolor='#f4ae59',
                   edgecolor=paint.AMBER,zorder=4,label='Outside common half-power band')
        ax.set(title=title,ylabel=label)
    if outside.any():
        c_ax.legend(frameon=False,fontsize=7.5,loc='upper left')
    for trace,color,linestyle in (('Without Heatload',paint.MUTED,':'),('Steady',paint.AMBER,'--'),
                                  ('Transient',paint.CYAN,'-')):
        for ax,metric in ((transmission_ax,'transmission_percent'),(flux_ax,'beamline_flux')):
            values=np.array([row['metrics'][trace].get(metric,np.nan) for row in rows])
            (line,) = ax.plot(energies,values,color=color,ls=linestyle,lw=1.4,label=trace)
            line._workbench_csv_harmonic = harmonics
            ax.scatter(energies[outside_rows],values[outside_rows],marker='D',s=15,color=color,zorder=3)
    transmission_ax.set(title='Traced transmission',ylabel='Photon transmission [%]',xlabel='Photon energy [eV]')
    flux_ax.set(title='Photon flux at sample',ylabel='Photon flux [ph/s]',xlabel='Photon energy [eV]')
    transmission_ax.legend(frameon=False,fontsize=7.5)
    for ax in panels.ravel():
        ax.set_facecolor(paint.PANEL)
        ax.grid(alpha=.22)
        ax.ticklabel_format(axis='y',style='sci',scilimits=(-2,4))
        ax.tick_params(labelsize=8,colors=paint.MUTED)
        ax.title.set_size(10)
        ax.xaxis.label.set_size(9)
        ax.yaxis.label.set_size(9)
        for spine in ax.spines.values():
            spine.set_color(paint.EDGE)
    return fig


def create_transient_figure(result, view=TRANSIENT_VIEWS[0], *, figure=None, openings=''):
    from beamline_core.plot_theme import Figure, map_cmap
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    if view==POWER_FOOTPRINTS_VIEW or view in _POWER_FOOTPRINTS_PLOTS:
        return _create_saved_power_footprints(result,view,figure,openings)
    if view in (TEMPERATURE_HOTSPOT_VIEW,_TEMPERATURE_VIEW,_HOTSPOT_VIEW):
        return _create_saved_temperature_hotspot(result,view,figure,openings)
    if view==BRAGG_LOAD_VIEW:
        return create_bragg_scan_figure(result,figure=figure,openings=openings)
    if view==BRAGG_TRANSMISSION_VIEW:
        return create_bragg_transmission_figure(result,figure=figure,openings=openings)
    fig = Figure(figsize=(13,7.2)) if figure is None else figure
    fig.clear()
    use_manual_plot_layout(fig)
    fig.set_facecolor(paint.PANEL)
    settings, rows = result['settings'], result['rows']
    full = settings.get('mode')=='full'
    history = view.startswith('Scan history')
    optic = next((item for item in result.get('optics',())
                  if view == f'Scan history · {item["name"]}'),result)
    optic_name = optic.get('name',result['mirror'])
    selected_names = ', '.join(item['name'] for item in result.get('optics',())) or result['mirror']
    title = f'{optic_name} · Scan history' if history else f'{view} · {selected_names}'
    fig.text(.07,.96,title,fontsize=15,weight='bold',color=paint.INK,va='top')
    harmonic = [row['harmonic'] for row in rows] if full else [settings['harmonic']]*len(rows)
    export_harmonic = np.asarray([h or 0 for h in harmonic],dtype=int)
    branches = ' / '.join(f'H{h:g}' for h in dict.fromkeys(harmonic))
    hold_label = 'per harmonic change' if full else 'at each end'
    c_label='Bragg auto c(E)' if settings.get('bragg') else f"c = {settings['cff']:g}"
    caption = (f"{branches} · {c_label} · {settings['rate_eV_s']:g} eV/s · "
               f"{settings['hold_s']:g} s hold {hold_label} · Si · {result['conductivity_W_mK']:.1f} W/(m·K)")
    fig.text(.07,.907,' · '.join(filter(None,(caption,openings))),fontsize=8.5,color=paint.MUTED)
    time = np.array([row['time_s'] for row in rows])
    energy = np.array([row['energy_eV'] for row in rows])
    legs = np.array([row['leg'] for row in rows])
    shutter_closed = legs=='Pre-hold'
    forward = ~shutter_closed if full else legs=='Forward'
    reverse = legs=='Reverse'
    switches = np.flatnonzero(legs=='Harmonic change')

    def style(axis, xlabel, ylabel):
        axis.set(xlabel=xlabel,ylabel=ylabel,facecolor=paint.PANEL)
        axis.tick_params(labelsize=8,colors=paint.MUTED)
        axis.xaxis.label.set_size(8)
        axis.yaxis.label.set_size(8)
        axis.grid(alpha=.22)
        axis.xaxis.set_major_locator(MaxNLocator(6))
        axis.yaxis.set_major_locator(MaxNLocator(5))
        for spine in axis.spines.values():
            spine.set_color(paint.EDGE)

    if history:
        panels = fig.subplots(2,2)
        fig.subplots_adjust(left=.085,right=.91,bottom=.115,top=.845,hspace=.46,wspace=.32)
        drive, temperatures, load_map, temperature_map = panels.ravel()
        (line,) = drive.plot(time,energy,color=paint.BLUE,label='Monochromator energy')
        line._workbench_csv_harmonic = export_harmonic
        style(drive,'Time [s]','Energy [eV]')
        drive.set_xlim(time[0],time[-1])
        k_axis = drive.twinx()
        (line,) = k_axis.plot(time,[r['undulator_k'] for r in rows],color=paint.PURPLE,ls='--')
        line._workbench_csv_harmonic = export_harmonic
        k_axis._workbench_csv_headers = ('Time [s]', 'Undulator K')
        k_axis.set_ylabel('Undulator K',color=paint.PURPLE,fontsize=8)
        k_axis.tick_params(labelsize=8,colors=paint.PURPLE)
        thermal_rows=optic['rows']
        series_optics = [dict(name=optic_name,rows=thermal_rows,time_s=time,harmonics=export_harmonic)]
        temperature_curves = _temperature_curves(series_optics,(('Steady','--'),('Transient','-')))
        _plot_thermal_series(temperatures,series_optics,temperature_curves)
        style(temperatures,'Time [s]','Temperature [°C]')
        temperatures.set_xlim(time[0],time[-1])
        temperatures.legend(frameon=False,fontsize=7,ncol=2)
        # Both samples at a harmonic switch share a time, so their cell boundary
        # falls at the switch instead of spreading the new load into the old ramp.
        unique = np.ones(len(time),dtype=bool) if full or shutter_closed.any() else np.r_[True,np.diff(time)>0.]
        def cell_edges(positions):
            positions=np.asarray(positions)
            return np.r_[positions[0],.5*(positions[:-1]+positions[1:]),positions[-1]]

        time_edges=cell_edges(time[unique])
        optic_edges=cell_edges(optic['mesh_y_mm'])
        for axis,key,caption in (
                (load_map,'power_line_W_mm','Absorbed power [W/mm]'),
                (temperature_map,'surface_profile_c','Peak across optic width [°C]')):
            data = np.asarray(optic[key])[unique]
            style(axis,'Time [s]','Optic length coordinate [mm]')
            axis.grid(False)
            mesh = axis.pcolormesh(time_edges,optic_edges,data.T,shading='flat',cmap=map_cmap())
            mesh._workbench_csv_harmonic = np.broadcast_to(export_harmonic[unique],data.T.shape).ravel()
            axis.set_xlim(time[0],time[-1])
            bar = fig.colorbar(mesh,ax=axis,pad=.02)
            bar.set_label(caption,fontsize=7)
            bar.ax.tick_params(labelsize=7)
        load_map.plot(time,[r['footprint_y_mm'] for r in thermal_rows],color='#6af4ec',lw=1.,label='Power centroid')
        temperature_map.plot(time,[r['hotspot_y_mm'] for r in thermal_rows],color='white',lw=1.,label='Hotspot')
        for axis in (load_map,temperature_map):
            axis.legend(framealpha=.85,fontsize=7)
        if shutter_closed.any():
            opening = time[np.flatnonzero(~shutter_closed)[0]]
            for axis in panels.ravel():
                axis.axvline(opening,color='#52768a',alpha=.6,lw=.8,ls=':')
            temperatures.axvspan(0.,opening,color='#9eabb0',alpha=.22)
        for i in switches:
            for axis in panels.ravel():
                axis.axvline(time[i],color='#52768a',alpha=.6,lw=.8,ls=':')
                axis.axvspan(time[i],time[i]+settings['hold_s'],color='#90b0c1',alpha=.15)
            drive.annotate(f'H{harmonic[i]}',xy=(time[i],1),xycoords=('data','axes fraction'),
                           xytext=(3,-3),textcoords='offset points',va='top',fontsize=8,color=paint.INK)
        footer = ('Starts in thermal equilibrium. Shaded intervals mark holds on the new harmonic.' if full else
                  'Starts in thermal equilibrium at the lower energy. Holds follow the forward and reverse ramps.')
        if shutter_closed.any():
            footer = 'The shutter is closed during the initial hold. The scan starts at coolant temperature.'
    else:
        difference = view==TRANSIENT_VIEWS[2]
        paired = view==ENERGY_DELTA_VIEW
        single = (('energy_centroid_eV',ENERGY_DELTA_VIEW,'Energy shift [meV]'),) if paired else tuple(
            metric for metric in TRANSIENT_METRICS if metric[1]==view and (full or view=='Energy offset'))
        if single:
            fig.subplots_adjust(left=.105,right=.96,bottom=.125,top=.81)
            panels = (fig.add_subplot(111),)
        else:
            fig.subplots_adjust(left=.07,right=.97,bottom=.105,top=.83 if difference else .79,hspace=.47,wspace=.37)
            panels = fig.subplots(2,4).ravel()
        outside = np.isin(energy,[point['energy_eV'] for point in result.get('bragg_settings',())
                                 if not point.get('half_power_overlap',True)])
        curves = (('Without Heatload',paint.MUTED,':'),('Steady',paint.AMBER,'--'),
                  ('Transient forward',paint.BLUE,'-'),('Transient reverse',paint.PURPLE,'-'))
        if full:
            curves=(*curves[:2],('Transient',paint.BLUE,'-'))
        if paired:
            curves=curves[1:]
        if not difference:
            fig.legend([Line2D([],[],color=color,ls=ls,lw=1.8) for _,color,ls in curves],
                       [f'{name} minus cold' if paired else name for name,_,_ in curves],
                       loc='upper left',bbox_to_anchor=(.062,.888),
                       frameon=False,ncol=4,fontsize=8)
        for ax,(key,_,label) in zip(panels,single or TRANSIENT_METRICS):
            probes = [probe for probe in ALL_END_FACE_READINGS if 'steady_'+probe[0] in rows[0]] if key=='temperature' and not difference else ()
            if key=='temperature':
                label=f"{optic_name} {'temperature' if probes else 'peak'} [°C]"
            style(ax,'Energy [eV]',label)
            if difference:
                values = np.asarray([row['transient_surface_c'] if key=='temperature'
                                     else row['metrics']['Transient'].get(key,np.nan) for row in rows],dtype=float)
                delta = values[reverse][::-1]-values[forward]
                if key=='energy_centroid_eV':
                    delta *= 1000.
                ax.axhline(0.,color='#8a99a3',lw=.8)
                ax.plot(energy[forward],delta,color=paint.PURPLE,lw=1.5,label='Reverse minus forward')
                ax.set_ylabel('Δ '+label)
                continue
            if paired:
                ax.axhline(0.,color='#8a99a3',lw=.8)
            for mode,(name,color,ls) in enumerate(curves,int(paired)):
                group = reverse if mode==3 else forward
                metric = name if mode<2 else 'Transient'
                samples = [row['metrics'].get(metric,{}) for row in rows]
                if key=='temperature':
                    values = [settings['temperature'] if mode==0 else
                              row['steady_surface_c' if mode==1 else 'transient_surface_c'] for row in rows]
                else:
                    values = [sample.get(key,np.nan) for sample in samples]
                values = np.asarray(values,dtype=float)
                if key=='energy_centroid_eV':
                    reference = (np.asarray([row['metrics'].get('Without Heatload',{}).get(key,np.nan)
                                             for row in rows],dtype=float) if paired else energy)
                    values = 1000.*(values-reference)
                    if paired:
                        values = np.asarray([sample.get('energy_delta_vs_cold_meV',value)
                                             for sample,value in zip(samples,values)],dtype=float)
                marker = '.' if full else None
                curve_label = f'{name} minus cold' if paired else name
                (line,) = ax.plot(energy[group],values[group],color=color,ls=ls,lw=1.5,
                                  marker=marker,ms=2.5,label=curve_label)
                line._workbench_csv_harmonic = export_harmonic[group]
                if key=='energy_centroid_eV':
                    _draw_energy_precision(ax,line,[sample for sample,keep in zip(samples,group) if keep],paired=paired)
                if probes and mode>0:
                    prefix = 'steady_' if mode==1 else 'transient_'
                    for probe,probe_label,probe_color,probe_marker in probes:
                        if prefix+probe in rows[0]:
                            reading = np.asarray([row.get(prefix+probe,np.nan) for row in rows],dtype=float)
                            (line,) = ax.plot(energy[group],reading[group],color=probe_color,ls=ls,marker=probe_marker,
                                              ms=3,markevery=max(1,np.count_nonzero(group)//12),label=f'{name} · {probe_label}')
                            line._workbench_csv_harmonic = export_harmonic[group]
                if key=='beamline_flux' and mode==2 and outside.any():
                    marked=group & outside
                    ax.scatter(energy[marked],values[marked],marker='D',s=14,facecolor='#f4ae59',
                               edgecolor=paint.AMBER,linewidth=.5,zorder=4,label='Outside common half-power band')
            if full:
                for i in switches:
                    ax.axvline(energy[i],color='#52768a',alpha=.55,lw=.8,ls=':')
                    if key=='temperature' or single:
                        ax.annotate(f'H{harmonic[i]}',xy=(energy[i],1),xycoords=('data','axes fraction'),
                                    xytext=(3,1),textcoords='offset points',fontsize=7,color=paint.INK)
            annotate_comparison_samples(ax,key,(metrics for row in rows if row.get('leg')!='Pre-hold'
                                                for metrics in row.get('metrics',{}).values()))
            if probes:
                ax.legend(handles=[Line2D([],[],color=color,marker=marker,ls='None',label=name)
                                   for _,name,color,marker in probes],fontsize=6.5,frameon=False)
        if full:
            footer = 'Common broadband start rays · Energy metrics within ±2% of nominal energy · Holds in Scan history.'
        else:
            footer = ('Reverse minus forward at matching energies. Zero means no thermal hysteresis.'
                      if difference else 'Same broadband start rays at each energy. Energy centroid and resolving power use ±2% around nominal energy.')
        if not difference and outside.any() and (not single or single[0][0]=='beamline_flux'):
            footer += '\nGold diamonds mark settings outside the common half-power band.'
        if not difference and (not single or single[0][0]=='energy_centroid_eV') and 'energy_precision_meV' in settings:
            footer += (f'\nError bars show estimated 95% intervals. '
                       f'Open circles mark intervals wider than ±{settings["energy_precision_meV"]:g} meV or unavailable.')
    if result.get('extrapolated_intervals_c'):
        footer += ' Extrapolated material properties.'
    if '\n' in footer:
        line_height = 11./(72.*fig.get_figheight())
        fig.subplots_adjust(bottom=min(.21,max(fig.subplotpars.bottom,.105+line_height)))
    fig.text(.07,.018,footer,fontsize=7.6,color=paint.MUTED,va='bottom')
    return fig
