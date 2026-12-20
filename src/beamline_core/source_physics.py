"""Detailed synchrotron source radiation and tuning curves."""
import hashlib
import json
import math
import re
import time
from functools import lru_cache
from pathlib import Path
import numpy as np

from .json_io import _atomic_json
from .rml import _layout_parameters, _layout_scalar
from .runtime import CalculationCancelled
from .version import SCRIPT_VERSION

# Detailed source radiation. RAY's Gaussian ray source is deliberately not
# used for this diagnostic. Beamline scans/SideView continue to use RAY.
# Classical LW normalization and electron-convolution conventions also used
# in the user's undulator_source_v2 example. Near-field reference:
# https://xrt.readthedocs.io/raycing-sources.html
# Power cross-check: https://www.esrf.fr/files/live/sites/www/files/Instrumentation/friday-lectures-slides/Talk_Chavanne.pdf
_sr_trapezoid=getattr(np,'trapezoid',None) or np.trapz
_SR_E=1.602176634e-19
_SR_C=299792458.
_SR_EPS0=8.8541878128e-12
_SR_HBAR=1.054571817e-34
_SR_HC=1.2398419843320026e-6
_SR_MEC2=510998.95
_SR_PREF=_SR_E**2/(16.*math.pi**3*_SR_EPS0*_SR_C)
_SR_REFERENCE_HARMONICS = (1, 3, 5, 7)


def _sr_source_name(source):
    """Physical name for internally calculated radiation; native RML identifiers belong to RAY."""
    name = str(source.get('name') or '').strip()
    kind = str(source.get('type') or source.get('kind') or name).lower()
    if 'undulator' not in kind:
        return name
    device = _layout_parameters(source).get('insertionDeviceName', {})
    attributes = device.get('attributes', {})
    if str(attributes.get('enabled', 'T')).lower() not in ('f', 'false', '0'):
        # An RML enumeration stores the device name in its comment and the numeric index in its text.
        for candidate in (attributes.get('comment'), device.get('text')):
            label = str(candidate or '').strip()
            if (label and not re.fullmatch(r'[+-]?\d+(?:\.\d+)?', label)
                    and label.casefold() not in ('none', 'unknown', 'user defined', 'user-defined')):
                name = label
                break
    return re.sub(r'gaussian[\s_-]*undulator', 'Undulator', name, flags=re.IGNORECASE) or 'Undulator'


def source_radiation_parameters(document,current_mA=None):
    """Translate physical RML parameters to SI; never infer a period from a name."""
    source=document['source'];p=_layout_parameters(source);notes=[]
    def value(key,default=None):return _layout_scalar(p,key,default)
    def quantity(key,default=None,default_unit='',dimension='length'):
        val=value(key,default)
        if val is None:return None
        unit=p.get(key,{}).get('attributes',{}).get('unit',default_unit).strip().replace('μ','µ')
        factors={'length':{'m':1.,'mm':1.e-3,'cm':.01,'µm':1.e-6,'um':1.e-6,'nm':1.e-9},
                 'angle':{'rad':1.,'mrad':1.e-3,'µrad':1.e-6,'urad':1.e-6,'°':math.pi/180.,'deg':math.pi/180.},
                 'energy':{'GeV':1.,'MeV':.001,'eV':1.e-9},
                 'current':{'A':1.,'mA':.001},'emittance':{'m.rad':1.,'m*rad':1.,'m rad':1.,'nm.rad':1.e-9}}
        try:return float(val)*factors[dimension][unit or default_unit]
        except KeyError:raise ValueError(f'Unknown source unit {unit!r} for {key}.')
    kind='undulator' if 'undulator' in source['type'].lower() else 'dipole' if 'dipole' in source['type'].lower() or 'bending' in source['type'].lower() else None
    if kind is None:raise ValueError('This workbench supports detailed source calculations only for Gaussian Undulator, Undulator Source (WAVE) and Dipole RML sources. Choose a compatible RML or change the source element in RAY-UI and reload.')
    ee=quantity('electronEnergy',default_unit='GeV',dimension='energy')
    if ee is None or ee<=0:raise ValueError('The RML must store a positive electronEnergy.')
    current=quantity('ringCurrent',default_unit='mA',dimension='current')
    if current_mA is not None:
        requested_current=float(current_mA)*.001
        if current is None or not math.isclose(current,requested_current,rel_tol=1.e-12):
            notes.append('Ring current overridden in Source; the RML is unchanged.')
        current=requested_current
    if current is not None and (not math.isfinite(current) or current<=0):raise ValueError('Ring current must be positive.')
    if current is None:notes.append('No ring current stored: absolute radiation is reported per ampere, not at an assumed current.')
    spread=value('electronEnergySpread',0.)
    if p.get('electronEnergySpread',{}).get('attributes',{}).get('unit')=='%':spread*=.01
    if not 0<=spread<.05:raise ValueError('Electron RMS relative energy spread must lie in [0, 0.05).')
    covariances=[];disp=[];twiss=[]
    distribution_mode=value('electronDistributionType')
    derived=(distribution_mode==1 if distribution_mode is not None else
        'derived' in p.get('electronDistributionType',{}).get('attributes',{}).get('comment','').lower())
    for a,size,angle in (('X','sourceWidth','horDiv'),('Y','sourceHeight','verEbeamDiv')):
        beta=value('beta'+a);alpha=value('alpha'+a);emit=quantity('epsilon'+a,default_unit='m.rad',dimension='emittance')
        eta=value('eta'+a,0.)
        # RAY names the dispersion slopes etaSx / etaSy.
        etap=value('etaS'+a.lower(),0.)
        if derived and beta is not None and alpha is not None and emit is not None:
            if beta<=0 or emit<0:raise ValueError('Invalid Twiss beta or electron emittance in RML.')
            cov=np.array([[emit*beta,-emit*alpha],[-emit*alpha,emit*(1.+alpha*alpha)/beta]])
            twiss.append(dict(beta=beta,alpha=alpha,emittance=emit))
            disp.append([eta,etap])
        else:
            sx=quantity('electronSigma'+a,default_unit='µm')
            sp=quantity('electronSigma'+a+'s',default_unit='µrad',dimension='angle')
            if sx is None:sx=quantity(size,0.,default_unit='µm')
            if sp is None:sp=quantity(angle,0.,default_unit='mrad',dimension='angle') if kind=='dipole' and a=='Y' else 0.
            if sx<0 or sp<0:raise ValueError('Electron source sizes/divergences cannot be negative.')
            cov=np.diag([sx*sx,sp*sp]);twiss.append(None);disp.append([0.,0.])
            notes.append(f'{a}: explicit electron RMS values; no unrecorded position-angle correlation is assumed.')
        covariances.append(cov.tolist())
    result=dict(name=_sr_source_name(source),rml_type=source['type'],kind=kind,electron_energy_GeV=ee,
        gamma=ee*1.e9/_SR_MEC2,current_A=current,energy_spread=spread,
        betatron_covariances=covariances,dispersion=disp,twiss=twiss,notes=notes,
        ring=p.get('acceleratorName',{}).get('attributes',{}).get('comment','Storage ring from RML'))
    if kind=='undulator':
        period=quantity('undulatorPeriodLength',default_unit='mm');periods=value('undulatorNumberOfPeriods')
        if period is None or period<=0 or periods is None or periods<1 or int(periods)!=periods:
            raise ValueError('RML requires positive undulatorPeriodLength and integer undulatorNumberOfPeriods.')
        label=p.get('undulatorType',{}).get('attributes',{}).get('comment','').lower()
        typ=value('undulatorType');ratio=0.;phase=0.;rotation=0.
        if 'horizontal' in label or (not label and typ==0):label='planar horizontal'
        elif 'vertical' in label:label='planar vertical';rotation=math.pi/2.
        elif 'ellipt' in label or (not label and typ==4):
            label='elliptical';ratio=value('undulatorEllipticityRatio',0.);phase=math.radians(value('undulatorFieldPhase',90.))
        elif any(w in label for w in ('circular','helical')):
            label='helical';ratio=1.;phase=math.radians(value('undulatorFieldPhase',90.))
        elif any(w in label for w in ('inclined','inclination','linear')):
            label='planar inclined';rotation=math.radians(value('undulatorInclinationAngle',0.))
        else:raise ValueError('Cannot determine undulator polarization from the RML undulatorType comment.')
        if not math.isfinite(ratio) or ratio<0:raise ValueError('Invalid undulator ellipticity ratio.')
        emax=2.*result['gamma']**2*_SR_HC/period
        emin=value('undulatorMinimalEnergyAt1stHarmonic')
        kmax=math.sqrt(max(0.,2.*(emax/emin-1.))) if emin and 0<emin<=emax else None
        result.update(period_m=period,periods=int(periods),length_m=period*int(periods),polarization=label,
            ratio=ratio,phase_rad=phase,rotation_rad=rotation,kmax=kmax,zero_field_fundamental_ev=emax,
            reference_energy_ev=value('photonEnergyAtNthHarmonic',value('photonEnergy',emax)),
            reference_harmonic=int(value('undulatorHarmonic',1)))
        result['notes'].append('Ideal sinusoidal magnetic field; actual field errors/end magnets are not stored as a field map in this RML.')
    else:
        radius=quantity('bendingRadius',default_unit='m')
        if radius is None or radius==0:raise ValueError('Dipole RML requires a nonzero bendingRadius.')
        radius=abs(radius);acceptance=quantity('horDiv',default_unit='mrad',dimension='angle')
        if acceptance is None or acceptance<=0:raise ValueError('Dipole horizontal fan acceptance horDiv must be stored in the RML.')
        result.update(radius_m=radius,fan_rad=acceptance,field_T=ee/(.299792458*radius),
            critical_energy_ev=1.5*_SR_HBAR*_SR_C*result['gamma']**3/(radius*_SR_E),
            reference_energy_ev=value('photonEnergy',1000.),reference_harmonic=None)
        result['notes'].append('Dipole horDiv is the full accepted horizontal fan, not an electron RMS divergence; power is per accepted fan, not an unspecified full magnet.')
    return result


def _sr_tune(parameters,energy_ev,harmonic):
    energy=float(energy_ev)
    if not math.isfinite(energy) or energy<=0:raise ValueError('Photon energy must be positive.')
    p=dict(parameters)
    if p['kind']=='undulator':
        if harmonic is None or int(harmonic)!=float(harmonic) or not 1<=int(harmonic)<=51:
            raise ValueError('Select an integer harmonic from 1 to 51 (even harmonics are supported).')
        harmonic=int(harmonic);k2=2.*(harmonic*p['zero_field_fundamental_ev']/energy-1.)
        if k2 < -1.e-8:raise ValueError('Photon energy exceeds the zero-field resonance of the selected harmonic.')
        k=math.sqrt(max(0.,k2))
        if p['kmax'] is not None and k>p['kmax']*(1.+1.e-6):
            raise ValueError(f'Requested K={k:.5g} exceeds the RML-derived K max={p["kmax"]:.5g}.')
        kx=k/math.sqrt(1.+p['ratio']**2);ky=p['ratio']*kx
        p.update(k=k,kx=kx,ky=ky,harmonic=harmonic,energy_ev=energy,
            fundamental_ev=energy/harmonic,field_effective_T=2.*math.pi*_SR_MEC2*k/(_SR_C*p['period_m']))
    else:p.update(harmonic=None,energy_ev=energy)
    return p


def _sr_cumulative_integral(y,x,initial=0.):
    try:
        from scipy.integrate import cumulative_simpson
    except ImportError:
        # Retain compatibility with SciPy releases before 1.12.
        from scipy.interpolate import CubicSpline
        integral=CubicSpline(x,y).antiderivative()
        return integral(x)-integral(x[0])+initial
    return cumulative_simpson(y,x=x,initial=initial)


def _sr_orbit(p,gamma=None,order=48,periods=None):
    """Gauss nodes on a centred orbit; stable time-of-flight slippage.

    A finely integrated one-period orbit is interpolated to Gauss nodes.
    Repeating its exact slippage avoids subtracting two ~nanosecond times
    to obtain their ~attosecond difference in the radiation phase.
    """
    cumulative_simpson=_sr_cumulative_integral
    from scipy.interpolate import CubicSpline
    gamma=float(gamma or p['gamma']);n=int(periods or p['periods']);period=p['period_m'];ku=2.*math.pi/period
    u=np.linspace(0.,1.,2049);z=u*period
    bx=p['kx']/gamma*np.sin(2.*math.pi*u);by=p['ky']/gamma*np.sin(2.*math.pi*u+p['phase_rad'])
    bz=np.sqrt(1.-gamma**-2-bx*bx-by*by)
    sx=cumulative_simpson(bx/bz,x=z,initial=0.);sy=cumulative_simpson(by/bz,x=z,initial=0.)
    # Integrate 1/beta_z - 1 through its cancellation-free identity.
    slip=cumulative_simpson((gamma**-2+bx*bx+by*by)/(bz*(1.+bz)*_SR_C),x=z,initial=0.)
    phase_nodes,phase_weights=np.polynomial.legendre.leggauss(int(order));f=(phase_nodes+1.)/2.
    j=np.repeat(np.arange(n),len(f));f=np.tile(f,n);weights=np.tile(phase_weights*period/2.,n)
    bx=p['kx']/gamma*np.sin(2.*math.pi*f);by=p['ky']/gamma*np.sin(2.*math.pi*f+p['phase_rad'])
    dx=p['kx']/gamma*ku*np.cos(2.*math.pi*f);dy=p['ky']/gamma*ku*np.cos(2.*math.pi*f+p['phase_rad'])
    bz=np.sqrt(1.-gamma**-2-bx*bx-by*by)
    positions=np.column_stack((CubicSpline(u,sx)(f)-_sr_trapezoid(sx,u),
        CubicSpline(u,sy)(f)-_sr_trapezoid(sy,u),(j+f-n/2.)*period))
    beta=np.column_stack((bx,by,bz));acc=np.column_stack((_SR_C*bz*dx,_SR_C*bz*dy,-_SR_C*(bx*dx+by*dy)))
    rotation=p['rotation_rad'];co,si=math.cos(rotation),math.sin(rotation)
    R=np.array([[co,-si],[si,co]])
    positions[:,:2]=positions[:,:2]@R.T;beta[:,:2]=beta[:,:2]@R.T;acc[:,:2]=acc[:,:2]@R.T
    return dict(position=positions,beta=beta,acceleration=acc,dt=weights/(_SR_C*bz),dz=weights,
        slip=j*slip[-1]+CubicSpline(u,slip)(f)-n*slip[-1]/2.,period_slip=float(slip[-1]),
        gamma=gamma,periods=n,length_m=n*period,order=int(order))


def _sr_lw_direct(orbit,tx,ty,energy_ev=None,distance_m=None,broadband=False,cancel=None,return_amplitude=False):
    """Full vector acceleration integral; no Gaussian photon divergence.

    distance=None yields spectral energy /sr; a distance yields /m².
    energy_ev can vary per angle (used to integrate individual harmonics).
    """
    cancel=cancel or (lambda:None);tx,ty=np.broadcast_arrays(tx,ty);shape=tx.shape
    tx=tx.ravel();ty=ty.ravel();energy=np.broadcast_to(energy_ev,shape).ravel() if energy_ev is not None else None
    pos=orbit['position'];beta=orbit['beta'];acc=orbit['acceleration'];dt=orbit['dt'];gamma=orbit['gamma']
    density=(np.zeros((len(tx),3),dtype=complex) if return_amplitude else np.zeros(len(tx)))
    power=np.zeros(len(tx));chunk=max(4,min(256,180000//len(dt)))
    for start in range(0,len(tx),chunk):
        cancel();sl=slice(start,min(start+chunk,len(tx)))
        if distance_m is None:
            norm=np.sqrt(1.+tx[sl]**2+ty[sl]**2)
            n=np.stack((tx[sl]/norm,ty[sl]/norm,1./norm),axis=1)[:,None,:]
            radius=1.
            nz_correction=(tx[sl]**2+ty[sl]**2)/(norm*(norm+1.))
            phase_time=orbit['slip'][None,:]+(nz_correction[:,None]*pos[None,:,2]-
                n[:,:,0]*pos[None,:,0]-n[:,:,1]*pos[None,:,1])/_SR_C
        else:
            d=float(distance_m);delta=np.stack(np.broadcast_arrays(d*tx[sl,None]-pos[None,:,0],
                d*ty[sl,None]-pos[None,:,1],d-pos[None,:,2]),axis=2)
            radius=np.sqrt(np.sum(delta*delta,axis=2));n=delta/radius[:,:,None]
            transverse=delta[:,:,0]**2+delta[:,:,1]**2
            phase_time=orbit['slip'][None,:]+transverse/((radius+delta[:,:,2])*_SR_C)
        difference=n-beta[None,:,:]
        den=.5*(np.sum(difference*difference,axis=2)+gamma**-2)
        nadot=np.sum(n*acc[None,:,:],axis=2)
        vector=(difference*nadot[:,:,None]-acc[None,:,:]*den[:,:,None])/(den[:,:,None]**2)
        if distance_m is not None:vector/=radius[:,:,None]
        if broadband:power[sl]=np.sum(np.sum(vector*vector,axis=2)/den*dt[None,:],axis=1)
        if energy is not None:
            phasor=np.exp((1j*_SR_E/_SR_HBAR)*energy[sl,None]*phase_time)*dt[None,:]
            amplitude=np.sum(vector*phasor[:,:,None],axis=1)
            density[sl]=amplitude if return_amplitude else np.sum(np.abs(amplitude)**2,axis=1)
    return density.reshape(shape+((3,) if return_amplitude else ())),power.reshape(shape)


def _sr_lw_screen_matrix(p,orbit,x_angles,y_angles,energy_ev,cancel=None):
    """Paraxial near-field Green integral with finite-orbit boundary terms.

    Separable Fresnel phases permit BLAS matrix products. Every calculation
    is checked against the full-vector acceleration integral at independent
    screen points; automatic fallback uses the full-vector integrator.
    """
    cancel=cancel or (lambda:None);d=p['distance_m'];position=orbit['position'];beta=orbit['beta']
    dz=d-position[:,2];omega=energy_ev*_SR_E/_SR_HBAR
    X=np.asarray(x_angles)*d;Y=np.asarray(y_angles)*d
    phaseX=np.exp(1j*omega*(orbit['slip'][None,:]+(X[:,None]-position[None,:,0])**2/(2.*dz[None,:]*_SR_C)))
    phaseY=np.exp(1j*omega*((Y[:,None]-position[None,:,1])**2/(2.*dz[None,:]*_SR_C)))
    wt=orbit['dt']/dz
    cancel();base=(phaseX*(wt/dz)[None,:])@phaseY.T
    ax=1j*omega*((phaseX*(wt*(beta[:,0]+position[:,0]/dz))[None,:])@phaseY.T-X[:,None]*base)
    cancel();ay=1j*omega*((phaseX*(wt*(beta[:,1]+position[:,1]/dz))[None,:])@phaseY.T-Y[None,:]*base)
    # Integration-by-parts endpoint contribution. Obtain endpoints using the
    # periodic orbit at integer phase; photon field is not abruptly set zero.
    gamma=orbit['gamma'];n=orbit['periods'];period=p['period_m']
    # The endpoint orbit position is obtained from a fine, explicitly
    # integrated orbit rather than extrapolating its nearest Gauss node.
    cumulative_simpson=_sr_cumulative_integral
    u=np.linspace(0.,1.,2049);bx=p['kx']/gamma*np.sin(2.*math.pi*u);by=p['ky']/gamma*np.sin(2.*math.pi*u+p['phase_rad'])
    bz=np.sqrt(1.-gamma**-2-bx*bx-by*by)
    xe=cumulative_simpson(bx/bz,x=u*period,initial=0.);ye=cumulative_simpson(by/bz,x=u*period,initial=0.)
    r=np.array([-_sr_trapezoid(xe,u),-_sr_trapezoid(ye,u)])
    co,si=math.cos(p['rotation_rad']),math.sin(p['rotation_rad']);R=np.array([[co,-si],[si,co]])
    r=r@R.T;b=np.array([bx[0],by[0]])@R.T
    for sign in (-1.,1.):
        rz=sign*n*period/2.;Z=d-rz
        nx=(X[:,None]-r[0])/Z;ny=(Y[None,:]-r[1])/Z
        denominator=.5*(gamma**-2+(nx-b[0])**2+(ny-b[1])**2)
        phase=omega*(sign*n*orbit['period_slip']/2.+((X[:,None]-r[0])**2+(Y[None,:]-r[1])**2)/(2.*Z*_SR_C))
        factor=sign*np.exp(1j*phase)/(Z*denominator)
        ax+=factor*(nx-b[0]);ay+=factor*(ny-b[1])
    return (np.abs(ax)**2+np.abs(ay)**2).T


def _sr_harmonic_power(p,order=96,radial=80,azimuth=48,cancel=None):
    """All-angle line-integrated power of harmonic n of the periodic orbit.

    Integral of the finite-N interference line is 2*pi*N/period_delay.
    This is the ideal periodic-device harmonic decomposition, not a chosen
    photon bandwidth multiplied by its central energy.
    """
    orbit=_sr_orbit(p,order=order,periods=1)
    a,w=np.polynomial.legendre.leggauss(radial);u=(a+1.)/2.;w=w/2.
    # Map [0,1) to all forward angles; truncate only above 0.15 rad, where
    # the ultrarelativistic source contribution is negligible.
    scale=(1.+p['k'])/p['gamma'];theta=scale*u/(1.-u)
    keep=theta<.15;theta=theta[keep];weights=w[keep]*scale/(1.-u[keep])**2
    phi=(np.arange(azimuth)+.5)*2.*math.pi/azimuth
    T,P=np.meshgrid(theta,phi,indexing='ij');tx=np.tan(T)*np.cos(P);ty=np.tan(T)*np.sin(P)
    norm=np.sqrt(1.+tx*tx+ty*ty)
    delay=orbit['period_slip']+(tx*tx+ty*ty)/(norm*(norm+1.))*p['period_m']/_SR_C
    energies=2.*math.pi*p['harmonic']*_SR_HBAR/(_SR_E*delay)
    amp,_=_sr_lw_direct(orbit,tx,ty,energies,cancel=cancel)
    rate=(p['current_A'] if p['current_A'] is not None else 1.)/_SR_E
    per_sr=_SR_PREF*amp*(2.*math.pi*p['periods']/delay)*rate
    return float(np.sum(per_sr*np.sin(T)*weights[:,None]*(2.*math.pi/azimuth)))


def _sr_total_power(p,k=None):
    """Liénard energy loss for a sinusoidal constant-speed orbit."""
    pp=dict(p)
    if k is not None:
        ratio=k/max(p['k'],1.e-100);pp.update(k=k,kx=p['kx']*ratio,ky=p['ky']*ratio)
        if p['k']==0:pp.update(kx=k/math.sqrt(1.+p['ratio']**2),ky=k*p['ratio']/math.sqrt(1.+p['ratio']**2))
    orbit=_sr_orbit(pp,order=192,periods=1);rate=(p['current_A'] if p['current_A'] is not None else 1.)/_SR_E
    return float(rate*_SR_E**2*p['gamma']**4/(6.*math.pi*_SR_EPS0*_SR_C)*p['periods']*
        np.sum(np.sum(orbit['acceleration']**2,axis=1)*orbit['dt']))


def _sr_blur(p,array,x,y,distance,delta=0.):
    from scipy.ndimage import gaussian_filter,shift
    width=[];offset=[]
    for covariance,dispersion in zip(p['betatron_covariances'],p['dispersion']):
        v=np.array([1.,distance]) if distance is not None else np.array([0.,1.])
        width.append(math.sqrt(max(0.,float(v@np.asarray(covariance)@v))))
        offset.append((dispersion[0]+distance*dispersion[1])*delta if distance is not None else dispersion[1]*delta)
    step=[float(x[1]-x[0]),float(y[1]-y[0])]
    result=gaussian_filter(array,sigma=(width[1]/step[1],width[0]/step[0]),mode='constant',truncate=5.)
    if any(offset):result=shift(result,(offset[1]/step[1],offset[0]/step[0]),order=1,mode='constant',prefilter=False)
    return result


def _sr_profile_fwhm(coordinate,profile):
    """Width of the connected half-maximum lobe around the highest peak."""
    x=np.asarray(coordinate);y=np.asarray(profile);peak=int(np.argmax(y));half=y[peak]/2.
    if half<=0:return None
    left=peak;right=peak
    while left>0 and y[left-1]>=half:left-=1
    while right<len(y)-1 and y[right+1]>=half:right+=1
    if left==0 or right==len(y)-1:return None
    lo=np.interp(half,y[left-1:left+1],x[left-1:left+1])
    hi=np.interp(half,y[right:right+2][::-1],x[right:right+2][::-1])
    return dict(width=float(hi-lo),left=float(lo),right=float(hi),half=float(half))


def _sr_integrate_map(array,x,y):
    return float(_sr_trapezoid(_sr_trapezoid(array,x=x,axis=1),x=y))


_SR_FEJER_RULES={}
_SR_LEGENDRE_RULES={}


def _sr_fejer_rule(periods,left,right,count):
    """Gaussian quadrature for the exact finite-N interference weight.

    The narrow harmonic lines are the quadrature *weight*, not samples
    which a coarse Cartesian mesh can accidentally hit or miss. Discrete
    Stieltjes / Golub-Welsch construction retains their exact line areas.
    """
    whole=abs(right-left-1.)<1.e-12 and abs(left-round(left))<1.e-12
    key=(periods,count)
    if whole and key in _SR_FEJER_RULES:
        nodes,weights=_SR_FEJER_RULES[key];return nodes+left,weights
    size=max(256,6*periods)
    if size not in _SR_LEGENDRE_RULES:_SR_LEGENDRE_RULES[size]=np.polynomial.legendre.leggauss(size)
    xx,ww=_SR_LEGENDRE_RULES[size];xx=left+(xx+1.)*(right-left)/2.;ww=ww*(right-left)/2.
    rem=xx-np.rint(xx);ww*=np.square(periods*np.sinc(periods*rem)/np.sinc(rem))
    mass=float(ww.sum());vector=np.sqrt(ww/mass);previous=np.zeros_like(vector);off=0.;alpha=[];beta=[];basis=[]
    for j in range(count):
        basis.append(vector.copy());v=xx*vector-off*previous;diagonal=float(vector@v);v-=diagonal*vector
        # Re-orthogonalization keeps the positive quadrature stable even
        # when nearly all of the line weight lies at the interval endpoints.
        for b in basis:v-=float(b@v)*b
        new_off=float(np.linalg.norm(v));alpha.append(diagonal)
        if j==count-1 or new_off<1.e-15:break
        beta.append(new_off);previous,vector=vector,v/new_off;off=new_off
    jacobi=np.diag(alpha)+np.diag(beta,1)+np.diag(beta,-1)
    nodes,vectors=np.linalg.eigh(jacobi);weights=mass*np.square(vectors[0,:])
    if whole:
        if not math.isclose(mass,float(periods),rel_tol=1.e-9):raise ValueError('Finite-N angular quadrature did not preserve the harmonic line area.')
        _SR_FEJER_RULES[key]=(nodes-left,weights)
    return nodes,weights


def _sr_dipole_vertical_profile(v, energy_ratio):
    """Spectral-angular shape in the scaled vertical angle v = gamma * theta."""
    from scipy.special import kv
    radius = 1.+v*v
    xi = .5*energy_ratio*radius**1.5
    return radius**2*(kv(2./3.,xi)**2+v*v/radius*kv(1./3.,xi)**2)


def _sr_dipole_vertical_moments(energy_ratio, gamma):
    """Return the unnormalized angular integral and the normalized variance."""
    from scipy.integrate import quad
    def profile(v):
        return _sr_dipole_vertical_profile(v, energy_ratio)
    area = quad(profile, 0., np.inf, epsabs=1.e-12)[0]
    second = quad(lambda v:v*v*profile(v), 0., np.inf, epsabs=1.e-12)[0]
    return 2.*area/gamma, second/(area*gamma**2) if area > 0. else math.nan


def _sr_truncated_normal_moments(mean,sigma,limit):
    """Unnormalized moments inside [-limit,limit], including electron blur."""
    from scipy.special import ndtr
    if sigma<=0:
        probability=(np.abs(mean)<=limit).astype(float)
        return probability,mean*probability,mean*mean*probability
    low=(-limit-mean)/sigma;high=(limit-mean)/sigma
    probability=np.where(low>0,ndtr(-low)-ndtr(-high),ndtr(high)-ndtr(low))
    pl=np.exp(-low*low/2.)/math.sqrt(2.*math.pi);ph=np.exp(-high*high/2.)/math.sqrt(2.*math.pi)
    first=mean*probability+sigma*(pl-ph)
    second=(mean*mean+sigma*sigma)*probability+2.*mean*sigma*(pl-ph)+sigma*sigma*(low*pl-high*ph)
    return probability,first,np.maximum(second,0.)


def _sr_angular_rms(p,half_angle,order,energy_nodes,cancel,grid_size=181):
    """Adaptive angular moments, resolving the finite-N harmonic comb.

    Gaussian electron angular spread is integrated analytically through
    truncated-normal moments. Angular field amplitudes remain full-vector
    LW; no Gaussian photon distribution is introduced.
    """
    sig=np.sqrt([np.asarray(c)[1,1] for c in p['betatron_covariances']]);eta=np.array(p['dispersion'])[:,1]
    rmax=float(np.linalg.norm(half_angle+7.*sig+7.*p['energy_spread']*np.abs(eta)))
    omega=p['energy_ev']*_SR_E/_SR_HBAR;turn_coefficient=omega*p['period_m']/(2.*math.pi*_SR_C)
    previous=None;change=None
    for radial_count,azimuth_count in ((12,48),(20,96),(28,192),(40,320)):
        sums=np.zeros(5)
        phi=(np.arange(azimuth_count)+.5)*2.*math.pi/azimuth_count
        for delta,weight in energy_nodes:
            cancel();one=_sr_orbit(p,gamma=p['gamma']*(1.+delta),order=order,periods=1)
            t0=omega*one['period_slip']/(2.*math.pi)
            t1=t0+turn_coefficient*(rmax*rmax/(math.sqrt(1.+rmax*rmax)*(math.sqrt(1.+rmax*rmax)+1.)))
            boundaries=np.unique(np.r_[t0,np.arange(math.ceil(t0),math.floor(t1)+1),t1])
            turns=[];radial_weights=[]
            for lo,hi in zip(boundaries[:-1],boundaries[1:]):
                if hi-lo<1.e-14:continue
                nodes,w=_sr_fejer_rule(p['periods'],float(lo),float(hi),radial_count);turns.append(nodes);radial_weights.append(w)
            turns=np.concatenate(turns);rw=np.concatenate(radial_weights)
            nz=1.-(turns-t0)/turn_coefficient
            radius=np.sqrt(np.maximum((1.-nz)*(1.+nz),0.))/nz
            tx=radius[:,None]*np.cos(phi)[None,:];ty=radius[:,None]*np.sin(phi)[None,:]
            px,mx,mxx=_sr_truncated_normal_moments(tx+eta[0]*delta,float(sig[0]),half_angle)
            py,my,myy=_sr_truncated_normal_moments(ty+eta[1]*delta,float(sig[1]),half_angle)
            active=px*py>1.e-12;amplitude=np.zeros(tx.shape)
            values,_=_sr_lw_direct(one,tx[active],ty[active],p['energy_ev'],cancel=cancel);amplitude[active]=values
            weights=amplitude*rw[:,None]*(2.*math.pi/azimuth_count)/turn_coefficient*weight
            for j,moment in enumerate((px*py,mx*py,px*my,mxx*py,px*myy)):sums[j]+=float(np.sum(weights*moment))
        if sums[0]<=0:return dict(rms=[0.,0.],flux=0.,relative_change=0.)
        means=sums[1:3]/sums[0];rms=np.sqrt(np.maximum(sums[3:5]/sums[0]-means*means,0.))
        if previous is not None:
            change=float(np.max(np.abs(rms-previous)/np.maximum(rms,1.e-30)))
            if change<.004:break
        previous=rms
    flux=sums[0]*_SR_PREF*((p['current_A'] if p['current_A'] is not None else 1.)/_SR_E)*.001/_SR_HBAR
    return dict(rms=[float(v) for v in rms],flux=float(flux),relative_change=float(change or 0.))


def _sr_odd_harmonic_moments(p, half_angle, order, energy_nodes, selected, cancel, notify):
    """Evaluate the same finite-window photon moments at each fixed-gap resonance."""
    harmonics = set(_SR_REFERENCE_HARMONICS)
    if p['harmonic'] % 2:
        harmonics.add(p['harmonic'])
    records = []
    for index,harmonic in enumerate(sorted(harmonics)):
        energy = p['fundamental_ev']*harmonic
        statistics = selected
        if harmonic != p['harmonic'] or not math.isclose(energy,p.get('energy_ev',energy),rel_tol=1.e-10):
            notify(f'Calculate X/Y angular widths · H{harmonic} at {energy:g} eV',
                   89.+2.*index/len(harmonics))
            spectral_spread = harmonic*p['periods']*p['energy_spread']
            count = 5 if spectral_spread<.25 else 9 if spectral_spread<.8 else 17
            nodes = energy_nodes
            if p['energy_spread'] and count > len(energy_nodes):
                points,weights = np.polynomial.hermite.hermgauss(count)
                nodes = list(zip(np.sqrt(2.)*p['energy_spread']*points,weights/math.sqrt(math.pi)))
            statistics = _sr_angular_rms(dict(p,harmonic=harmonic,energy_ev=energy),
                                         half_angle,max(order,8*(harmonic+2)),nodes,cancel)
        records.append(dict(harmonic=harmonic,energy_ev=energy,
                            rms_rad=statistics['rms'] if statistics['flux']>0. else None))
    return records


def _sr_accepted_spectrum(p, energy, half_angle, cancel, progress=None):
    """Photon flux per 0.1% BW in the far-field square |x'|, |y'| <= half_angle."""
    from scipy.fft import rfft
    from scipy.integrate import cumulative_trapezoid, quad_vec
    sigma = np.sqrt([c[1][1] for c in p['betatron_covariances']])
    dispersion = np.asarray(p['dispersion'])[:, 1]
    rate = (p['current_A'] if p['current_A'] is not None else 1.) / _SR_E
    spread = p['energy_spread']
    periods = p.get('periods', 1)
    highest = energy[-1] / p['fundamental_ev'] if p['kind'] == 'undulator' else 1.
    spread_order = max(7, min(65, 1 + 2 * int(np.ceil(4 * highest * periods * spread))))
    nodes, weights = np.polynomial.hermite.hermgauss(spread_order if spread else 1)
    flux = np.zeros_like(energy, dtype=float)
    if p.get('k') == 0. and p['kind'] == 'undulator':
        cancel()
        return flux
    if p['kind'] == 'undulator':
        # dΩ = dφ d(1-cosθ). Integrate the narrow finite-train interference
        # exactly in each radial cell up to the tabulation error of this primitive.
        phase = np.linspace(0., 1., max(8192, 128 * periods) + 1)
        residual = phase - np.rint(phase)
        kernel = (periods * np.sinc(periods * residual) / np.sinc(residual))**2
        integral = cumulative_trapezoid(kernel, phase, initial=0.)
        integral *= periods / integral[-1]
        def primitive(t):
            return np.floor(t) * periods + np.interp(t % 1., phase, integral)
        az_nodes, az_weights = np.polynomial.legendre.leggauss(6)
    for index, (node, weight) in enumerate(zip(nodes, weights)):
        cancel()
        if progress:
            progress(f'Integrate accepted spectrum · electron energy {index+1}/{len(nodes)}')
        delta = math.sqrt(2.) * spread * node
        gamma = p['gamma'] * (1. + delta)
        offset = dispersion * delta
        weight /= math.sqrt(math.pi)
        if p['kind'] == 'dipole':
            from scipy.special import kv
            fan = p['fan_rad'] / 2.
            def horizontal(x):
                return _sr_truncated_normal_moments(x+offset[0], sigma[0], half_angle)[0]
            xwidth = quad_vec(horizontal, -fan, fan, points=np.clip(
                [-half_angle-offset[0], half_angle-offset[0]], -fan, fan), epsabs=1.e-16)[0]
            ratio = energy / (p['critical_energy_ev'] * (1.+delta)**2)
            def vertical(v):
                cancel()
                a = 1.+v*v
                xi = .5*ratio*a**1.5
                prob = _sr_truncated_normal_moments(v/gamma+offset[1], sigma[1], half_angle)[0]
                return prob * ratio**2 * (a*a*kv(2./3.,xi)**2 + v*v*a*kv(1./3.,xi)**2)
            limit = gamma*(half_angle+abs(offset[1])+8.*sigma[1])
            breaks = np.clip([0., -1., 1., gamma*(-half_angle-offset[1]), gamma*(half_angle-offset[1])], -limit, limit)
            profile = quad_vec(vertical, -limit, limit, points=breaks, epsabs=1.e-16)[0]
            alpha = _SR_E**2 / (4.*math.pi*_SR_EPS0*_SR_HBAR*_SR_C)
            flux += weight * 3.*alpha/(4.*math.pi**2) * gamma * rate * .001 * xwidth * profile
            continue
        # Single-period LW amplitude: its integrand in arrival time is the
        # derivative of transverse beta/(1-n·beta). Periodic linear segments
        # of that primitive have a sinc-corrected FFT at arbitrary frequencies.
        order = max(256, int(8*(highest+2)), int(32*(1+p['k'])))
        orbit = _sr_orbit(p, gamma=gamma, order=order, periods=1)
        ntime = 2**int(math.ceil(math.log2(max(512, 12*highest, min(16*(1+p['k'])**3, 64*(highest+1))))))
        sample = np.arange(ntime)/ntime
        oversample = 24
        beta = orbit['beta']
        pos = orbit['position']
        period_time = p['period_m']/_SR_C
        t_per_ev = _SR_E/(2*math.pi*_SR_HBAR)
        rmax = np.linalg.norm(half_angle + np.abs(offset) + 8.*sigma)
        scale = min(1./gamma, rmax)
        edges = scale*np.sinh(np.linspace(0., np.arcsinh(rmax/scale), 385))
        edges = np.unique(np.r_[edges, np.clip([half_angle, math.sqrt(2)*half_angle], 0., rmax)])
        norm = np.hypot(1., edges)
        u = edges**2/(norm*(norm+1.))
        turns = energy[:,None]*t_per_ev*(orbit['period_slip']+period_time*u)
        mass = np.diff(primitive(turns), axis=1)/(energy[:,None]*t_per_ev*period_time)
        # Subtractive cancellation in an infinitesimal aperture.
        dt = np.diff(turns, axis=1)
        midturn = (turns[:,1:]+turns[:,:-1])*.5
        rem = midturn-np.rint(midturn)
        mass = np.where(dt*periods < 1.e-4,
                        np.diff(u)*(periods*np.sinc(periods*rem)/np.sinc(rem))**2, mass)
        for j, mid in enumerate(.5*(u[:-1]+u[1:])):
            cancel()
            cosine = 1.-mid
            sine = math.sqrt(mid*(2.-mid))
            radius = sine/cosine
            # Split the azimuth integral exactly at all four aperture edges.
            acos = np.arccos(np.clip((np.array([-half_angle,half_angle])-offset[0])/radius,-1.,1.))
            asin = np.arcsin(np.clip((np.array([-half_angle,half_angle])-offset[1])/radius,-1.,1.))
            cuts = np.unique(np.r_[0., 2.*math.pi, np.arange(8)*math.pi/4.,
                                   acos, 2.*math.pi-acos, asin%(2.*math.pi), math.pi-asin])
            half = np.diff(cuts)*.5
            phi = (cuts[:-1,None] + half[:,None]*(1.+az_nodes)).ravel()
            co, si = np.cos(phi), np.sin(phi)
            aw = (half[:,None]*az_weights).ravel()
            for direction, shift, width in zip((co,si),offset,sigma):
                aw *= _sr_truncated_normal_moments(radius*direction+shift,width,half_angle)[0]
            active = aw > 1.e-16 * aw.max()
            if not np.any(active):
                continue
            co, si, aw = co[active,None], si[active,None], aw[active]
            period_delay = orbit['period_slip'] + mid*period_time
            phase_time = (orbit['slip'] + (mid*pos[:,2]-sine*(co*pos[:,0]+si*pos[:,1]))/_SR_C)/period_delay
            # Extrapolate the arrival phase at the entrance of this same period.
            z = pos[:,2]
            start = phase_time[:,0] + (phase_time[:,1]-phase_time[:,0])*(-.5*p['period_m']-z[0])/(z[1]-z[0])
            phase_time -= start[:,None]
            den = .5*((sine*co-beta[:,0])**2+(sine*si-beta[:,1])**2+(cosine-beta[:,2])**2+gamma**-2)
            table = np.zeros(ntime*oversample//2+1)
            # Both polarizations use identical periodic arrival phases.
            phase_time %= 1.
            phase_order = np.argsort(phase_time,axis=1)
            phase_sorted = np.take_along_axis(phase_time,phase_order,axis=1)
            phase_grid = np.concatenate((phase_sorted[:,-1:]-1.,phase_sorted,phase_sorted[:,:1]+1.),axis=1)
            for component in ((cosine*(co*beta[:,0]+si*beta[:,1])-sine*beta[:,2])/den,
                              (-si*beta[:,0]+co*beta[:,1])/den):
                samples_sorted = np.take_along_axis(component,phase_order,axis=1)
                periodic_samples = np.concatenate((samples_sorted[:,-1:],samples_sorted,samples_sorted[:,:1]),axis=1)
                uniform = np.array([np.interp(sample,t,v) for t,v in zip(phase_grid,periodic_samples)])
                derivative = np.roll(uniform,-1,axis=1)-uniform
                transform = rfft(derivative,n=ntime*oversample,axis=1,workers=1)
                table += np.einsum('i,ij->j', aw, transform.real**2+transform.imag**2)
            t = midturn[:,j]
            frequency = abs((t+ntime/2.)%ntime-ntime/2.)
            amplitude = np.interp(frequency*oversample,np.arange(table.size),table)*np.sinc(t/ntime)**2
            flux += weight*amplitude*np.maximum(mass[:,j],0.)*_SR_PREF*rate*.001/_SR_HBAR
    return flux


def _sr_accepted_window(p, half_angle):
    """Energy detail around the nominal order, including the red-shifted wing."""
    fundamental = p['fundamental_ev']
    centre = fundamental*p['harmonic']
    _, hi = _sr_harmonic_window(p)
    angular_sigma = np.sqrt(sum(c[1][1] for c in p['betatron_covariances']) +
                            p['energy_spread']**2 * sum(e[1]**2 for e in p['dispersion']))
    angle = math.sqrt(2.)*half_angle + 3.*angular_sigma
    red = centre/(1.+(p['gamma']*angle)**2/(1.+p['k']**2/2.))
    margin = max(hi-centre, 6.*centre*p['energy_spread'])
    return max(centre-.5*fundamental, red-margin), min(centre+.5*fundamental, centre+margin)


def _sr_harmonic_window(p):
    # Four finite-N fringe intervals on each side. Keep neighbouring resonances
    # outside the window even for short undulators.
    fundamental = p['fundamental_ev']
    centre = p['harmonic'] * fundamental
    half_width = fundamental * min(4. / p['periods'], .45)
    return centre - half_width, centre + half_width


def _sr_undulator_spectrum(p, quadrature, cancel=None):
    """Fixed-gap, on-axis filament spectrum. Both views share these absolute flux densities."""
    fundamental = p['fundamental_ev']
    highest = min(51, max(7, p['harmonic'] + 2))
    overview = np.geomspace(.35 * fundamental, (highest + .3) * fundamental, 240)
    fringe = np.linspace(-4., 4., 51) * fundamental / p['periods']
    lines = [h * fundamental + fringe for h in range(1, highest + 1)]
    detail = np.linspace(*_sr_harmonic_window(p), 513)
    energy = np.unique(np.concatenate([overview, *lines, detail, [p['energy_ev']]]))
    energy = energy[energy > 0.]
    one_period = _sr_orbit(p, order=max(quadrature, 8 * (highest + 2)), periods=1)
    on_axis = np.zeros_like(energy)
    intensity, _ = _sr_lw_direct(one_period, on_axis, on_axis, energy, cancel=cancel)
    turns = energy * _SR_E / _SR_HBAR * one_period['period_slip'] / (2. * math.pi)
    remainder = turns - np.rint(turns)
    interference = np.square(p['periods'] * np.sinc(p['periods'] * remainder) / np.sinc(remainder))
    electrons_per_second = (p['current_A'] if p['current_A'] is not None else 1.) / _SR_E
    flux = intensity * interference * _SR_PREF * electrons_per_second * .001 / _SR_HBAR * 1.e-6
    return energy, flux


def calculate_source_radiation(document,energy_ev,harmonic,distance_m=10.,grid_size=181,
        current_mA=None,half_angle_mrad=None,event_callback=None,cancel_file=None,tuning_cache_directory=None,
        resonance_ev=None):
    """Deterministic detailed radiation, completely independent of RAY.

    No electron-emittance convolution is applied to amplitudes: electrons
    are incoherent and their *intensities* are averaged. Full photon-field
    interference within an electron trajectory is retained, including even
    harmonics. A screen inside a finite undulator is replaced, explicitly,
    by the far-field angular distribution (never a Gaussian source image).
    """
    started=time.perf_counter()
    p=_sr_tune(source_radiation_parameters(document,current_mA),
               energy_ev if resonance_ev is None else resonance_ev,harmonic)
    if p['kind']=='undulator':
        p['resonance_ev']=p['energy_ev']
        p['energy_ev']=float(energy_ev)
    d=float(distance_m);n=int(grid_size)
    if not math.isfinite(d) or not 0<=d<=10:raise ValueError('Source distance must be in [0, 10] m.')
    if n not in (121,181,241,321):raise ValueError('Source grid must be 121, 181, 241 or 321.')
    def cancel():
        if cancel_file and Path(cancel_file).exists():raise CalculationCancelled('Source radiation cancelled.')
    def notify(message,percent=None):
        cancel()
        if event_callback:event_callback(dict(type='stage' if percent is None else 'progress',stage='Detailed source radiation',message=message,percent=percent))
    cancel();angular=(d==0. or (p['kind']=='undulator' and d<=p['length_m']/2.) or
        (p['kind']=='dipole' and d<=p['radius_m']*p['fan_rad']/2.))
    p['distance_m']=d
    if angular:p['notes'].append('Angular radiation shown: the selected screen plane is at the source or inside the finite undulator / accepted dipole arc. Area densities are not defined there.')
    rate=(p['current_A'] if p['current_A'] is not None else 1.)/_SR_E
    bandwidth=.001
    if p['kind']=='undulator':
        theta0=math.sqrt(2.*(1.+p['k']**2/2.)/p['harmonic'])/p['gamma']
        sigma_angles=[math.sqrt(np.asarray(c)[1,1]) for c in p['betatron_covariances']]
        theta_limit=max(theta0*1.35,6.*max(sigma_angles),2.e-5)
    else:theta_limit=max(p['fan_rad']*.65,5./p['gamma'],2.e-5)
    if half_angle_mrad is not None:
        theta_limit=float(half_angle_mrad)*.001
        if not math.isfinite(theta_limit) or not 0<theta_limit<=.05:raise ValueError('Half angle must be positive and no more than 50 mrad.')
    # Padding prevents electron convolution from artificially drawing dark
    # edges or moving clipped tails back into the plotted field of view.
    step=2.*theta_limit/(n-1)
    blur_angles=[]
    for cov,eta in zip(p['betatron_covariances'],p['dispersion']):
        v=np.array([0.,1.]) if angular else np.array([1./d,1.])
        blur_angles.append(math.sqrt(max(0.,float(v@np.asarray(cov)@v)))+
            abs(eta[1] if angular else eta[0]/d+eta[1])*p['energy_spread'])
    pad=max(12,int(math.ceil(5.5*max(blur_angles)/step)))
    a=np.arange(-pad,n+pad)*step-theta_limit
    X,Y=np.meshgrid(a,a);physical_x=a if angular else a*d;physical_y=physical_x
    notes=p['notes'];solver='';probe_error=0.
    if p['kind']=='undulator':
        notify('Integrate the finite undulator electron trajectory; preserve phase and polarization',2.)
        # Adaptive longitudinal integration is checked at holdout screen
        # locations, independently of the separable-field acceleration.
        q=max(32,8*(p['harmonic']+2));q=int(math.ceil(q/8.)*8)
        probes=np.array([[0.,0.],[.1,0.],[0.,.1],[.32,.18],[-.57,.12],[.1,.73],[.85,-.4],[-.9,.9]])*theta_limit
        last=None
        while True:
            cancel();orbit=_sr_orbit(p,order=q)
            direct,_=_sr_lw_direct(orbit,probes[:,0],probes[:,1],p['energy_ev'],None if angular else d,cancel=cancel)
            if last is not None:
                integration_error=float(np.max(np.abs(direct-last))/max(float(np.max(direct)),1.e-200))
                if integration_error<.002:break
            if q>=512:raise ValueError('Longitudinal radiation integral did not converge; increase source distance or reduce the angular field of view.')
            last=direct;q=min(q*2,512)
        gh=5 if p['harmonic']*p['periods']*p['energy_spread']<.25 else 9 if p['harmonic']*p['periods']*p['energy_spread']<.8 else 17
        energy_average_error=0.
        if p['energy_spread']==0:energies=[(0.,1.)]
        else:
            previous_average=None;previous_nodes=None
            for gh_count in (gh,*[value for value in (9,17,33,65) if value>gh]):
                nodes,weights=np.polynomial.hermite.hermgauss(gh_count)
                trial_nodes=list(zip(np.sqrt(2.)*p['energy_spread']*nodes,weights/math.sqrt(math.pi)))
                average=np.zeros(len(probes))
                for delta,weight in trial_nodes:
                    orb=_sr_orbit(p,gamma=p['gamma']*(1.+delta),order=q)
                    samples,_=_sr_lw_direct(orb,probes[:,0],probes[:,1],p['energy_ev'],None if angular else d,cancel=cancel)
                    average+=weight*samples
                if previous_average is not None:
                    energy_average_error=float(np.max(np.abs(average-previous_average))/max(float(np.max(average)),1.e-200))
                    if energy_average_error<.002:
                        energies=previous_nodes;break
                previous_average=average;previous_nodes=trial_nodes
            else:raise ValueError('Electron energy-spread quadrature did not converge at the requested harmonic.')
        raw=np.zeros(X.shape);density=np.zeros(X.shape);solver='Full-vector LW angular integral' if angular else 'Finite-distance LW / paraxial Green integral (verified)'
        for index,(delta,weight) in enumerate(energies):
            notify(f'Electron energy-spread average {index+1}/{len(energies)} · {q} Gauss points/period',5.+65.*index/len(energies))
            orb=_sr_orbit(p,gamma=p['gamma']*(1.+delta),order=q)
            if angular:
                # Identical periods interfere coherently. Compute one period,
                # then use the exact finite-N geometric sum (including phase).
                one=_sr_orbit(p,gamma=orb['gamma'],order=q,periods=1)
                raw,_=_sr_lw_direct(one,X,Y,p['energy_ev'],cancel=cancel)
                norm=np.sqrt(1.+X*X+Y*Y)
                delay=one['period_slip']+(X*X+Y*Y)/(norm*(norm+1.))*p['period_m']/_SR_C
                turns=p['energy_ev']*_SR_E/_SR_HBAR*delay/(2.*math.pi)
                rem=turns-np.rint(turns)
                raw*=np.square(p['periods']*np.sinc(p['periods']*rem)/np.sinc(rem))
            else:
                raw=_sr_lw_screen_matrix(p,orb,a,a,p['energy_ev'],cancel)
                # Independent points are deliberately not the earlier
                # longitudinal-convergence nodes.
                idx=np.array([pad,pad+n//5,pad+n//2,pad+4*n//5,pad+n-1])
                px,py=np.meshgrid(idx,idx)
                reference,_=_sr_lw_direct(orb,a[px.ravel()],a[py.ravel()],p['energy_ev'],d,cancel=cancel)
                trial=raw[py.ravel(),px.ravel()]
                err=float(np.max(np.abs(reference-trial))/max(float(np.max(reference)),1.e-200));probe_error=max(err,probe_error)
                if err>.005:
                    solver='Full-vector finite-distance LW (automatic fallback)'
                    notify('Use the full-vector near-field integral after the independent field check',None)
                    raw,_=_sr_lw_direct(orb,X,Y,p['energy_ev'],d,cancel=cancel)
            photons=raw*_SR_PREF*rate*bandwidth/_SR_HBAR*1.e-6
            density+=weight*_sr_blur(p,photons,physical_x,physical_y,None if angular else d,delta)
        notify('Integrate broadband power and the selected harmonic over all forward angles',75.)
        # Broadband power is incoherent across observation times, and must
        # not be estimated from a monochromatic photon-density maximum.
        power_order=max(64,int(16*(1.+p['k'])))
        power_orbit=_sr_orbit(p,order=power_order,periods=1 if angular else None)
        # A coarser power mesh is allowed only if sampling is dense compared
        # with the single-electron power lobe and electron blur.
        power_axis=np.linspace(a[0],a[-1],min(len(a),121));PX,PY=np.meshgrid(power_axis,power_axis)
        _,power=_sr_lw_direct(power_orbit,PX,PY,None,None if angular else d,broadband=True,cancel=cancel)
        if angular:power*=p['periods']
        power*=math.pi*_SR_PREF*rate*1.e-6
        from scipy.interpolate import RectBivariateSpline
        power=RectBivariateSpline(power_axis,power_axis,power,kx=1,ky=1)(a,a)
        power=_sr_blur(p,power,physical_x,physical_y,None if angular else d)
        harmonic_power=_sr_harmonic_power(p,order=max(96,q),cancel=cancel)
        total_power=_sr_total_power(p);max_power=_sr_total_power(p,p['kmax']) if p['kmax'] is not None else None
        notify('Evaluate actual photon angular RMS widths (finite angular window)',88.)
        angular_statistics=_sr_angular_rms(p,theta_limit,q,energies,cancel)
        odd_moments=_sr_odd_harmonic_moments(p,theta_limit,q,energies,angular_statistics,cancel,notify)
        scan, spectrum = _sr_undulator_spectrum(p, q, cancel)
        result_extra=dict(total_power_W=total_power,max_total_power_W=max_power,harmonic_power_W=harmonic_power,
            integration_error=integration_error,quadrature=q,field_probe_error=probe_error,energy_nodes=len(energies),
            energy_average_error=energy_average_error,
            angular_rms_rad=angular_statistics['rms'],angular_moment_change=angular_statistics['relative_change'],
            odd_harmonic_angular_moments=odd_moments,
            farfield_window_flux=angular_statistics['flux'],
            spectrum_label='On-axis spectrum · fixed K · filament electron beam',spectrum_unit='ph/s/mrad²/0.1% BW')
    else:
        notify('Evaluate the dipole Bessel radiation distribution (not a Gaussian)',10.)
        from scipy.special import kv
        gamma=p['gamma'];ratio=p['energy_ev']/p['critical_energy_ev'];v=gamma*Y
        # Jackson bending-magnet spectral-angular energy per traversal and
        # solid angle, multiplied by I/e and the reference relative BW.
        pref=3.*(_SR_E**2/(4.*math.pi*_SR_EPS0*_SR_HBAR*_SR_C))/(4.*math.pi**2)*rate*gamma**2*ratio**2*bandwidth
        vertical=_sr_dipole_vertical_profile(v,ratio)
        # Uniform accepted horizontal fan; p['fan_rad'] is a full width.
        density=pref*vertical*(np.abs(X)<=p['fan_rad']/2.)*1.e-6
        # The textbook BM expression is per horizontal radian after summing
        # emission positions through the accepted arc; its angular-density
        # horizontal scale carries 1/gamma² compared with a single pulse.
        # Normalize with the standard vertically integrated BM flux below.
        from scipy.integrate import quad
        G=ratio*quad(lambda z:kv(5./3.,z),ratio,np.inf,epsabs=1.e-10)[0]
        expected=math.sqrt(3.)/(2.*math.pi)*(_SR_E**2/(4.*math.pi*_SR_EPS0*_SR_HBAR*_SR_C))*rate*gamma*bandwidth*G*p['fan_rad']
        # Integrate the Bessel profile over the complete vertical line,
        # independently of the plotting window, so changing FOV never
        # renormalizes the accepted flux.
        full_vertical,vertical_variance=_sr_dipole_vertical_moments(ratio,gamma)
        bm_angular_rms=[math.sqrt(p['fan_rad']**2/12.+np.asarray(p['betatron_covariances'][0])[1,1]+p['energy_spread']**2*p['dispersion'][0][1]**2),
            math.sqrt(vertical_variance+np.asarray(p['betatron_covariances'][1])[1,1]+p['energy_spread']**2*p['dispersion'][1][1]**2)]
        density=vertical*(np.abs(X)<=p['fan_rad']/2.)*expected/(p['fan_rad']*full_vertical)*1.e-6
        if not angular:density/=d*d
        density=_sr_blur(p,density,physical_x,physical_y,None if angular else d)
        # Broadband BM power per accepted angle from the exact Liénard
        # energy loss; angular vertical power distribution is normalized.
        total_power=(_SR_E**2/(6.*math.pi*_SR_EPS0))*rate*gamma**4/p['radius_m']*p['fan_rad']
        power_shape=(1.+(12./7.)*v*v)/np.power(1.+v*v,3.5)
        integral=2.*quad(lambda t:(1.+12.*t*t/7.)/(1.+t*t)**3.5,0.,np.inf)[0]/gamma
        power=power_shape*(np.abs(X)<=p['fan_rad']/2.)*total_power/(p['fan_rad']*integral)*1.e-6
        if not angular:power/=d*d
        power=_sr_blur(p,power,physical_x,physical_y,None if angular else d)
        scan=np.geomspace(p['critical_energy_ev']*.01,p['critical_energy_ev']*10.,180)
        spectrum=np.array([math.sqrt(3.)/(2.*math.pi)*(_SR_E**2/(4.*math.pi*_SR_EPS0*_SR_HBAR*_SR_C))*rate*gamma*bandwidth*
            (en/p['critical_energy_ev'])*quad(lambda z:kv(5./3.,z),en/p['critical_energy_ev'],np.inf,epsabs=1.e-9)[0]*p['fan_rad'] for en in scan])
        solver='Dipole Bessel radiation; accepted horizontal fan'
        result_extra=dict(total_power_W=total_power,max_total_power_W=None,harmonic_power_W=None,
            integration_error=None,quadrature=0,field_probe_error=None,energy_nodes=1,
            angular_rms_rad=bm_angular_rms,
            spectrum_label='Dipole spectrum · full accepted fan',spectrum_unit='ph/s/0.1% BW')
    cancel();crop=slice(pad,pad+n);x=physical_x[crop]*1000.;y=physical_y[crop]*1000.
    density=np.maximum(density[crop,crop],0.);power=np.maximum(power[crop,crop],0.)
    flux=_sr_integrate_map(density,x,y)
    sum_density=float(np.sum(density));xc=float(np.sum(density*x[None,:])/sum_density) if sum_density else 0.
    yc=float(np.sum(density*y[:,None])/sum_density) if sum_density else 0.
    rms=[float(np.sqrt(np.sum(density*(x[None,:]-xc)**2)/sum_density)) if sum_density else 0.,
         float(np.sqrt(np.sum(density*(y[:,None]-yc)**2)/sum_density)) if sum_density else 0.]
    units='mrad' if angular else 'mm';perA='/A' if p['current_A'] is None else ''
    result_extra.update(window_flux=flux,window_spectral_power_W=flux*p['energy_ev']*_SR_E,
        peak_photon_density=float(np.max(density)),peak_broadband_power_density=float(np.max(power)),
        peak_spectral_power_density=float(np.max(density))*p['energy_ev']*_SR_E,
        fwhm_x=_sr_profile_fwhm(x,density[len(y)//2]),fwhm_y=_sr_profile_fwhm(y,density[:,len(x)//2]),
        rms_window=rms,coordinate_unit=units,angular_view=angular,solver=solver,parameters=p,
        source_name=p['name'],source_type=p['rml_type'],energy_ev=p['energy_ev'],harmonic=p['harmonic'],
        distance_m=d,half_angle_mrad=theta_limit*1000.,grid_size=n,reference_bandwidth=bandwidth,
        density_unit=f'ph/s{perA}/{units}²/0.1% BW',power_density_unit=f'W{perA}/{units}²',
        rml_document=document,rml_sha256=document['rml_sha256'],seconds=time.perf_counter()-started,
        application=SCRIPT_VERSION,schema=3,notes=notes)
    if angular and p['kind']=='undulator':
        result_extra['sampled_window_flux']=result_extra['window_flux']
        result_extra['window_flux']=result_extra['farfield_window_flux']
        result_extra['window_spectral_power_W']=result_extra['window_flux']*p['energy_ev']*_SR_E
        result_extra['rms_window']=[value*1000. for value in result_extra['angular_rms_rad']]
    accepted_energy = scan
    if p['kind']=='undulator':
        detail = np.linspace(*_sr_accepted_window(p, theta_limit), 321)
        accepted_energy = np.unique(np.r_[scan, detail])
    accepted_flux = _sr_accepted_spectrum(p, accepted_energy, theta_limit, cancel,
        lambda message: notify(message, 92.))
    result_extra['half_angle_auto'] = half_angle_mrad is None
    notes.append('Accepted spectrum integrates photon flux over the same far-field half angle in X and Y. The selected harmonic view crops the total spectrum and includes overlapping undulator harmonics.' if p['kind']=='undulator' else
                 'Accepted spectrum integrates the dipole fan through the selected far-field half angle in X and Y.')
    if p['kind']=='undulator' and angular_statistics['flux']>0.:
        at_requested_energy = float(np.interp(p['energy_ev'], accepted_energy, accepted_flux))
        mismatch = abs(at_requested_energy/angular_statistics['flux'] - 1.)
        notes.append(f'Accepted spectral flux at the requested energy differs by {mismatch:.2%} from the independent angular quadrature.')
    result_extra['tuning_curves']=source_tuning_curves(p,tuning_cache_directory,cancel,event_callback)
    result_extra['seconds']=time.perf_counter()-started
    notify('Detailed source radiation complete',100.)
    return dict(x=x,y=y,density=density,power_density=power,spectrum_energy=scan,spectrum=spectrum,accepted_energy=accepted_energy,accepted_flux=accepted_flux,metadata=result_extra)


_SR_TUNING_CURVE_CACHE={}


def source_has_kim_reference(parameters):
    """The planar on-axis formula needs a defined gap-tuning range."""
    return (parameters.get('kind') == 'undulator' and parameters.get('ratio') == 0.
            and (parameters.get('kmax') or 0.) > 0.)


def source_kim_flux(parameters, harmonic, energy_ev):
    """Kim central-cone reference for odd harmonics of a planar undulator.

    The energy samples follow the resonance as the gap changes. Flux uses
    the same 0.1% bandwidth and ring current (or per-ampere units) as LW.
    """
    from scipy.constants import alpha
    from scipy.special import jv

    if not source_has_kim_reference(parameters) or harmonic < 1 or harmonic % 2 == 0:
        raise ValueError('Kim reference requires an odd harmonic of a planar undulator with a defined tuning range.')
    energy = np.asarray(energy_ev, dtype=float)
    resonance_ratio = harmonic * parameters['zero_field_fundamental_ev'] / energy
    k_squared = np.maximum(0., 2. * (resonance_ratio - 1.))
    denominator = 1. + k_squared / 2.
    argument = harmonic * k_squared / (4. * denominator)
    order = (harmonic - 1) // 2
    bessel_difference = jv(order, argument) - jv(order + 1, argument)
    q_n = harmonic * k_squared / denominator * bessel_difference**2
    current = parameters['current_A'] if parameters['current_A'] is not None else 1.
    return math.pi * alpha * parameters['periods'] * .001 * current / _SR_E * q_n


@lru_cache(maxsize=1)
def _central_cone_quadrature():
    nodes, weights = np.polynomial.legendre.leggauss(20)
    radius = (nodes+1.)/2.
    phi = (np.arange(32)+.5)*2.*math.pi/32.
    return (radius[:,None]*np.cos(phi), radius[:,None]*np.sin(phi),
            (weights/2.*radius)[:,None]*(2.*math.pi/32.))


def _sr_central_cone_flux(p, energy, harmonic, orbit, cancel):
    """LW flux per 0.1% bandwidth in the on-axis harmonic's central cone."""
    if p['k'] == 0.:
        return 0.
    x, y, angular_weights = _central_cone_quadrature()
    theta = math.sqrt((1.+p['k']**2/2.)/(harmonic*p['periods']))/p['gamma']
    tx, ty = theta*x, theta*y
    amp, _ = _sr_lw_direct(orbit,tx,ty,energy,cancel=cancel)
    norm = np.sqrt(1.+tx*tx+ty*ty)
    delay = orbit['period_slip']+(tx*tx+ty*ty)/(norm*(norm+1.))*p['period_m']/_SR_C
    turns = energy*_SR_E/_SR_HBAR*delay/(2.*math.pi)
    rem = turns-np.rint(turns)
    interference = np.square(p['periods']*np.sinc(p['periods']*rem)/np.sinc(rem))
    rate = (p['current_A'] if p['current_A'] is not None else 1.)/_SR_E
    return float(np.sum(amp*interference*angular_weights*theta*theta/(norm**3))*_SR_PREF*rate*.001/_SR_HBAR)


def source_tuning_curves(parameters,cache_directory=None,cancel=None,event_callback=None):
    """Gap-tuning curves at exact resonance; finite-N circular central cone.

    Single-electron LW intensities are integrated over theta <=
    sqrt((1+K²/2)/(n*N))/gamma. At fixed on-axis resonance the angular phase
    varies as theta squared, driving the interference intensity to its first
    zero at the cone rim. The vector integral also resolves off-axis intensity
    for even harmonics in this filament-beam model.
    """
    cancel=cancel or (lambda:None);p=parameters
    if p['kind']!='undulator' or p.get('kmax') is None:return []
    harmonics=sorted({*_SR_REFERENCE_HARMONICS,int(p['harmonic'])})
    identity={key:p[key] for key in ('gamma','period_m','periods','kmax','ratio','phase_rad','rotation_rad','current_A')}
    identity.update(model='finite-N-central-cone-LW-v1',harmonics=harmonics)
    digest=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    if digest in _SR_TUNING_CURVE_CACHE:return _SR_TUNING_CURVE_CACHE[digest]
    cache=None
    if cache_directory:
        cache=Path(cache_directory)/('tuning_'+digest+'.json')
        try:
            data=json.loads(cache.read_text(encoding='utf-8'))
            if data['identity']==identity:
                cancel();return data['curves']
        except (OSError,ValueError,KeyError):pass
    K_values=p['kmax']*np.linspace(0.,1.,81)**1.6
    curves={h:dict(harmonic=h,energy_ev=[],flux=[]) for h in harmonics}
    for index,K in enumerate(K_values):
        cancel()
        if event_callback and index%10==0:event_callback(dict(type='progress',stage='Source tuning curves',percent=94.+5.*index/len(K_values),message=f'Central-cone flux curves · gap point {index+1}/{len(K_values)}'))
        pp=dict(p,k=float(K),kx=float(K)/math.sqrt(1.+p['ratio']**2),ky=float(K)*p['ratio']/math.sqrt(1.+p['ratio']**2))
        orbit=_sr_orbit(pp,order=max(72,8*(max(harmonics)+2)),periods=1)
        for h in harmonics:
            energy=h*p['zero_field_fundamental_ev']/(1.+K*K/2.)
            flux = _sr_central_cone_flux(pp,energy,h,orbit,cancel)
            curves[h]['energy_ev'].append(float(energy));curves[h]['flux'].append(flux)
    output=[]
    for h in harmonics:
        curve=curves[h];order=np.argsort(curve['energy_ev'])
        output.append(dict(harmonic=h,energy_ev=np.asarray(curve['energy_ev'])[order].tolist(),flux=np.asarray(curve['flux'])[order].tolist()))
    if cache:
        try:cache.parent.mkdir(parents=True,exist_ok=True);_atomic_json(cache,dict(identity=identity,curves=output))
        except OSError:pass
    _SR_TUNING_CURVE_CACHE[digest]=output
    while len(_SR_TUNING_CURVE_CACHE)>8:_SR_TUNING_CURVE_CACHE.pop(next(iter(_SR_TUNING_CURVE_CACHE)))
    return output


def source_physical_rows(document,result=None,current_mA=None,*,numeric=False):
    """A short, translated physical report; no exporter/internal XML fields."""
    rows=[]
    def ordered():
        priorities={'Angular widths (6σ) · fixed K':-1,'Source':0,'Storage ring':0,'Undulator':1,'Dipole':1,'Radiation power':2,
            'Selected radiation':3,'Footprint / angular distribution':4,'Electron beam':5}
        return sorted(rows,key=lambda row:priorities.get(row['group'],10))
    def add(group,label,value,unit='',description=''):
        if not numeric:
            if value is None or isinstance(value,(float,np.floating)) and not math.isfinite(value):value='—'
            elif isinstance(value,(float,np.floating)):value=f'{value:.6g}'
            else:value=str(value)
        rows.append(dict(group=group,parameter=label,value=value,unit=unit,description=description))
    if not document:return rows
    try:p=source_radiation_parameters(document,current_mA)
    except (ValueError,KeyError,TypeError) as error:
        add('Source','Source',_sr_source_name(document['source']));add('Source','Model input',str(error));return rows
    md=(result or {}).get('metadata',{})
    if md.get('schema')==3:p=md['parameters']
    add('Storage ring','Storage ring',p['ring'])
    add('Storage ring','Electron energy',p['electron_energy_GeV'],'GeV')
    add('Storage ring','Ring current',p['current_A']*1000. if p['current_A'] is not None else 'not stored','mA')
    add('Storage ring','RMS energy spread',p['energy_spread']*100.,'%')
    for i,a in enumerate(('x','y')):
        cov=np.asarray(p['betatron_covariances'][i]);eta=np.asarray(p['dispersion'][i])
        total=cov+p['energy_spread']**2*np.outer(eta,eta)
        sig,div=np.sqrt(np.maximum(np.diag(total),0.))
        add('Electron beam',f'Electron σ{a}',sig*1.e6,'µm','RMS electron beam size at the source reference plane, including dispersion where stored.')
        add('Electron beam',f'Electron σ{a}′',div*1.e6,'µrad','RMS electron divergence, distinct from the radiation angular distribution.')
        if sig*div:add('Electron beam',f'Correlation ρ({a},{a}′)',float(total[0,1]/(sig*div)))
    group='Undulator' if p['kind']=='undulator' else 'Dipole'
    add(group,'Source',p['name'])
    if p['kind']=='undulator':
        add(group,'Periods',p['periods'])
        add(group,'Period length',p['period_m']*1000.,'mm')
        add(group,'Magnetic length',p['length_m'],'m')
        add(group,'Polarization geometry',p['polarization'])
        add(group,'K max (from RML E min)',p['kmax'],'','Inferred from the first-harmonic minimum energy and the ideal resonance. K here is sqrt(Kx²+Ky²).')
        if 'k' in p:
            add(group,'K = √(Kx²+Ky²)',p['k'])
            if numeric:
                add(group,'Kx',p['kx'])
                add(group,'Ky',p['ky'])
            else:
                add(group,'Kx / Ky',f'{p["kx"]:.5g} / {p["ky"]:.5g}')
            add(group,'Effective peak B',p['field_effective_T'],'T','Square root of the sum of squared peak transverse magnetic field components.')
    else:
        add(group,'Bending radius',p['radius_m'],'m');add(group,'Magnetic field',p['field_T'],'T')
        add(group,'Critical photon energy',p['critical_energy_ev'],'eV')
        add(group,'Accepted horizontal fan',p['fan_rad']*1000.,'mrad','Full accepted horizontal opening. The rest of the physical dipole is not specified by this source RML.')
    if not md.get('schema')==3:return ordered()
    add('Selected radiation','Photon energy',md['energy_ev'],'eV')
    add('Selected radiation','Wavelength',_SR_HC/md['energy_ev']*1.e9,'nm')
    if md['harmonic'] is not None:add('Selected radiation','Harmonic',md['harmonic'])
    add('Selected radiation','Spectral reference bandwidth',.1,'%','Spectral densities are evaluated at E and normalized per 0.1% relative bandwidth, rather than integrated over the entire harmonic.')
    add('Selected radiation','Distance from source centre',md['distance_m'],'m')
    add('Selected radiation','Display','angular radiation' if md['angular_view'] else 'finite-distance screen')
    if md.get('angular_rms_rad') is not None:
        for i,a in enumerate(('x','y')):
            domain='angular window' if p['kind']=='undulator' else 'accepted fan'
            description=(f'RMS of the detailed far-field photon distribution including electron divergence; angular window ±{md["half_angle_mrad"]:.5g} mrad in both axes.'
                if p['kind']=='undulator' else 'RMS over the entire accepted horizontal fan and complete vertical Bessel profile, including electron angular spread.')
            add('Selected radiation',f'Photon σ{a}′ ({domain})',md['angular_rms_rad'][i]*1.e6,'µrad',description+' Not a fitted Gaussian divergence.')
    if p['kind']=='undulator':
        moments = md.get('odd_harmonic_angular_moments')
        harmonic = md['harmonic']
        if moments is None and harmonic % 2 and md.get('angular_rms_rad') is not None:
            moments = [dict(harmonic=harmonic,energy_ev=md['energy_ev'],rms_rad=md['angular_rms_rad'])]
        group = 'Angular widths (6σ) · fixed K'
        description = (f'Full ±3σ angular span around the photon-weighted mean in each axis, '
                       f'using the same ±{md["half_angle_mrad"]:g} mrad window at the indicated resonance. '
                       'The angular distribution includes off-axis radiation within the window.')
        for item in moments or ():
            name,energy = f'H{item["harmonic"]}',item['energy_ev']
            widths = [6.e3*rms for rms in item['rms_rad']] if item['rms_rad'] is not None else [None,None]
            if numeric:
                add(group,f'{name} photon energy',energy,'eV')
                for axis,value in zip(('X','Y'),widths):
                    add(group,f'{name} 6σ {axis}',value,'mrad',description)
            else:
                pair = ' / '.join(f'{value:.5g}' if value is not None else '—' for value in widths)
                add(group,f'{name} · {energy:.6g} eV',pair,'mrad (X / Y)',description)
    perA='/A' if p['current_A'] is None else ''
    add('Radiation power','Total broadband power'+(' (accepted fan)' if p['kind']=='dipole' else ''),md['total_power_W'],'W'+perA,
        'Full spectrum and all forward angles for the ideal undulator. For a dipole, only the accepted fan stored in RML is included.')
    if md['max_total_power_W'] is not None:add('Radiation power','Total broadband at K max',md['max_total_power_W'],'W'+perA)
    if md['harmonic_power_W'] is not None:
        add('Radiation power',f'Power in harmonic {md["harmonic"]}',md['harmonic_power_W'],'W'+perA,
            'Line-integrated over all forward angles at the selected K; ideal periodic-device harmonic decomposition. Even harmonics can have finite off-axis power.')
    add('Radiation power','Broadband peak (window)',md['peak_broadband_power_density'],md['power_density_unit'],
        'Peak of the independently integrated all-frequency power distribution inside the displayed window; not photon density multiplied by energy.')
    add('Radiation power','Spectral peak at E / 0.1% BW',md['peak_spectral_power_density'],md['power_density_unit']+'/0.1% BW')
    add('Radiation power','Spectral power in window',md['window_spectral_power_W'],'W'+perA+'/0.1% BW',
        'The spectral photon flux at E multiplied by E; a spectral quantity per 0.1% BW, not power integrated over a whole harmonic.')
    add('Footprint / angular distribution','Photon flux in window',md['window_flux'],'ph/s'+perA+'/0.1% BW')
    add('Footprint / angular distribution','Peak photon density',md['peak_photon_density'],md['density_unit'])
    for key,a in (('fwhm_x','x'),('fwhm_y','y')):
        f=md[key]
        add('Footprint / angular distribution',f'Central-cut peak-lobe FWHM {a}',None if f is None else f['width']*1000.,
            'µrad' if md['angular_view'] else 'µm','Connected half-maximum lobe of the actual cut. A multi-peak pattern is not fitted to a Gaussian.')
    for i,a in enumerate(('x','y')):
        add('Footprint / angular distribution',f'RMS {a} (window)',md['rms_window'][i]*1000.,'µrad' if md['angular_view'] else 'µm',
            'Intensity-weighted second moment in the finite plotted window; not an aperture-independent source divergence.')
    return ordered()


