"""Mechanical dimensions for the heat and elasticity meshes."""
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class OpticProfile:
    kind: str
    width_mm: float
    length_mm: float
    height_mm: float
    web_width_mm: float = 0.
    flange_thickness_mm: float = 0.

    def __post_init__(self):
        if self.kind not in ('cuboid','tee'):
            raise ValueError('Choose Cuboid or T-profile.')
        if not all(math.isfinite(v) and v > 0. for v in (self.width_mm,self.length_mm,self.height_mm)):
            raise ValueError('Enter positive finite width, length and height in mm.')
        if self.kind=='tee' and not (0. < self.web_width_mm < self.width_mm
                                     and 0. < self.flange_thickness_mm < self.height_mm):
            raise ValueError('The web must be narrower than the flange and the flange thinner than the total height.')

    @property
    def is_tee(self):
        return self.kind=='tee'

    @property
    def shoulder_mm(self):
        return -self.height_mm/2.+self.flange_thickness_mm

    @property
    def active_width_mm(self):
        return self.web_width_mm if self.is_tee else self.width_mm

    def active_face_mask(self, x):
        return np.abs(x) <= self.active_width_mm/2.+1.e-10

    def contains_section(self, x, z):
        return self.active_face_mask(x) | (z <= self.shoulder_mm+1.e-10)

    def section_outline_mm(self):
        """Outline in (width, height) coordinates, starting on the active face."""
        w,h = self.width_mm/2.,self.height_mm/2.
        if not self.is_tee:
            return ((-w,h),(w,h),(w,-h),(-w,-h))
        b,shoulder = self.web_width_mm/2.,self.shoulder_mm
        return ((-b,h),(b,h),(b,shoulder),(w,shoulder),(w,-h),(-w,-h),(-w,shoulder),(-b,shoulder))

    def mesh_interfaces(self, x, z):
        if not self.is_tee:
            return x,z

        def insert(nodes, edges):
            keep = np.all(np.abs(nodes[:,None]-edges[None,:])>1.e-8,axis=1)
            return np.sort(np.r_[nodes[keep],edges])

        half = self.web_width_mm/2.
        x = insert(x,np.array([-half,half]))
        if np.count_nonzero(self.active_face_mask(x))<4:
            x = insert(x,np.linspace(-half,half,5))
        return x,insert(z,np.array([self.shoulder_mm]))


def mechanical_profile(settings, optical_bounds):
    """Keep the original cuboid default and validate a centred custom body."""
    bounds = np.asarray(optical_bounds,dtype=float)
    if bounds.shape!=(2,2) or not np.isfinite(bounds).all() or np.any(np.diff(bounds,axis=1)<=0.):
        raise ValueError('The optic needs finite width and length in the RML.')
    if settings is None:
        width,length = np.diff(bounds,axis=1).ravel()
        return OpticProfile('cuboid',width,length,width),bounds
    profile = settings if isinstance(settings,OpticProfile) else OpticProfile(**settings)
    if profile.is_tee and np.max(np.abs(bounds[0]))>profile.web_width_mm/2.+1.e-8:
        minimum = 2.*np.max(np.abs(bounds[0]))
        raise ValueError(f'The T-profile web must be at least {minimum:g} mm wide to cover the optical area given in the RML.')
    dimensions = np.array([profile.width_mm,profile.length_mm])
    physical = dimensions[:,None]*np.array([-.5,.5])
    if np.any(physical[:,0]>bounds[:,0]+1.e-8) or np.any(physical[:,1]<bounds[:,1]-1.e-8):
        raise ValueError('The centred mechanical body must cover the optical area given in the RML.')
    return profile,physical
