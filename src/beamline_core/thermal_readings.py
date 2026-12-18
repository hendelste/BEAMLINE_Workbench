"""Names and modeled locations of the two longitudinal end-face probes."""
from beamline_core import theme as paint
import numpy as np


END_FACE_READINGS = (
    ('pt100_us_c', 'PT100 US', paint.BLUE, 'o'),
    ('pt100_ds_c', 'PT100 DS', paint.PURPLE, 's'),
)
LOCAL_END_FACE_READINGS = (
    ('pt100_minus_c', 'PT100 · local − end', paint.BLUE, 'o'),
    ('pt100_plus_c', 'PT100 · local + end', paint.PURPLE, 's'),
)
ALL_END_FACE_READINGS = (*END_FACE_READINGS,*LOCAL_END_FACE_READINGS)
PEAK_READING = ('peak_temperature_c', 'Surface peak', paint.ORANGE, '^')


def end_face_probe_axes(x, y, z, direction=None):
    """Centres of the two end faces in thermal mesh coordinates (x, y, z)."""
    ends = [y[-1],y[0]] if direction==-1 else [y[0],y[-1]]
    return np.array([.5*(x[0]+x[-1])]), np.array(ends), np.array([.5*(z[0]+z[-1])])


def end_face_probe_positions(axes, direction=None):
    x,y,z = axes
    probes = END_FACE_READINGS if direction in (-1,1) else LOCAL_END_FACE_READINGS
    return {key: (float(x[0]),float(length),float(z[0]))
            for (key,*_),length in zip(probes,y)}


def end_face_temperatures(positions, values, prefix=''):
    return {prefix+key:float(value) for key,value in zip(positions,np.asarray(values).ravel())}
