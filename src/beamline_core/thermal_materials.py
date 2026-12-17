"""Bulk substrate properties for the steady thermal and thermoelastic FEM."""
from dataclasses import dataclass
from typing import Callable

import numpy as np


SI_TRANSIENT_SPECIFIC_HEAT_J_KG_K = 754.


@dataclass(frozen=True)
class MaterialReference:
    label: str
    temperature_range_c: tuple[float, float]
    evaluate: Callable


@dataclass(frozen=True)
class ThermalMaterial:
    label: str
    temperature_range_c: tuple[float, float]
    expansion: Callable
    conductivity: Callable
    young_modulus_GPa: float
    poisson_ratio: float
    source_note: str
    constant_conductivity: bool = False
    young_modulus_reference: MaterialReference | None = None
    specific_heat_reference: MaterialReference | None = None

    def extrapolated_intervals(self, minimum_c, maximum_c):
        """Return the parts of a temperature interval beyond the tabulated range."""
        low, high = self.temperature_range_c
        intervals = []
        if minimum_c < low-1.e-9:
            intervals.append((minimum_c, min(maximum_c, low)))
        if maximum_c > high+1.e-9:
            intervals.append((max(minimum_c, high), maximum_c))
        return intervals


def _interpolated(temperatures_k, values):
    temperatures_c = np.asarray(temperatures_k) - 273.15
    return lambda temperature_c: np.interp(temperature_c, temperatures_c, values)


def _kelvin_range(low, high):
    return round(low - 273.15, 2), round(high - 273.15, 2)


def _reference_table(label, temperatures_k, values):
    return MaterialReference(label, _kelvin_range(temperatures_k[0], temperatures_k[-1]),
                             _interpolated(temperatures_k, values))


def _log_heat_capacity(temperature_c, coefficients):
    temperature_k = np.asarray(temperature_c) + 273.15
    return 10.**np.polynomial.polynomial.polyval(np.log10(temperature_k), coefficients)


def _silicon_young_100(temperature_c):
    # Varshni stiffness fits and the cubic-crystal compliance along [100].
    temperature_k = np.asarray(temperature_c) + 273.15
    c11 = 167.5 - 5.33/np.expm1(407.0/temperature_k)
    c12 = 65.0 - 2.31/np.expm1(334.8/temperature_k)
    return (c11-c12)*(c11+2.*c12)/(c11+c12)


def _al_young(temperature_c):
    temperature_k = np.asarray(temperature_c) + 273.15
    return np.polynomial.polynomial.polyval(
        temperature_k, (77.71221, .01030646, -2.924100e-4, 8.993600e-7, -1.070900e-9))


def _cu_young(temperature_c):
    temperature_k = np.asarray(temperature_c) + 273.15
    return 137. - 1.27e-4*temperature_k**2


def _silicon_expansion_coefficient(temperature_c):
    """NIST silicon CTE fit, valid for 0–600 K, in 1/K."""
    from scipy.special import erf

    t = np.asarray(temperature_c, dtype=float) + 273.15
    if np.any((t < 0.) | (t > 600.)):
        raise ValueError('The silicon CTE fit is defined from 0 to 600 K.')
    x = np.maximum(t, 1.e-12)
    a, b, c, d, e = 1.00500e-5, -5.99688e-6, 1.25574e-6, -1.12086e-7, 3.63225e-9
    f, g, h = 2.67708e-2, -1.22829e-4, 1.62544e-18
    i, j, k, l = 4.72374e2, -3.58796e4, -1.24191e7, 1.25972e9
    low = (4.8e-5*x**3 + (a*x**5+b*x**5.5+c*x**6+d*x**6.5+e*x**7)
           *((1.+erf(x-15.))/2.)) *((1.-erf(.2*(x-52.)))/2.)
    middle = (-47.6+f*(x-76.)**2+g*(x-76.)**3+h*(x-76.)**9)
    middle *= ((1.+erf(.2*(x-52.)))/2.)*((1.-erf(.1*(x-200.)))/2.)
    high = (i+j/x+k/x**2+l/x**3)*((1.+erf(.1*(x-200.)))/2.)
    value = np.where(t == 0., 0., (low+middle+high)*1.e-8)
    return float(value) if value.ndim == 0 else value


def _room_temperature_fit(zero_c, linear, quadratic):
    def expansion(temperature_c):
        delta = np.asarray(temperature_c) - zero_c
        return delta * (linear + quadratic * delta)
    return expansion


def _constant_conductivity(value):
    return lambda temperature_c: np.full_like(temperature_c, value, dtype=float)


def _al_expansion(temperature_c):
    # Derivative of the NIST relative length fit (reported in units of 10^-5).
    t = np.asarray(temperature_c) + 273.15
    def derivative(kelvin):
        return (-.30389 + 2*.0087696*kelvin - 3*.0000099821*kelvin*kelvin)*1.e-5
    cold = np.where(t > 18., derivative(t), 0.)
    # NASA MSFC, Fedotowsky et al., AIAA SciTech 2024, Table 3.
    warm = np.interp(t, (300., 323.15, 373.15), (derivative(300.), 22.6e-6, 23.e-6))
    return np.where(t <= 300., cold, warm)


def _al_conductivity(temperature_c):
    t = np.asarray(temperature_c) + 273.15
    coefficients = (.07918, 1.0957, -.07277, .08084, .02803, -.09464, .04179, -.00571)
    log_k = np.polynomial.polynomial.polyval(np.log10(t), coefficients)
    anchor = 10.**np.polynomial.polynomial.polyval(np.log10(300.), coefficients)
    # TPRC Table I-15 estimates above 300 K joined to the NIST curve.
    warm = np.interp(t, (300., 350., 400.), (0., 7., 11.))
    return np.where(t <= 300., 10.**log_k, anchor + warm)


def _cu_expansion(temperature_c):
    t = np.asarray(temperature_c) + 273.15
    coefficients = (-17.9081289, 67.131914, -118.809316, 109.9845997, -53.8696089, 13.30247491, -1.30843441)
    log_alpha = np.polynomial.polynomial.polyval(np.log10(t), coefficients)
    anchor = 10.**np.polynomial.polynomial.polyval(np.log10(300.), coefficients)
    # NIST SRM 736 expansivity above 300 K, joined to the OFHC curve.
    warm = np.interp(t, (300., 320., 340., 360., 380., 400.),
                    np.array((16.71, 16.90, 17.07, 17.22, 17.38, 17.53)) - 16.71)
    return 1.e-6 * np.where(t <= 300., 10.**log_alpha, anchor + warm)


def _cu_conductivity(temperature_c):
    t = np.asarray(temperature_c) + 273.15
    def fit(kelvin):
        root_t = np.sqrt(kelvin)
        numerator = np.polynomial.polynomial.polyval(root_t, (1.8743, -.6018, .26426, -.051276, .003723))
        denominator = np.polynomial.polynomial.polyval(root_t, (1., -.41538, .13294, -.0219, .0014871))
        return 10.**(numerator/denominator)
    # High-purity copper values from TPRC Table I-4, joined to the OFHC curve.
    warm = np.interp(t, (300., 350., 400.), (0., -4., -6.))
    return np.where(t <= 300., fit(t), fit(300.) + warm)


# TPRC Table I-10, https://ntrs.nasa.gov/citations/19660014513
# The 125 K point is from Glassbrenner and Slack, Table I, doi:10.1103/PhysRev.134.A1058.
_SI_K = _interpolated(
    (70, 80, 90, 100, 125, 150, 200, 250, 273, 300, 350, 400, 450, 500, 600),
    (1720, 1370, 1120, 930, 600, 440, 270, 193, 169, 148, 120, 101, 87, 76, 60))

# Typical ZERODUR curves digitized from SCHOTT catalog Fig. 2.1 and TIE-43 Fig. 1.
# Normalize the graph of k(T) to the separately tabulated 1.46 W/(m K) at 20 °C.
_ZERODUR_ALPHA = _interpolated(
    (70, 80, 100, 120, 150, 180, 200, 225, 250, 275, 300, 325, 350, 375, 400, 425, 450, 475, 500),
    1.e-6 * np.array((-.365, -.287, -.194, -.178, -.182, -.189, -.189, -.164, -.121,
                     -.062, -.016, .003, .005, .009, .012, .026, .066, .156, .310)))
_ZERODUR_K = _interpolated(
    (70, 80, 100, 125, 150, 175, 200, 225, 250, 273.15, 293.15, 325, 350, 375, 400, 425, 450, 500),
    np.array((.632, .745, .903, 1.052, 1.165, 1.262, 1.343, 1.413, 1.470, 1.513,
              1.547, 1.592, 1.619, 1.637, 1.656, 1.666, 1.675, 1.675)) * (1.46/1.547))

# Desai, Thermodynamic Properties of Iron and Silicon, tables 4–5.
# Convert J/(mol·K) to J/(kg·K) with the silicon molar mass.
_SI_CP = _reference_table('Desai, Tables 4–5',
    (70, 80, 90, 100, 125, 150, 175, 200, 225, 250, 273.15, 290, 300, 350, 400, 450, 500, 550, 600),
    np.array((4.251, 5.283, 6.293, 7.286, 9.721, 11.955, 13.921, 15.642, 17.037, 18.219,
              19.133, 19.738, 20.066, 21.324, 22.258, 23.000, 23.588, 24.047, 24.420)) / .0280855)
_SI_YOUNG = MaterialReference('Si [100], Varshni', _kelvin_range(78, 600), _silicon_young_100)

# Approximate read-offs of the SCHOTT TIE-43 curves. Use the tabulated 20 °C
# specific heat at room temperature.
_ZERODUR_YOUNG = _reference_table('SCHOTT Fig. 3 (approx.)',
    (153.15, 193.15, 233.15, 273.15, 293.15, 333.15), (88.2, 88.9, 89.55, 89.98, 90.14, 90.34))
_ZERODUR_CP = _reference_table('SCHOTT Fig. 2 (approx.)',
    (100, 200, 293.15, 500), (320., 650., 800., 1200.))
_ULE_CP = _reference_table('Corning 7972 at 298.15 K', (298.15,), (767.,))
_NEXCERA_CP = _reference_table('NEXCERA N113, room temperature', (298.15,), (750.,))

# Published NIST ranges for each fit, independent of the expansion and k ranges.
_AL_YOUNG = MaterialReference('NIST 6061-T6', _kelvin_range(2, 295), _al_young)
_CU_YOUNG = MaterialReference('NIST Monograph 177', _kelvin_range(4, 300), _cu_young)
_AL_CP = MaterialReference('NIST 6061-T6', _kelvin_range(4, 300),
    lambda t: _log_heat_capacity(t, (46.6467, -314.292, 866.662, -1298.3, 1162.27,
                                    -637.795, 210.351, -38.3094, 2.96344)))
_CU_CP = MaterialReference('NIST OFHC Cu', _kelvin_range(4, 300),
    lambda t: _log_heat_capacity(t, (-1.91844, -.15973, 8.61013, -18.996, 21.9661,
                                    -12.7328, 3.54322, -.3797)))


THERMAL_MATERIALS = {
    'Si': ThermalMaterial('Silicon (high purity)', _kelvin_range(70, 600),
        _silicon_expansion_coefficient, _SI_K, 130., .28,
        'α(T) from NIST. k(T) from TPRC Table I-10 with the 125 K point from Glassbrenner and Slack.',
        young_modulus_reference=_SI_YOUNG, specific_heat_reference=_SI_CP),
    'Zerodur': ThermalMaterial('ZERODUR (typical)', _kelvin_range(70, 500),
        _ZERODUR_ALPHA, _ZERODUR_K, 90.3, .24,
        'Typical SCHOTT curves read from the catalog and TIE-43. k(20 °C) is anchored to the tabulated value.',
        young_modulus_reference=_ZERODUR_YOUNG, specific_heat_reference=_ZERODUR_CP),
    'ULE': ThermalMaterial('ULE (measured sample)', (10., 34.),
        _room_temperature_fit(28.97, 1.4171e-9, -10.37e-12), _constant_conductivity(1.31),
        67.6, .17, 'Wagner et al., Tables 1–2. k is constant at the room-temperature value.', True,
        specific_heat_reference=_ULE_CP),
    'Cordierite': ThermalMaterial('Cordierite (NEXCERA sample)', (10., 34.),
        _room_temperature_fit(21.58, 8.811e-9, -9.97e-12), _constant_conductivity(4.2),
        145., .31, 'Wagner et al., Tables 1–2. k is constant at the room-temperature value.', True,
        specific_heat_reference=_NEXCERA_CP),
    'Al': ThermalMaterial('Aluminium 6061-T6', _kelvin_range(4, 373.15),
        _al_expansion, _al_conductivity, 69., .33,
        'NIST 6061-T6 fits. Above 300 K, α uses NASA data and k uses TPRC estimates.',
        young_modulus_reference=_AL_YOUNG, specific_heat_reference=_AL_CP),
    'Cu': ThermalMaterial('OFHC copper (RRR 50)', _kelvin_range(4, 400),
        _cu_expansion, _cu_conductivity, 117., .34,
        'NIST OFHC Cu fits. Above 300 K, α uses NIST SRM 736 and k uses TPRC high-purity copper data.',
        young_modulus_reference=_CU_YOUNG, specific_heat_reference=_CU_CP),
}
