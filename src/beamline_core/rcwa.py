"""Modal solver for diffraction by a one-dimensional grating."""
import math

import numpy as np

from .source_physics import _SR_HC


def _heat_rcwa_forward_root(value):
    root = np.sqrt(np.asarray(value,dtype=complex))
    nearly_real = np.abs(root.imag)<=2.e-14
    return np.where(nearly_real,np.abs(root.real)+0j,np.where(root.imag<0.,-root,root))


def repeated_layer_modes(fractions, uniform_material):
    """Find repeated lateral patterns in the mesh, independent of layer thickness."""
    first_by_pattern = {}
    repeated = {}
    roundoff = 64 * np.finfo(float).eps
    for index in np.flatnonzero(uniform_material < 0):
        pattern = fractions[index]
        # Depth offsets accumulated through a periodic coating can shift its
        # normalized Fourier coefficients by floating-point roundoff.
        rounded = np.round(pattern.view(np.float64), 12)
        rounded[rounded == 0.] = 0.
        first = first_by_pattern.setdefault(rounded.tobytes(), index)
        if first != index and np.max(np.abs(fractions[first] - pattern)) <= roundoff:
            repeated[first] = first
            repeated[index] = first
    return repeated


def solve_modal_rcwa(profile, mesh, energy_ev, grazing_deg, refractive_indices, *,
                     with_substrate_flux=False):
    """Workbench 1D modal RCWA, s/TE and p/TM, with a passive half-space.

    Depth is positive into the optic. The modal F and G matrices are the
    tangential field pair. Interfaces match both fields and propagate only
    decaying exponentials, including for evanescent orders. TM uses Li's
    Fourier factorization. For the half-space absorbed heat is 1 - sum(R).
    References: Li, JOSA A 13, 1870 (1996), DOI 10.1364/JOSAA.13.001870;
    JOSA A 13, 1024 (1996), DOI 10.1364/JOSAA.13.001024.
    """
    from scipy.linalg import eig, lu_factor, lu_solve, solve
    if not math.isfinite(energy_ev) or energy_ev<=0. or not 0.<grazing_deg<=90.:
        raise ValueError('RCWA requires positive photon energy and a grazing angle in (0,90] degrees.')
    eps = np.asarray(refractive_indices,dtype=complex)**2
    if eps.shape!=(len(mesh['materials']),) or np.any(np.abs(eps)<1.e-14) or not np.all(np.isfinite(eps)):
        raise ValueError('Invalid permittivity for the RCWA material stack.')
    orders = mesh['orders']
    zero = len(orders)//2
    k0 = 2.*math.pi*energy_ev/(_SR_HC*1.e9)
    alpha = math.radians(grazing_deg)
    shift = (_SR_HC*1.e9)/(energy_ev*profile.period_nm)*orders
    kx = math.cos(alpha)-shift
    # Avoid cancellation near grazing and at the zero order.
    q_vac2 = math.sin(alpha)**2 + shift*(2.*math.cos(alpha)-shift)
    q_vac = _heat_rcwa_forward_root(q_vac2)
    material_roots = _heat_rcwa_forward_root(q_vac2 + eps[:, None] - 1.)
    eye = np.eye(len(orders),dtype=complex)
    diagonal = np.diag_indices(len(orders))
    kx_diagonal = np.diag(kx)
    eps_coeff = np.einsum('smb,m->sb',mesh['fractions'],eps)
    inv_coeff = np.einsum('smb,m->sb',mesh['fractions'],1./eps)
    difference = mesh['difference']
    repeated = mesh.get('repeated_modes', {})
    layer_order = range(len(mesh['thickness_nm']) - 1, -1, -1)
    depth_scale = 1j * k0 * mesh['thickness_nm']
    reflected, entered = [], []

    for tm in (False,True):
        # A local mode depends on energy, angle and polarization. The
        # interface match below also depends on every layer underneath it.
        layer_modes = {}
        uniform_admittance = material_roots / eps[:, None] if tm else material_roots
        uniform_matrices = [np.diag(values) for values in uniform_admittance]
        bottom_admittance = uniform_admittance[mesh['substrate']]
        field, flux = eye, np.diag(bottom_admittance)
        substrate_amplitude = eye
        for index in layer_order:
            material = mesh['uniform_material'][index]
            if material>=0:
                q = material_roots[material]
                admittance = uniform_matrices[material]
                admittance_vector = uniform_admittance[material, :, None]
                inside = field
                lower_flux = admittance_vector * inside
            else:
                source = repeated.get(index)
                local_modes = layer_modes.get(source)
                if local_modes is None:
                    coefficient_row = index if source is None else source
                    epsilon = eps_coeff[coefficient_row][difference]
                    if tm:
                        inverse_epsilon = inv_coeff[coefficient_row][difference]
                        product = kx[:,None]*solve(epsilon,kx_diagonal,assume_a='gen',check_finite=False)
                        operator = solve(inverse_epsilon,eye-product,assume_a='gen',check_finite=False)
                    else:
                        operator = epsilon.copy()
                        operator[diagonal] -= kx*kx
                    eigenvalues,modes = eig(operator,check_finite=False)
                    q = _heat_rcwa_forward_root(eigenvalues)
                    admittance = modes*q
                    if tm:
                        admittance = inverse_epsilon@admittance
                    if source is None:
                        inside = solve(modes,field,assume_a='gen',check_finite=False)
                    else:
                        factor = lu_factor(modes, check_finite=False)
                        layer_modes[source] = (q, modes, admittance, factor)
                        inside = lu_solve(factor, field, check_finite=False)
                else:
                    q, modes, admittance, factor = local_modes
                    inside = lu_solve(factor, field, check_finite=False)
                lower_flux = admittance @ inside
            # F_bottom=F a and G_bottom=G a for the lower stack. Matching
            # the two fields yields c=(G + V W^-1 F)^-1 2V a_down.
            link = solve(flux+lower_flux,2.*admittance,assume_a='gen',check_finite=False)
            phase = np.exp(depth_scale[index]*q)
            bounce = (inside@link-eye)*phase[:,None]*phase[None,:]
            if material >= 0:
                field = eye + bounce
                flux = admittance_vector * (eye-bounce)
            else:
                field = modes@(eye+bounce)
                flux = admittance@(eye-bounce)
            if with_substrate_flux:
                substrate_amplitude = (substrate_amplitude@link)*phase
        incoming = np.zeros(len(orders),dtype=complex)
        incoming[zero] = 2.*q_vac[zero]
        link = solve(flux+q_vac[:,None]*field,incoming,assume_a='gen',check_finite=False)
        amplitudes = field@link
        amplitudes[zero] -= 1.
        eff = np.square(np.abs(amplitudes))*np.maximum(q_vac.real,0.)/q_vac[zero].real
        reflected.append(eff)
        if with_substrate_flux:
            t = substrate_amplitude@link
            entered.append(np.square(np.abs(t))*np.maximum(bottom_admittance.real,0.)/q_vac[zero].real)
    response = np.asarray(reflected)
    return (response,np.asarray(entered)) if with_substrate_flux else response
