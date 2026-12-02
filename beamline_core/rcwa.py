"""Modal solver for diffraction by a one-dimensional grating."""
import math

import numpy as np

from .source_physics import _SR_HC


def _heat_rcwa_forward_root(value):
    root = np.sqrt(np.asarray(value,dtype=complex))
    nearly_real = np.abs(root.imag)<=2.e-14
    return np.where(nearly_real,np.abs(root.real)+0j,np.where(root.imag<0.,-root,root))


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
    from scipy.linalg import eig, solve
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
    q_sub = _heat_rcwa_forward_root(q_vac2+eps[mesh['substrate']]-1.)
    eye = np.eye(len(orders),dtype=complex)
    diagonal = np.diag_indices(len(orders))
    kx_diagonal = np.diag(kx)
    eps_coeff = np.einsum('smb,m->sb',mesh['fractions'],eps)
    inv_coeff = np.einsum('smb,m->sb',mesh['fractions'],1./eps)
    difference = mesh['difference']
    reflected, entered = [], []

    for tm in (False,True):
        bottom_admittance = q_sub/eps[mesh['substrate']] if tm else q_sub
        field, flux = eye, np.diag(bottom_admittance)
        substrate_amplitude = eye
        for index in range(len(mesh['thickness_nm'])-1,-1,-1):
            material = mesh['uniform_material'][index]
            if material>=0:
                q = _heat_rcwa_forward_root(q_vac2+eps[material]-1.)
                modes = eye
                admittance = np.diag(q/eps[material] if tm else q)
                inside = field
            else:
                epsilon = eps_coeff[index][difference]
                if tm:
                    inverse_epsilon = inv_coeff[index][difference]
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
                inside = solve(modes,field,assume_a='gen',check_finite=False)
            # F_bottom=F a and G_bottom=G a for the lower stack. Matching
            # the two fields yields c=(G + V W^-1 F)^-1 2V a_down.
            link = solve(flux+admittance@inside,2.*admittance,assume_a='gen',check_finite=False)
            phase = np.exp((1j*k0*mesh['thickness_nm'][index])*q)
            bounce = (inside@link-eye)*phase[:,None]*phase[None,:]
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
