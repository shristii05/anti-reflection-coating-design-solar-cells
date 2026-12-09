
import numpy as np


def fresnel_reflectance(n0, ns):
    """
    Reflectance at a direct interface between two materials
    at normal incidence.
    """
    r = (n0 - ns) / (n0 + ns)
    return abs(r) ** 2


def tmm_reflectance(wavelength_nm, n0, n_layer, thickness_nm, n_substrate):
    """
    Calculate normal-incidence reflectance of:

        Ambient -> Single coating layer -> Substrate

    Parameters
    ----------
    wavelength_nm : float
        Wavelength in nanometres.
    n0 : complex or float
        Refractive index of ambient (usually air = 1.0).
    n_layer : complex or float
        Refractive index of coating.
    thickness_nm : float
        Physical coating thickness in nanometres.
    n_substrate : complex or float
        Refractive index of substrate.

    Returns
    -------
    float
        Reflectance between 0 and 1.
    """
    if wavelength_nm <= 0:
        raise ValueError("Wavelength must be positive.")

    if thickness_nm < 0:
        raise ValueError("Thickness cannot be negative.")

    # Optical phase thickness of the coating
    delta = 2 * np.pi * n_layer * thickness_nm / wavelength_nm

    # Characteristic matrix of the coating
    m11 = np.cos(delta)
    m12 = -1j * np.sin(delta) / n_layer
    m21 = -1j * n_layer * np.sin(delta)
    m22 = np.cos(delta)

    # Effective optical admittance
    numerator = (
        n0 * m11
        + n0 * n_substrate * m12
        - m21
        - n_substrate * m22
    )

    denominator = (
        n0 * m11
        + n0 * n_substrate * m12
        + m21
        + n_substrate * m22
    )

    r = numerator / denominator

    return float(abs(r) ** 2)



def tmm_multilayer_reflectance(
    wavelength_nm,
    n0,
    layers,
    n_substrate
):
    """
    Calculate normal-incidence reflectance for
    multiple coating layers.

    layers must be supplied in order from air
    towards the substrate.

    Each layer is a tuple:
        (complex_refractive_index, thickness_nm)
    """

    if wavelength_nm <= 0:
        raise ValueError("Wavelength must be positive.")

    # Start with identity matrix
    M = np.identity(2, dtype=complex)

    for n_layer, thickness_nm in layers:

        if thickness_nm < 0:
            raise ValueError("Thickness cannot be negative.")

        delta = (
            2 * np.pi * n_layer
            * thickness_nm / wavelength_nm
        )

        layer_matrix = np.array([
            [
                np.cos(delta),
                -1j * np.sin(delta) / n_layer
            ],
            [
                -1j * n_layer * np.sin(delta),
                np.cos(delta)
            ]
        ], dtype=complex)

        M = M @ layer_matrix

    numerator = (
        n0 * M[0, 0]
        + n0 * n_substrate * M[0, 1]
        - M[1, 0]
        - n_substrate * M[1, 1]
    )

    denominator = (
        n0 * M[0, 0]
        + n0 * n_substrate * M[0, 1]
        + M[1, 0]
        + n_substrate * M[1, 1]
    )

    r = numerator / denominator

    return float(abs(r) ** 2)
