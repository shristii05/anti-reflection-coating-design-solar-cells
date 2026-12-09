
import numpy as np

from tmm import (
    fresnel_reflectance,
    tmm_reflectance,
    tmm_multilayer_reflectance
)

# Test 1: Zero-thickness coating must equal bare-interface Fresnel reflectance

n0 = 1.0
n_substrate = 3.5 + 0.5j
wavelength = 600

R_fresnel = fresnel_reflectance(n0, n_substrate)

R_zero = tmm_reflectance(
    wavelength,
    n0,
    1.38,
    0,
    n_substrate
)

print("TEST 1: Zero thickness")
print("Fresnel:", R_fresnel)
print("TMM:", R_zero)
assert np.isclose(R_fresnel, R_zero, atol=1e-10)


# Test 2: Single-layer TMM and multilayer TMM must agree

thickness = 108.7
n_layer = 1.38

R_single = tmm_reflectance(
    wavelength,
    n0,
    n_layer,
    thickness,
    n_substrate
)

R_multi = tmm_multilayer_reflectance(
    wavelength,
    n0,
    [(n_layer, thickness)],
    n_substrate
)

print("\nTEST 2: Single-layer vs multilayer")
print("Single-layer:", R_single)
print("Multilayer:", R_multi)
assert np.isclose(R_single, R_multi, atol=1e-10)


# Test 3: Reflectance must be physically bounded for these passive materials

assert 0 <= R_single <= 1

print("\nTEST 3: Reflectance bounds")
print("Reflectance:", R_single)


print("\nAll TMM validation tests passed!")
