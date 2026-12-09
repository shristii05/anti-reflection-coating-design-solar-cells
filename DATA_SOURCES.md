# Data source register

| Project variable | Dataset | Record / field | Units | Notes |
|---|---|---|---|---|
| Solar spectral irradiance | ASTM G173-03 from NLR | Global 37° Tilt | wavelength nm; irradiance W m-2 nm-1 | AM1.5G reference spectrum |
| Silicon substrate | Refractiveindex.info | Si / Green-2008 | wavelength µm in source; n,k dimensionless | Intrinsic Si, 300 K, 0.25–1.45 µm |
| Silica coating | Refractiveindex.info | SiO2 / Malitson | wavelength µm in source; n | Fused silica, 20 °C; formula record |
| MgF2 coating | Refractiveindex.info | MgF2 / Dodge-o | wavelength µm in source; ordinary ray | Uniaxial material; orientation assumptions must be stated |
| Silicon nitride coating | Refractiveindex.info | Si3N4 / Luke | verify downloaded record | Film-specific optical constants may vary by deposition |

Do not combine datasets outside their valid wavelength ranges. Do not replace missing k values with invented values. If a record provides n only, k=0 is an approximation that must be stated and justified for a transparent dielectric in the selected band.
