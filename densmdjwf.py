import xarray as _xr
import numpy as _np
import copy as _copy

def densmdjwf(s, t, p):
    """
    Density of Sea Water using McDougall et al. 2003 (JAOT 20)
    polynomial (Gibbs Potential) [McJa03]_.
    mdjwf.py:
    `<https://github.com/\
    MITgcm/MITgcm/blob/master/utils/python/MITgcmutils/MITgcmutils/mdjwf.py>`_

    Parameters
    ----------
    s: xarray.DatArray, array-like
        salinity [psu (PSS-78)]
    t: xarray.DatArray, array-like
        potential temperature [degree C (IPTS-68)]
    p: xarray.DatArray, array-like
        pressure [dbar]
        (p may have dims 1x1, mx1, 1xn or mxn for S(mxn))

    Returns
    -------
    rho: xarray.DatArray, array-like
        density  [kg/m^3]

    References
    ----------
    .. [McJa03]
        McDougall, T.J., D.R. Jackett, D.G. Wright, and R. Feistel, 2003:\
        Accurate and Computationally Efficient Algorithms for\
        Potential Temperature and Density of Seawater.\
        J. Atmos. Oceanic Technol., 20, 730–741,\
        https://doi.org/10.1175/1520-0426(2003)20<730:AACEAF>2.0.CO;2
    """

    # make sure arguments are floating point
    for var in [s, t, p]:
        if isinstance(var, _xr.DataArray):
            var = var.astype("float")
        else:
            var = _np.asarray(var)

    # coefficients nonlinear equation of state in pressure coordinates for
    eosMDJWFnum = [
        7.35212840e00,
        -5.45928211e-02,
        3.98476704e-04,
        2.96938239e00,
        -7.23268813e-03,
        2.12382341e-03,
        1.04004591e-02,
        1.03970529e-07,
        5.18761880e-06,
        -3.24041825e-08,
        -1.23869360e-11,
        9.99843699e02,
    ]

    eosMDJWFden = [
        7.28606739e-03,
        -4.60835542e-05,
        3.68390573e-07,
        1.80809186e-10,
        2.14691708e-03,
        -9.27062484e-06,
        -1.78343643e-10,
        4.76534122e-06,
        1.63410736e-09,
        5.30848875e-06,
        -3.03175128e-16,
        -1.27934137e-17,
        1.00000000e00,
    ]

    p1 = _copy.copy(p)
    t1 = _copy.copy(t)
    t2 = t * t
    s1 = _copy.copy(s)
    sp5 = _np.sqrt(s1)
    p1t1 = p1 * t1

    num = (
        eosMDJWFnum[11]
        + t1 * (eosMDJWFnum[0] + t1 * (eosMDJWFnum[1] + eosMDJWFnum[2] * t1))
        + s1 * (eosMDJWFnum[3] + eosMDJWFnum[4] * t1 + eosMDJWFnum[5] * s1)
        + p1
        * (
            eosMDJWFnum[6]
            + eosMDJWFnum[7] * t2
            + eosMDJWFnum[8] * s1
            + p1 * (eosMDJWFnum[9] + eosMDJWFnum[10] * t2)
        )
    )

    den = (
        eosMDJWFden[12]
        + t1
        * (
            eosMDJWFden[0]
            + t1 * (eosMDJWFden[1] + t1 * (eosMDJWFden[2] + t1 * eosMDJWFden[3]))
        )
        + s1
        * (
            eosMDJWFden[4]
            + t1 * (eosMDJWFden[5] + eosMDJWFden[6] * t2)
            + sp5 * (eosMDJWFden[7] + eosMDJWFden[8] * t2)
        )
        + p1 * (eosMDJWFden[9] + p1t1 * (eosMDJWFden[10] * t2 + eosMDJWFden[11] * p1))
    )

    epsln = 0
    denom = 1.0 / (epsln + den)
    rho = num * denom

    return rho

