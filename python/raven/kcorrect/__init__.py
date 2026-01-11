__all__ = ["kcorrect"]

import numpy as np
from ..astrofilter import AstroFilter
# from .._models import FluxModel
from raven.spectrum import SpectrumModel
from astropy import units as u

def kcorrect(spectrum: SpectrumModel, astro_filter: AstroFilter, redshift: float):
    """
    m_{obs} = m_{rest} + **K**

    K is the K-correction of spectrum.
    """
    assert redshift >= 0.0, "redshift must be larger than zero."
    
    data = astro_filter.get_transmission_data()
    # wl = data[0] * u.cm
    # d_wl = data[1] * u.cm
    # transmission = data[2] / u.cm

    wl = data[0] # cm
    d_wl = data[1] # cm
    transmission = data[2] # cm-1

    xunit = u.cm
    yunit = u.Jy # u.erg/u.cm/u.cm/u.s/u.AA

    flux_spec = spectrum(wl, xunit=xunit, unit=yunit)
    flux_wl_based = np.sum(transmission * flux_spec * d_wl)

    zflux_spec = spectrum(wl*(1+redshift), xunit=xunit, unit=yunit)
    zflux_wl_based = np.sum(transmission * zflux_spec * d_wl)

    return -2.5 * np.log10(
        flux_wl_based / zflux_wl_based / (1+redshift)
    )

