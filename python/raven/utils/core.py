import numpy as np
from typing import  Any

from astropy import units as u
from astropy.units import Quantity
from astropy import constants as const
from astropy.coordinates import SkyCoord

import dustmaps
from dustmaps.config import config as dmconfig
from dustmaps.sfd import SFDQuery
from dust_extinction.parameter_averages import G23
from raven.env import RAVEN_ENV

import os

DEFAULT_UNIT_FLUX_WAVELENGTH = u.Unit('erg s-1 cm-2 AA-1')
DEFAULT_UNIT_FLUX_FREQUENCE = u.Jy
DEFAULT_UNIT_WAVELENGTH = u.AA
DEFAULT_UNIT_FREQUENCE = u.Hz

def mag2flux(mag: float, zero_point: Quantity) -> Quantity:
    flux = zero_point / (10**(0.4*mag))
    return flux


def flux2mag(flux: Quantity, zero_point: Quantity) -> float:
    mag = 2.5 * np.log10(zero_point/flux)
    return mag.to_value(u.dimensionless_unscaled)


def wl2nu(
    wavelength: Quantity,
    unit: Any = DEFAULT_UNIT_FREQUENCE
) -> Quantity:
    return (const.c / wavelength).to(unit)


def nu2wl(
    frequence: Quantity,
    unit: Any = DEFAULT_UNIT_WAVELENGTH
) -> Quantity:
    return (const.c / frequence).to(unit)

# def nu2velocity(frequence: Quantity) -> Quantity:
#     ...


def flux_wl2nu(
    flux_lamb: Quantity,
    wavelength: Quantity,
    unit: Any = DEFAULT_UNIT_FLUX_FREQUENCE
) -> Quantity:
    flux_nu: Quantity = wavelength * wavelength / const.c * flux_lamb
    return flux_nu.to(unit)


def flux_nu2wl(
    flux_nu: Quantity,
    frequence: Quantity,
    unit: Any = DEFAULT_UNIT_FLUX_WAVELENGTH
) -> Quantity:
    flux_lamb: Quantity = frequence * frequence / const.c * flux_nu
    return flux_lamb.to(unit)


AV_CACHE = ...

def extcorrect(wl: u.Quantity, coord: SkyCoord, Rv: float = 2.74, fetch: bool = False):
    data_dir = RAVEN_ENV.get('datapath') / 'dustmaps'
    if not data_dir.exists():
        os.makedirs(data_dir)

    dmconfig['data_dir'] = str(data_dir)

    if fetch:
        print('Fetching SFD dust map...')
        dustmaps.sfd.fetch()

    extmod = G23(Rv=Rv)
    sfd = SFDQuery()
    Av = Rv * sfd(coord)

    return extmod(wl) * Av
    


