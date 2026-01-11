import numpy as np
import pandas as pd

import numpy.typing as npt
from typing import Union, Literal

from .core import SpectrumModel, Transmission
from raven.model import Parameter
from numba import jit

from scipy.interpolate import interp1d
import astropy.units as u
from raven.utils import nu2wl, wl2nu, flux_nu2wl, flux_wl2nu

from os.path import join as pjoin
# from functools import lru_cache

from astropy.io import fits
from astropy import constants as const
from scipy.interpolate import CloughTocher2DInterpolator
from raven.env import RAVEN_ENV

def _calc_x_is_nu(self: SpectrumModel, p, nu: u.Quantity, *args, **kwargs) -> u.Quantity:
    wl = nu2wl(nu, u.cm)
    return self.calc_x_is_wl(p, wl, *args, **kwargs)

# Global cache for dust absorption efficiency interpolators
# Keys: dust composition types, Values: Scipy interpolator objects
DUST_QABS_INTERPOLATORS = {
    "Silicate": None,
    "Graphite": None,
    "SiC": None
}

# @lru_cache(maxsize=10)
def get_dust_qabs(comp: Literal['Silicate', 'Graphite', 'SiC']):
    """
    Retrieve or create an interpolator for dust absorption efficiency (Q_abs).
    
    This function caches interpolators for different dust compositions to avoid
    repeated file I/O and interpolator creation. It reads data from FITS files
    and creates a 2D interpolator for Q_abs as a function of wavelength and grain size.
    
    Parameters
    ----------
    comp : {'Silicate', 'Graphite', 'SiC'}
        Dust composition type
        
    Returns
    -------
    CloughTocher2DInterpolator
        2D interpolator for Q_abs(wavelength, grain_size)
    """
    interpolator = DUST_QABS_INTERPOLATORS.get(comp)

    if interpolator is not None:
        return interpolator

    # datafile = pjoin(DEFAULT_CACHE_DIR, 'dustdata.fits')
    model_dir = RAVEN_ENV.get('datapath') / 'models'
    datafile = model_dir / 'dustdata.fits'
    try:
        with fits.open(datafile) as hdul:
            data = hdul[comp].data
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Dust data file not found: {datafile}. "
            f"Ensure dustdata.fits is in {model_dir}"
        )

    data_wl = data['wl'] # um
    data_a = data['a'] # um
    data_qabs = data['Q_abs']


    # 检查是否为规则网格
    # wl_unique = np.unique(data_wl)
    # a_unique = np.unique(data_a)
    
    # if len(wl_unique) * len(a_unique) == len(data_wl):
    #     qabs_2d = data_qabs.reshape(len(wl_unique), len(a_unique))
    #     interpolator = RegularGridInterpolator(
    #         (wl_unique, a_unique),
    #         qabs_2d,
    #         method='linear',
    #         bounds_error=False,
    #         fill_value=np.nan
    #     )
    # else:
    #     interpolator = CloughTocher2DInterpolator(
    #         points=np.column_stack([data_wl, data_a]),
    #         values=data_qabs,
    #         fill_value=np.nan,
    #         rescale=True
    #     )
    
    interpolator = CloughTocher2DInterpolator(
        points=np.column_stack([data_wl, data_a]),
        values=data_qabs,
        fill_value=0.0,
        rescale=True
    )

    # Cache the interpolator
    DUST_QABS_INTERPOLATORS[comp] = interpolator
    return interpolator


def _convert_x_to_cm(x, xunit):
    if u.Unit.is_equivalent(xunit, u.AA): # wavelength
        wl_cm = x * u.cm.to(xunit)
    else: # frequency
        wl_cm = nu2wl(x*xunit, u.cm).value
    
    return wl_cm

def _convert_x_to_hz(x, xunit):
    if u.Unit.is_equivalent(xunit, u.AA): # wavelength
        nu_hz = wl2nu(x*xunit, u.Hz).value
    else: # frequency
        nu_hz = x * u.Hz.to(xunit)
    
    return nu_hz


class Spectrum(SpectrumModel):
    def __init__(
        self,
        wl: u.Quantity,
        flux: u.Quantity,
        name = 'spec[unknown]',
        scale: float = 1,
        unit: u.Unit = u.Jy,
        xunit: u.Unit = u.Hz
    ) -> None:
        assert len(wl) == len(flux), f"Wavelength ({len(wl)}) and flux ({len(flux)}) arrays must have same length."

        flux_unit = flux.unit
        if u.Unit.is_equivalent(flux_unit, u.Jy):
            nu = wl2nu(wl, u.Hz)
            flux = flux_nu2wl(flux, nu)
        
        flux = flux.to(u.Unit('erg s-1 cm-2 AA-1'))

        wl = wl.to_value(u.cm) # cm
        flux = flux.value # erg s-1 cm-2 AA-1

        sort_idx = np.argsort(wl)
        self._wl = wl[sort_idx]
        self._flux = flux[sort_idx]

        if not np.all(np.diff(self._wl) > 0):
            raise ValueError("Wavelength array must be strictly increasing.")
        
        self._interp = interp1d(
            self._wl,
            self._flux,
            kind='linear',
            bounds_error=False,
            fill_value=0.0,
            assume_sorted=True
        )

        self.scale = Parameter(name, 'scale', scale, frozen=True, min=1e-10)
        SpectrumModel.__init__(self, name, (self.scale,), unit, xunit)
    
    def calc_x_is_wl(self, p, wl: u.Quantity, *args, **kwargs):
        scale, = p

        wl_cm = wl.to_value(u.cm)
        flux = scale * self._interp(wl_cm) * u.Unit('erg s-1 cm-2 AA-1')

        return flux
    
    calc_x_is_nu = _calc_x_is_nu

    # def calc_x_is_nu(self, p, nu: u.Quantity, *args, **kwargs) -> u.Quantity:
    #     wl = nu2wl(nu, u.cm)
    #     return self.calc_x_is_wl(p, wl, *args, **kwargs)


class Blackbody(SpectrumModel):
    @staticmethod
    @jit(nopython=True)
    def planck_function(wl: Union[np.ndarray, float], temperature: float, scale: float) -> Union[np.ndarray, float]:
        """
        Calculate Planck blackbody radiation flux density.
        
        Parameters
        ----------
        wl : Union[np.ndarray, float]
            Wavelength array with cm
        temperature : float
            Blackbody temperature with Kelvin
        scale : float
            Scaling factor for the blackbody spectrum
            
        Returns
        -------
        Union[np.ndarray, float]
            wavelength based flux density with erg s-1 cm-2 cm-1
        """

        hck = 1.4387768775039338 # h*c/k_B [K cm]
        double_hc2 = 1.1910429723971884e-05 # 2*h*c*c [erg cm2 s-1]
        exponent = np.exp( hck / (temperature * wl) ) - 1
        flux = scale * double_hc2 / np.power(wl, 5) / exponent

        return flux
    
    def __init__(
        self,
        name = 'blackbody',
        T: float = 5000,
        scale: float = 1,
        unit: u.Unit = u.Jy,
        xunit: u.Unit = u.Hz
    ) -> None:
        self.T = Parameter(name, 'T', T, u.K, min = 1e-10)
        self.scale = Parameter(name, 'scale', scale, min = 1e-10)

        SpectrumModel.__init__(self, name, (self.T, self.scale), unit, xunit)
    
    def calc_x_is_nu(self, p, nu: u.Quantity, *args, **kwargs) -> u.Quantity:
        T, scale = p
        wl = nu2wl(nu, u.cm)

        flux = Blackbody.planck_function(wl.value, T, scale) * u.Unit('erg s-1 cm-2 cm-1')
        return flux


class ModifiedBlackbody(SpectrumModel):
    """
    Modified blackbody model with dust absorption efficiency.
    
    This model accounts for the wavelength-dependent absorption properties
    of dust grains by multiplying the blackbody spectrum with Q_abs(\\lambda, a).
    """

    def __init__(
        self,
        name = 'ModifiedBB',
        T: float = 500,
        a: float = 0.2,
        scale: float = 1,
        dust_type: Literal['Silicate', 'Graphite', 'SiC'] = 'Graphite',
        unit: u.Unit = u.Jy,
        xunit: u.Unit = u.Hz
    ):
        """
        Initialize modified blackbody model.
        
        Parameters
        ----------
        temperature : astropy.Quantity
            Dust temperature
        norm : float
            Normalization factor
        a : astropy.Quantity
            Grain size (converted to microns)
        dust_type : {'Silicate', 'Graphite', 'SiC'}
            Dust composition type
        unit : astropy.Unit, optional
            Output units for the flux
        """

        self.T = Parameter(name, 'T', T, u.K, min = 1e-10)
        self.a = Parameter(name, 'a', a, u.um, min = 1e-10, max=5)
        self.scale = Parameter(name, 'scale', scale, min = 1e-30)

        SpectrumModel.__init__(self, f"{name}({dust_type[:3]})", (self.T, self.a, self.scale), unit, xunit)

        self.dust_type = dust_type

        self._interp = get_dust_qabs(dust_type)

    def calc_x_is_wl(self, p, wl: u.Quantity, *args, **kwargs) -> u.Quantity:
        T, a_um, scale = p

        wl_cm = wl.to_value(u.cm)
        wl_um =  wl.to_value(u.um)
        flux = Blackbody.planck_function(wl_cm, T, scale) * u.Unit('erg s-1 cm-2 cm-1')
        qabs = self._interp((wl_um, a_um))

        return flux * qabs
    
    calc_x_is_nu = _calc_x_is_nu

    def qabs(self, wl: u.Quantity) -> float:
        wl_um = wl.to_value(u.um)
        a_um = self.a.value
        return self._interp((wl_um, a_um))
    

class GaussianAbsorption(Transmission):
    @staticmethod
    @jit(nopython=True)
    def tau_func(wl: Union[np.ndarray, float], center: float, sigma: float, ampl: float):
        return ampl * np.exp(-(wl - center)**2 / (2 * sigma**2))
    
    def __init__(
        self,
        name = 'gabs',
        center: float = 1e15,
        width: float = 5e13,
        tau: float = 0.0,
        xunit: u.Unit = u.Hz
    ):
        self.center = Parameter(name, 'center', center, u.Hz, min = 1e-10)
        self.width = Parameter(name, 'width', width, u.Hz, min = 1e-10)
        self.tau = Parameter(name, 'tau', tau, min = 0.0)

        Transmission.__init__(self, name, (self.center, self.width, self.tau), xunit)
    
    def eval(self, p, *args, **kwargs):
        par1, par2, par3 = p # center, width, tau
        x = args[0]

        # Convert the unit of x to `Hz`
        nu_hz = _convert_x_to_hz(x, self.xunit)

        return np.exp(
            -(par3 / np.sqrt(2*np.pi) / par2) * np.exp(
                -0.5 * ((nu_hz - par1)/par2)**2
            )
        )


class Powerlaw(SpectrumModel):
    def __init__(
        self,
        name = 'powerlaw',
        index: float = 0,
        scale: float = 1,
        x0: float = 1,
        unit: u.Unit = u.Jy,
        xunit: u.Unit = u.Hz):

        self.index = Parameter(name, 'index', index)
        self.scale = Parameter(name, 'scale', scale, unit=unit)
        self.x0 = Parameter(name, 'x0', x0, unit=xunit, frozen=True)

        SpectrumModel.__init__(self, name, (self.index, self.scale, self.x0), unit, xunit)

    def _evaluate_raw(self, wl: u.Quantity, **kwargs) -> u.Quantity:
        x = (wl/self.wl0).to_value(u.dimensionless_unscaled)
        flux = self.norm * x ** (self.alpha)
        
        return flux
    
    def calc_x_is_wl(self, p, wl: u.Quantity, *args, **kwargs):
        index, scale, x0 = p

        x = wl.value / x0
        flux = scale * x**index

        return flux * self.unit
    
    calc_x_is_nu = _calc_x_is_nu


class Assef2010AGN(SpectrumModel):
    TEMP_AGN = None

    def __init__(
        self,
        name = 'Assef2010AGN',
        scale: float = 1.0,
        unit: u.Unit = u.Jy,
        xunit: u.Unit = u.Hz
    ):
        if Assef2010AGN.TEMP_AGN is None:
            print('Loading Assef2010AGN model data...')
            model_dir = RAVEN_ENV.get('datapath') / 'models'
            datafile = model_dir / 'Assef2010.txt'
            temp = pd.read_csv(datafile)

            wl = temp.wavelength.to_numpy()
            flux = temp['AGN'].to_numpy() * 0.03

            Assef2010AGN.TEMP_AGN = interp1d(wl, flux, kind='linear', bounds_error=False)
            print('Completed.')

        self.scale = Parameter(name, 'scale', scale, unit=unit, min=0)

        SpectrumModel.__init__(self, name, (self.scale,), unit, xunit)
    
    def calc_x_is_wl(self, p, wl: u.Quantity, *args, **kwargs):
        scale, = p

        wl_um = wl.to_value(u.um)
        flux = scale * Assef2010AGN.TEMP_AGN(wl_um) * u.Jy

        return flux
    
    calc_x_is_nu = _calc_x_is_nu


class Assef2010(SpectrumModel):
    TEMP_GAL_DICT = {}

    def __init__(
        self,
        name = 'Assef2010',
        scale: float = 1.0,
        galaxy_type: str = 'Sbc',
        unit: u.Unit = u.Jy,
        xunit: u.Unit = u.Hz
    ):
        if len(Assef2010.TEMP_GAL_DICT) == 0:
            print('Loading Assef2010 model data...')
            model_dir = RAVEN_ENV.get('datapath') / 'models'
            datafile = model_dir / 'Assef2010.txt'
            temp = pd.read_csv(datafile)
            wl = temp.wavelength.to_numpy()
            
            Assef2010.TEMP_GAL_DICT.update(
                {
                    "Sbc": interp1d(wl, temp["Sbc"] * 1e-6,  kind='linear', bounds_error=False),
                    "E":   interp1d(wl, temp["E"]   * 6e-6,  kind='linear', bounds_error=False),
                    "Im":  interp1d(wl, temp["Im"]  * 45e-6, kind='linear', bounds_error=False)
                }
            )
            print('Completed.')


        self.scale = Parameter(name, 'scale', scale, unit=unit, min=0)
        self._galaxy_type = galaxy_type
        self._interp = Assef2010.TEMP_GAL_DICT.get(galaxy_type)

        SpectrumModel.__init__(self, name, (self.scale,), unit, xunit)


    @property
    def galaxy_type(self):
        return self._galaxy_type

    @galaxy_type.setter
    def galaxy_type(self, value):
        self._interp = Assef2010.TEMP_GAL_DICT.get(value)
        self._galaxy_type = value
    
    def calc_x_is_wl(self, p, wl: u.Quantity, *args, **kwargs):
        scale, = p

        wl_um = wl.to_value(u.um)
        flux = scale * self._interp(wl_um) * u.Jy

        return flux
    
    calc_x_is_nu = _calc_x_is_nu


class FeltreDisk(SpectrumModel):
    def __init__(
        self,
        name = 'feltre2012',
        scale: float = 1.0,
        unit = u.Jy,
        xunit = u.Hz
    ):
        self.scale = Parameter(name, 'scale', scale, unit=u.Unit('erg s-1 cm-2 AA-1'), min=0.0)

        SpectrumModel.__init__(self, name, (self.scale,), unit, xunit)
    
    def calc_x_is_wl(self, p, wl: u.Quantity, *args, **kwargs) -> u.Quantity:
        scale, = p
        wl_nm = wl.to_value(u.nm)

        # flux = 0.0

        # if 8 <= wl_nm < 50:
        #     flux = wl_nm
        # elif 50 <= wl_nm < 125:
        #     flux = wl_nm ** (-0.2)
        # elif 125 <= wl_nm < 1e4:
        #     flux = wl_nm ** (-1.5)
        # elif wl_nm >= 1e4:
        #     flux = wl_nm ** (-4)

        # return scale * flux * self.unit
        conditions = [
            (8 <= wl_nm) & (wl_nm < 50),
            (50 <= wl_nm) & (wl_nm < 125),
            (125 <= wl_nm) & (wl_nm < 1e4),
            (wl_nm >= 1e4)
        ]

        A1 = 1
        A2 = A1 * 50**(2-0.8)
        A3 = A2 * 125**(0.8+0.5)
        A4 = A3 * 10**10
        
        choices = [
            A1 * wl_nm,
            A2 * wl_nm ** (-0.2),
            A3 * wl_nm ** (-1.5),
            A4 * wl_nm ** (-4)
        ]
        
        flux = np.select(conditions, choices, default=0.0)
        
        return scale * flux * u.Unit('erg s-1 cm-2 AA-1')
    
    calc_x_is_nu = _calc_x_is_nu

# class DiskBlackbody(SpectrumModel):
#     def __init__(self, name, params, unit = u.Jy, xunit = u.Hz):
#         super().__init__(name, params, unit, xunit)

# class 

class SSDisk(SpectrumModel):
    def __init__(
        self,
        name = 'ssdisk',
        R_in: float = 6.0, # unit: Rg
        R_out: float = 200.0, # unit: Rg
        T_in: float = 5e4,
        mass: float = 5e7,
        scale: float = 1.0, # scale = 2 pi cosi * (Rg/D)^2
        unit: u.Unit = u.Jy,
        xunit: u.Unit = u.Hz
    ):
        self.R_in = Parameter(name, 'R_in', R_in, min=0.0, frozen=True)
        self.R_out = Parameter(name, 'R_out', R_out, min=0.0, frozen=True)
        self.T_in = Parameter(name, 'T_in', T_in, u.K, min=0.0)
        self.mass = Parameter(name, 'mass', mass, u.Msun, frozen=True)
        self.scale = Parameter(name, 'scale', scale, min=0.0)

        # self.R_g = Parameter(name, 'R_g', 1.0, u.au, min=0)
        # self.R_g << const.G * mass / const.c**2

        SpectrumModel.__init__(self, name, (R_in, R_out, T_in, mass, scale), unit, xunit)

        self._R_g = const.G * mass / const.c**2 << u.au
        
    # @mass.setter
    # def mass(self, value):
    #     self._mass = value
    #     self._R_g = const.G * value / const.c**2 << u.au

    # @property
    # def R_g(self):
    #     return self._R_g
    
    # def temperature_profile(self, radius: float) -> u.Quantity:
    #     return self.T_in * (radius / self.R_in)**(-3/4)
    
    # def integrand(self, radius: float, wl: u.Quantity) -> u.Quantity:
    #     T = self.temperature_profile(radius)
    #     B_wl = Blackbody.planck_function(wl, T, 1)
    #     B_nu = flux_wl2nu(B_wl, wl, unit=u.Jy)

    #     return radius * B_nu
    
    # def _evaluate_raw(self, wl: u.Quantity, **kwargs) -> u.Quantity:
    #     R_grid = np.linspace(self.R_in, self.R_out, 50)
    #     dr = R_grid[1] - R_grid[0]

    #     results = []
        
    #     temp_unit = None
    #     for r in R_grid:
    #         T = self.temperature_profile(r)
    #         B_wl = planck_function(wl, T, 1)

    #         if temp_unit is None:
    #             temp_unit = B_wl.unit

    #         # B_nu = flux_lamb2nu(B_wl, wl, unit=u.Jy)
    #         results.append(r * B_wl.value)
        
    #     integrate = np.sum(results, axis=0) * dr * temp_unit
        
    #     flux_wl_based = integrate * self.norm
    #     return flux_wl2nu(flux_wl_based, wl, u.Jy)



class EmissionLine(SpectrumModel):
    def __init__(self, name = 'eline', sigma: float = 1.0, center: float = 0.0, ampl: float = 1.0):
        ...
    
    @property
    def fwhm(self) -> float:
        ...

    @property
    def area(self) -> float:
        ...
    
    @property
    def velocity(self) -> float:
        ...


# class N2HLines(CompositeModel):
#     frequencies = np.array([
#         93171.6157,
#         93171.9106,
#         93172.0477,

#         93173.4734,
#         93173.7699, # <<<---- the default reference emission line ---->>>
#         93173.9640,

#         93176.2595
#     ]) * u.MHz

#     intensities = np.array([
#         3.85325,
#         2.98693 + 16.27889,
#         5.88334 + 1.38046 + 4.2956,

#         16.27835 + 2.98683,
#         26.97166,
#         3.61664 + 7.48869 + 0.45468,

#         2.05961 + 2.69082 + 6.80902
#     ])

#     def __init__(self, name = 'N2H', sigma: float = 1.0, mu: float = 0.0, ampl: float = 1.0, ref_line_idx: int = 4):
#         self.sigma = Parameter(name, 'sigma', sigma, min=tinyval)
#         self.mu = Parameter(name, 'mu', mu)
#         self.ampl = Parameter(name, 'ampl', ampl)
#         super().__init__(name, (self.sigma, self.mu, self.ampl))

#         freq = N2HLines.frequencies
#         ref_intensities = N2HLines.intensities / N2HLines.intensities[ref_line_idx]
#         delta_velocities = (freq[ref_line_idx] - freq)/freq[ref_line_idx] * const.c << u.Unit('km/s')
#         delta_velocities = delta_velocities.value

#         lines: list[Gauss1D] = []
#         for i in range(len(freq)):
#             name = f'line{i+1}'
#             line = Gauss1D(name)
#             lines.append(line)
        
#         ref_line = lines[ref_line_idx]
#         ref_line.mu.value = mu
#         ref_line.ampl.value = ampl
#         ref_line.sigma.value = sigma
#         ref_line.ampl.min = 0.0
#         ref_line.mu.min = 70
#         ref_line.mu.max = 80
#         # ref_line.ampl.max = 0.45
#         for line, dv, intensity in zip(lines, delta_velocities, ref_intensities):
#             if line == ref_line:
#                 continue

#             line.mu << ref_line.mu + dv
#             line.sigma << ref_line.sigma
#             line.ampl << intensity * ref_line.ampl
            
        
#         model = lines[0]
#         for line in lines[1:]:
#             model += line

#     @property
#     def refline(self):
#         return self.lines
    
#     def eval(self, p, *args, **kwargs):
#         sigma, mu, ampl = p
#         x = args[0]

#         return ampl * np.exp(- (x - mu)**2 / (2 * sigma**2))