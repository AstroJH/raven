from abc import abstractmethod
from typing import Sequence, Tuple, Union

from raven.model import Model, DimensionalModel, DimensionlessModel, Parameter
from raven.utils import flux_nu2wl, flux_wl2nu, nu2wl, wl2nu

import astropy.units as u


WAVELENGTH_BASED = u.Unit('erg s-1 cm-2 AA-1')
FREQUENCY_BASED = u.Unit('Jy')

FLUX_DENSITY_TYPES = {
    'wavelength': WAVELENGTH_BASED.physical_type,
    'frequency': FREQUENCY_BASED.physical_type
}


def _check_unit_type(unit: u.Unit):
    if unit.physical_type not in FLUX_DENSITY_TYPES.values():
        raise ValueError(
            f"Unit of spectrum ({unit}) is not valid. "
            f"Expected physical types: {list(FLUX_DENSITY_TYPES.keys())}"
        )


def _check_xunit_type(xunit: u.Unit):
    if not u.Unit.is_equivalent(xunit, u.cm) and not u.Unit.is_equivalent(xunit, u.Hz):
        raise ValueError(
            f"Unit of x ({xunit}) is not valid. "
            f"Expected physical types: wavelength or frequency"
        )


class SpectrumModel(DimensionalModel):

    def __init__(
        self,
        name: str,
        params: Sequence[Parameter],
        unit: u.Unit = u.Jy,
        xunit: u.Unit = u.Hz
    ) -> None:
        
        _check_unit_type(unit)
        _check_xunit_type(xunit)

        Model.__init__(self, name, params, unit, xunit)
    
    @DimensionalModel.unit.setter
    def unit(self, val: u.Unit) -> None:
        _check_unit_type(val)
        self._unit = val

    @DimensionalModel.xunit.setter
    def xunit(self, val: u.Unit) -> None:
        _check_xunit_type(val)
        self._xunit = val
    
    @abstractmethod
    def calc_x_is_nu(self, p, nu: u.Quantity, *args, **kwargs) -> u.Quantity:
        pass

    # @abstractmethod
    def calc_x_is_wl(self, p, wl: u.Quantity, *args, **kwargs) -> u.Quantity:
        nu = wl2nu(wl, u.Hz)
        return self.calc_x_is_nu(p, nu, *args, **kwargs)
    
    def eval(self, p, *args, **kwargs) -> float:
        unit = kwargs.pop('unit', self.unit)
        xunit = kwargs.pop('xunit', self.xunit)

        x = args[0]

        if u.Unit.is_equivalent(xunit, u.AA): # wavelength
            wl = x * xunit
            nu = wl2nu(wl)
            flux = self.calc_x_is_wl(p, wl, *args[1:], **kwargs)

        elif u.Unit.is_equivalent(xunit, u.Hz): # frequency
            nu = x * xunit
            wl = nu2wl(nu)
            flux = self.calc_x_is_nu(p, nu, *args[1:], **kwargs)
        else:
            raise u.UnitConversionError(f"{xunit} is not supported.")
        
        flux_unit = flux.unit
        
        if u.Unit.is_equivalent(flux_unit, unit):
            flux = flux.to(unit)
        elif u.Unit.is_equivalent(flux_unit, u.Jy): # frequency based
            flux = flux_nu2wl(flux, nu, unit)
        elif u.Unit.is_equivalent(flux_unit, u.Unit('erg cm-2 s-1 AA-1')): # wavelength based
            flux = flux_wl2nu(flux, wl, unit)
        else:
            raise u.UnitConversionError(f"{flux_unit} is not an unit of flux density.")
        

        return flux.value


class Transmission(DimensionlessModel):
    def __init__(
        self,
        name: str,
        params: Sequence[Parameter],
        xunit: u.Unit = u.Hz
    ) -> None:
        _check_xunit_type(xunit)

        DimensionlessModel.__init__(self, name, params, xunit)

    @DimensionlessModel.xunit.setter
    def xunit(self, val: u.Unit) -> None:
        _check_xunit_type(val)
        self._xunit = val


class CompositeSpectrumModel(SpectrumModel):
    ...