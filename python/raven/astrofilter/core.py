from typing import Tuple, Dict, Optional, List, Union

import os
from io import StringIO

from os.path import join as pjoin
from pathlib import Path

import pickle
import traceback
from functools import lru_cache

import numpy as np
import pandas as pd
import requests
from scipy.interpolate import interp1d

from astropy import units as u
from astropy.units import Quantity
from astropy.io import votable

from raven.spectrum import SpectrumModel, Spectrum
from raven.utils import flux_wl2nu
from raven.env import RAVEN_ENV

# SVO2 service URLs
URL_SVO2 = "http://svo2.cab.inta-csic.es"
URL_SVO2_FPS = pjoin(URL_SVO2, "theory", "fps", "fps.php")
URL_SVO2_VEGA = pjoin(URL_SVO2, "theory", "fps", "morefiles", "vega.dat")
URL_SVO2_SUN = pjoin(URL_SVO2, "theory", "fps", "morefiles", "sun.dat")


def get_spectrum_from_svo(url: str) -> Tuple[Quantity, Quantity]:
    """
    Retrieve a spectrum from the Spanish Virtual Observatory (SVO) service.

    Parameters
    ----------
    url: URL to the spectrum data file on SVO service.

    Returns
    -------
    Tuple containing
        - wavelength array in centimeters (cm)
        - flux array in frequency units (Jansky, Jy)

    Raises
    ------
    ValueError: If the HTTP request fails or data cannot be parsed.
    requests.RequestException: For network-related errors.

    Example
    -------
    >>> wl, flux = get_spectrum_from_svo(URL_SVO2_VEGA)
    """
    try:
        resp = requests.get(url)
        resp.raise_for_status()
    except requests.RequestException as e:
        raise ValueError(f"Failed to fetch spectrum from {url}: {str(e)}") from e

    try:
        # Parse the spectrum data (space-separated values)
        spec = pd.read_csv(
            StringIO(resp.content.decode('utf-8')),
            delimiter="\\s+",
            header=0,
            names=["wavelength", "flux"]
        )
    except Exception as e:
        raise ValueError(f"Failed to parse spectrum data from {url}: {str(e)}") from e

    # Convert wavelength from Angstrom to centimeters
    wl = spec["wavelength"].to_numpy() * u.AA
    wl = wl.to(u.cm)

    # Convert flux from wavelength-based to frequency-based units
    flux_wl_based = spec["flux"].to_numpy() * u.erg / u.cm / u.cm / u.s / u.AA
    flux_freq_based = flux_wl2nu(flux_wl_based, wl, unit=u.Jy)

    return wl, flux_freq_based


@lru_cache(maxsize=2)
def get_vega_spectrum() -> Spectrum:
    """
    Get the Vega reference spectrum from SVO.
    
    Returns
    -------
    FluxModel: Vega spectrum as a flux model object.
        
    Note
    ----
    The result is cached to avoid repeated downloads.
    """
    wl, flux_freq_based = get_spectrum_from_svo(URL_SVO2_VEGA)
    return Spectrum(wl, flux_freq_based, 'vega')


@lru_cache(maxsize=2)
def get_sun_spectrum() -> Spectrum:
    """
    Get the Sun reference spectrum from SVO.

    Returns
    -------
    FluxModel: Solar spectrum as a flux model object.

    Note
    ----
    The result is cached to avoid repeated downloads.
    """
    wl, flux_freq_based = get_spectrum_from_svo(URL_SVO2_SUN)
    return Spectrum(wl, flux_freq_based, 'sun')


class AstroFilter:
    """
    Astronomical filter representation.
    
    This class represents a single astronomical filter with its transmission curve.
    It provides methods to calculate filter properties and convolve with spectra.
    
    Attributes
    ----------
    facility (str): Telescope or observatory name.

    instrument (str): Instrument name.

    band (str): Filter band/passband name.

    name (str): Full filter name in format "facility.instrument.band".

    wl_mean (Quantity): Mean wavelength of the filter.

    wl_pivot (Quantity): Pivot wavelength of the filter.

    wl_ref (Quantity): Reference wavelength (usually pivot wavelength).

    zp_vega (Quantity): Vega zero-point flux for this filter.
        
    Example
    -------
    >>> filter = AstroFilter.download_from_svo2("HST/WFC3.f160w")
    >>> print(filter.wl_pivot)
    >>> flux = filter @ spectrum
    """

    def __init__(self, facility: str, instrument: str, band: str,
                 wavelength: Quantity, transmission: np.ndarray) -> None:
        """
        Initialize an astronomical filter.
        
        Parameters
        ----------
        facility: Telescope or observatory name.
        
        instrument: Instrument name.
        
        band: Filter band/passband name.
        
        wavelength: Wavelength array (must have at least 5 points).
        
        transmission: Transmission array (same length as wavelength).
            
        Raises
        ------
        AssertionError: If wavelength has less than 5 points or arrays mismatch.

        Note
        ----
        The transmission curve is normalized such that \\int T(\\lambda)d\\lambda = 1.
        The normalized transmission has units of cm^{-1}.
        """
        assert len(wavelength) >= 5, "Wavelength array must have at least 5 points"
        assert len(wavelength) == len(transmission), \
            "Wavelength and transmission arrays must have same length"

        self.facility = facility
        self.instrument = instrument
        self.band = band
        self.name = f"{facility}.{instrument}.{band}"

        # Convert wavelength to cm and compute wavelength intervals
        wl = wavelength.to_value(u.cm)
        d_wl = np.empty_like(wl)

        # Compute wavelength intervals for integration
        half_interval = (wl[1:] - wl[:-1]) / 2
        d_wl[1:-1] = half_interval[:-1] + half_interval[1:]
        d_wl[0] = half_interval[0] * 2
        d_wl[-1] = half_interval[-1] * 2

        # Normalize transmission curve
        norm_tran = np.sum(transmission * d_wl)
        if norm_tran == 0:
            raise ValueError("Transmission curve cannot be normalized (zero integral)")
        transmission = transmission / norm_tran # Now, the unit of transmission has become to cm^{-1}.

        # Store data as numpy array for efficient access
        self._data = np.array([wl, d_wl, transmission])

        # Calculate filter properties
        self.wl_mean: Quantity = self.calc_wl_mean()
        self.wl_pivot: Quantity = self.calc_wl_pivot()
        self.wl_ref: Quantity = self.wl_pivot # Use pivot wavelength as reference
        self.zp_vega: Quantity = self.calc_zp_vega()

    def calc_wl_pivot(self) -> Quantity:
        """
        Calculate the pivot wavelength of the filter.
        
        The pivot wavelength is defined as:
        \\lambda_pivot = \\sqrt( \\int \\lambda T(\\lambda) d\\lambda / \\int T(\\lambda)/\\lambda d\\lambda )
        
        Returns
        -------
        Quantity: Pivot wavelength in centimeters.
        """
        data = self._data
        wl = data[0]
        d_wl = data[1]
        transmission = data[2]

        numerator = np.sum(wl * transmission * d_wl)
        denominator = np.sum(transmission * d_wl / wl)

        wl_pivot = np.sqrt(numerator / denominator) * u.cm
        return wl_pivot
    
    def calc_wl_mean(self) -> Quantity:
        """
        Calculate the mean wavelength of the filter.
        
        The mean wavelength is defined as:
        \\lambda_mean = \\int \\lambda T(\\lambda) d\\lambda / \\int T(\\lambda) d\\lambda
        
        Since the transmission is normalized (\\int T(\\lambda)d\\lambda = 1), this simplifies to:
        \\lambda_mean = \\int \\lambda T(\\lambda) d\\lambda
        
        Returns
        -------
        Quantity: Mean wavelength in cm.
        """
        data = self._data
        wl = data[0]
        d_wl = data[1]
        transmission = data[2]

        return np.sum(wl * transmission * d_wl) * u.cm
    
    def calc_zp_vega(self) -> Quantity:
        """
        Calculate the Vega zero-point flux for this filter.
        
        The Vega zero-point is defined as the flux of Vega through this filter.
        
        Returns
        -------
        Quantity: Vega zero-point flux in Jy.
        """
        vega = get_vega_spectrum()
        return self.calc_flux(vega)
    
    def get_transmission_data(self) -> np.ndarray:
        """
        Get the transmission curve data.
        
        Returns
        -------
        np.ndarray: 3xN array where:
            - Row 0: Wavelength in cm
            - Row 1: Wavelength interval in cm
            - Row 2: Normalized transmission in cm^{-1}
        """
        return self._data
    
    def get_transmission_interp(self, kind: str = "linear") -> interp1d:
        """
        Get an interpolation function for the transmission curve.
        
        Parameters
        ----------
        kind: Interpolation kind ('linear', 'cubic', etc.). 
                See scipy.interpolate.interp1d for options.
        
        Returns
        -------
        interp1d: Interpolation function f(wavelength_cm) -> transmission.
        """
        wl = self._data[0] # cm
        resp = self._data[2] # cm^{-1}

        # return interp1d(wl, resp, kind=kind)
        return interp1d(wl, resp, kind=kind, bounds_error=False, fill_value=0.0)
    
    def calc_flux(self, spectrum: SpectrumModel, unit: u.Unit = u.Jy) -> Quantity:
        """
        Calculate the flux of a spectrum through this filter.
        
        Parameters
        ----------
        spectrum: FluxModel object representing the spectrum.

        unit: Desired output flux unit.
            
        Returns
        -------
        Quantity: Integrated flux through the filter.
            
        Note
        ----
        This performs the convolution:
        F_filter = \\int F_\\lambda(\\lambda) T(\\lambda) d\\lambda
        """
        data = self._data
        wl = data[0] # cm
        d_wl = data[1] # cm
        transmission = data[2] # cm-1

        flux_unit = u.Unit('erg s-1 cm-2 cm-1')
        flux_spec = spectrum(wl, unit=flux_unit, xunit=u.cm) # erg s-1 cm-2 cm-1

        flux_wl_based: u.Quantity = np.sum(transmission * flux_spec * d_wl) * flux_unit

        if u.Unit.is_equivalent(flux_unit, unit):
            return flux_wl_based.to(unit)
        else:
            return flux_wl2nu(flux_wl_based, self.wl_ref, unit)
    
    def __matmul__(self, other: SpectrumModel):
        """
        Overload @ operator for filter-spectrum convolution.
        """
        return self.calc_flux(other)

    @staticmethod
    def download_from_svo2(svo2_filterID: str) -> 'AstroFilter':
        """
        Download a filter from the SVO2 service.
        
        Parameters
        ----------
        svo2_filterID: Filter ID in format "facility/instrument.band"
            
        Returns
        -------
        AstroFilter: Downloaded filter object.
            
        Raises
        ------
        ValueError: If download or parsing fails.
            
        Example
        -------
        >>> filter = AstroFilter.download_from_svo2("HST/WFC3.f160w")
        """
        try:
            table = votable.parse(f"{URL_SVO2_FPS}?ID={svo2_filterID}")
            # wlen_eff = table.get_field_by_id("WavelengthEff").value * u.AA
            # wlen_eff = wlen_eff.to_value(u.cm)

            # magsys = table.get_field_by_id("MagSys").value
            # zeropoint = table.get_field_by_id("ZeroPoint").value

            wl_unit = u.Unit(
                table.get_field_by_id("WavelengthUnit").value
            )

            table = table.get_first_table().to_table().to_pandas()

            wl = table["Wavelength"].to_numpy() * wl_unit
            trans = table["Transmission"].to_numpy()

            # Parse filter ID components
            slash_idx = svo2_filterID.find('/')
            dot_idx = svo2_filterID.find('.', slash_idx + 1)

            facility = svo2_filterID[:slash_idx]
            instrument = svo2_filterID[slash_idx+1 : dot_idx]
            band = svo2_filterID[dot_idx+1:] 

            return AstroFilter(
                facility=facility,
                instrument=instrument,
                band=band,
                wavelength=wl,
                transmission=trans
            )
        except Exception as e:
            raise ValueError(f"Failed to download filter {svo2_filterID}: {str(e)}") from e


class AstroFilterDB:
    """
    Database for managing astronomical filters with caching.
    
    This class provides a unified interface to retrieve filters from:
    1. In-memory cache
    2. Local file cache
    3. SVO2 online service (with automatic caching)
    
    Attributes
    ----------
    _memory_db (Dict): In-memory cache of loaded filters.

    _store_path (str): Path to local filter cache directory.
        
    Example
    -------
    >>> db = AstroFilterDB('/path/to/cache')
    >>> filter = db.get_filter('HST.WFC3.f160w')
    >>> db.persist()  # Save all cached filters to disk
    """
    def __init__(self, filter_db_path: Optional[Union[str, Path]] = None):
        """
        Initialize the filter database.
        
        Parameters
        ----------
        filter_db_path: Path to directory for filter cache storage.
            
        Raises
        ------
        ValueError: If path exists but is not a directory.
        """
        if filter_db_path is None:
            # using default path
            filter_db_path = RAVEN_ENV.get('datapath') / 'filters'


        if not os.path.exists(filter_db_path):
            os.makedirs(filter_db_path, exist_ok=True)
        elif not os.path.isdir(filter_db_path):
            raise ValueError(f"{filter_db_path} is not a directory!")

        self._memory_db: Dict[str, AstroFilter] = {}
        self._store_path = filter_db_path

    def get_filter(self, filterID: str) -> Optional[AstroFilter]:
        """
        Retrieve a filter by its ID.
        
        Search order:
        1. In-memory cache
        2. Local pickle file
        3. SVO2 online service
        
        Parameters
        ----------
        filterID: Filter ID in format "facility.instrument.band"
            
        Returns
        -------
        AstroFilter or None: Requested filter, or None if not found.
            
        Note
        ----
        Filters downloaded from SVO2 are automatically cached.
        """
        # Check in-memory cache
        memory = self._memory_db
        astro_filter = memory.get(filterID)
        if astro_filter is not None:
            return astro_filter
        
        # Check local storage
        store_path = self._store_path
        filter_path = pjoin(store_path, filterID + ".pkl")

        if os.path.exists(filter_path):
            try:
                with open(filter_path, "rb") as file:
                    astro_filter = pickle.load(file)

                memory.update({ filterID: astro_filter })
                return astro_filter
            except (pickle.PickleError, EOFError) as e:
                print(f"Warning: Corrupted cache file {filter_path}: {e}")

        # Download from SVO2
        try:
            firstdot_idx = filterID.find('.')
            svo2_filterID = filterID[:firstdot_idx] + '/' + filterID[firstdot_idx+1:]

            print(f"{filterID}: Downloading from SVO2... (SVO2 ID: {svo2_filterID})")

            astro_filter = AstroFilter.download_from_svo2(svo2_filterID)

            # Cache in memory and persist
            memory[filterID] = astro_filter
            self._persist_filter(filterID, astro_filter)

            return astro_filter
        
        except Exception as e:
            error_msg = f"""
            Failed to retrieve filter '{filterID}':
            
            Possible reasons:
            1. Filter ID format incorrect (expected: 'facility.instrument.band')
            2. Network connection issue
            3. Filter not available in SVO2 database
            4. Local cache corrupted
            
            Original error: {str(e)}
            """
            print(error_msg)
        
            if __debug__:
                traceback.print_exc()

        return None


    def register(self, filterID: str, astro_filter: AstroFilter,
                 override: bool = False) -> None:
        """
        Register a filter in the database.
        
        Parameters
        ----------
        filterID: Identifier for the filter.

        astro_filter: AstroFilter object to register.

        override: If True, overwrite existing filter.
            
        Raises
        ------
        KeyError: If filterID already exists and override is False.
        """
        memory = self._memory_db
        if filterID in memory and not override:
            raise KeyError(f"Filter {filterID} already exists in database.")
        
        memory[filterID] = astro_filter


    def _persist_filter(self, filterID: str, astro_filter: AstroFilter) -> None:
        """
        Persist a single filter to disk.
        
        Parameters
        ----------
        filterID: Filter identifier.

        astro_filter: Filter object to save.
        """
        filter_path = pjoin(self._store_path, filterID + ".pkl")
        try:
            with open(filter_path, "wb") as file:
                pickle.dump(astro_filter, file, protocol=pickle.HIGHEST_PROTOCOL)
        except IOError as e:
            print(f"Warning: Could not save filter {filterID} to disk: {e}")


    def persist(self, override: bool = False) -> None:
        """
        Persist all filters in memory to disk.
        
        Parameters
        ----------
        override: If True, overwrite existing files.
        """
        for filterID, astro_filter in self._memory_db.items():
            filter_path = pjoin(self._store_path, filterID + ".pkl")
            
            if os.path.exists(filter_path) and not override:
                continue
            
            self._persist_filter(filterID, astro_filter)
    

    def clear_cache(self) -> None:
        """Clear the in-memory filter cache."""
        self._memory_db.clear()


    def list_filters(self) -> List[str]:
        """
        List all filters available in the database.
        
        Returns
        -------
        list: List of filter IDs in the database.
        """
        return list(self._memory_db.keys())
    
    def find_filters(self, pattern: str = "") -> List[str]:
        """
        Find filters matching a pattern.
        
        Parameters
        ----------
        pattern: Pattern to search in filter IDs (case-insensitive).
            
        Returns
        -------
        List of matching filter IDs.
        """
        pattern = pattern.lower()
        return [
            filter_id for filter_id in self._memory_db.keys()
            if pattern in filter_id.lower()
        ]
