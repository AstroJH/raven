from .model import Model
from .parameter import Parameter, tinyval
import numpy as np
from astropy import units as u

class Constant(Model):
    def __init__(
        self,
        name = 'const',
        value: float = 1.0,
        unit = u.dimensionless_unscaled,
        xunit = u.dimensionless_unscaled
    ):
        self.value = Parameter(name, 'value', value)
        super().__init__(name, (self.value,), unit, xunit)
    
    def eval(self, p, *args, **kwargs):
        val = p[0]
        x = args[0]

        return np.full_like(x, val)


class Gauss(Model):
    def __init__(
        self,
        name = 'gauss',
        mu: float = 0.0,
        sigma: float = 1.0,
        ampl: float = 1.0,
        unit: u.Unit = u.dimensionless_unscaled,
        xunit: u.Unit = u.dimensionless_unscaled
    ):
        self.mu = Parameter(name, 'mu', mu)
        self.sigma = Parameter(name, 'sigma', sigma, min = tinyval)
        self.ampl = Parameter(name, 'ampl', ampl)

        super().__init__(name, (self.mu, self.sigma, self.ampl), unit, xunit)
    
    @property
    def area(self):
        return (np.sqrt(2*np.pi)) * self.ampl.value * self.sigma.value
    
    def eval(self, p, *args, **kwargs):
        mu, sigma, ampl = p
        x = args[0]

        return ampl * np.exp(- (x - mu)**2 / (2 * sigma**2))