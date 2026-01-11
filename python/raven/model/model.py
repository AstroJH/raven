"""
BUG:
>>> g1 = Gauss('ga1', xunit=u.um)
>>> g2 = Gauss('ga2', xunit=u.um)
>>> g = g1 * g2
>>> g1.xunit = u.s
>>> g1(3) # panic!!!
"""

from abc import ABC, abstractmethod
from typing import Union, TypeVar, Sequence, Tuple, Callable, Iterator, List
from .parameter import Parameter

from astropy import units as u
import numpy.typing as npt
import numpy as np


T = TypeVar('T', bound='Model')
M = TypeVar('M', bound='Model')

class Model(ABC):
    @staticmethod
    def _make_binop(op: Callable, opstr: str) -> tuple[Callable, Callable]:
        def func(self, rhs):
            return BinaryOpModel(self, rhs, op, opstr)

        def rfunc(self, lhs):
            return BinaryOpModel(lhs, self, op, opstr)

        return (func, rfunc)
    
    def __init__(
        self,
        name: str,
        params: Sequence[Parameter],
        unit: u.Unit = u.dimensionless_unscaled,
        xunit: u.Unit = u.dimensionless_unscaled
    ) -> None:
        self.name = name

        self._params = tuple(params)
        self._unit = unit
        self._xunit = xunit
    
    @property
    def params(self) -> Tuple[Parameter, ...]:
        return tuple(par for par in self._params)
    
    @property
    def unit(self) -> u.Unit:
        return self._unit
    
    @unit.setter
    def unit(self, val: u.Unit) -> None:
        # FIXME: check the validation of unit
        self._unit = val
    
    @property
    def xunit(self) -> u.Unit:
        return self._xunit
    
    @xunit.setter
    def xunit(self, val: u.Unit) -> None:
        # FIXME: check the validation of unit
        self._xunit = val
    
    @property
    def dimensionless(self) -> bool:
        return self.unit is None or self.unit == u.dimensionless_unscaled
    
    @property
    def dimensional(self) -> bool:
        return not self.dimensionless
    
    @abstractmethod
    def eval(
        self,
        p: Sequence[float],
        *args,
        **kwargs
    ) -> npt.NDArray:
        """
        Evaluate the model on a grid.

        Parameters
        ----------
        p : sequence of numbers
            The parameter values to use. The order matches the
            ``params`` field.
        *args
            The model grid. The values can be scalar or arrays,
            and the number depends on the dimensionality of the
            model and whether it is being evaluated over an
            integrated grid or at a point (or points).
        **kwargs
            Any model-specific values that are not parameters.
        """
        pass

    def __call__(self, *args, **kwargs) -> npt.NDArray:
        return self.eval([p.value for p in self.params], *args, **kwargs)
    
    def __repr__(self) -> str:
        return f"<{type(self).__name__} model instance '{self.name}'>"

    def __str__(self) -> str:
        s = self.name
        sep5 = '-' * 5
        sep4 = '-' * 4
        sep3 = '-' * 3
        hfmt = '\n   %-12s %-6s %12s %12s %12s %10s'
        s += hfmt % ('Param', 'Type', 'Value', 'Min', 'Max', 'Unit')
        s += hfmt % (sep5, sep4, sep5, sep3, sep3, sep5)
        for p in self.params:

            if p.link is not None:
                tp = 'linked'
            elif p.frozen:
                tp = 'frozen'
            else:
                tp = 'thawed'

            s += f'\n   {p.fullname:<12s} {tp:<6s} {p.value:12g} '
            if p.link is not None:
                linkstr = f'<-- {p.link.fullname}'
                s += f'{linkstr:>24s}'
            else:
                s += f'{p.min:12g} {p.max:12g}'

            s += f" {p.unit:>10s}"

        return s
    
    # Binary operations
    __add__, __radd__ = _make_binop(np.add, '+')
    __sub__, __rsub__ = _make_binop(np.subtract, '-')
    __mul__, __rmul__ = _make_binop(np.multiply, '*')
    __div__, __rdiv__ = _make_binop(np.divide, '/')
    __truediv__, __rtruediv__ = _make_binop(np.true_divide, '/')


class DimensionalModel(Model, ABC):
    def __init__(
        self,
        name: str,
        params: Sequence[Parameter],
        unit: u.Unit,
        xunit: u.Unit = u.dimensionless_unscaled
    ) -> None:
        if unit.is_equivalent(u.dimensionless_unscaled):
            raise ValueError("The unit of DimensionalModel cannot be astropy.units.dimensionless_unscaled.")

        Model.__init__(self, name, params, unit, xunit)
    
    @Model.unit.setter
    def unit(self, val: u.Unit) -> None:
        # FIXME
        # raise ValueError("The unit of DimensionlessModel cannot be set.")
        ...


# class SpecificDimensionModel(DimensionalModel, ABC):
#     def __init__(
#         self,
#         name: str,
#         params: Sequence[Parameter],
#         unit: u.Unit,
#         xunit: u.Unit = u.dimensionless_unscaled
#     ) -> None:
#         DimensionalModel.__init__(self, name, params, unit, xunit)

#     @Model.unit.setter
#     def unit(self, val: u.Unit) -> None:
#         # FIXME
#         # raise ValueError("The unit of DimensionlessModel cannot be set.")
#         ...


class DimensionlessModel(Model, ABC):
    def __init__(
        self,
        name: str,
        params: Sequence[Parameter],
        xunit: u.Unit = u.dimensionless_unscaled
    ) -> None:
        Model.__init__(self, name, params, u.dimensionless_unscaled, xunit)
    
    @Model.unit.setter
    def unit(self, val: u.Unit) -> None:
        raise ValueError("The unit of DimensionlessModel cannot be set.")


class CompositeModel(Model, ABC):
    @staticmethod
    def mixable(parts: Sequence[Model]) -> bool:
        if len(parts) <= 1:
            return True
        
        xunits = [mdl.xunit for mdl in parts]

        return all(
            u.Unit.is_equivalent(_xu, xunits[0]) \
            for _xu in xunits
        )
    
    def __init__(self, name: str, parts: Sequence[Model]) -> None:
        if not self.mixable(parts):
            mdlnames = [mdl.name for mdl in parts]
            mdlnames_str = ', '.join(mdlnames)
            raise ValueError(f"The following models can not be mixed: {mdlnames_str}")
        
        self._parts = parts

        allparams = []
        for mdl in parts:
            for param in mdl.params:
                if param in allparams:
                    # HACK: Is it graceful to do so?
                    #
                    newparam = Parameter(param.modelname, param.name, param.value)
                    newparam << param
                    param = newparam
                allparams.append(param)

        Model.__init__(self, name, allparams)

    def _get_parts(self) -> List[Model]:
        parts = []

        for mdl in self._parts:
            # A CompositeModel should not hold a reference to itself
            assert (mdl is not self), f"'{type(self).__name__}' "\
                "object holds a reference to itself"

            if isinstance(mdl, CompositeModel):
                parts.extend(mdl._get_parts())
            else:
                parts.append(mdl)
            
        return parts
    
    def __iter__(self) -> Iterator[Model]:
        return iter(self._get_parts())
    

class BinaryOpModel(CompositeModel):

    def __init__(
        self,
        lhs: Model,
        rhs: Model,
        op: Callable[[float, float], float],
        opstr: str
    ) -> None:
        
        self._lhs = lhs
        self._rhs = rhs
        self._op = op
        self.opstr = opstr

        name_cs: List[str] = []
        BinaryOpModel._generate_name(self, name_cs)
        name = ''.join(name_cs[1:-1])

        CompositeModel.__init__(self, name, (lhs, rhs))

        self.xunit = lhs.xunit

        is_equivalent = u.Unit.is_equivalent(lhs.unit, rhs.unit)
        if opstr in ['+', '-']:
            if not is_equivalent:
                raise ValueError(
                    "The +/- operator requires models with equivalent units.\n"
                    f"{lhs.name}: {lhs.unit}\n"
                    f"{rhs.name}: {rhs.unit}"
                )
            
            self.unit = lhs.unit
        elif opstr == '*':
            self.unit = lhs.unit ** 2 if is_equivalent else lhs.unit * rhs.unit
        elif opstr == '/':
            self.unit = u.dimensionless_unscaled if is_equivalent else lhs.unit / rhs.unit
        else:
            raise ValueError(f"Unknown operator: {opstr}. Supported operators are: '+', '-', '*', and '/'.")
    
    @staticmethod
    def _generate_name(mdl: Model, cs: List[str]) -> None:
        if not isinstance(mdl, BinaryOpModel):
            cs.append(mdl.name)
            return

        lhs = mdl._lhs
        rhs = mdl._rhs
        opstr = mdl.opstr

        cs.append('(')
        BinaryOpModel._generate_name(lhs, cs)
        cs.append(f' {opstr} ')
        BinaryOpModel._generate_name(rhs, cs)
        cs.append(')')
        

    def eval(self, p: Sequence[float],
             *args, **kwargs) -> npt.NDArray:
        
        nlhs = len(self._lhs.params)
        lhs = self._lhs
        rhs = self._rhs

        # Some are confusing. :( TODO: Check the codes again!
        #
        x = args[0]
        lx = lhs.xunit.to(self.xunit) * x
        rx = rhs.xunit.to(self.xunit) * x

        largs = (lx,) + args[1:]
        rargs = (rx,) + args[1:]

        lval = lhs.eval(p[:nlhs], *largs, **kwargs) * lhs.unit
        rval = rhs.eval(p[nlhs:], *rargs, **kwargs) * rhs.unit
        # lval = lval * self.unit.to(lhs.unit)
        # rval = rval * self.unit.to(rhs.unit)
        
        val: u.Quantity = self._op(lval, rval)
        
        return val.to_value(self.unit)
