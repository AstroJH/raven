from pathlib import Path
from typing import Optional, Callable, Dict, List, Any, Sequence, Tuple, Union, Iterator
import numpy as np
import logging
from astropy import units as u

DEFAULT_CACHE_DIR = Path.home() / ".raven" / "models"

info = logging.getLogger(__name__).info
warning = logging.getLogger(__name__).warning

tinyval = float(np.finfo(np.float32).tiny)
hugeval = float(np.finfo(np.float32).max)

class Parameter:
    @staticmethod
    def _make_binop(op: Callable, opstr: str) -> tuple[Callable, Callable]:
        def func(self, rhs):
            return BinaryOpParameter(self, rhs, op, opstr)

        def rfunc(self, lhs):
            return BinaryOpParameter(lhs, self, op, opstr)

        return (func, rfunc)

    # Binary operations
    __add__, __radd__ = _make_binop(np.add, '+')
    __sub__, __rsub__ = _make_binop(np.subtract, '-')
    __mul__, __rmul__ = _make_binop(np.multiply, '*')
    __truediv__, __rtruediv__ = _make_binop(np.divide, '/')
    __pow__, __rpow__ = _make_binop(np.power, '**')

    # deprecated in Python3
    # __div__, __rdiv__ = _make_binop(np.divide, '/')


    def __init__(
        self,
        modelname: str,
        name: str,
        value: float,
        unit: u.Unit = u.dimensionless_unscaled,
        frozen: bool = False,
        min: Optional[float] = -hugeval,
        max: Optional[float] = hugeval
    ):
        self.modelname = modelname
        self.name = name

        if len(modelname) == 0 or modelname is None:
            self.fullname = name
        else:
            self.fullname = f"{modelname}.{name}"

        self.unit = unit
        self.frozen = frozen
        self.min = min
        self.max = max
        self.link: Optional[Parameter] = None

        self._value = value
        self._default_value: float = value

        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError(f"Parameter {self.name}: min ({self.min}) > max ({self.max})")

    @property
    def value(self) -> float:
        link = self.link
        if hasattr(self, 'eval'):
            return self.eval()

        if link is None:
            return self._value

        _value = link.value
        self._value = _value
        return _value

    @value.setter
    def value(self, val: Union['Parameter', float]) -> None:
        if isinstance(val, Parameter):
            self.link = val
            return
        
        self.link = None

        if val < self.min:
            raise ValueError('< min')
        if val > self.max:
            raise ValueError('> max')

        self._value = val
        self._default_val = val

    def freeze(self) -> None:
        """
        Set the `frozen` attribute for the parameter.

        See Also
        --------
        thaw
        """
        self.frozen = True
    
    def thaw(self) -> None:
        """
        Unset the `frozen` attribute for the parameter.

        Raises
        ------
        ParameterErr
           The parameter is marked as always frozen.

        See Also
        --------
        frozen
        """
        self.frozen = False
    
    def unlink(self) -> None:
        """
        Remove any link to other parameters.
        """
        self.link = None

    def __repr__(self) -> str:
        r = f"<{type(self).__name__} '{self.name}'"
        if self.modelname:
            r += f" of model '{self.modelname}'"
        r += '>'
        return r

    def __str__(self) -> str:
        if self.link is not None:
            linkstr = self.link.fullname
        else:
            linkstr = 'None'
        
        if self.unit is u.dimensionless_unscaled:
            unitstr = '<dimensionless>'
        elif self.unit is None:
            unitstr = 'None'
        else:
            unitstr = str(self.unit)

        out = [f'value       = {self.value}',
               f'min         = {self.min}',
               f'max         = {self.max}',
               f'unit        = {unitstr}',
               f'frozen      = {self.frozen}',
               f'link        = {linkstr}']
        return "\n".join(out)

    def __lshift__(self, other):
        if self == other:
            # FIXME: Recursion Error
            raise ValueError("Cannot link parameter to itself")

        if isinstance(other, Parameter):
            link_of_other = other.link
            if link_of_other is not None:
                # FIXME: Circular reference detected
                ...

            self.link = other
            # self.frozen = True # FIXME: Is it needed?

        elif isinstance(other, (float, np.number, int)):
            self.value = other
        
        else:
            raise TypeError('Linking operation only support Parameter object.')


class CompositeParameter(Parameter):
    def __init__(
        self,
        name: str,
        parts: Sequence[Parameter],
        unit: u.Unit = u.dimensionless_unscaled,
    ):
        self.parts = tuple(parts)
        Parameter.__init__(self, '', name, 0.0, unit)
        self.fullname = name

    def __iter__(self) -> Iterator[Parameter]:
        return iter(self._get_parts())
    
    def _get_parts(self) -> List[Parameter]:
        parts = []

        for p in self.parts:
            # A CompositeParameter should not hold a reference to itself
            assert (p is not self), (f"'{type(self).__name__}' object "
                                     "holds a reference to itself")

            parts.append(p)
            if isinstance(p, CompositeParameter):
                parts.extend(p._get_parts())
                
        return parts
    
    def eval(self) -> float:
        """Evaluate the composite expression."""
        raise NotImplementedError


class ConstantParameter(Parameter):
    def __init__(self, value: float, unit: u.Unit = u.dimensionless_unscaled):
        Parameter.__init__(self, '', str(value), value, unit=unit, frozen=True)

    def eval(self) -> float:
        return self._value


class BinaryOpParameter(CompositeParameter):
    """
    A parameter that represents a binary operation between two parameters.
    """

    @staticmethod
    def wrap_to_param_obj(obj: Union[Parameter, float]) -> Parameter:
        if isinstance(obj, Parameter):
            return obj
        
        return ConstantParameter(obj)


    def __init__(
        self,
        lhs: Union[Parameter, float],
        rhs: Union[Parameter, float],
        op: Callable[[float, float], float],
        opstr: str,
    ):
        strformat: str = '({lhs} {opstr} {rhs})'

        self.lhs = self.wrap_to_param_obj(lhs)
        self.rhs = self.wrap_to_param_obj(rhs)
        self.op = op
        self.opstr = opstr
        
        name = strformat.format(lhs=self.lhs.fullname, rhs=self.rhs.fullname, opstr=opstr)
        CompositeParameter.__init__(self, name, (self.lhs, self.rhs), unit=None)

    def eval(self) -> float:
        lhs_value = self.lhs.value
        rhs_value = self.rhs.value
        
        return self.op(lhs_value, rhs_value)
    
    @property
    def value(self) -> float:
        return self.eval()
