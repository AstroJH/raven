from abc import ABC, abstractmethod
from typing import Optional, Callable, Dict, List, Any, Sequence, Tuple, Union, Iterator
import numpy as np
import logging

from .model import Model
from .parameter import Parameter

class Fitter:
    def __init__(self):
        pass
    
    def fit(
        self,
        model: Model,
        x: np.ndarray,
        y: np.ndarray, 
        y_err: Optional[np.ndarray] = None, 
        method: str = 'leastsq'
    ) -> Dict[str, Any]:
        
        fit_params: List[Parameter] = []
        for par in model.params:
            if (par.link is None) and (not par.frozen):
                fit_params.append(par)
        
        # for par in fit_params:
        #     print(par)
        #     print()
        
        if not fit_params:
            return {
                'success': False,
                'message': 'No free parameters to fit',
                'chi2': None,
                'params': {}
            }

        # set initial values
        initial_values = np.array([p.value for p in fit_params])

        # set bounds
        bounds = []
        for par in fit_params:
            min_val = par.min if par.min is not None else -np.inf
            max_val = par.max if par.max is not None else np.inf
            bounds.append((min_val, max_val))

        try:
            result = self._least_squares_fit(model, x, y, y_err, 
                                           fit_params, initial_values, bounds)
            return result
        except Exception as e:
            return {
                'success': False,
                'message': str(e),
                'chi2': None,
                'params': {}
            }
    
    def _least_squares_fit(self, model: 'Model', x: np.ndarray, y: np.ndarray,
                      y_err: Optional[np.ndarray], fit_params: List[Parameter],
                      initial_values: np.ndarray, bounds: List[Tuple[float, float]]) -> Dict[str, Any]:
        try:
            import scipy.optimize as opt
        except ImportError:
            raise ImportError("scipy.optimize is required for fitting")
        
        lower_bounds = []
        upper_bounds = []
        for bound in bounds:
            lower_bounds.append(bound[0] if bound[0] is not None else -np.inf)
            upper_bounds.append(bound[1] if bound[1] is not None else np.inf)
        
        bounds_tuple = (lower_bounds, upper_bounds)
        
        # residual function
        def residual(params_vec):

            for input_par_val, par in zip(params_vec, fit_params):
                par.value = input_par_val
            
            y_pred = model(x)
            if y_err is not None:
                return (y - y_pred) / y_err
            else:
                return y - y_pred
        
        has_bounds = any(lb != -np.inf or ub != np.inf for lb, ub in zip(lower_bounds, upper_bounds))
        
        try:

            if has_bounds:
                result = opt.least_squares(
                    residual,
                    initial_values,
                    bounds=bounds_tuple,
                    method='trf',  # Trust Region Reflective
                    max_nfev=2000,
                    verbose=0,
                    ftol=1.22e-10
                )
            else:
                result = opt.least_squares(
                    residual,
                    initial_values,
                    method='lm',
                    max_nfev=2000
                )
            fit_values = result.x
            
            for par_val, par in zip(fit_values, fit_params):
                par.value = par_val
            
            # calculate chi2
            y_pred = model(x)
            if y_err is not None:
                chi2 = np.sum(((y - y_pred) / y_err) ** 2)
            else:
                chi2 = np.sum((y - y_pred) ** 2)
            
            try:
                jac = result.jac
                residuals = result.fun
                
                # calculate Hessian Matrix
                hessian = jac.T @ jac
                
                # 防止奇异矩阵
                epsilon = 1e-10
                hessian_reg = hessian + epsilon * np.eye(len(fit_values))
                
                # 计算协方差矩阵
                cov_matrix = np.linalg.inv(hessian_reg)
                
                # 计算参数标准误差
                param_errors = np.sqrt(np.diag(cov_matrix))
                
                # 计算约化卡方
                n_free_params = len([p for p in fit_params if not p.frozen])
                reduced_chi2 = chi2 / max(1, len(y) - n_free_params)
                
                # 收集结果
                result_params = {}
                for i, param in enumerate(fit_params):
                    result_params[param.fullname] = {
                        'value': fit_values[i],
                        'error': float(param_errors[i]),
                        'min': param.min,
                        'max': param.max,
                        'frozen': param.frozen
                    }
                
                return {
                    'success': True,
                    'message': f'Fit converged successfully',
                    'chi2': float(chi2),
                    'reduced_chi2': float(reduced_chi2),
                    'params': result_params,
                    'n_iterations': result.nfev,
                    'covariance_matrix': cov_matrix.tolist(),
                    'jacobian': jac.tolist() if hasattr(jac, 'tolist') else jac,
                    'optimality': float(result.optimality) if hasattr(result, 'optimality') else None
                }
                
            except Exception as e:
                # 如果协方差计算失败，只返回基本结果
                result_params = {}
                for i, param in enumerate(fit_params):
                    result_params[param.fullname] = {
                        'value': fit_values[i],
                        'error': None,
                        'min': param.min,
                        'max': param.max,
                        'frozen': param.frozen
                    }
                
                return {
                    'success': True,
                    'message': f'Fit converged but covariance calculation failed: {str(e)}',
                    'chi2': float(chi2),
                    'reduced_chi2': None,
                    'params': result_params,
                    'n_iterations': result.nfev
                }
                
        except Exception as e:
            return {
                'success': False,
                'message': f'Fitting failed: {str(e)}',
                'chi2': None,
                'reduced_chi2': None,
                'params': {},
                'n_iterations': 0
            }


class SimpleGuiFitter(Fitter):
    def start(self):
        ...