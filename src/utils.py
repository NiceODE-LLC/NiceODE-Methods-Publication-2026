import mlflow.data.pandas_dataset
from scipy.integrate import solve_ivp
import numpy as np
import scipy.optimize
from tqdm import tqdm
from scipy.optimize import minimize
from joblib import dump, load
from functools import partial
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from copy import deepcopy
from dataclasses import dataclass, field
from sklearn.base import BaseEstimator, RegressorMixin
from typing import List, Dict
from joblib import Parallel, delayed
from numba import njit
from scipy.special import huber
import os
import warnings
import inspect
import ast
from scipy.linalg import block_diag, cho_factor, cho_solve
from scipy.optimize import approx_fprime
from line_profiler import profile
from typing import Literal, Tuple, Union
import scipy
from scipy.optimize._minimize import MINIMIZE_METHODS_NEW_CB
import joblib as jb
from typing import Self
from .diffeqs import PKBaseODE
import uuid
import mlflow
import multiprocessing
import jax.numpy as jnp
from itertools import product
from .jax_utils import (
                        create_jax_objective,
                        create_aug_dynamics_ode,
                        predict_with_params,
                        )
import jaxopt
from mlflow.data.pandas_dataset import from_pandas
from .mlflow_utils import (get_class_source_without_docstrings,
                                  generate_class_contents_hash, 
                                  get_function_source_without_docstrings_or_comments, 
                                  MLflowCallback, JaxMLflowCallbackFactory)
from typing import Type
from .pd_templates import InitValsPdCols
from warnings import warn
import diffrax
import flax.struct
from diffrax import (ODETerm, SaveAt, diffeqsolve,
                     Kvaerno5, Tsit5, PIDController, BacksolveAdjoint, 
                     RecursiveCheckpointAdjoint
                     )
import jax
from io import BytesIO
from .model_assesment import construct_profile_ci, get_robust_ci_foce_ndt, get_robust_ci_foce_jax
import re
import optax
import jaxopt
from scipy.optimize import OptimizeResult
from .sympy_utils import generate_aug_dynamcis_ode_sympy
from .jaxopt_utils import LoggingScipyWrapper
from textwrap import dedent
from .optimistix_utils import run_training_loop, run_chunk
import optimistix as optx
import lineax as lx
from optimistix import minimise as optx_minimize, Solution
from jax import lax
import equinox as eqx
from typing import Optional
from .jax_utils import objective_l2_passthrough
import scipy.linalg as la
from scipy.optimize import Bounds

def safe_inv_softplus(y, stability_floor=0.0):
    """Safely calculates the inverse softplus to avoid np.log domain errors."""
    target = y - stability_floor
    return np.where(target > 20.0, target, np.log(np.exp(np.maximum(target, 1e-12)) - 1.0))

def generate_outer_optimizer_bounds(config, params_idx, opt_params_combined_params_idx, total_n_params, scaling_factor, init_params_for_scaling, omega_lower_chol_idx=None):
    """
    Generates SciPy Bounds objects for the raw opt_params array by inverse-transforming 
    the biological and extreme clips.
    """
    # 1. Initialize full parameters to wide open
    lower_params = np.full(total_n_params, -np.inf)
    upper_params = np.full(total_n_params, np.inf)

    # 2. Population Structural Coefficients (Optimized in log-scale natively)
    lower_params[params_idx.pop] = config['log_ode_coeff_extreme_lower_clip_outer']
    upper_params[params_idx.pop] = config['log_ode_coeff_extreme_upper_clip_outer']
    
    # 3. Fixed Effects / Covariates (Optimized on the true linear scale)
    if hasattr(params_idx, 'theta') and len(params_idx.theta) > 0:
        # Assuming you add these keys to your config to define the linear boundary (e.g., -10 to 10)
        lower_params[params_idx.theta] = config.get('theta_extreme_lower_clip_outer', -10.0)
        upper_params[params_idx.theta] = config.get('theta_extreme_upper_clip_outer', 10.0)

    # 4. Additive Sigma
    if config.get('use_additive_sigma', False):
        lb = config['sigma2_add_extreme_lower_clip']
        ub = config['sigma2_add_extreme_upper_clip']
        
        if config['optimize_sigma_on_log_scale']:
            lb_raw = 0.5 * np.log(lb)
            ub_raw = 0.5 * np.log(ub)
        elif config['optimize_sigma_on_softplus_scale']:
            lb_raw = safe_inv_softplus(lb, config['softplus_sigma_stability_floor'])
            ub_raw = safe_inv_softplus(ub, config['softplus_sigma_stability_floor'])
        else:
            lb_raw, ub_raw = lb, ub
            
        lower_params[params_idx.sigma_add] = lb_raw
        upper_params[params_idx.sigma_add] = ub_raw

    # 5. Proportional Sigma
    if config.get('use_proportional_sigma', False):
        lb = config['sigma_prop_extreme_lower_clip']
        ub = config['sigma_prop_extreme_upper_clip']
        
        if config['optimize_sigma_on_log_scale']:
            lb_raw = np.log(np.maximum(lb, 1e-12))
            ub_raw = np.log(ub)
        elif config['optimize_sigma_on_softplus_scale']:
            lb_raw = safe_inv_softplus(lb, config['softplus_sigma_stability_floor'])
            ub_raw = safe_inv_softplus(ub, config['softplus_sigma_stability_floor'])
        else:
            lb_raw, ub_raw = lb, ub
            
        lower_params[params_idx.sigma_prop] = lb_raw
        upper_params[params_idx.sigma_prop] = ub_raw

    # 6. Omega Variance
    omega_idx = slice(params_idx.omega[0], params_idx.omega[-1] + 1) if isinstance(params_idx.omega, list) else params_idx.omega
    lb_omega2 = config['omega2_extreme_lower_clip']
    ub_omega2 = config['omega2_extreme_upper_clip']
    
    if config.get('use_full_omega', False):
        rows, cols = omega_lower_chol_idx
        is_diag = (rows == cols)
        
        diag_max = np.sqrt(ub_omega2)
        diag_min = np.sqrt(lb_omega2)
        
        if config['optimize_omega_on_log_scale']:
            diag_lb_raw = np.log(diag_min)
            diag_ub_raw = np.log(diag_max)
        elif config['optimize_omega_on_softplus_scale']:
            diag_lb_raw = safe_inv_softplus(diag_min, config['softplus_omega_stability_floor'])
            diag_ub_raw = safe_inv_softplus(diag_max, config['softplus_omega_stability_floor'])
        else:
            diag_lb_raw, diag_ub_raw = diag_min, diag_max
            
        off_diag_ub_raw = diag_max
        off_diag_lb_raw = -diag_max

        omega_lower = np.where(is_diag, diag_lb_raw, off_diag_lb_raw)
        omega_upper = np.where(is_diag, diag_ub_raw, off_diag_ub_raw)
        lower_params[omega_idx] = omega_lower
        upper_params[omega_idx] = omega_upper
        
    else:
        if config['optimize_omega_on_log_scale']:
            lb_raw = 0.5 * np.log(lb_omega2)
            ub_raw = 0.5 * np.log(ub_omega2)
        elif config['optimize_omega_on_softplus_scale']:
            lb_raw = safe_inv_softplus(np.sqrt(lb_omega2), config['softplus_omega_stability_floor'])
            ub_raw = safe_inv_softplus(np.sqrt(ub_omega2), config['softplus_omega_stability_floor'])
        else:
            lb_raw, ub_raw = np.sqrt(lb_omega2), np.sqrt(ub_omega2)
            
        lower_params[omega_idx] = lb_raw
        upper_params[omega_idx] = ub_raw

    # 7. Apply inverse scaling factor and shift
    raw_lower = lower_params[opt_params_combined_params_idx]
    raw_upper = upper_params[opt_params_combined_params_idx]
    scales = scaling_factor[opt_params_combined_params_idx]
    inits = init_params_for_scaling[opt_params_combined_params_idx]
    
    scaled_bound_1 = (raw_lower - inits) / scales
    scaled_bound_2 = (raw_upper - inits) / scales
    
    final_lower_bounds = np.minimum(scaled_bound_1, scaled_bound_2)
    final_upper_bounds = np.maximum(scaled_bound_1, scaled_bound_2)

    return Bounds(final_lower_bounds, final_upper_bounds)


# Assuming these are imported from diffrax
from diffrax import (
   
    RESULTS,
    AbstractStepSizeController # For type hinting
)

def debug_print(print_obj, debug=False):
    if debug:
        if isinstance(print_obj, str):
            print(print_obj)



def plot_subject_levels(df: pd.DataFrame, x="TIME", y="DV", subject="SUBJID", ax=None):
    if ax is None:
        fig, ax = plt.subplots(1)
    for c in df.columns:
        df.loc[df[c] == ".", c] = pd.NA
    df[y] = df[y].astype(pd.Float32Dtype())
    df[x] = df[x].astype(pd.Float32Dtype())
    sns.lineplot(data=df, x=x, y=y, hue=subject, ax=ax)


@dataclass
class ObjectiveFunctionColumn:
    coeff_name:str
    column_name: str
    log_name:str = None
    allometric_norm_value: float = None
    model_method: Literal['linear', 'allometric'] = "linear"
    optimization_init_val: np.float64 = 0.0
    optimization_history: list[np.float64] = field(default_factory=list)
    optimization_lower_bound: np.float64 = None
    optimization_upper_bound: np.float64 = None
    fix_param_value:bool = False

    def __post_init__(self):
        log_name = self.coeff_name + '__' + self.column_name
        self.log_name = log_name if self.log_name is None else log_name
        # Define the allowed methods.
        allowed_methods = ["linear", "allometric"]

        if self.model_method not in allowed_methods:
            raise ValueError(
                f"""Method '{
                    self.model_method.__name__
                }' is not an allowed method. Allowed methods are: {
                    [method.__name__ for method in allowed_methods]
                }"""
            )
        if self.model_method == "allometric" and self.allometric_norm_value is None:
            raise ValueError(
                f"""Method '{
                    self.model_method.__name__
                }' is not allowed without providing the `allometric_norm_value`"""
            )
        self.allometric = (True
                        if self.model_method == 'allometric'
                        else False)
    
    def to_pandas(self) -> pd.DataFrame:
        cols = InitValsPdCols()
        row_data = {
                        cols.model_coeff: self.coeff_name,
                        cols.log_name: self.log_name,
                        cols.model_coeff_dep_var: self.column_name,
                        cols.population_coeff: False,
                        cols.model_error: False,
                        cols.init_val: self.optimization_init_val,
                        cols.model_coeff_lower_bound: self.optimization_lower_bound,
                        cols.model_coeff_upper_bound: self.optimization_upper_bound,
                        cols.allometric: self.allometric,
                        cols.allometric_norm_value: self.allometric_norm_value,
                        cols.subject_level_intercept: False,
                        cols.subject_level_intercept_name: None,
                        cols.subject_level_intercept_sd_init_val: False,
                        cols.subject_level_intercept_init_vals_column_name: None,
                        cols.subject_level_intercect_sd_lower_bound: None,
                        cols.subject_level_intercect_sd_upper_bound: None,
                    }
        row_data = cols.validate_df_row(row_data)
        pd_row = (pd.DataFrame([row_data], ))
        return pd_row.copy()


@dataclass
class PopulationCoeffcient:
    coeff_name: str
    log_name:str = None 
    optimization_init_val: np.float64 = None
    #true_scale_l2_prior_mean:np.float64 = None
    #true_scale_l2_prior_cv:np.float64 = None
    log_transform_init_val: bool = True
    optimization_history: list[np.float64] = field(default_factory=list)
    optimization_lower_bound: np.float64 = None
    optimization_upper_bound: np.float64 = None
    subject_level_intercept: bool = False
    subject_level_intercept_sd_name: str = None
    subject_level_intercept_sd_init_val: np.float64 = (
        None  # this is on the log scale, but the opt inti val is not, confusing
    )
    subject_level_intercept_sd_lower_bound: np.float64 = None
    subject_level_intercept_sd_upper_bound: np.float64 = None
    subject_level_intercept_opt_step_size: np.float64 = None
    subject_level_intercept_init_vals_column_name: str = None
    fix_param_value:bool = False
    fix_subject_level_effect:bool = False
    
    aux_hierarchy_levels: bool = False
    aux_hierarchy_names: list[str] = field(default_factory=list)
    aux_hierarchy_group_by_cols: list[str] = field(default_factory=list)
    aux_hierarchy_init_vals: list[np.float64] = field(default_factory=list)
    def __post_init__(self):
        self.log_name = (self.coeff_name + "_pop" 
                         if self.log_name is None 
                         else self.log_name)
        if self.optimization_init_val is None:
            self.optimization_init_val = np.random.rand() + 1e-6
        self.optimization_init_val = (
            np.log(self.optimization_init_val)
            if self.log_transform_init_val
            else self.optimization_init_val
        )

        c1 = self.subject_level_intercept_sd_init_val is None
        c2 = self.subject_level_intercept
        c3 = self.subject_level_intercept_sd_name is None
        if c2 and c3:
            self.subject_level_intercept_sd_name = f"omega2_{self.coeff_name}"
        if c1 and c2:
            self.subject_level_intercept_sd_init_val = np.random.rand() + 1e-6
        
        required_aux_fields = [self.aux_hierarchy_names, self.aux_hierarchy_init_vals, self.aux_hierarchy_group_by_cols]
        len_aux0 = len(required_aux_fields[0])
        aux_lens_match = [len(i) == len_aux0 for i in required_aux_fields]
        if not aux_lens_match:
            raise ValueError("""The number of provided `aux_hierarchy_names` does not match the number of `aux_hierarchy_init_vals`
                             and/or `aux_hierarchy_group_by_cols`.""")

    def to_pandas(self):
        cols = InitValsPdCols()
        row_data = {   
                #the name of the ODE parameter
                cols.model_coeff: self.coeff_name,
                #the name of the population component of the parameter's variance
                cols.log_name:self.log_name,
                cols.model_coeff_dep_var: None,
                cols.population_coeff: True,
                cols.model_error: False,
                cols.init_val: self.optimization_init_val,
                cols.model_coeff_lower_bound: self.optimization_lower_bound,
                cols.model_coeff_upper_bound: self.optimization_upper_bound,
                cols.allometric: None,
                cols.allometric_norm_value: None,
                cols.subject_level_intercept: self.subject_level_intercept,
                cols.subject_level_intercept_name: self.subject_level_intercept_sd_name,
                cols.subject_level_intercept_sd_init_val: self.subject_level_intercept_sd_init_val,
                cols.subject_level_intercept_init_vals_column_name: self.subject_level_intercept_init_vals_column_name,
                cols.subject_level_intercect_sd_lower_bound: self.subject_level_intercept_sd_lower_bound,
                cols.subject_level_intercect_sd_upper_bound: self.subject_level_intercept_sd_upper_bound,
                }
        row_data = cols.validate_df_row(row_data)
        pd_row = (pd.DataFrame([row_data], ))
        return pd_row.copy()


@dataclass
class ModelError:
    coeff_name: str
    model_method: Literal['constant', 'proportional', 'combined'] = 'constant'
    optimization_init_val: np.float64 = None
    log_transform_init_val: bool = True
    optimization_history: list[np.float64] = field(default_factory=list)
    optimization_lower_bound: np.float64 = None
    optimization_upper_bound: np.float64 = None
    subject_level_intercept: bool = False
    subject_level_intercept_sd_name: str = None
    subject_level_intercept_sd_init_val: np.float64 = (
        None  # this is on the log scale, but the opt inti val is not, confusing
    )
    subject_level_intercept_sd_lower_bound: np.float64 = None
    subject_level_intercept_sd_upper_bound: np.float64 = None
    subject_level_intercept_opt_step_size: np.float64 = None
    subject_level_intercept_init_vals_column_name: str = None

    def __post_init__(self):
        self.log_name = self.coeff_name + "_const"
        if self.model_method != 'constant':
            warn(f"Error model {self.model_method} is not currently implemented, defaulting to constant")
            self.model_method = 'constant'
        if self.optimization_init_val is None:
            self.optimization_init_val = np.random.rand() + 1e-6
        self.optimization_init_val = (
            np.log(self.optimization_init_val)
            if self.log_transform_init_val
            else self.optimization_init_val
        )

        c1 = self.subject_level_intercept_sd_init_val is None
        c2 = self.subject_level_intercept
        c3 = self.subject_level_intercept_sd_name is None
        if c2 and c3:
            self.subject_level_intercept_sd_name = f"omega2_{self.coeff_name}"
        if c1 and c2:
            self.subject_level_intercept_sd_init_val = np.random.rand() + 1e-6

    def to_pandas(self):
        cols = InitValsPdCols()
        row_data = {
                    cols.model_coeff: self.coeff_name,
                    cols.log_name:self.log_name ,
                    cols.model_coeff_dep_var: None,
                    cols.population_coeff: False,
                    cols.model_error: True,
                    cols.init_val: self.optimization_init_val,
                    cols.model_coeff_lower_bound: self.optimization_lower_bound,
                    cols.model_coeff_upper_bound: self.optimization_upper_bound,
                    cols.allometric: None,
                    cols.allometric_norm_value: None,
                    #Consider settings these to None as they do not currenly do anything
                        #That is, there is currently no subject level model error and it seems like
                        #it would be very difficult to estimate if it was included in the model as 
                        #such alongside the 
                    cols.subject_level_intercept: self.subject_level_intercept,
                    cols.subject_level_intercept_name: self.subject_level_intercept_sd_name,
                    cols.subject_level_intercept_sd_init_val: self.subject_level_intercept_sd_init_val,
                    cols.subject_level_intercept_init_vals_column_name: self.subject_level_intercept_init_vals_column_name,
                    cols.subject_level_intercect_sd_lower_bound: self.subject_level_intercept_sd_lower_bound,
                    cols.subject_level_intercect_sd_upper_bound: self.subject_level_intercept_sd_upper_bound,
                }
        row_data = cols.validate_df_row(row_data)
        pd_row = (pd.DataFrame([row_data], ))
        return pd_row.copy()

@dataclass
class ObjectiveFunctionBeta:
    column_name: str
    value: np.float64
    allometric_norm_value: float = None
    model_method: Literal["linear", "allometric"] = "linear"
    optimization_lower_bound: np.float64 = None
    optimization_upper_bound: np.float64 = None

    def __post_init__(self):
        # Define the allowed methods. Using a dictionary for better lookup performance
        # if the list becomes very large. You can also use a set.
        allowed_methods = ["linear", "allometric"]

        if self.model_method not in allowed_methods:
            raise ValueError(
                f"""Method '{
                    self.model_method.__name__
                }' is not an allowed method. Allowed methods are: {
                    [method.__name__ for method in allowed_methods]
                }"""
            )


@dataclass
class ODEInitVals:
    column_name: str


#    init_val_is_measured_t0_val: bool = True


def sum_of_squares_loss(y_true, y_pred):
    return np.sum((y_true - y_pred) ** 2)


def mean_squared_error_loss(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)


def huber_loss(y_true, y_pred, delta=1.0):
    resid = y_pred - y_true
    loss = huber(delta, resid)
    return np.mean(loss)

#consider changing this to allow sigma to be None, would be much more simple
def neg2_log_likelihood_loss(y_true, y_pred, sigma):
    sigma = sigma.to_numpy(dtype = np.float64)
    residuals = y_true - y_pred
    ss = np.sum(residuals**2)
    n = len(y_true)
    if len(sigma) == 0:
        sigma = np.array([np.sqrt(ss/n)])
    neg2_log_likelihood = n * np.log(2 * np.pi * sigma**2) + ss / sigma**2
    return neg2_log_likelihood[0]


def get_function_args(func):
    signature = inspect.signature(func)
    params = signature.parameters
    arg_names = [param.name.lower() for param in params.values()]
    return arg_names


def determine_ode_output_size(ode_func):
    """Reads the signature of a function to determine the length of the output. 
    This length is used in CompartmentalModel.__init__ to verify that the number of 
    columns in the data indicated to contain the per subject initial conditions (y0)
    matches the length of the defined ODE

    Args:
        ode_func (_type_): _description_

    Returns:
        _type_: _description_
    """
    try:
        source = inspect.getsource(ode_func)  # ode_func is a class method
        source = dedent(source)  # thus we need to strip out the indentation in the method to make it look like a normal function
        tree = ast.parse(source)

        for node in ast.walk(tree):
            if isinstance(node, ast.Return):
                if isinstance(node.value, ast.List):
                    return len(node.value.elts)  # Return the length of the tuple
                elif isinstance(node.value, jnp.array): #this does not detect the jnp.array, probably need to subclass it with hypothetical ast.make_ast_class?
                    return len(node.value)
                else:
                    return 0  # Not a tuple, implies a scalar (or single value)

        return None  # No return statement found

    except (TypeError, OSError):
        return None


def safe_signed_log(x):
    sign = np.sign(x)
    return sign * np.log1p(np.abs(x))


def estimate_fprime_jac(
    pop_coeffs, thetas, theta_data, apprx_fprime_j_cols_filt, y, model_obj
):
    def wrapped_solve_ivp(pop_coeffs_array):
        # pop_coeffs_array will have shape n_pop,
        # pop_coeffs_series = pd.Series(pop_coeffs_array, index = model_obj.pop_cols)
        pop_coeffs_array = (
            pop_coeffs_array.reshape(1, -1)
            if len(pop_coeffs_array.shape) == 1
            else pop_coeffs_array
        )
        pop_coeffs_inner = pd.DataFrame(
            pop_coeffs_array, dtype=pd.Float64Dtype(), columns=pop_coeffs.columns
        )
        model_coeffs_local = model_obj._generate_pk_model_coeff_vectorized(
            pop_coeffs_inner, thetas, theta_data
        )
        dep_var_preds, full_preds = model_obj._solve_ivp(model_coeffs_local, parallel=False)
        return dep_var_preds

    # the flatten is causing issues when pop_coeffs is not one row
    if pop_coeffs.shape[0] == 1:
        pop_coeffs_in = np.copy(pop_coeffs.values.flatten())
    else:
        pop_coeffs_in = np.copy(pop_coeffs.values)
    # need to call for each row in pop_coeffs_in when it is not one row long
    # this is way slower than the loop in `estimate_cdiff_jac`
    # Thus, this only works for the FO approximation, not FOCE
    J_afp = approx_fprime(pop_coeffs_in, wrapped_solve_ivp, epsilon=1e-6)
    # J_afp = J_afp.reshape(len(y), len(pop_coeffs.columns))
    # The reshape below will fail when there are less random effects than pop_coeffs
    # J_afp = J_afp.reshape(len(y), n_random_effects)
    J_afp = J_afp[:, apprx_fprime_j_cols_filt]
    return J_afp


def estimate_cdiff_jac(
    pop_coeffs, thetas, theta_data, n_random_effects, omegas_names, y, model_obj
):
    plus_pop_coeffs = pop_coeffs.copy()
    minus_pop_coeffs = pop_coeffs.copy()
    epsilon = 1e-6
    J_cd = np.zeros((len(y), n_random_effects), dtype=np.float64)
    for omega_idx, omega_i in enumerate(omegas_names):
        c = omega_i[0]
        plus_pop_coeffs[c] = plus_pop_coeffs[c] + epsilon
        plus_model_coeffs = model_obj._generate_pk_model_coeff_vectorized(
            plus_pop_coeffs, thetas, theta_data
        )
        plus_preds, full_plus_preds = model_obj._solve_ivp(
            plus_model_coeffs,
            parallel=False,
        )

        minus_pop_coeffs[c] = minus_pop_coeffs[c] - epsilon
        minus_model_coeffs = model_obj._generate_pk_model_coeff_vectorized(
            minus_pop_coeffs, thetas, theta_data
        )
        minus_preds, full_minus_preds = model_obj._solve_ivp(
            minus_model_coeffs,
            parallel=False,
        )

        J_cd[:, omega_idx] = (plus_preds - minus_preds) / (
            2 * epsilon
        )  # the central difference
    return J_cd

#@profile
def estimate_cdiff_jac_adaptive(
    pop_coeffs, thetas, theta_data, n_random_effects, omegas_names, y, model_obj
):
    """
    Estimates the Jacobian using central differences with an adaptive step size.

    The step size h for perturbing parameter x_j is calculated as:
    h_j = rel_step * |x_j| + abs_step
    where rel_step is sqrt(machine_epsilon) and abs_step is a small floor value.

    Args:
        pop_coeffs (dict): Dictionary of population coefficients.
        thetas (...): Thetas parameters.
        theta_data (...): Theta data.
        n_random_effects (int): Number of random effects (columns in Jacobian).
        omegas_names (list): List of tuples, where the first element [0] is the key
                             in pop_coeffs corresponding to the random effect.
        y (np.ndarray): Output vector from the model for the base coefficients.
                        Used here only to determine the size of the Jacobian.
        model_obj (object): An object with methods _generate_pk_model_coeff_vectorized
                            and _solve_ivp.

    Returns:
        np.ndarray: The estimated Jacobian matrix (len(y) x n_random_effects).
    """
    # Determine machine epsilon for the float type used in pop_coeffs
    # Use a default float64 if pop_coeffs is empty or types are mixed/non-float
    try:
        # Attempt to get dtype from a value, assuming dictionary values are numeric
        first_val = next(iter(pop_coeffs.values()))
        coeff_dtype = np.array(first_val).dtype
        if not np.issubdtype(coeff_dtype, np.floating):
            coeff_dtype = np.float64  # Default if not float
    except (StopIteration, TypeError):
        coeff_dtype = np.float64  # Default if empty or error

    machine_epsilon = np.finfo(coeff_dtype).eps
    rel_step = machine_epsilon ** (1 / 3)  # Relative step size factor
    # abs_step can be rel_step or a smaller fixed value like 1e-10 or machine_epsilon
    abs_step = rel_step  # Absolute step size floor (handles zero coeffs)
    # Or: abs_step = machine_epsilon

    J_cd = np.zeros((len(y), n_random_effects), dtype=coeff_dtype)  # Match dtype
    perturbed_pop_coeffs = pop_coeffs.copy()  # Work on a copy

    for omega_idx, omega_i in enumerate(omegas_names):
        c = omega_i[0]  # Key for the coefficient to perturb

        # Ensure the coefficient exists before perturbing
        if c not in pop_coeffs:
            # Option 1: Raise an error
            # raise KeyError(f"Coefficient key '{c}' from omegas_names not found in pop_coeffs")
            # Option 2: Skip this parameter (Jacobian column will be zero)
            print(f"Warning: Coefficient key '{c}' not found in pop_coeffs. Skipping.")
            continue  # Jacobian column remains zero
            # Option 3: Assume value is 0 (if appropriate for your model)
            # original_coeff_val = 0.0

        original_coeff_val = pop_coeffs[c]

        # --- Calculate adaptive step size h_j for this coefficient ---
        h_j = rel_step * np.abs(original_coeff_val) + abs_step
        h_j = h_j.values[0]
        # ---

        # --- Forward Perturbation ---
        perturbed_pop_coeffs[c] = original_coeff_val + h_j
        plus_model_coeffs = model_obj._generate_pk_model_coeff_vectorized(
            perturbed_pop_coeffs, thetas, theta_data
        )
        plus_preds, full_plus_preds = model_obj._solve_ivp(plus_model_coeffs, parallel=False)

        # --- Backward Perturbation ---
        perturbed_pop_coeffs[c] = original_coeff_val - h_j
        minus_model_coeffs = model_obj._generate_pk_model_coeff_vectorized(
            perturbed_pop_coeffs, thetas, theta_data
        )
        minus_preds, full_minus_preds = model_obj._solve_ivp(minus_model_coeffs, parallel=False)

        # --- Reset coefficient for the next iteration ---
        perturbed_pop_coeffs[c] = original_coeff_val

        # --- Central Difference Calculation ---
        # Ensure h_j is not zero if original_coeff_val was extremely small non-zero
        # and abs_step was also zero (unlikely with recommended abs_step).
        # Adding machine_epsilon avoids potential division by zero in extreme cases.
        denominator = 2.0 * h_j
        if denominator == 0:
            # Handle cases where h_j calculated to zero - shouldn't happen with abs_step > 0
            # If it does, the gradient is likely zero or numerically unstable anyway.
            # You might log a warning or set the column to zero explicitly.
            print(
                f"Warning: Calculated step size h_j is zero for coefficient {c}. Jacobian column set to zero."
            )
            J_cd[:, omega_idx] = 0.0
        else:
            J_cd[:, omega_idx] = (plus_preds - minus_preds) / denominator

    return J_cd


# This function needs to be updated to allow the dependent variable to be on the log scale


def estimate_jacobian(
    pop_coeffs: pd.DataFrame,
    thetas: pd.DataFrame,
    theta_data: List[pd.DataFrame],
    omega_names: List,
    y: np.array,
    model_obj,
    use_fprime: bool = True,
    use_cdiff: bool = True,
    use_adaptive=True,
    use_numdifftools=False,
):
    n_random_effects = len(omega_names)
    apprx_fprime_j_cols_filt = [
        pc in [i[0] for i in omega_names] for pc in pop_coeffs.columns
    ]
    J_afp = None
    J_cd = None
    J_cd_adap = None
    use_nonadaptive = False
    if use_fprime:  # this method currently only works when there is only one pop_coeffs
        J_afp = estimate_fprime_jac(
            pop_coeffs, thetas, theta_data, apprx_fprime_j_cols_filt, y, model_obj
        )
    if use_cdiff:
        if use_adaptive:
            J_cd_adap = estimate_cdiff_jac_adaptive(
                pop_coeffs, thetas, theta_data, n_random_effects, omega_names, y, model_obj
            )
        if use_nonadaptive: #for debugging
            J_cd = estimate_cdiff_jac(
                pop_coeffs, thetas, theta_data, n_random_effects, omega_names, y, model_obj
            )
        if use_adaptive and use_nonadaptive:
            if np.any(np.abs((J_cd_adap - J_cd)) > 1e-6):
                debug_this = True
                
    J = [i for i in [J_cd_adap,J_afp, J_cd] if i is not None][0]
    return J


def estimate_cov_chol(J, y_groups_idx, y, residuals, sigma2, omegas2, model_obj):
    # V_all = []
    log_det_V = 0
    L_all = []
    try:
        for sub in model_obj.unique_groups:
            filt = y_groups_idx == sub
            J_sub = J[filt]
            n_timepoints = len(J_sub)
            R_i = sigma2 * np.eye(n_timepoints)  # Constant error
            # Omega = np.diag(omegas**2) # Construct D matrix from omegas
            V_i = R_i + J_sub @ omegas2 @ J_sub.T

            L_i, lower = cho_factor(V_i)  # Cholesky of each V_i
            L_all.append(L_i)
            log_det_V += 2 * np.sum(np.log(np.diag(L_i)))  # log|V_i|

        L_block = block_diag(*L_all)  # key change from before
        V_inv_residuals = cho_solve((L_block, True), residuals)
        neg2_ll_chol = (
            log_det_V + residuals.T @ V_inv_residuals + len(y) * np.log(2 * np.pi)
        )
        
    except np.linalg.LinAlgError:
        neg2_ll_chol = np.inf
        print("Cholesky decomposition failed with args: ")
        print(f"sub: {sub}")
        print(f"J_sub: {J_sub}")
        print(f"n_timepoints: {n_timepoints}")
        print(f"R_i: {R_i}")
        print(f"omegas2: {omegas2}")
        print("Returning infinity.")


    return neg2_ll_chol


def estimate_cov_naive(
    J,
    y_groups_idx,
    y,
    residuals,
    sigma2,
    omega2,
    n_individuals,
    n_random_effects,
):
    J_vec = create_vectorizable_J(J, y_groups_idx, n_random_effects)
    Omega_expanded = np.kron(np.eye(n_individuals), omega2)
    covariance_matrix = (
        J_vec @ Omega_expanded @ J_vec.T
        + np.diag(np.full(len(y), sigma2))
        + 1e-6 * np.eye(len(y))
    )
    det_cov_matrix = np.linalg.det(covariance_matrix)
    if (
        (det_cov_matrix == 0)
        or (det_cov_matrix == np.inf)
        or (det_cov_matrix == -np.inf)
    ):
        need_debug = True
    inv_cov_matrix = np.linalg.inv(covariance_matrix)
    # this rarely is usuable due to inf or zero determinant when vectorized
    direct_neg2_ll = (
        len(y) * np.log(2 * np.pi)
        + np.log(det_cov_matrix)
        + residuals.T @ inv_cov_matrix @ residuals
    )
    return direct_neg2_ll


def estimate_cov_naive_subj(J, y_groups_idx, residuals, sigma2, omega2, model_obj):
    per_sub_direct_neg2_ll = 0.0
    debug_extreme_J = {}
    debug_near_zero_resid = {}
    debug_cov_diag_near_zero = {}
    cov_matrix_i = []
    for sub_idx, sub in enumerate(model_obj.unique_groups):
        filt = y_groups_idx == sub
        J_sub = J[filt]
        residuals_sub = residuals[filt]
        if np.any(np.abs(J_sub) < 1e-5) or np.any(np.abs(J_sub) > 1e5):
            debug_extreme_J[sub_idx] = J_sub
        n_timepoints = len(J_sub)
        covariance_matrix_sub = (
            J_sub @ omega2 @ J_sub.T
            + np.diag(np.full(n_timepoints, sigma2))
            + 1e-6 * np.eye(n_timepoints)
        )
        cov_matrix_i.append(covariance_matrix_sub)
        if np.any(np.abs(np.diag(covariance_matrix_sub)) < 1e-5):
            debug_cov_diag_near_zero[sub_idx] = np.diag(covariance_matrix_sub)

        if np.all(np.abs(residuals_sub) < 1e-5) or np.all(np.abs(residuals_sub) > 1e5):
            debug_near_zero_resid[sub_idx] = residuals_sub
        det_cov_matrix_i = np.linalg.det(covariance_matrix_sub)
        inv_cov_matrix_i = np.linalg.inv(covariance_matrix_sub)
        neg2_log_likelihood_i = (
            n_timepoints * np.log(2 * np.pi)
            + np.log(det_cov_matrix_i)
            + residuals_sub.T @ inv_cov_matrix_i @ residuals_sub
        )
        per_sub_direct_neg2_ll = per_sub_direct_neg2_ll + neg2_log_likelihood_i
    return per_sub_direct_neg2_ll


#@profile
def estimate_neg_log_likelihood(
    J,
    y_groups_idx,
    y,
    residuals,
    sigma2,
    omegas2,
    n_individuals,
    n_random_effects,
    model_obj,
    cholsky_cov=True,
    naive_cov_vec=False,
    naive_cov_subj=False,
):
    cholsky_neg_ll = None
    naive_vec_neg_ll = None
    naive_subj_neg_ll = None
    if cholsky_cov:
        cholsky_neg_ll = estimate_cov_chol(
            J, y_groups_idx, y, residuals, sigma2, omegas2, model_obj
        )
    if naive_cov_vec:
        naive_vec_neg_ll = estimate_cov_naive(
            J,
            y_groups_idx,
            y,
            residuals,
            sigma2,
            omegas2,
            n_individuals,
            n_random_effects,
        )
    if naive_cov_subj:
        naive_subj_neg_ll = estimate_cov_naive_subj(
            J, y_groups_idx, residuals, sigma2, omegas2, model_obj
        )
    neg_ll = [
        i
        for i in [cholsky_neg_ll, naive_vec_neg_ll, naive_subj_neg_ll]
        if i is not None
    ][0]

    return neg_ll


#@profile
def _estimate_b_i(
    model_obj,
    pop_coeffs,
    thetas,
    beta_data,
    sigma2,
    Omega2,
    omega_diag_names,
    b_i_init,
    ode_t0_val,
    time_mask_i,
    y_i,
    sub,
    debug_print=debug_print,
):
    """Estimates b_i for a *single* individual using Newton-Raphson (or similar)."""

    def conditional_log_likelihood(
        b_i,
        y_i,
        pop_coeffs,
        thetas,
        beta_data,
        sigma2,
        Omega2,
        model_obj,
        debug_print=debug_print,
    ):
        # Combine the population coefficients and b_i for this individual
        debug_print("INNER OPTIMIZATION START ===================")
        # debug_print(f"inner_opt_calls: {inner_opt_calls}\n")
        debug_print(f"sub: {sub}\n")
        debug_print(f"b_i: {b_i}\n")
        debug_print(f"pop_coeffs: {pop_coeffs}\n")
        debug_print(f"thetas: {thetas}\n")
        debug_print(f"beta_data: {beta_data}\n")
        debug_print(f"sigma2: {sigma2}\n")
        debug_print(f"Omega: {Omega2}\n")

        check_pos_inf = np.any(np.isinf(b_i))
        check_neg_inf = np.any(np.isneginf(b_i))
        if check_pos_inf or check_neg_inf:
            warnings.warn(
                f"Estimated b_i for subject {sub} was infinite, setting b_i to zero."
            )
            b_i[check_pos_inf] = 0
            b_i[check_neg_inf] = 0
        combined_coeffs = pop_coeffs.copy()
        # Ensure b_i is a Series with correct index for merging

        b_i = (
            b_i.reshape(1, -1) if len(b_i) == 1 else b_i
        )  # not sure if this is necessary
        b_i_df = pd.DataFrame(
            b_i.reshape(1, -1), dtype=pd.Float64Dtype(), columns=omega_diag_names
        )
        b_i_df.columns = pd.MultiIndex.from_tuples(b_i_df.columns)

        for col in combined_coeffs.columns:
            if col in b_i_df.columns:
                # not sure why these need to be flattened now, but that seems like the case.
                # these are flattened elsewhere, orginally didn't need to be b/v b_i_df was b_i_series
                # and this is the only place where pd.Series is being used, although it is probably
                # better to use pd.Series
                combined_coeffs[col] = (
                    pop_coeffs[col].values + b_i_df[col].values.flatten()
                )
        # Generate the model coefficients for this individual
        model_coeffs_i = model_obj._generate_pk_model_coeff_vectorized(
            combined_coeffs, thetas, beta_data, expected_len_out=1
        )
        # Solve the ODEs for this individual
        bail_check1 = np.any(np.isinf(model_coeffs_i.to_numpy().flatten()))
        bail_check2 = np.any(model_coeffs_i.to_numpy().flatten() < 1e-9)
        if bail_check1 or bail_check2:
            neg2_ll_data = 1e12
        else:
            preds_i, full_preds_i = model_obj._solve_ivp(
                model_coeffs_i, ode_t0_val, time_mask_i, parallel=False
            )
            # compute residuals
            residuals_i = y_i - preds_i
            # Calculate the negative conditional log-likelihood
            error_model = 'additive'
            if error_model == 'additive':
                n_t = len(y_i)
                sum_sq_residuals = np.sum(residuals_i**2)
                neg2_ll_data = (n_t * np.log(2 * np.pi) 
                                    + n_t * np.log(sigma2) 
                                    + sum_sq_residuals / sigma2)
                assert len(neg2_ll_data) == 1
                neg2_ll_data = neg2_ll_data[0]
            
        b_i_flat = b_i.flatten()
        n_random_effects = len(b_i_flat)

        try:
            # 1. Decompose Omega2 into its Cholesky factor L.
            # This serves as a robust check that Omega2 is valid (positive-definite).
            L = np.linalg.cholesky(Omega2)
            
            # 2. Calculate the log-determinant from L.
            log_det_omega2 = 2 * np.sum(np.log(np.diag(L)))
            
            # 3. Calculate the quadratic penalty term b_i.T * inv(Omega2) * b_i
            # This is done by solving the linear system L*z = b_i for z, which is 
            # equivalent to z = inv(L)*b_i. cho_solve is highly optimized for this.
            z = cho_solve((L, True), b_i_flat) # The 'True' indicates L is lower-triangular
            prior_penalty = b_i_flat @ z

        except np.linalg.LinAlgError:
            # This will trigger if the Omega2 from the outer loop is not positive-definite.
            # This is the correct way to penalize an invalid Omega matrix.
            return np.inf

        neg2ll_prior = (n_random_effects * np.log(2 * np.pi) 
                                      + log_det_omega2 
                                      + prior_penalty)
        
        
        debug_print(f"neg2 log_likelihood_data: {neg2_ll_data}\n")
        debug_print(f"neg2 log_likelihood_prior: {neg2ll_prior}\n")
        debug_print(
            f"total neg2 log_likelihood: {neg2_ll_data + neg2ll_prior}\n"
        )
        debug_print("INNER OPTIMIZATION END ===================")
        loss_out = (neg2_ll_data + neg2ll_prior)
        return loss_out

    # y_i = model_obj.y[model_obj.y_groups == b_i_init.name] #b_i_init.name will contain subject id
    bound_bi = False
    if bound_bi:
        b_i_bounds = []
        if np.any(b_i_init == 0):
            for omega in np.diag(Omega2) ** 0.5:  # Iterate through standard deviations
                lower_bound = -6 * omega
                upper_bound = 6 * omega
                b_i_bounds.append((lower_bound, upper_bound))
        else:
            for b_i in b_i_init.to_numpy().flatten():
                lower_bound = b_i - np.abs(
                    2 * b_i
                )  # 3 is a hyperparameter that should be visible to the user.
                upper_bound = b_i + np.abs(2 * b_i)
                b_i_bounds.append((lower_bound, upper_bound))
        debug_print(f"INNER b_i_bounds: {b_i_bounds}")
    else:
        b_i_bounds = None
    # Use scipy.optimize.minimize for the inner optimization
    result_b_i = minimize(
        conditional_log_likelihood,
        b_i_init.values.flatten(),  # Initial guess for b_i (flattened)
        args=(y_i, pop_coeffs, thetas, beta_data, sigma2, Omega2, model_obj),
        method="L-BFGS-B",
        bounds=b_i_bounds,
        #tol = 1e-4
        # tol = 1e-6
    )

    b_i_estimated = pd.DataFrame(
        result_b_i.x.reshape(1, -1),
        dtype=pd.Float64Dtype(),
        columns=b_i_init.columns,
    )
    
    #hess_inv = result_b_i.hess_inv

    return b_i_estimated, result_b_i


#@profile
def FOCE_approx_ll_loss(
    pop_coeffs,
    sigma,
    omegas,
    thetas,
    theta_data,
    model_obj,
    FO_b_i_apprx=None,
    tqdm_bi=False,
    debug=None,
    debug_print=debug_print,
    focei = False,
    use_full_omega = True,
    optimize_omega_on_log_scale = True,
    optmize_sigma_on_log_scale = True,
    use_surrogate_neg2ll = False,
    **kwargs,
):
    loss_is_apprx_neg2ll = not use_surrogate_neg2ll
    debug_print("Objective Call Start")
    y = np.copy(model_obj.y)
    y_groups_idx = np.copy(model_obj.y_groups)
    omegas_names = list(omegas.columns)
    omega_diag_names = list(model_obj.subject_level_intercept_sds.columns)
    omegas_diag_size = model_obj.n_subject_level_intercept_sds
    omegas = omegas.to_numpy(dtype = np.float64()).flatten()
    if use_full_omega:
        update_idx = model_obj.omega_lower_chol_idx
        omegas_lchol = np.zeros((omegas_diag_size, omegas_diag_size), dtype = np.float64)
        for idx, np_idx in enumerate(update_idx):
            omegas_lchol[np_idx] = omegas[idx]
        if optimize_omega_on_log_scale:
            omegas_diag = np.diag(omegas_lchol)
            omegas_diag = np.exp(omegas_diag)
            np.fill_diagonal(omegas_lchol, omegas_diag)
        omegas2 = omegas_lchol @ omegas_lchol.T
    else:
          # omegas as SD, we want Variance, thus **2 below
        if optimize_omega_on_log_scale:
            omegas = np.exp(omegas)
        omegas2 = np.diag(
            omegas**2
        )  # FO assumes that there is no cov btwn the random effects, thus off diags are zero
        #this is not actually FO's assumption, but a simplification, 
    sigma = sigma.to_numpy(dtype=np.float64)[0]
    if optmize_sigma_on_log_scale:
        sigma = np.exp(sigma)
    sigma2 = sigma**2
    n_individuals = len(model_obj.unique_groups)
    n_random_effects = omegas_diag_size
    debug_print(
        "Inner Loop Optimizing b_i ================= INNER LOOP =================="
    )
    b_i_estimates = []
    b_i_hess_invs = []
    b_i_objfs = []
    if tqdm_bi:
        iter_obj = tqdm(model_obj.unique_groups)
    else:
        iter_obj = model_obj.unique_groups
    for sub_idx, sub in enumerate(iter_obj):
        FO_b_i_approx_exists = False
        if FO_b_i_apprx is not None:
            if FO_b_i_apprx.size > 0:
                FO_b_i_approx_exists = True
        b_i_init = (
            FO_b_i_apprx.iloc[sub_idx, :].to_numpy().flatten()
            if FO_b_i_approx_exists
            else np.zeros(n_random_effects)
        )
        b_i_init_s = pd.Series(b_i_init, index=omega_diag_names, name=sub)
        b_i_init = pd.DataFrame(
            b_i_init.reshape(1, -1), columns=omega_diag_names, dtype=pd.Float64Dtype()
        )
        b_i_init.columns = pd.MultiIndex.from_tuples(b_i_init.columns)
        thetas_i = thetas.iloc[sub_idx, :] if len(thetas) > 1 else thetas
        theta_data_i = (
            theta_data.iloc[sub_idx, :] if len(theta_data) > 1 else theta_data
        )
        ode_t0_i = model_obj.ode_t0_vals.iloc[[sub_idx], :]
        time_mask_i = model_obj.time_mask[
            sub_idx, :
        ]  # very confusing to have these sometimes be arrays
        y_i = model_obj.y[model_obj.y_groups == sub]
        debug_print("INNER LOOP VALUES IN START =================")
        debug_print(f"sub_idx: {sub_idx}\n")
        debug_print(f"sub: {sub}\n")
        debug_print(f"b_i: {b_i_init}\n")
        debug_print(f"pop_coeffs: {pop_coeffs}\n")
        debug_print(f"thetas_i: {thetas_i}\n")
        debug_print(f"theta_data_i: {theta_data_i}\n")
        debug_print(f"ode_t0_i: {ode_t0_i}\n")
        debug_print(f"time_mask_i: {time_mask_i}\n")
        debug_print(f"y_i: {y_i}\n")
        debug_print(f"omegas2: {omegas2}")
        debug_print("INNER LOOP VALUES IN END ===================")

        b_i_est, result_b_i = _estimate_b_i(
            model_obj,
            pop_coeffs,
            thetas_i,
            theta_data_i,
            sigma2,
            omegas2,
            omega_diag_names, 
            b_i_init,
            ode_t0_i,
            time_mask_i,
            y_i,
            sub,
        )
        b_i_hess_inv = result_b_i.hess_inv
        b_i_objf = result_b_i.fun
        b_i_estimates.append(b_i_est)
        b_i_hess_invs.append(b_i_hess_inv)
        b_i_objfs.append(b_i_objf)

    b_i_estimates = pd.concat(b_i_estimates)
    b_i_estimates.columns = pd.MultiIndex.from_tuples(b_i_estimates.columns)
    objf_cond_neg2ll = np.sum(np.array(b_i_objfs))
    
    if loss_is_apprx_neg2ll:
        combined_coeffs = pd.DataFrame(
            np.tile(pop_coeffs.values, (b_i_estimates.shape[0], 1)),
            dtype=np.float64,
            columns=pop_coeffs.columns,
        )
        for col in combined_coeffs.columns:
            if col in b_i_estimates.columns:
                # so much fuckery with these df . . .
                combined_coeffs[col] = (
                    combined_coeffs[col].values + b_i_estimates[col].values.flatten()
                )

        model_coeffs = model_obj._generate_pk_model_coeff_vectorized(
            combined_coeffs, thetas, theta_data
        )
        #check if the model coeffs are valid
        bail_check1 = np.any(np.isinf(model_coeffs.to_numpy().flatten()))
        bail_check2 = np.any(model_coeffs.to_numpy().flatten() < 1e-9)
        if bail_check1 or bail_check2:
                neg2_ll = 1e12
                preds = None
                full_preds = None
        else:
            preds, full_preds = model_obj._solve_ivp(
                model_coeffs,
                parallel=False,
            )
            residuals = y - preds

            apprx_fprime_jac = False
            central_diff_jac = True
            J = estimate_jacobian(
                combined_coeffs,
                thetas,
                theta_data,
                omega_diag_names,
                y,
                model_obj,
                use_fprime=apprx_fprime_jac,
                use_cdiff=central_diff_jac,
            )
            #check if the jacobian is valid
            jcheck1 = not np.all(np.isfinite(J))
            jcheck2 = np.all(J == 0)
            if jcheck1 or jcheck2:
                neg2_ll = 1e12
                preds = None
                full_preds = None
            else:
                if model_obj.ode_t0_vals_are_subject_y0:
                    drop_idx = model_obj.subject_y0_idx
                    J = np.delete(J, drop_idx, axis=0)
                    residuals = np.delete(residuals, drop_idx)
                    y = np.delete(y, drop_idx)
                    y_groups_idx = np.delete(y_groups_idx, drop_idx)

                direct_det_cov = False
                per_sub_direct_neg_ll = False
                cholsky_cov = True
                neg2_ll = estimate_neg_log_likelihood(
                    J,
                    y_groups_idx,
                    y,
                    residuals,
                    sigma2,
                    omegas2,
                    n_individuals,
                    n_random_effects,
                    model_obj,
                    cholsky_cov=cholsky_cov,
                    naive_cov_vec=direct_det_cov,
                    naive_cov_subj=per_sub_direct_neg_ll,
                )
                
                
                
    else:
        neg2_ll = objf_cond_neg2ll
        preds = None
        full_preds = None

    if focei:
        interaction_term = 0
        calculation_successful = True 

        # Loop through the inverse Hessians from your optimizer results
        for hess_inv_i in b_i_hess_invs:
            try:
                # 1. Apply Cholesky directly to the INVERSE Hessian.
                # This serves as our stability and convergence check.
                L_inv_i = np.linalg.cholesky(hess_inv_i.todense())
                
                # 2. Calculate the log-determinant of the INVERSE Hessian.
                logdet_H_inv_i = 2 * np.sum(np.log(np.diag(L_inv_i)))
                
                # 3. The log-determinant of H is the NEGATIVE of the above.
                logdet_H_i = -logdet_H_inv_i
                
                interaction_term += logdet_H_i

            except np.linalg.LinAlgError as e:
                # This block executes if hess_inv_i is not positive-definite,
                # indicating a failure in the inner optimization step.
                calculation_successful = False
                raise e
        neg2_ll = neg2_ll + interaction_term
        
    debug_print(
                    "Objective Call Complete ============= OBEJECTIVE CALL COMPLETE ======================="
                )
    debug_print(f"Loss: {neg2_ll}\n")
    debug_print(f"b_i_estimates: {b_i_estimates}\n")
    return neg2_ll, b_i_estimates, (preds, full_preds)

def FOCEi_approx_ll_loss(
    pop_coeffs,
    sigma,
    omegas,
    thetas,
    theta_data,
    model_obj,
    FO_b_i_apprx=None,
    tqdm_bi=False,
    debug=None,
    debug_print=debug_print,
    use_full_omega = True,
    optimize_omega_on_log_scale = True,
    optmize_sigma_on_log_scale = True,
    loss_is_apprx_neg2ll = False,
    **kwargs
):

    res_collection = FOCE_approx_ll_loss(
        pop_coeffs,
        sigma,
        omegas,
        thetas,
        theta_data,
        model_obj,
        FO_b_i_apprx=FO_b_i_apprx,
        tqdm_bi=tqdm_bi,
        debug=debug,
        debug_print=debug_print,
        focei = True,
        use_full_omega = use_full_omega,
        optimize_omega_on_log_scale=optimize_omega_on_log_scale,
        optmize_sigma_on_log_scale = optmize_sigma_on_log_scale,
        loss_is_apprx_neg2ll = loss_is_apprx_neg2ll,
        **kwargs,)
    
    return res_collection

#@profile
def FO_approx_ll_loss(
    pop_coeffs,
    sigma,
    omegas,
    thetas,
    theta_data,
    model_obj,
    solve_for_omegas=False,
    use_full_omega = True,
    optimize_omega_on_log_scale = True,
    optmize_sigma_on_log_scale = True,
    **kwargs,
):
    # unpack some variables locally for clarity
    y = np.copy(model_obj.y)
    y_groups_idx = np.copy(model_obj.y_groups)
    omegas_names = list(omegas.columns)
    omega_diag_names = list(model_obj.subject_level_intercept_sds.columns)
    omegas = omegas.to_numpy(
            dtype=np.float64
        ).flatten()
    omegas_diag_size = model_obj.n_subject_level_intercept_sds
    if use_full_omega:
        update_idx = model_obj.omega_lower_chol_idx
        omegas_lchol = np.zeros((omegas_diag_size, omegas_diag_size), dtype = np.float64)
        for idx, np_idx in enumerate(update_idx):
            omegas_lchol[np_idx] = omegas[idx]
        if optimize_omega_on_log_scale:
            omegas_diag = np.diag(omegas_lchol)
            omegas_diag = np.exp(omegas_diag)
            np.fill_diagonal(omegas_lchol, omegas_diag)
        omegas2 = omegas_lchol @ omegas_lchol.T
    else:
          # omegas as SD, we want Variance, thus **2 below
        if optimize_omega_on_log_scale:
            omegas = np.exp(omegas)
        omegas2 = np.diag(
            omegas**2
        )  # FO assumes that there is no cov btwn the random effects, thus off diags are zero
        #this is not actually FO's assumption, but a simplification, 
    sigma = sigma.to_numpy(dtype=np.float64)[0]
    if optmize_sigma_on_log_scale:
        sigma = np.exp(sigma)
    sigma2 = sigma**2
    n_individuals = len(model_obj.unique_groups)
    n_random_effects = omegas_diag_size

    # estimate model coeffs when the omegas are zero -- the first term of the taylor exapansion apprx
    model_coeffs = model_obj._generate_pk_model_coeff_vectorized(
        pop_coeffs, thetas, theta_data
    )
    bail_check1 = np.any(np.isinf(model_coeffs.to_numpy().flatten()))
    bail_check2 = np.any(model_coeffs.to_numpy().flatten() < 1e-9)
    if bail_check1 or bail_check2:
        neg2_ll = 1e12
        preds = None
        full_preds = None
    else:
        # would be good to create wrapper methods inside of the model obj with these args (eg. `parallel = model_obj.parallel`)
        # prepopulated with partial
        preds, full_preds = model_obj._solve_ivp(
            model_coeffs,
            parallel=False,
        )
        residuals = y - preds

        # estimate jacobian
        # there is something going on with the way this is filtered to use fprime and
        # when there are multiple omegas
        apprx_fprime_jac = False
        central_diff_jac = True
        use_adaptive = True
        J = estimate_jacobian(
            pop_coeffs,
            thetas,
            theta_data,
            omega_diag_names,
            y,
            model_obj,
            use_fprime=apprx_fprime_jac,
            use_cdiff=central_diff_jac,
            use_adaptive=use_adaptive,
        )

        if np.all(J == 0):
            raise ValueError("All elements of the Jacobian are zero")
        # drop initial values from relevant arrays if `model_obj.ode_t0_vals_are_subject_y0`
        # perfect predictions can cause issues during optimization and also add no information to the loss
        # If there are any subjects with only one data point this will fail by dropping the entire subject
        if model_obj.ode_t0_vals_are_subject_y0:
            drop_idx = model_obj.subject_y0_idx
            J = np.delete(J, drop_idx, axis=0)
            residuals = np.delete(residuals, drop_idx)
            y = np.delete(y, drop_idx)
            y_groups_idx = np.delete(y_groups_idx, drop_idx)

        # Estimate the covariance matrix, then estimate neg log likelihood
        direct_det_cov = False
        per_sub_direct_neg_ll = False
        cholsky_cov = True
        neg2_ll = estimate_neg_log_likelihood(
            J,
            y_groups_idx,
            y,
            residuals,
            sigma2,
            omegas2,
            n_individuals,
            n_random_effects,
            model_obj,
            cholsky_cov=cholsky_cov,
            naive_cov_vec=direct_det_cov,
            naive_cov_subj=per_sub_direct_neg_ll,
        )

        # if predicting or debugging, solve for the optimal b_i given the first order apprx
        # perhaps b_i approx is off in the 2cmpt case bc the model was learned on t1+ w/
        # t0 as the intial condition but now t0 is in the data w/out a conc in the DV
        # col, this should make the resdiduals very wrong
    b_i_approx = np.zeros((n_individuals, n_random_effects))
    if solve_for_omegas:
        for sub_idx, sub in enumerate(model_obj.unique_groups):
            filt = y_groups_idx == sub
            J_sub = J[filt]
            residuals_sub = residuals[filt]
            try:
                # Ensure omegas2 is invertible (handle near-zero omegas)
                # Add a small value to diagonal for stability if needed, or use pinv
                L = np.linalg.cholesky(omegas2)
                L_inv = np.linalg.inv(L)
                omega_inv = L_inv.T @ L_inv

                # Corrected matrix A
                A = J_sub.T @ J_sub + sigma2 * omega_inv
                # Right-hand side
                rhs = J_sub.T @ residuals_sub
                # Solve
                b_i_approx[sub_idx, :] = np.linalg.solve(A, rhs)

            except np.linalg.LinAlgError:
                print(
                    f"Warning: Linear algebra error (likely singular matrix) for subject {sub}. Setting b_i to zero."
                )

            except Exception as e:
                print(f"Error calculating b_i for subject {sub}: {e}")

    return neg2_ll, b_i_approx, (preds, full_preds)


# @njit
def create_vectorizable_J(J, groups_idx, n_random_effects):
    unique_groups = np.unique(groups_idx)
    J_reshaped = np.zeros((len(J), len(unique_groups) * n_random_effects))
    start_row = 0
    for g_idx, group in enumerate(unique_groups):
        n_timepoints = np.sum(groups_idx == group)
        end_row = start_row + n_timepoints
        for j in range(n_random_effects):
            # start_row = g_idx * n_timepoints
            # end_row = (g_idx + 1) * n_timepoints
            start_col_original = j  # Use j directly
            start_col_reshaped = g_idx * n_random_effects + j
            end_col_reshaped = start_col_reshaped + 1
            J_tmp = J[start_row:end_row, start_col_original : start_col_original + 1]
            J_reshaped[start_row:end_row, start_col_reshaped:end_col_reshaped] = J_tmp
        start_row = end_row
    return J_reshaped


ALLOWED_MINIMIZE_METHODS: Tuple[str, ...] = tuple(MINIMIZE_METHODS_NEW_CB)


def optimize_with_checkpoint_joblib(
    func,
    x0,
    checkpoint_filename,
    *args,
    verbose_callback=False,
    n_checkpoint: int = 0,
    warm_start=False,
    tol=None,
    minimize_method: ALLOWED_MINIMIZE_METHODS = "l-bfgs-b",
    **kwargs,
):
    """
    Optimizes a function using scipy.optimize.minimize() with checkpointing every n iterations,
    using joblib for saving and loading checkpoints.

    Args:
        func: The objective function to be minimized.
        x0: The initial guess.
        n_checkpoint: The number of iterations between checkpoints.
        checkpoint_filename: The filename to save checkpoints to.
        *args: Additional positional arguments to be passed to minimize().
        **kwargs: Additional keyword arguments to be passed to minimize().

    Returns:
        The optimization result from scipy.optimize.minimize().
    """

    iteration = 0

    # Try to load a previous checkpoint if it exists
    check_name = checkpoint_filename.replace(".jb", "")
    if not os.path.exists("logs"):
        os.mkdir("logs")
    checkpoints = [i.replace(".jb", "") for i in os.listdir("logs") if check_name in i]
    max_check_idx = [i.split("__")[-1] for i in checkpoints if len(i.split("__")) > 1]
    try:
        max_check_idx = [int(i) for i in max_check_idx]
    except ValueError:
        max_check_idx = []
    max_check_idx = f"__{np.max(max_check_idx)}" if len(max_check_idx) > 1 else ""
    checkpoint_filename = os.path.join("logs", check_name + f"{max_check_idx}.jb")
    if warm_start:
        try:
            checkpoint = load(checkpoint_filename)
            x0 = checkpoint["x"]
            iteration = checkpoint["iteration"]
            print(f"Resuming optimization from iteration {iteration}")
        except FileNotFoundError:
            print("No checkpoint found, starting from initial guess.")
        except Exception as e:
            print(f"Error loading checkpoint: {e}, starting from initial guess.")

    def callback_with_checkpoint(xk, checkpoint_filename):
        nonlocal iteration
        iteration += 1
        # print(iteration)
        if iteration % n_checkpoint == 0:
            checkpoint = {"x": xk, "iteration": iteration}
            checkpoint_filename = checkpoint_filename.replace(
                ".jb", f"__{iteration}.jb"
            )
            dump(checkpoint, checkpoint_filename)
            print(f"Iteration {iteration}: Checkpoint saved to {checkpoint_filename}")
        # print('no log')

    # Ensure callback is not already in kwargs
    if n_checkpoint > 0:
        if "callback" not in kwargs:
            kwargs["callback"] = partial(
                callback_with_checkpoint, checkpoint_filename=checkpoint_filename
            )
        else:
            # If callback exists, combine it with the existing one
            user_callback = kwargs["callback"]

            def combined_callback(xk):
                callback_with_checkpoint(xk, checkpoint_filename)
                user_callback(xk)

            kwargs["callback"] = combined_callback

    result = minimize(
        func,
        x0,
        *args,
        method=minimize_method,
        tol=tol,
        options={"disp": False, 
                 },
        **kwargs,
    )

    # Remove checkpoint file at end.
    # try:
    #    os.remove(checkpoint_filename)
    # except:
    #    pass

    return result

@dataclass
class FitResult:
    """
    A data class to store the results of a fitting procedure.
    """
    fit_method: Literal['scipy', 'jaxopt', 'optax']
    """The optimization library used for the fit."""

    x: jnp.ndarray | np.ndarray
    """The optimized parameters, as either a JAX or NumPy array."""

    state: Tuple | OptimizeResult
    """
    The final state of the optimizer. This can be a tuple for stateful
    optimizers like optax or a Scipy `OptimizeResult` object.
    """
    fun: np.float64|jnp.float64
    
    nit:np.int32|jnp.int32
    
    success:bool
    
    nfev:Optional[np.int32|jnp.int32] = None
    
    aux:Optional[dict] = None
    
    optx_result:Optional[eqx.Enumeration] = None
    
    optx_sol:Optional[optx.Solution] = None
    
    b_i:jnp.ndarray | np.ndarray = field(init=False)
    
    pred_y:jnp.ndarray | np.ndarray = field(init=False)
    
    _loss_bundle:Tuple = field(init=False)
    
    neg2ll:np.float64|jnp.float64 = field(init=False)
    
    pred_df:pd.DataFrame = field(init=False)
    
    param_summary:pd.DataFrame = field(init=False)
    
    subject_ode_params_PRED: pd.DataFrame = field(init=False)
    
    subject_ode_params_IPRED: pd.DataFrame = field(init=False)
    
    subject_pk_params_PRED: pd.DataFrame = field(init=False)
    
    subject_pk_params_IPRED: pd.DataFrame = field(init=False)
    
    aic:np.float64|jnp.float64 = field(init=False)
    
    bic:np.float64|jnp.float64 = field(init=False)
    
    metrics:pd.DataFrame = field(init=False)

@flax.struct.dataclass
class ParamsIdx:
    pop: tuple
    sigma_add: tuple
    sigma_prop: tuple
    omega: tuple
    theta: tuple
    


def calculate_cwres_cpred(value_out, loss_static_kwargs, ):
    """
    Post-processes the auxiliary outputs of the FOCEi objective to calculate 
    Conditional Population Predictions (CPRED) and Conditional Weighted Residuals (CWRES)
    using the Lindstrom-Bates first-order Taylor expansion (Hooker et al. 2007).
    
    Arguments:
      value_out: dict, the aux dictionary returned by approx_neg2ll_loss_jax
      padded_y: list of arrays, the original DV observation batches
      time_mask_y: list of boolean arrays, masks for valid observations
      subject_ode_active_status: boolean array (n_subjects, n_batches), active occasions
      
    Returns:
      cpred_padded: list of arrays matching padded_y shape containing CPREDs
      cwres_padded: list of arrays matching padded_y shape containing CWRES
    """
    
    padded_y = loss_static_kwargs['padded_y']
    time_mask_y = loss_static_kwargs['time_mask_y']
    subject_ode_active_status = loss_static_kwargs['subject_ode_active_status']
    
    # Extract components from the JAX output dictionary
    b_i = np.array(value_out['b_i'])                                # Shape: (n_subjects, n_eta)
    omega2 = np.array(value_out['omega2'])                          # Shape: (n_eta, n_eta)
    sigma2_add = np.array(value_out['sigma2_add'])                  # Additive error variance
    sigma_prop = np.array(value_out['sigma_prop'])                  # Proportional error variance
    padded_pred_y = value_out['padded_pred_y']                      # IPRED batches
    J_conc_wrt_eta_masked = value_out['J_conc_wrt_eta_masked']      # Jacobian batches
    
    n_batches = len(padded_pred_y)
    n_subjects = b_i.shape[0]
    
    # Initialize output lists with the exact same padded shapes
    cpred_padded_list = [np.zeros_like(y) for y in padded_y]
    cwres_padded_list = [np.zeros_like(y) for y in padded_y]
    
    for batch_idx in range(n_batches):
        ode_i_sigma_prop = sigma_prop[batch_idx]
        ode_i_sigma2_add = sigma2_add[batch_idx]
        for subj_idx in range(n_subjects):
            # Skip if this subject is not active in this batch/occasion
            if not subject_ode_active_status[subj_idx, batch_idx]:
                continue
                
            # 1. Extract valid (unmasked) data for this specific subject
            mask = np.array(time_mask_y[batch_idx][subj_idx], dtype=bool)
            if not np.any(mask):
                continue # No valid observations for this subject in this batch
                
            dv_i = np.array(padded_y[batch_idx][subj_idx][mask])
            ipred_i = np.array(padded_pred_y[batch_idx][subj_idx][mask])
            J_i = np.array(J_conc_wrt_eta_masked[batch_idx][subj_idx][mask, :])
            eta_i = b_i[subj_idx]
            
            # 2. Calculate FOCE Conditional Prediction (CPRED)
            # E[y] approx = IPRED - J * eta
            cpred_i = ipred_i - (J_i @ eta_i)
            
            # 3. Calculate the Residual Error Variance Matrix (Sigma_i)
            # Diagonal matrix based on the combined error model evaluated at IPRED
            # Note: Ensure sigma_prop matches your objective (is it var or std? Assuming std here based on name, so we square it)
            # If sigma_prop in your model is already variance, remove the ** 2.
            var_res_i = ode_i_sigma2_add + (ode_i_sigma_prop ** 2) * (ipred_i ** 2)
            Sigma_i = np.diag(var_res_i)
            
            # 4. Calculate the FOCE Marginal Variance Matrix (V_i)
            # V = J * Omega * J^T + Sigma
            V_i = (J_i @ omega2 @ J_i.T) + Sigma_i
            
            # 5. Cholesky Decomposition
            # Factor V_i into L * L^T (lower=True means we want the lower triangular L)
            L = la.cholesky(V_i, lower=True)
            
            # 6. Calculate CWRES via Forward Substitution
            # We want x such that L * x = res_foce_i
            # This mathematically evaluates to x = L^-1 * res_foce_i
            res_foce_i = dv_i - cpred_i
            cwres_i = la.solve_triangular(L, res_foce_i, lower=True)
            
            # 7. Map unmasked arrays back to the padded structures
            cpred_padded_list[batch_idx][subj_idx, mask] = cpred_i
            cwres_padded_list[batch_idx][subj_idx, mask] = cwres_i

    return cpred_padded_list, cwres_padded_list

class CompartmentalModel(RegressorMixin, BaseEstimator):

    def __init__(
        self,
        model_name: str = None,
        subject_id_col: str = "SUBJID",
        aux_group_by_cols:str|List[str] = None,
        conc_at_time_col: str = "DV",
        dep_var_cols: str | List[str] = "DV",
        dep_var_cols_src: str | List[str] = "DV",
        dep_var_cols_ode_output_idx:int | List[int] = 0,
        dose_col:str = 'AMT',
        within_subj_dose_occ_col:str = 'SUBJID_DOSE_OCC',
        time_col="TIME",
        solve_ode_at_time_col: str = None,
        pk_model_class: List[Type[PKBaseODE]]|Type[PKBaseODE] = None,
        ode_t0_cols: List[str] | List[List[str]] = None,
        ode_t0_time_val: int | float = 0,
        population_coeff: List[PopulationCoeffcient] = [
            PopulationCoeffcient("k", 0.6),
            PopulationCoeffcient("vd", 2.0),
        ],
        dep_vars: Dict[str, List[ObjectiveFunctionColumn]] = None,
        dep_vars2: List[ObjectiveFunctionColumn] = None,
        no_me_loss_function=neg2_log_likelihood_loss,
        no_me_loss_params={},
        no_me_loss_needs_sigma=True,
        me_loss_function=FO_approx_ll_loss,
        loss_summary_name = "neg2_loglikelihood",
        model_error_sigma: PopulationCoeffcient | List[PopulationCoeffcient] = None,
        model_error_sigma_prop: PopulationCoeffcient | List[PopulationCoeffcient] = None,
        model_error2:ModelError = None,
        #optimizer_tol=1e-4,
        #ode_solver_tol = 
        significant_digits = 3,
        verbose=False,
        minimize_method: Literal[*MINIMIZE_METHODS_NEW_CB] = "l-bfgs-b",
        batch_id: uuid.UUID = None,
        model_id: uuid.UUID = None,
        use_full_omega = True,
        optimize_omega_on_log_scale = True,
        optimize_sigma_on_log_scale = True,
        optimize_omega_on_softplus_scale = False,
        optimize_sigma_on_softplus_scale = False,
        softplus_stability_floor = 1e-6,
        stiff_ode = True,
        center_log_scale_params = True,
        use_surrogate_neg2ll = False, 
        jax_loss = None,
        jit_jax_ivp_solver = True, 
        jit_jax_loss = True, 
        fit_jax_objective = True,
        internal_chain = True,
        objective_regularization_func = None,
    ):
        """Workhorse class for parameterizing and fitting the parameters of an ODE to data.

        Args:
            model_name (str, optional): The name of the model which will be used for logging the model result. Defaults to None.
            subject_id_col (str, optional): The column in the Pandas Dataframe which will be provided to this class's
            `fit` method corresponding to the unique subject identifier. Defaults to "SUBJID".
            conc_at_time_col (str, optional): The column in the Pandas Dataframe which will be provided to this class's
            `fit` method corresponding to the dependant variable. Defaults to "DV".
            dose_col (str, optional): The column in the Pandas Dataframe which will be provided to this class's
            `fit` method corresponding to the dose given at t0. Defaults to 'AMT'.
            time_col (str, optional): The column in the Pandas Dataframe which will be provided to this class's
            `fit` method corresponding to the timepoints in the study. Defaults to "TIME".
            solve_ode_at_time_col (str, optional): The column in the Pandas Dataframe which will be provided to this class's
            `fit` method deliniating if a given timepoint should be used to cacluate the loss of predictions. When the dosing
            method is not PO, the initial timepoint (t0) `DV` is probably not known, so the row containing the t0 DV
            should have this column set to False. Defaults to None.
            pk_model_class (Type[PKBaseODE], optional): The ODE for which the coeffcients will be determined. Defaults to None.
            ode_t0_cols (List[ODEInitVals], optional): The column(s) in the Pandas Dataframe which will be provided to this class's
            `fit` method corresponding to the t0 values of the ODE. These columns MUST be in the same order as the ODE output. Defaults to None.
            ode_t0_time_val (int | float, optional): The time corresponding to t0 for all subjects. Defaults to 0.
            population_coeff (List[PopulationCoeffcient], optional): A list of `PopulationCoeffcient`, each describing the parameterization
            of the ODE coeffcients. Defaults to [ PopulationCoeffcient("k", 0.6), PopulationCoeffcient("vd", 2.0), ].
            dep_vars (Dict[str, List[ObjectiveFunctionColumn]], optional): A dictionary with keys corresponding to the `population_coeff` and values
            which are lists of `ObjectiveFunctionColumn` describing the fixed effects for each ODE coeff. Defaults to None.
            dep_vars2 (List[ObjectiveFunctionColumn], optional): Currently does not do anything. Defaults to None.
            no_me_loss_function (_type_, optional): Deprecated. Defaults to neg2_log_likelihood_loss.
            no_me_loss_params (dict, optional): Deprecated. Defaults to {}.
            no_me_loss_needs_sigma (bool, optional): Deprecated. Defaults to True.
            me_loss_function (_type_, optional): Deprecated. Defaults to FO_approx_ll_loss.
            loss_summary_name (str, optional): The name of the objective calculated by the `jax_loss` if `use_surrogate_neg2ll` is False.
            Ensures that following fit there will be a variable with a common name between FO, FOCE, and FOCEi fits. Defaults to "neg2_loglikelihood".
            model_error_sigma (PopulationCoeffcient, optional): Parameterization of additive (constant) model error. Defaults to PopulationCoeffcient( "sigma", optimization_init_val=0.2, optimization_lower_bound=1e-6, optimization_upper_bound=20, ).
            model_error2 (ModelError, optional): Deprecated. Defaults to None.
            significant_digits (int, optional): The number of significant digits which should be used to estimate the parameters of the ODE. Used by this 
            classes `_initialize_tols` to determine the tol of the outer optmizer and ivp solvers. Defaults to 3.
            verbose (bool, optional): Deprecated. Defaults to False.
            minimize_method (Literal[, optional): Deprecated l-bfgs-b is always used. Defaults to "l-bfgs-b".
            batch_id (uuid.UUID, optional): _description_. Defaults to None.
            model_id (uuid.UUID, optional): _description_. Defaults to None.
            use_full_omega (bool, optional): _description_. Defaults to True.
            optimize_omega_on_log_scale (bool, optional): _description_. Defaults to True.
            optimize_sigma_on_log_scale (bool, optional): _description_. Defaults to True.
            stiff_ode (bool, optional): _description_. Defaults to True.
            center_log_scale_params (bool, optional): _description_. Defaults to True.
            use_surrogate_neg2ll (bool, optional): _description_. Defaults to False.
            jax_loss (_type_, optional): _description_. Defaults to None.
            jit_jax_ivp_solver (bool, optional): _description_. Defaults to True.
            jit_jax_loss (bool, optional): _description_. Defaults to True.
            fit_jax_objective (bool, optional): _description_. Defaults to True.
        """
        #determine if there are multiple ODEs
        #Then determine if the odes have the same  dependant variable
        # sharing sigma may be permissable/is required
        if isinstance(pk_model_class, list):
            self._n_ode = len(pk_model_class)
        else:
            self._n_ode = 1
            pk_model_class = [pk_model_class]
            
        #defaults related to ODE solving
        self.fit_jax_objective = fit_jax_objective
        self.jax_loss = jax_loss
        self.jit_jax_ivp_solver = jit_jax_ivp_solver
        self.jit_jax_loss = jit_jax_loss
        self.stiff_ode = stiff_ode
        #consider removing all of these, the func which compiles them is better of returning a dict
        self.jax_augdyn_ivp_stiff_compiled_solver_ = None
        self.jax_augdyn_ivp_stiff_solver_is_compiled = False
        self.jax_ivp_closed_stiff_compiled_solver_= None
        self.jax_ivp_closed_stiff_solver_is_compiled = False
        self.jax_ivp_nonstiff_solver_is_compiled = False 
        self.jax_ivp_nonstiff_compiled_solver_ = None
        self.jax_ivp_stiff_solver_is_compiled = False 
        self.jax_ivp_stiff_compiled_solver_ = None
        self.jax_ivp_pymcstiff_solver_is_compiled = False
        self.jax_ivp_pymcstiff_compiled_solver_ = None
        self.jax_ivp_pymcnonstiff_compiled_solver_ = None
        self.jax_ivp_pymcnonstiff_solver_is_compiled = False
        self.jax_ivp_keys_stiff_solver_is_compiled = False
        self.jax_ivp_keys_stiff_compiled_solver_ = None
        self.jax_ivp_pymcnonstiff_nondim_compiled_solver_ = None
        self.jax_ivp_pymcnonstiff_nondim_solver_is_compiled = False
        self.jax_ivp_pymcnonstiff_hybrid_compiled_solver_ = None
        self.jax_ivp_pymcnonstiff_hybrid_solver_is_compiled = False
        self.jax_ivp_pymcstiff_nondim_compiled_solver_ = None
        self.jax_ivp_pymcstiff_nondim_solver_is_compiled = False
        self.use_full_omega = use_full_omega
        self.loss_summary_name = loss_summary_name
        self.init_vals_pd_cols = InitValsPdCols()
        self.b_i_approx = None
        self.batch_id = uuid.uuid4() if batch_id is None else batch_id
        self.model_id = uuid.uuid4() if model_id is None else model_id
        self.model_name = model_name
        self.center_log_scale_params = center_log_scale_params
        self.use_surrogate_neg2ll = use_surrogate_neg2ll
        
        self.within_subj_dose_occ_col = within_subj_dose_occ_col
        #uninitialized pk_model_class to use for signature inspection
        self._pk_model_class = pk_model_class
        #initialized pk_model_class to use with an ivp solver
        self.pk_model_class = [i() for i in pk_model_class]
        #the ode within the pk_model_class
        self._pk_model_function_scipy = [i.ode for i in self.pk_model_class]
        self._pk_model_function_jax = [i.diffrax_ode_internalchain for i in self.pk_model_class]
        self.dose_col = dose_col
        dep_vars = {} if dep_vars is None else dep_vars
        population_coeff = [] if population_coeff is None else population_coeff
        self.model_error_sigma = model_error_sigma if isinstance(model_error_sigma, list) else [model_error_sigma]  # perhaps update this to do a check and set the attr to None if this param is not needed
        self.model_error_sigma_prop = model_error_sigma_prop if isinstance(model_error_sigma_prop, list) else [model_error_sigma_prop]
        
        self.ode_output_size = []
        self.ode_t0_cols = []
        ode_t0_cols = ode_t0_cols if np.array(ode_t0_cols).ndim == 2 else [ode_t0_cols]
        validate_ode_output_size = False
        if validate_ode_output_size:
            for _idx, ode_func in enumerate(self._pk_model_function_jax):
                tmp_size = determine_ode_output_size(ode_func)
                self.ode_output_size.append(tmp_size)
                self.ode_t0_cols.append(self._validate_ode_t0_vals_size(ode_t0_cols[_idx], ode_output_size=tmp_size))
        else:
            ode_output_names = []
            self.ode_t0_cols = ode_t0_cols
            for _idx, ode_func in enumerate(self.pk_model_class):
                ode_output_names.append(ode_func.ode_output_names)
            self.ode_output_names = deepcopy(ode_output_names)
            
       
            
        self.groupby_col = subject_id_col
        self.aux_group_by_cols = self.initialize_aux_group_by_cols(aux_group_by_cols)
        self.conc_at_time_col = conc_at_time_col
        self.dep_var_cols = dep_var_cols if isinstance(dep_var_cols, list) else [dep_var_cols]
        self.dep_var_cols_src = dep_var_cols_src if isinstance(dep_var_cols_src, list) else [dep_var_cols_src]
        self.dep_var_cols_ode_output_idx = (dep_var_cols_ode_output_idx 
                                                if isinstance(dep_var_cols_ode_output_idx, list)
                                                else [dep_var_cols_ode_output_idx])
        self.time_col = time_col
        self.solve_ode_at_time_col = solve_ode_at_time_col
        self.ode_t0_time_val = ode_t0_time_val #leave this fixed to zero for now
        self.verbose = verbose
        self.minimize_method = minimize_method
        
        self.initialize_omega_sigma_scaling(
            optimize_omega_on_log_scale,
            optimize_omega_on_softplus_scale,
            optimize_sigma_on_log_scale,
            optimize_sigma_on_softplus_scale,
            softplus_stability_floor,
        )
        
        if self.fit_jax_objective:
            _all_pk_func_args = []
            for model_class in self.pk_model_class:
                _single_pk_func_args = np.array(model_class.ordered_str_params)
                _all_pk_func_args.append(_single_pk_func_args)
            _combined_pk_func_args = np.unique(np.concat(_all_pk_func_args))
            sorter = np.argsort(_combined_pk_func_args)
            single_pk_func_args_combined_idx = []
            for _single_pk_func_args in _all_pk_func_args:
                ranks = np.searchsorted(_combined_pk_func_args, _single_pk_func_args, sorter=sorter)
                single_pk_func_args_combined_idx.append(sorter[ranks])
            self.single_pk_func_args_combined_idx = single_pk_func_args_combined_idx
            self.pk_args_diffeq = _combined_pk_func_args.tolist()
        
        else:
            self.pk_args_diffeq = get_function_args(self.pk_model_function)[
                2:
            ]  # this relys on defining the dif eqs as I have done
        #ensure the pop coeffs exist and are in the same order as the diffeq
        sorted_pk_args = [None for i in self.pk_args_diffeq]
        known_pk_args = [(i.coeff_name, idx) for idx, i in enumerate(population_coeff)]
        for arg_name_idx, arg_name in enumerate(self.pk_args_diffeq):
            if arg_name in [i[0] for i in known_pk_args]:
                pop_coeff_obj_idx = [i[1] for i in known_pk_args if i[0] == arg_name]
                assert len(pop_coeff_obj_idx) == 1
                pop_coeff_obj_idx = pop_coeff_obj_idx[0]
                pop_coeff_obj = population_coeff[pop_coeff_obj_idx]
            else:
                pop_coeff_obj = PopulationCoeffcient(arg_name)
            sorted_pk_args[arg_name_idx] = deepcopy(pop_coeff_obj) 
        population_coeff = deepcopy(sorted_pk_args)
        
        self.no_me_loss_function = no_me_loss_function
        self.no_me_loss_needs_sigma = no_me_loss_needs_sigma
        self.me_loss_function = me_loss_function
        # not sure if the section below needs to be in two places
        self.model_error2 = model_error2
        self.dep_vars2 = dep_vars2
        #ensure each of the pop_coeffs has an entry in dep_vars
        for coef_obj in population_coeff:
            c = coef_obj.coeff_name
            if c not in (i for i in dep_vars):
                dep_vars[c] = []
        #ensure depvars are in the correct order
        sorted_dep_vars = {}
        for tmp_obj in population_coeff:
            sorted_dep_vars[tmp_obj.coeff_name] = deepcopy(dep_vars[tmp_obj.coeff_name])
        dep_vars = deepcopy(sorted_dep_vars)
        assert [i.coeff_name for i in population_coeff] == [i for i in dep_vars]
        # END section
        self.population_coeff = population_coeff
        self.dep_vars = dep_vars
        
        #check if the n_odes matches n_sigmas
        if self.model_error_sigma is not None:
            if len(self.model_error_sigma) == self._n_ode:
                sigma_add_len_valid = True
            else:
                sigma_add_len_valid = False
        if self.model_error_sigma_prop is not None:
            if len(self.model_error_sigma_prop) == self._n_ode:
                sigma_prop_len_valid = True
            else:
                sigma_prop_len_valid = False
        if len(self.dep_var_cols) == self._n_ode:
            dep_var_cols_len_valid = True
        else:
            dep_var_cols_len_valid = False 
        if len(self.dep_var_cols_src) == self._n_ode:
            dep_var_cols_src_len_valid = True
        else:
            dep_var_cols_src_len_valid = False 
        if len(self.dep_var_cols_ode_output_idx) == self._n_ode:
            dep_var_cols_ode_output_idx_len_valid = True
        else:
            dep_var_cols_ode_output_idx_len_valid = False       
        if len(self.ode_t0_cols) == self._n_ode:
            ode_t0_cols_len_valid = True
        else:
            ode_t0_cols_len_valid = False      

        
        
        self.init_vals = self._unpack_init_vals()
        #self.init_vals_pd_alt = self._unpack_init_vals2()
        #self.result_template = self._initialize_result_template(self.init_vals_pd_alt)
        utilize_outer_opt_bounds = False
        if utilize_outer_opt_bounds:
            self.bounds = self._unpack_upper_lower_bounds(self.model_error_sigma, 
                                                        self.model_error_sigma_prop, 
                                                        )
        self.no_me_loss_params = no_me_loss_params
        self.significant_digits = significant_digits
        self._initialize_tols(self.significant_digits)
        
        # helper attributes possibly defined later
        self.fit_result_ = None
        self.internal_chain = internal_chain
        
        if objective_regularization_func is None:
            self.objective_regularization_func = objective_l2_passthrough
        else:
            self.objective_regularization_func = objective_regularization_func
        
    def initialize_omega_sigma_scaling(
        self,
        optimize_omega_on_log_scale,
        optimize_omega_on_softplus_scale,
        optimize_sigma_on_log_scale,
        optimize_sigma_on_softplus_scale,
        softplus_stability_floor,
    ):
        if optimize_omega_on_log_scale and optimize_omega_on_softplus_scale:
            raise ValueError(
                dedent("""`optimize_omega_on_log_scale` and `optimize_omega_on_softplus_scale` cannot both be `True`.
                                    Omega must either be optmized on log or softplus scale""")
            )
        else:
            self.optimize_omega_on_log_scale = optimize_omega_on_log_scale
            self.optimize_omega_on_softplus_scale = optimize_omega_on_softplus_scale

        if optimize_sigma_on_log_scale and optimize_sigma_on_softplus_scale:
            raise ValueError(
                dedent("""`optimize_sigma_on_log_scale` and `optimize_sigma_on_softplus_scale` cannot both be `True`.
                                    Sigma must either be optmized on log or softplus scale""")
            )
        else:
            self.optimize_sigma_on_log_scale = optimize_sigma_on_log_scale
            self.optimize_sigma_on_softplus_scale = optimize_sigma_on_softplus_scale
        self.softplus_sigma_stability_floor = softplus_stability_floor
        self.softplus_omega_stability_floor = np.sqrt(softplus_stability_floor)
        
    def initialize_aux_group_by_cols(self, aux_group_by_cols):
        if aux_group_by_cols is not None:
            warn(f"""Multiple hierarchy levels are only valid for MCMC analysis.
                 The levels {aux_group_by_cols} will be ignored for frequentisit analysis.""")
            if isinstance(aux_group_by_cols, str):
                aux_group_by_cols = [aux_group_by_cols]
        return aux_group_by_cols
    
    def _initialize_tols(self, significant_digits):
        tol_mode = '1'
        tol_modes = {
            '1':{'start':1e-2, 'increase':.5e-1}, 
            '2':{'start':1e-2, 'increase':1e-2},
            '3':{'start':1e-4, 'increase':1e-2},
            '4':{'start':1e-6, 'increase':1e-2}
        }
        tol_use = tol_modes[tol_mode]
        self.optimizer_outer_gtol = tol_use['start']
        self.optimizer_inner_gtol = self.optimizer_outer_gtol * tol_use['increase']
        
        self.augdyn_ode_solver_atol = self.optimizer_inner_gtol * tol_use['increase']
        self.augdyn_ode_solver_rtol = self.augdyn_ode_solver_atol
        
        self.ode_solver_atol = self.augdyn_ode_solver_rtol * (0.5*tol_use['increase'])
        self.ode_solver_rtol = self.ode_solver_atol
        
        
        
        #self.optimizer_inner_tol = 10**(-significant_digits - 2)
        #self.optimizer_outer_tol = 10**(-significant_digits - 1)
        #self.ode_solver_atol = (10**(-significant_digits - 5))
        #self.ode_solver_rtol = (10**(-significant_digits - 3))
    
    def _initialize_result_template(self, init_vals_pd):
        #pop_coeffs
        cols = self.init_vals_pd_cols
        pop_coeff_rows = init_vals_pd.loc[init_vals_pd[cols.population_coeff]]
        result_rows = []
        for idx, row in pop_coeff_rows.iterrows():
            result_rows.append(
                {
                "model_coeff": row[cols.model_coeff],
                "log_name":row[cols.log_name],
                "population_coeff": True,
                "model_error": False,
                "subject_level_intercept": False,
                "coeff_dep_var": False,
                "model_coeff_dep_var": None,
                "subject_level_intercept_name": None,
                "init_val":row[cols.init_val],
                "lower_bound":row[cols.model_coeff_lower_bound],
                "upper_bound":row[cols.model_coeff_upper_bound]
                }
            )
            
        c1 = self.no_me_loss_needs_sigma
        c2 = self._subject_intercept_detected
        model_error_rows = init_vals_pd.loc[init_vals_pd[cols.model_error]]
        if c1 or c2 or len(model_error_rows) > 0:
            for idx, row in model_error_rows.iterrows():
                result_rows.append(
                    {
                    "model_coeff": row[cols.model_coeff],
                    "log_name":row[cols.log_name],
                    "population_coeff": False,
                    "model_error": True,
                    "subject_level_intercept": False,
                    "coeff_dep_var": False,
                    "model_coeff_dep_var": None,
                    "subject_level_intercept_name": None,
                    "init_val":row[cols.init_val],
                    "lower_bound":row[cols.model_coeff_lower_bound],
                    "upper_bound":row[cols.model_coeff_upper_bound]
                    }
                )
        
        omega_rows = init_vals_pd.loc[init_vals_pd[cols.subject_level_intercept]]
        for idx, row in omega_rows.iterrows():
            result_rows.append(
                {
                        "model_coeff": row[cols.model_coeff],
                        "log_name": row[cols.subject_level_intercept_name],
                        "population_coeff": False,
                        "model_error": False,
                        "subject_level_intercept": True,
                        "coeff_dep_var": False,
                        "model_coeff_dep_var": None,
                        "subject_level_intercept_name": row[cols.subject_level_intercept_name],
                        "init_val":row[cols.subject_level_intercept_sd_init_val],
                        "lower_bound":row[cols.subject_level_intercect_sd_lower_bound],
                        "upper_bound":row[cols.subject_level_intercect_sd_upper_bound]
                    }
                
            )
        theta_rows = (init_vals_pd.loc[
            init_vals_pd[cols.model_coeff_dep_var].isnull() == False
        ])
        for idx, row in theta_rows.iterrows():
            result_rows.append(
                 {
                        "model_coeff": row[cols.model_coeff],
                        "log_name": row[cols.log_name],
                        "population_coeff": False,
                        "model_error": False,
                        "subject_level_intercept": False,
                        "coeff_dep_var": True,
                        "model_coeff_dep_var": row[cols.model_coeff_dep_var],
                        "subject_level_intercept_name": None,
                        "init_val":row[cols.init_val], 
                        "lower_bound":row[cols.model_coeff_lower_bound],
                        "upper_bound":row[cols.model_coeff_upper_bound]
                        
                    }
            )
        return pd.DataFrame(result_rows)
        
             

    def _initalize_mlflow_experiment(self):
        # set_experiment automatically creates the experiment if it doesn't exist
        # and returns an Experiment object containing the ID
        experiment = mlflow.set_experiment(experiment_name=self.batch_id)
        
        self.mlf_experiment_id = experiment.experiment_id
    
    def _validate_ode_t0_vals_size(self, ode_t0_vals, ode_output_size:int) -> List[ODEInitVals]:
        """Validates that the list of `ODEInitVals` stored in `self.ode_t0_vals`
        has the same length as the output of the ODE function to be integrated.

        Args:
            ode_t0_vals (list): A list of `ODEInitVals`

        Raises:
            ValueError: Indicates the size of the provided y0 does not match the shape of the ODE output. 

        Returns:
            list: The validated input `ode_t0_vals` list. 
        """
        size_tmp = len(ode_t0_vals)
        if size_tmp != ode_output_size:
            raise ValueError(
                f"n={size_tmp} ODE t0 args were provided (`ode_t0_vals`) but the provided ODE (`pk_model_function`) requires n = {ode_output_size}"
            )
        else:
            return ode_t0_vals

    def _unpack_init_vals2(self, ):
        init_vals_pd = []
        init_vals_pop = []
        init_vals_sigma = []
        init_vals_theta = []
        cols = self.init_vals_pd_cols
        subject_intercept_detected = False
        #pop_coeffs
        for pop_coeff in self.population_coeff:
            if pop_coeff.subject_level_intercept:
                subject_intercept_detected = True
            init_vals_pop.append(pop_coeff.to_pandas())
        #then sigma
        if subject_intercept_detected or self.no_me_loss_needs_sigma:
            init_vals_sigma.append(self.model_error2.to_pandas())
        #then thetas
        for theta in self.dep_vars2:
            init_vals_theta.append(theta.to_pandas())
        init_vals_pd = init_vals_pop + init_vals_sigma + init_vals_theta
        col_order = init_vals_pop[0].columns
        init_vals_pd = pd.concat(init_vals_pd)[col_order].copy()
        #self.n_optimized_coeff = len(init_vals)
        init_vals_pd = init_vals_pd.fillna(pd.NA)
        for c_idx, c in enumerate(cols.__dataclass_fields__):
            target_dtype = cols.pd_dtypes[c_idx]
            #this try except really seems to be a bug in pandas, iloc just
            #doesnt work
            try:
                init_vals_pd.iloc[:, [c_idx]] = init_vals_pd.iloc[:, [c_idx]].astype(target_dtype)
            except AttributeError:
                c = init_vals_pd.columns[c_idx]
                init_vals_pd.loc[:, [c]] = init_vals_pd.loc[:, [c]].astype(target_dtype)
        self._subject_intercept_detected  = subject_intercept_detected
        return init_vals_pd.reset_index(drop = True)
    
    def _unpack_init_vals(
        self,
    ):
        

        init_vals = [obj.optimization_init_val for obj in self.population_coeff]
        init_vals_pd = []
        cols = self.init_vals_pd_cols
        subject_intercept_detected = False
        #unpack the information related to each ODE parameter
        for pop_coeff in self.population_coeff:
            if pop_coeff.subject_level_intercept:
                subject_intercept_detected = True
            init_vals_pd.append(
                {   
                #the name of the ODE parameter
                cols.model_coeff: pop_coeff.coeff_name,
                #the name of the population component of the parameter's variance
                cols.log_name:pop_coeff.coeff_name + "_pop",
                cols.model_coeff_dep_var: None,
                cols.population_coeff: True,
                cols.model_error: False,
                cols.model_error_additive:False,
                cols.model_error_proportional:False,
                cols.init_val: pop_coeff.optimization_init_val,
                cols.fix_param_value: pop_coeff.fix_param_value,
                cols.model_coeff_lower_bound: pop_coeff.optimization_lower_bound,
                cols.model_coeff_upper_bound: pop_coeff.optimization_upper_bound,
                cols.allometric: False,
                cols.allometric_norm_value: None,
                cols.subject_level_intercept: pop_coeff.subject_level_intercept,
                cols.subject_level_intercept_name: pop_coeff.subject_level_intercept_sd_name,
                cols.subject_level_intercept_sd_init_val: pop_coeff.subject_level_intercept_sd_init_val,
                cols.fix_subject_level_effect: pop_coeff.fix_subject_level_effect,
                cols.subject_level_intercept_init_vals_column_name: pop_coeff.subject_level_intercept_init_vals_column_name,
                cols.subject_level_intercect_sd_lower_bound: pop_coeff.subject_level_intercept_sd_lower_bound,
                cols.subject_level_intercect_sd_upper_bound: pop_coeff.subject_level_intercept_sd_upper_bound,
                cols.aux_hierarchy_levels: pop_coeff.aux_hierarchy_levels,
                cols.aux_hierarchy_names: pop_coeff.aux_hierarchy_names,
                cols.aux_hierarchy_group_by_cols: pop_coeff.aux_hierarchy_group_by_cols,
                cols.aux_hierarchy_init_vals: pop_coeff.aux_hierarchy_init_vals,
                }
            )
        if subject_intercept_detected or self.no_me_loss_needs_sigma:
            self.sigma_types = []
            if any([i is not None for i in self.model_error_sigma]):
                self.sigma_types.append('add')
                seen_dep_vars = {}
                sigma_add_unpack_map = {}
                for ode_idx, ode_sigma_add in enumerate(self.model_error_sigma):
                    init_vals_idx = len(init_vals_pd)
                    corresponding_dep_var = self.dep_var_cols_src[ode_idx]
                    if corresponding_dep_var not in [i for i in seen_dep_vars]:
                        ode_idx_str = f"_ode{ode_idx}"
                        model_coeff_str = [ode_sigma_add.coeff_name, ode_idx_str]
                        _model_coeff_str = "".join(model_coeff_str)
                        seen_dep_vars[corresponding_dep_var] = (init_vals_idx, ode_idx, model_coeff_str)
                        sigma_add_unpack_map[ode_idx] = {'local':ode_idx, "global":init_vals_idx}
                        init_vals_pd.append(
                            {
                                cols.model_coeff:_model_coeff_str ,
                                cols.log_name:_model_coeff_str + '_const',
                                cols.model_coeff_dep_var: None,
                                cols.population_coeff: False,
                                cols.model_error: True,
                                cols.model_error_additive:True,
                                cols.model_error_proportional:False,
                                cols.init_val: ode_sigma_add.optimization_init_val,
                                cols.fix_param_value: ode_sigma_add.fix_param_value,
                                cols.model_coeff_lower_bound: ode_sigma_add.optimization_lower_bound,
                                cols.model_coeff_upper_bound: ode_sigma_add.optimization_upper_bound,
                                cols.allometric: False,
                                cols.allometric_norm_value: None,
                                cols.subject_level_intercept: ode_sigma_add.subject_level_intercept,
                                cols.subject_level_intercept_name: ode_sigma_add.subject_level_intercept_sd_name,
                                cols.subject_level_intercept_sd_init_val: ode_sigma_add.subject_level_intercept_sd_init_val,
                                cols.fix_subject_level_effect: ode_sigma_add.fix_subject_level_effect,
                                cols.subject_level_intercept_init_vals_column_name: ode_sigma_add.subject_level_intercept_init_vals_column_name,
                                cols.subject_level_intercect_sd_lower_bound: ode_sigma_add.subject_level_intercept_sd_lower_bound,
                                cols.subject_level_intercect_sd_upper_bound: ode_sigma_add.subject_level_intercept_sd_upper_bound,
                                cols.aux_hierarchy_levels: ode_sigma_add.aux_hierarchy_levels,
                                cols.aux_hierarchy_names: ode_sigma_add.aux_hierarchy_names,
                                cols.aux_hierarchy_group_by_cols: ode_sigma_add.aux_hierarchy_group_by_cols,
                                cols.aux_hierarchy_init_vals: ode_sigma_add.aux_hierarchy_init_vals,
                            }
                        )
                    else:
                        
                        update_idx = seen_dep_vars[corresponding_dep_var][0]
                        existing_ode_idx = seen_dep_vars[corresponding_dep_var][1]
                        str_to_update = seen_dep_vars[corresponding_dep_var][2]
                        str_to_update[1] = str_to_update[1] + f"_ode{ode_idx}"
                        _model_coeff_str = "".join(str_to_update)
                        init_vals_pd[update_idx][cols.model_coeff] = _model_coeff_str
                        init_vals_pd[update_idx][cols.log_name] = _model_coeff_str + "_const"
                        sigma_add_unpack_map[ode_idx] = {'local':existing_ode_idx, "global":update_idx}
                self.sigma_add_unpack_map = deepcopy(sigma_add_unpack_map)
                    
            if any([i is not None for i in self.model_error_sigma_prop]):
                self.sigma_types.append("prop")
                seen_dep_vars = {}
                sigma_prop_unpack_map = {}
                for ode_idx, ode_sigma_prop in enumerate(self.model_error_sigma_prop):
                    init_vals_idx = len(init_vals_pd)
                    corresponding_dep_var = self.dep_var_cols_src[ode_idx]
                    if corresponding_dep_var not in [i for i in seen_dep_vars]:
                        ode_idx_str = f"_ode{ode_idx}"
                        model_coeff_str = [ode_sigma_prop.coeff_name, ode_idx_str]
                        _model_coeff_str = "".join(model_coeff_str)
                        seen_dep_vars[corresponding_dep_var] = (init_vals_idx, ode_idx, model_coeff_str)
                        sigma_prop_unpack_map[ode_idx] = {'local':ode_idx, "global":init_vals_idx}
                        init_vals_pd.append(
                            {
                            cols.model_coeff: _model_coeff_str,
                            cols.log_name:_model_coeff_str + '_prop',
                            cols.model_coeff_dep_var: None,
                            cols.population_coeff: False,
                            cols.model_error: True,
                            cols.model_error_additive:False,
                            cols.model_error_proportional:True,
                            cols.init_val: ode_sigma_prop.optimization_init_val,
                            cols.fix_param_value: ode_sigma_prop.fix_param_value,
                            cols.model_coeff_lower_bound: ode_sigma_prop.optimization_lower_bound,
                            cols.model_coeff_upper_bound: ode_sigma_prop.optimization_upper_bound,
                            cols.allometric: False,
                            cols.allometric_norm_value: None,
                            cols.subject_level_intercept: ode_sigma_prop.subject_level_intercept,
                            cols.subject_level_intercept_name: ode_sigma_prop.subject_level_intercept_sd_name,
                            cols.subject_level_intercept_sd_init_val: ode_sigma_prop.subject_level_intercept_sd_init_val,
                            cols.fix_subject_level_effect: ode_sigma_prop.fix_subject_level_effect,
                            cols.subject_level_intercept_init_vals_column_name: ode_sigma_prop.subject_level_intercept_init_vals_column_name,
                            cols.subject_level_intercect_sd_lower_bound: ode_sigma_prop.subject_level_intercept_sd_lower_bound,
                            cols.subject_level_intercect_sd_upper_bound: ode_sigma_prop.subject_level_intercept_sd_upper_bound,
                            cols.aux_hierarchy_levels: ode_sigma_prop.aux_hierarchy_levels,
                            cols.aux_hierarchy_names: ode_sigma_prop.aux_hierarchy_names,
                            cols.aux_hierarchy_group_by_cols: ode_sigma_prop.aux_hierarchy_group_by_cols,
                            cols.aux_hierarchy_init_vals: ode_sigma_prop.aux_hierarchy_init_vals,
                            }
                        )
                    else:
                        update_idx = seen_dep_vars[corresponding_dep_var][0]
                        existing_ode_idx = seen_dep_vars[corresponding_dep_var][1]
                        str_to_update = seen_dep_vars[corresponding_dep_var][2]
                        str_to_update[1] = str_to_update[1] + f"_ode{ode_idx}"
                        _model_coeff_str = "".join(str_to_update)
                        init_vals_pd[update_idx][cols.model_coeff] = _model_coeff_str
                        init_vals_pd[update_idx][cols.log_name] = _model_coeff_str + "_prop"
                        sigma_prop_unpack_map[ode_idx] = {'local':existing_ode_idx, "global":update_idx}
                self.sigma_prop_unpack_map = deepcopy(sigma_prop_unpack_map)
        # unpack the dep vars for the population coeffs
        for model_coeff in self.dep_vars:
            coeff_dep_vars = self.dep_vars[model_coeff]
            init_vals.extend(
                [
                    coeff_obj.optimization_init_val
                    for coeff_obj in coeff_dep_vars
                    if isinstance(coeff_obj, ObjectiveFunctionColumn)
                ]
            )
            for coeff_dep_var in coeff_dep_vars:
                init_vals_pd.append(
                    {
                        cols.model_coeff: model_coeff,
                        cols.log_name: model_coeff + '__' + coeff_dep_var.column_name,
                        cols.model_coeff_dep_var: coeff_dep_var.column_name,
                        cols.population_coeff: False,
                        cols.model_error: False,
                        cols.model_error_additive:False,
                        cols.model_error_proportional:False,
                        cols.init_val: coeff_dep_var.optimization_init_val,
                        cols.fix_param_value: coeff_dep_var.fix_param_value,
                        cols.model_coeff_lower_bound: coeff_dep_var.optimization_lower_bound,
                        cols.model_coeff_upper_bound: coeff_dep_var.optimization_upper_bound,
                        cols.allometric: True
                        if coeff_dep_var.model_method == 'allometric'
                        else False,
                        cols.allometric_norm_value: coeff_dep_var.allometric_norm_value,
                        cols.subject_level_intercept: False,
                        cols.subject_level_intercept_name: None,
                        cols.subject_level_intercept_sd_init_val: None,
                        cols.fix_subject_level_effect: None,
                        cols.subject_level_intercept_init_vals_column_name: None,
                        cols.subject_level_intercect_sd_lower_bound: None,
                        cols.subject_level_intercect_sd_upper_bound: None,
                        cols.aux_hierarchy_levels: None,
                        cols.aux_hierarchy_names: None,
                        cols.aux_hierarchy_group_by_cols: None,
                        cols.aux_hierarchy_init_vals: None,
                    }
                )
        self.init_vals_pd = pd.DataFrame(init_vals_pd)
        self.n_optimized_coeff = len(init_vals)
        return np.array(init_vals, dtype=np.float64)


    def _unpack_upper_lower_bounds(self,
                                   model_error: PopulationCoeffcient, 
                                   model_error_prop: PopulationCoeffcient
                                   
                                   ):
        # pop coeff bounds
        bounds = [
            (obj.optimization_lower_bound, obj.optimization_upper_bound)
            for obj in self.population_coeff
        ]
        # then sigma
        sigma_case_1 = any(
            [obj.subject_level_intercept for obj in self.population_coeff]
        )
        sigma_case_2 = self.no_me_loss_needs_sigma
        if sigma_case_1 or sigma_case_2:
            if self.optimize_sigma_on_log_scale:
                sigma_lower = 2e-9
                sigma_upper = 22000 
            else:
                sigma_lower = model_error.optimization_lower_bound
                sigma_upper = model_error.optimization_upper_bound
            bounds.append(
                (
                    sigma_lower, 
                    sigma_upper,
                )
            )
            if model_error_prop is not None:
                if self.optimize_sigma_on_log_scale:
                    sigma_lower = 2e-9
                    sigma_upper = 22000 
                else:
                    sigma_lower = model_error_prop.optimization_lower_bound
                    sigma_upper = model_error_prop.optimization_upper_bound
                bounds.append(
                    (
                        sigma_lower, 
                        sigma_upper,
                    )
                )
                

        # then omega2s
        if self.use_full_omega:
            n_eff = len([obj for obj in self.population_coeff
                     if obj.subject_level_intercept])
            n_lower_omega_lower_chol = int(n_eff * (n_eff + 1) / 2)
            bounds.extend((2e-9, 22000) for i in range(n_lower_omega_lower_chol))

        else:
            bounds.extend(
                [
                    (
                        obj.subject_level_intercept_sd_lower_bound,
                        obj.subject_level_intercept_sd_upper_bound,
                    )
                    for obj in self.population_coeff
                    if obj.subject_level_intercept
                ]
            )

        # then dep var bounds
        for model_coeff in self.dep_vars:
            coeff_dep_vars = self.dep_vars[model_coeff]
            bounds.extend(
                [
                    (obj.optimization_lower_bound, obj.optimization_upper_bound)
                    for obj in coeff_dep_vars
                    if isinstance(obj, ObjectiveFunctionColumn)
                ]
            )
        return deepcopy(bounds)

    def _unpack_validate_params(self, params):
        population_coeff = deepcopy(self.population_coeff)
        dep_vars = deepcopy(self.dep_vars)
        for coeff_obj in population_coeff:
            if coeff_obj.coeff_name not in (i for i in dep_vars):
                dep_vars[coeff_obj.coeff_name] = []
        # Ensure the dep vars correspond to the pop coeff in the correct order
        assert [i.coeff_name for i in population_coeff] == [i for i in dep_vars]
        # change how this in unpacked to be based on the length of `population_coeff`
        # population_coeff_alt = {}  # overwrite the list with a dict in the same order
        for idx, coeff_obj in enumerate(population_coeff):
            coeff_obj.optimization_history.append(params[idx])
        self.population_coeff = deepcopy(population_coeff)
        self.dep_vars = deepcopy(dep_vars)

    #@profile
    def _homongenize_timepoints(self, ode_data, subject_data, subject_id_c, time_col):
        time_mask:List[np.ndarray] = []
        global_tp_eval:List[np.ndarray] = []
        global_t0_eval:List[:np.float64] = []
        global_tf_eval:List[:np.float64] = []
        global_tspan_eval:List[np.ndarray] = []
        global_tspan_init:List[np.ndarray] = []
        time_mask_subject_id:List[np.ndarray] = []
        for _ode_data_and_key in ode_data:
            _ode_data = _ode_data_and_key['padded_data']
            _ode_data_y_col = _ode_data_and_key['y']
            data = _ode_data.copy()
            data["tmp"] = 1
            time_mask_df = data.pivot(
                index=subject_id_c, columns=time_col, values="tmp"
            ).fillna(0)
            time_mask_subject_id.append(time_mask_df.index.values)
            time_mask.append(time_mask_df.to_numpy().astype(bool))
            #diffrax saveat times, that is: `diffeqsolve(saveat = self.global_tp_eval)`
            _global_tp_eval = np.array(time_mask_df.columns.values, dtype=np.float64)
            global_tp_eval.append(_global_tp_eval)
            #jax wants the saveat times as a list containing 
            # all times where the ODE should be eval'd and reported at
            # so these three below are not relevant
            global_t0_eval.append(_global_tp_eval[0])
            global_tf_eval.append(_global_tp_eval[-1])
            global_tspan_eval.append(np.array(
                [_global_tp_eval[0], _global_tp_eval[-1]], dtype=np.float64
            ))
            # this assumes that all of the subjects have the ODE init
            #diffrax t0 and t1, that is:
            #`diffeqsolve(t0 = self.global_tspan_init[0],t1 = self.global_tspan_init[0] )`
            global_tspan_init.append(np.array(
                [self.ode_t0_time_val, _global_tp_eval[-1]], dtype=np.float64
            ))
        return {'time_mask':time_mask,
                'time_mask_subject_id':time_mask_subject_id,
            'global_tp_eval':global_tp_eval,
            'global_t0_eval':global_t0_eval,
            'global_tf_eval':global_tf_eval,
            'global_tspan_eval':global_tspan_eval,
            'global_tspan_init':global_tspan_init,
         }
        

    
    def _unpack_prepare_thetas(
        self, model_param_dep_vars: pd.DataFrame, subject_data: List[Dict]
    ):
        self.theta_fix_status = []
        theta_datas_out = []
        thetas = pd.DataFrame()
        theta_fix_status = {}
        ivc = self.init_vals_pd_cols
        for idx, row in model_param_dep_vars.iterrows():
            coeff_name = row[ivc.model_coeff]
            theta_name = row[ivc.model_coeff_dep_var]
            theta_is_allometric = row[ivc.allometric]
            col = (coeff_name, theta_name)
            if col not in thetas.columns:
                thetas[col] = [np.nan]
                thetas[col] = thetas[col].astype(pd.Float64Dtype())
            thetas[col] = [row[ivc.init_val]]
            theta_fix_status[col] = row[ivc.fix_param_value]
        thetas.columns = (
                pd.MultiIndex.from_tuples(thetas.columns)
                if len(thetas.columns) > 0
                else thetas.columns
            )
        self.theta_fix_status = deepcopy(theta_fix_status)
        thetas_out = thetas.copy()
        
        for subj_data_entry in subject_data:
            #each subj_data_entry is a pd.DataFrame with the same columns, but different rows based on which column 
            #corresponds to the dep var, as the rows present in each df are the first rows per subject among those rows 
            #where that subject has ODE data, sorted by time in ascending order (thus the first row is the row from the data corresponding to the first
            # t0 per subject, in the future this part will possibly be expanded to allow new data per dosing in repeated dosing data (so each ode with its
            # internal t0 at global t0 > 0 would be solved with the state of the prior
            # ode endpoint, and the new subject data)). The index of each _subject_data is the 
            _subject_data, _subject_data_y_col, _padded_subject_data = subj_data_entry['data'], subj_data_entry['y'], subj_data_entry['padded_data']
            
            theta_data = pd.DataFrame()
            #because each _subject_data has the same columns, the original input data columns, the constructed theta_data will have shape,
            # (n_subj_relevant to ODE, n_total_indep_vars), even when certain indep vars are not part of a a given ode, 
            #concating the theta_datas_out without sorting will thus give a combined theta_data suitable for multiplying by the complete set of 
            #inpep 
            for idx, row in model_param_dep_vars.iterrows():
                coeff_name = row[ivc.model_coeff]
                theta_name = row[ivc.model_coeff_dep_var]
                theta_is_allometric = row[ivc.allometric]
                col = (coeff_name, theta_name)
                #add the column
                if col not in theta_data.columns:
                    theta_data[col] = np.repeat(np.nan, len(_padded_subject_data))
                    theta_data[col] = thetas[col].astype(pd.Float64Dtype())
                #add the data
                if theta_is_allometric:
                    theta_data_col = safe_signed_log(
                        _padded_subject_data[theta_name].values / row[ivc.allometric_norm_value]
                    )
                    
                else:
                    theta_data_col = _padded_subject_data[theta_name].values
                theta_data[col] = theta_data_col

            
            theta_data.columns = (
                pd.MultiIndex.from_tuples(theta_data.columns)
                if len(theta_data.columns) > 0
                else theta_data.columns
            )
            
            
            theta_datas_out.append(theta_data.copy())
        
        
        
        return thetas_out, theta_datas_out

    
    #@profile
    def _unpack_prepare_pop_coeffs(self, model_params: pd.DataFrame):
        pop_coeffs = pd.DataFrame()
        pop_coeff_fix_status = {}
        subject_level_intercept_sds = pd.DataFrame(dtype=pd.Float64Dtype())
        subject_level_effect_fix_status = {}
        subject_level_intercept_init_vals = [pd.DataFrame(dtype=pd.Float64Dtype()) for i in self.subject_data]
        sigma_fix_status = {}
        sigma_types = []
        ivc = self.init_vals_pd_cols
        for idx, row in model_params.iterrows():
            pop_coeff_name = row[ivc.log_name]
            coeff_name = row[ivc.model_coeff]
            col_outer = (coeff_name, pop_coeff_name)
            if coeff_name not in pop_coeffs.columns:
                pop_coeffs[col_outer] = [np.nan]
                pop_coeffs[col_outer] = pop_coeffs[col_outer].astype(
                    pd.Float64Dtype()
                )
            pop_coeffs[col_outer] = [row[ivc.init_val]]
            pop_coeff_fix_status[col_outer] = row[ivc.fix_param_value]
            if row[ivc.subject_level_intercept]: 
                omega_name = row[ivc.subject_level_intercept_name]
                col = (coeff_name, omega_name)
                if col not in subject_level_intercept_sds.columns:
                    subject_level_intercept_sds[col] = [np.nan]
                    subject_level_intercept_sds[col] = subject_level_intercept_sds[
                        col
                    ].astype(pd.Float64Dtype())
                subject_level_intercept_sds[col] = [
                    row[ivc.subject_level_intercept_sd_init_val] 
                ]  # this is terrible, referencing the names like this
                subject_level_effect_fix_status[col] = row[ivc.fix_subject_level_effect]
                init_vals_col = row[ivc.subject_level_intercept_init_vals_column_name]
                for _idx, _subject_data_bundle in enumerate(self.subject_data):
                    _subject_data = _subject_data_bundle['data']
                    if init_vals_col in _subject_data.columns:
                        subject_level_intercept_init_vals[_idx][col] = (
                            _subject_data[init_vals_col]
                            .copy()
                            .astype(pd.Float64Dtype())
                        )
        pop_coeffs.columns = pd.MultiIndex.from_tuples(pop_coeffs.columns)
  
        subject_level_intercept_sds.columns = (
            pd.MultiIndex.from_tuples(subject_level_intercept_sds.columns)
            if len(subject_level_intercept_sds.columns) > 0
            else subject_level_intercept_sds.columns
        )
        for _idx, _df in enumerate(subject_level_intercept_init_vals):
            _df.columns = (
                pd.MultiIndex.from_tuples(_df.columns)
                if len(_df.columns) > 0
                else _df.columns
            )
            subject_level_intercept_init_vals[_idx] = _df.copy()

        #unpack from the full model parameters rather than from the init vals objects
        model_error_params = self.init_vals_pd.copy()
        model_error_params = model_error_params.loc[model_error_params[ivc.model_error], :]
        
        for _idx, _row in model_error_params.iterrows():
            coeff_name = _row[ivc.log_name]
            if coeff_name not in pop_coeffs.columns:
                pop_coeffs[coeff_name] = [np.nan]
                pop_coeffs[coeff_name] = pop_coeffs[coeff_name].astype(
                    pd.Float64Dtype()
                )
            if self.optimize_sigma_on_log_scale:
                sigma_tmp = np.log(_row[ivc.init_val])
            elif self.optimize_sigma_on_softplus_scale:
                variance_user = _row[ivc.init_val]**2
                sigma_target = ( variance_user - 
                                self.softplus_sigma_stability_floor
                                )
                sigma_tmp = np.log(np.exp(sigma_target) - 1)
            else:
                sigma_tmp = _row[ivc.init_val]
            if _row[ivc.model_error_additive]:
                sigma_types.append(('additive', {
                    ivc.model_error_additive:_row[ivc.model_error_additive],
                    ivc.model_error_proportional:_row[ivc.model_error_proportional]
                }))
            elif _row[ivc.model_error_proportional]:
                sigma_types.append(('proportional', 
                                    #could have done this like _row[[ivc.model_error_additive, ivc.model_error_proportional]]
                                    #is this better?
                                    {
                    ivc.model_error_additive:_row[ivc.model_error_additive],
                    ivc.model_error_proportional:_row[ivc.model_error_proportional]
                }))
            pop_coeffs[coeff_name] = sigma_tmp
            pop_coeff_fix_status[coeff_name] = _row[ivc.fix_param_value]
            sigma_fix_status[coeff_name] = _row[ivc.fix_param_value]
        self._sigma_types_unpack = deepcopy(sigma_types)
            
        
        
        # if there are subject level intercepts, then we need to have model error sigma to perform FO, FOCE etc.
        use_old_prep = False
        if use_old_prep:
            sigma_case_1 = len(subject_level_intercept_sds.columns) > 0
            sigma_case_2 = self.no_me_loss_needs_sigma
            if sigma_case_1 or sigma_case_2:
                coeff_name = self.model_error_sigma.coeff_name + "_const"
                if coeff_name not in pop_coeffs.columns:
                    pop_coeffs[coeff_name] = [np.nan]
                    pop_coeffs[coeff_name] = pop_coeffs[coeff_name].astype(
                        pd.Float64Dtype()
                    )
                if self.optimize_sigma_on_log_scale:
                    sigma_tmp = np.log(self.model_error_sigma.optimization_init_val)
                elif self.optimize_sigma_on_softplus_scale:
                    variance_user = self.model_error_sigma.optimization_init_val**2
                    sigma_target = ( variance_user - 
                                    self.softplus_sigma_stability_floor
                                    )
                    sigma_tmp = np.log(np.exp(sigma_target) - 1)
                else:
                    sigma_tmp = self.model_error_sigma.optimization_init_val
                pop_coeffs[coeff_name] = sigma_tmp
                pop_coeff_fix_status[coeff_name] = self.model_error_sigma.fix_param_value
                sigma_fix_status[coeff_name] = self.model_error_sigma.fix_param_value
                
                if self.model_error_sigma_prop is not None:
                    coeff_name = self.model_error_sigma_prop.coeff_name + "_prop"
                    if coeff_name not in pop_coeffs.columns:
                        pop_coeffs[coeff_name] = [np.nan]
                        pop_coeffs[coeff_name] = pop_coeffs[coeff_name].astype(
                            pd.Float64Dtype()
                        )
                    if self.optimize_sigma_on_log_scale:
                        sigma_tmp = np.log(self.model_error_sigma_prop.optimization_init_val)
                    elif self.optimize_sigma_on_softplus_scale:
                        variance_user = self.model_error_sigma_prop.optimization_init_val**2
                        sigma_target = ( variance_user - 
                                        self.softplus_sigma_stability_floor
                                        )
                        sigma_tmp = np.log(np.exp(sigma_target) - 1)
                    else:
                        sigma_tmp = self.model_error_sigma_prop.optimization_init_val
                    pop_coeffs[coeff_name] = sigma_tmp
                    pop_coeff_fix_status[coeff_name] = self.model_error_sigma_prop.fix_param_value
                    sigma_fix_status[coeff_name] = self.model_error_sigma_prop.fix_param_value
                    
            
        self.sigma_fix_status = deepcopy(sigma_fix_status)
        self.pop_coeff_fix_status = deepcopy(pop_coeff_fix_status)
        self.omega_diag_subject_level_effect_fix_status = deepcopy(subject_level_effect_fix_status)
        
        
        return pop_coeffs, (
            subject_level_intercept_sds,
            subject_level_intercept_init_vals,
        )

    #@profile
    def _assemble_pred_matrices(self, data,):
        subject_id_c = self.groupby_col
        
        conc_at_time_c = self.dep_var_cols
        time_col = deepcopy(self.time_col)
        data = data.reset_index(drop=True).copy()
        self.data = data.copy()
        
        init_vals = self.init_vals_pd.copy()
        ivc = self.init_vals_pd_cols
        #init_val should never be null, but just to be safe
        init_vals[ivc.init_val] = init_vals[ivc.init_val].fillna(0.0)
        model_params = init_vals.loc[init_vals[ivc.population_coeff], :]
        self.n_population_coeff = len(model_params)
        model_param_dep_vars = init_vals.loc[
            (init_vals[ivc.population_coeff] == False)
            & (init_vals[ivc.model_error] == False),
            :,
        ]
        required_cols = model_param_dep_vars[ivc.model_coeff_dep_var].to_list() + [time_col]
        
        self.subject_data:List[Dict] = []
        ode_data_index_combined = []
        subject_data_index_combined = []
        subjects_combined = []
        for _ode_data_col in self.dep_var_cols:
            _tmp_data = data.loc[~data[_ode_data_col].isnull(), :]
            ode_data_index_combined.append(_tmp_data.index.values)
            subject_data = _tmp_data.drop_duplicates(subset=subject_id_c, keep="first").copy()
            _subject_data = subject_data.reset_index(drop = True).copy()
            subs = _subject_data[subject_id_c].to_numpy()
            subjects_combined.append(subs)
            subject_data_index_combined.append(subject_data.index.values)
            subject_data_alt = data.loc[data[self.time_col] == 0, :].copy()
            self.subject_data.append({'data':subject_data.copy(), 'y':deepcopy(_ode_data_col), 'subjects':subs})
        
        all_required_subjects = np.unique(np.concatenate(subjects_combined))
        all_required_subjects = pd.DataFrame(all_required_subjects, dtype = data[subject_id_c].dtype, columns = [subject_id_c])
        
        subject_ode_active_status = np.zeros((len(all_required_subjects), len(self.subject_data)))
        subject_ode_lookup_idx = np.zeros((len(all_required_subjects), len(self.subject_data))) - 1
        global_stack_counter = 0.0
        for ode_idx, ode_subject_data in enumerate(self.subject_data):
            _combined_df = all_required_subjects.copy()
            _tmp_data = ode_subject_data['data'].copy()
            _tmp_data['subject_is_active'] = 1.0
            n_active_in_task =  len(_tmp_data)
            current_idx = np.arange(global_stack_counter, global_stack_counter + n_active_in_task)
            _tmp_data['integer_idx'] = current_idx
            _combined_df = _combined_df.merge(_tmp_data, how = 'left', on = subject_id_c)
            _combined_df['subject_is_active'] = _combined_df['subject_is_active'].fillna(0.0)
            _combined_df['integer_idx'] = _combined_df['integer_idx'].fillna(-1.0)
            _combined_df[required_cols] = _combined_df[required_cols].fillna(0.0)
            ode_subject_data['padded_data'] = _combined_df.copy()
            subject_ode_active_status[:, ode_idx] = _combined_df['subject_is_active'].to_numpy()
            subject_ode_lookup_idx[:, ode_idx] =  _combined_df['integer_idx'].to_numpy()
            global_stack_counter = global_stack_counter + n_active_in_task
        
        self._subject_data_lookup = {
            'active_status':deepcopy(subject_ode_active_status), 
            'idx':deepcopy(subject_ode_lookup_idx), 
            'unique_subjects':all_required_subjects.to_numpy()
            
        }
        _n_ode = self._n_ode
        _subject_data_lookup_df = pd.DataFrame(self._subject_data_lookup['unique_subjects'], columns = ['global_unique_subject_id'])
        for ode_i in range(_n_ode):
            _subject_data_lookup_df[f"subject_is_active_ode_{ode_i}"] = self._subject_data_lookup['active_status'][:,ode_i]
            _subject_data_lookup_df[f"subject_global_idx_{ode_i}"] = self._subject_data_lookup['idx'][:,ode_i]
        
        
        
        
        #construct ode_data and required lookup idx
        #ode_data is the data at which the ode will be solved
        #When the initial concentration is known (eg. absorption models)
        #the ode_data is just the data, when the initial concentration is 
        #unknown then the ode_data starts at the first tp with known conc
        if self.solve_ode_at_time_col is None:
            ode_data = data.copy()
            ic_data = data.copy()
        else:
            ode_data = data.loc[data[self.solve_ode_at_time_col], :].copy() #this is a legacy column, currently this else does not come into play
            ic_data = data.copy()
        # ode data is the slices of the data where the ODE's dep var is not null
        #TODO: Below loop only makes sense when the min time_col is zero. I think perhaps padded_data should be disregarded. 
        self.ode_data:List[Dict] = []
        for _ode_data_col in self.dep_var_cols:
            _tmp_data = ode_data.loc[~ode_data[_ode_data_col].isnull(), :]
            _tmp_data['subject_is_active'] = 1.0
            _padded_df = all_required_subjects.copy()
            #_padded_df[time_col] = _tmp_data[time_col].min()
            _padded_df = _padded_df.merge(_tmp_data, how = 'outer', on = [subject_id_c])#, time_col])
            _padded_df[_ode_data_col] = _padded_df[_ode_data_col].fillna(0.0)
            _padded_df[time_col] = _padded_df[time_col].fillna(_tmp_data[time_col].min())
            _padded_df['subject_is_active'] = _padded_df['subject_is_active'].fillna(0.0)
            self.ode_data.append({'data':_tmp_data.copy(), 'padded_data':_padded_df.copy(), 'y':deepcopy(_ode_data_col), 'ic':ic_data})
        verbose = self.verbose

        self.unique_groups = [subject_data['padded_data'][
            subject_id_c
        ].unique() for subject_data in self.subject_data]  # list of unique subjects in order
        self.y_groups = [ode_data['padded_data'][
            subject_id_c
        ].to_numpy() for ode_data in self.ode_data]  # subjects in order, repeated n timepoints time per subject
        
        self.y = [ode_data['padded_data'][ode_data['y']].dropna().to_numpy(dtype=np.float64) for ode_data in self.ode_data]
        
        self.unpadded_ode_y_lookup = []
        for ode_idx, _ in enumerate(self.ode_data): 
            ode_y_i_sub = pd.DataFrame(self.y_groups[ode_idx], columns = ['global_unique_subject_id'])
            ode_y_i_sub = ode_y_i_sub.merge(_subject_data_lookup_df, how = 'left', on = 'global_unique_subject_id')
            ode_y_i_sub['unpadded_y_idx'] = ode_y_i_sub.index.values
            self.unpadded_ode_y_lookup.append(ode_y_i_sub.copy())
            
            
        #OLD COMMENT
            # y0 is the fist y where ODE solutions are generated, this may or may not be the solution to the ODE at t0
            # In the case of a model without absorption if all timepoints before
            #the notation is confusing here b/c I am mixing the minimizer and ivp solver param names
        #Comment on OLD COMMENT
            #Not sure if the above is still relevant, the purpose of this portion is to get the values we need to set up an ivp solver
        #first_pred_t_df = [{'data':ode_data['data'].drop_duplicates(subset=subject_id_c, keep="first"),
        #                    'padded_data':ode_data['padded_data'].drop_duplicates(subset=subject_id_c, keep="first"),
        #                    "y":ode_data['y']} for ode_data in self.ode_data]
        #self.subject_y0 = first_pred_t_df[conc_at_time_c].to_numpy(dtype=np.float64)
        #self._subject_y0 = [(_df['padded_data'][[_df['y']] + [self.time_col]]
        #                    .copy()
        #                    ) for _df in first_pred_t_df]
        #self.subject_y0_idx = [np.array(_df['padded_data'].index.values, dtype=np.int64) for _df in first_pred_t_df]
        ode_init_val_cols = self.ode_t0_cols
        #initial conditions for the ODE solver
        self.ode_t0_vals  = [subject_data['padded_data'][_cols].reset_index(drop=True).fillna(0.0).copy() for _cols, subject_data in zip(ode_init_val_cols, self.subject_data) ]
        
        self._ode_t0_vals = [subject_data['padded_data'][_cols + [self.time_col]]
                             .fillna(0.0)
                             .reset_index(drop=True).copy() for _cols, subject_data in zip(ode_init_val_cols, self.subject_data)]
        ode_t0_vals_nondim = [ode_t0_vals.copy() for ode_t0_vals in self.ode_t0_vals] #this `ode_t0_vals` might need to the be df with time (_ode_t0_vals)?
        #This immediately below might be hardcoded for one ODE, take care when working with PYMC before this is investigated
        for _df in ode_t0_vals_nondim:
            _df[[self.dose_col]] = 1.0
        self.ode_t0_vals_nondim = deepcopy(ode_t0_vals_nondim)
        
        self.dose_t0 = [ode_t0_vals[self.dose_col].copy() for ode_t0_vals in self.ode_t0_vals]
        #ode_saveat_min_time = [_subject_y0[self.time_col].to_numpy() for _subject_y0 in self._subject_y0]
        ode_init_cond_time = [_ode_t0_vals[self.time_col].to_numpy() for _ode_t0_vals in self._ode_t0_vals]

        self.ode_t0_vals_are_subject_y0 = [False for i in ode_init_cond_time] #No longer relvant, left in for potential compatiblity reasons
        
        
        # n_subs = len(subs)
        

        tmp_htp = self._homongenize_timepoints(self.ode_data, 
                                     self.subject_data,
                                     subject_id_c,
                                     time_col)
         
        self.time_mask = deepcopy(tmp_htp["time_mask"])
        self.time_mask_subject_id = deepcopy(tmp_htp['time_mask_subject_id'])
        self.global_tp_eval = deepcopy(tmp_htp["global_tp_eval"])
        self.global_t0_eval = deepcopy(tmp_htp["global_t0_eval"])
        self.global_tf_eval = deepcopy(tmp_htp["global_tf_eval"])
        self.global_tspan_eval = deepcopy(tmp_htp["global_tspan_eval"])
        self.global_tspan_init  = deepcopy(tmp_htp["global_tspan_init"])   
        
        #`thetas` and `theta_data` are a list with length n_ode and  entries of length n_total_eta, perhaps slice the 
        #df up more later, perphaps pad and pull from the just 1st one. Note that the subject_data is the 
        #subject data for the ode dep var, so it could be a subset of the whole dataset, in terms of subjects
        #and in terms of timepoints.                           
        thetas, theta_data = self._unpack_prepare_thetas(
            model_param_dep_vars, self.subject_data
        )
        #I think these can be left the shape n_pop_coefs, as the same coeffs are used btwn the odes based on the unpacker
        pop_coeffs, subject_level_intercept_info = self._unpack_prepare_pop_coeffs(
            model_params
        )
        
        subject_level_intercept_sds = subject_level_intercept_info[0]
        subject_level_intercept_init_vals = subject_level_intercept_info[
            1
        ]  # this is so bad, fast tho
        if self.optimize_omega_on_log_scale:
            subject_level_intercept_sds = np.log(subject_level_intercept_sds)
        elif self.optimize_omega_on_softplus_scale:
            target_sds = subject_level_intercept_sds - self.softplus_omega_stability_floor
            subject_level_intercept_sds = np.log(np.exp(target_sds) - 1)
        #self.subject_level_intercept_init_vals are the previously solved for b_i for use in FOCE
        self.subject_level_intercept_init_vals = (
            subject_level_intercept_init_vals.copy()
        )
        #These are the omegas
        self.n_subject_level_intercept_sds = len(subject_level_intercept_sds.columns)
        self.subject_level_intercept_sds = deepcopy(subject_level_intercept_sds)
        
        self.subject_level_lower_chol = self._construct_init_omega_lower_chol(
            self.subject_level_intercept_sds)
        self.init_pop_coeffs = deepcopy(pop_coeffs)
        self.init_thetas = deepcopy(thetas)
        # this is too many things to return in this manner
        if self.use_full_omega:
            omegas_out = self.subject_level_lower_chol.copy()
            self.subject_level_effect_fix_status = deepcopy(self.full_omega_subject_level_effect_fix_status)
        else:
            omegas_out = self.subject_level_intercept_sds.copy()
            self.subject_level_effect_fix_status = deepcopy(self.omega_diag_subject_level_effect_fix_status)
        return (
            pop_coeffs.copy(),
            omegas_out.copy(),
            thetas.copy(),
            theta_data.copy(),
        )
    
    def _construct_init_omega_lower_chol(self, subject_level_effect_sd):
        subject_level_effect_fix_status = {}
        n_eff = self.n_subject_level_intercept_sds
        self.n_lower_omega_lower_chol = int(n_eff * (n_eff + 1) / 2)
        diag_eff = np.diag(subject_level_effect_sd.to_numpy().flatten())
        flat_lower_diag_idx = np.tril_indices_from(diag_eff)
        flat_lower_diag = diag_eff[flat_lower_diag_idx]
        rows, cols = flat_lower_diag_idx
        lotril_no_diag_idx = np.tril_indices_from(diag_eff, k=-1)
        ltril_rows, ltril_cols = lotril_no_diag_idx
        ltril_rnames = subject_level_effect_sd.columns[ltril_rows]
        ltril_cnames = subject_level_effect_sd.columns[ltril_cols]
        ltril_names = tuple(zip(ltril_rnames, ltril_cnames))
        self.omega_lower_chol_idx = list(zip(rows, cols))
        row_names = subject_level_effect_sd.columns[rows]
        col_names = subject_level_effect_sd.columns[cols]
        cell_names = tuple(zip(row_names, col_names))
        flat_lower_diag = pd.DataFrame(flat_lower_diag.reshape(1,-1))
        flat_lower_diag.columns = pd.MultiIndex.from_tuples(cell_names)
        self.omega_lower_diag_names = cell_names
        self.cb_omega_diag_names =  [f"omega_{i[0]}" for i in 
                                     list(subject_level_effect_sd.columns)]
        ltril_names
        self.cb_omega_ltri_nodiag_names = [
            f"cor_omega{i[0][0]}_omega{i[1][0]}" for i in ltril_names
        ]
        for n in cell_names:
            if n[0] == n[1]:
                subject_level_effect_fix_status[n] = self.omega_diag_subject_level_effect_fix_status[n[0]]
            else:
                subject_level_effect_fix_status[n] = False #There is currently not a way to parameterize these, thus have to let them opt from zero. 
        self.full_omega_subject_level_effect_fix_status = deepcopy(subject_level_effect_fix_status)
        return flat_lower_diag

    def _assemble_pred_matrices_jax(self, init_params, theta_data, params_idx):
        jax_bundle_out = {}
        n_pop_e = self.n_population_coeff
        #`n_subj_e` is the diag of omega
        n_subj_e = self.n_subject_level_intercept_sds
        unique_groups = self.unique_groups
        groups_idx = self.y_groups
        y = self.y #PADDED y per ODE
        unpadded_y_len = [len(ode_y) for ode_y in y]
        #`expected_len_out` is the expected number of ODE coeffs sets (the number of subjects)
        expected_len_out =  len(unique_groups)
        time_mask = self.time_mask
        time_mask_y = []
        time_mask_J = []
        #mask_df = []
        padded_y = []
        for ode_idx, ode_i_time_mask in enumerate(time_mask):
            ode_i_time_mask_y = np.array(ode_i_time_mask)
            time_mask_y.append(np.copy(ode_i_time_mask_y))
            
            ode_i_time_mask_J = [ode_i_time_mask.reshape((ode_i_time_mask.shape[0], ode_i_time_mask.shape[1], 1)) for n in range(n_subj_e)]
            ode_i_time_mask_J = np.array(np.concatenate(ode_i_time_mask_J, axis = 2))
            time_mask_J.append(np.copy(ode_i_time_mask_J))
            
            #ode_t0_vals = np.array(self.ode_t0_vals.to_numpy())
            #self._compile_jax_ivp_solvers()
            #generate_pk_model_coeff_jax = make_jittable_pk_coeff(len(unique_groups))
            #params_order = tuple([i for i in init_params])
        
            ode_i_unique_groups = unique_groups[ode_idx]
            ode_i_global_tp_eval = self.global_tp_eval[ode_idx]
            ode_i_y = y[ode_idx]
            ode_i_groups_idx = groups_idx[ode_idx]
            ode_i_data = self.ode_data[ode_idx]['padded_data']
            mask_df = []
            for row in range(ode_i_time_mask.shape[0]):
                inner_df = pd.DataFrame()
                id = ode_i_unique_groups[row]
                dat = ode_i_time_mask[row]
                inner_df['mask'] = dat
                inner_df['id'] = id
                inner_df['time'] = ode_i_global_tp_eval
                mask_df.append(inner_df)
            mask_df = pd.concat(mask_df)
        
            tmp_y = pd.DataFrame()
            tmp_y['y'] = ode_i_y
            tmp_y['id'] = ode_i_groups_idx
            tmp_y['time'] = ode_i_data[self.time_col]

            masked_y = mask_df.merge(tmp_y, how = 'left', on = ['id', 'time'])

            masked_y['y'] = masked_y['y'].fillna(0.0)
            padded_y.append(np.copy(
                masked_y['y']
                .to_numpy()
                .reshape(len(ode_i_unique_groups), len(ode_i_global_tp_eval))
                ))

            1==1
        
        unpack_names = False
        if unpack_names:
            pop_coeff_names = [i for idx, i in enumerate(init_params) if idx < n_pop_e ]
            start_idx = n_pop_e
            end_idx = start_idx + 1
            sigma_names = [i for idx, i in enumerate(init_params) if idx >= start_idx and idx < end_idx ]
            start_idx = end_idx
            end_idx = start_idx + n_subj_e
            omega_names =   [i for idx, i in enumerate(init_params) if idx >= start_idx and idx < end_idx ]
            start_idx = end_idx
            theta_names = [i for idx, i in enumerate(init_params) if idx >= start_idx ]
        
        dfs = []
        td_tensor = []
        for ode_idx, ode_i_theta_data in enumerate(theta_data):
            td_df = pd.DataFrame(ode_i_theta_data)
            theta_params = [i[0] for i in pd.DataFrame(td_df).columns]
            unique_pop_params = [i[0] for idx, i in enumerate(init_params) if idx < n_pop_e ]
            
            td_df_alt = td_df.copy()
            last_seen_param = None
            #new_theta_full = np.copy(unique_theta_params)
            new_td_df = td_df.copy()
            for p_idx, p in enumerate(unique_pop_params):
                if p not in np.unique(theta_params):
                    c_new = (p, f'{p}_zero_feature')
                    if last_seen_param is None:
                        insert_idx = 0
                    else:
                        insert_idx_tmp = [idx for idx, i in enumerate(theta_params) if i == last_seen_param ]
                        insert_idx = insert_idx_tmp[-1] + 1
                    d_new = np.zeros((td_df.shape[0], 1))
                    old_cols = list(new_td_df.columns)
                    oc_pre = old_cols[:insert_idx]
                    oc_post = old_cols[insert_idx:]
                    new_cols = oc_pre + [c_new] + oc_post 
                    new_tmp_pre = new_td_df.copy().to_numpy()[:, :insert_idx]
                    new_tmp_post = new_td_df.to_numpy()[:, insert_idx:]
                    new_tmp = np.concatenate([new_tmp_pre, d_new, new_tmp_post], axis = 1)
                    new_td_df = pd.DataFrame(new_tmp, columns = new_cols)
                    
                    theta_params = [i[0] for i in new_td_df.columns]
                last_seen_param = p
                
            ode_i_td_tensor = []    
            for p_idx, p in enumerate(unique_pop_params):
                tmp_df = new_td_df.copy()
                other_cols = [i for i in tmp_df.columns if i[0] != p]
                tmp_df[other_cols] = 0.0
                ode_i_td_tensor.append(tmp_df.to_numpy())
            td_tensor_cols = tuple(tmp_df.columns)
            td_tensor.append(np.stack(ode_i_td_tensor, axis = 2))
        td_tensor = np.stack(td_tensor, axis = 1, dtype = np.float64)
        if td_tensor.size == 0:
            td_tensor_cols = ()
        jax_bundle_out['td_tensor'] = deepcopy(td_tensor)
        jax_bundle_out['td_tensor_cols'] = deepcopy(td_tensor_cols)
        jax_bundle_out['padded_y'] = deepcopy(padded_y)
        jax_bundle_out['time_mask_y'] = deepcopy(time_mask_y)
        jax_bundle_out['unpadded_y_len'] = deepcopy(unpadded_y_len)
        jax_bundle_out['time_mask_J'] = deepcopy(time_mask_J)

        return deepcopy(jax_bundle_out)
    

    #@profile
    def _generate_pk_model_coeff_vectorized(
        self, pop_coeffs, thetas, theta_data, expected_len_out=None, 
        regularization_constant = 0.0
    ):
        use_jax = False
        expected_len_out = (
                len(self.subject_y0) if expected_len_out is None else expected_len_out
            )
        pop_coeff_cols = pop_coeffs.columns
        if not use_jax:
            
            model_coeffs = pd.DataFrame(dtype=pd.Float64Dtype())
            for c in pop_coeff_cols:
                pop_coeff = pop_coeffs[c].to_numpy(dtype = np.float64)
                theta = (
                    thetas[c].to_numpy(dtype = np.float64).flatten()
                    if c in thetas.columns
                    else np.zeros_like(pop_coeff)
                )
                X = (
                    theta_data[c].to_numpy(dtype = np.float64)
                    if c in theta_data.columns
                    else np.zeros_like(pop_coeff)
                )
                data_contribution = (X @ theta)
                out = np.exp(data_contribution + pop_coeff)   + regularization_constant
                if len(out) != expected_len_out:
                    out = np.repeat(out, expected_len_out)
                if c not in model_coeffs.columns:
                    model_coeffs[c] = np.repeat(np.nan, expected_len_out)
                    model_coeffs[c] = model_coeffs[c].astype(pd.Float64Dtype())
                model_coeffs[c] = out
            if len(model_coeffs) != expected_len_out:
                tmp_coeff = np.tile(model_coeffs.values, (expected_len_out, 1))
                model_coeffs = pd.DataFrame(
                    tmp_coeff, columns=model_coeffs.columns, dtype=pd.Float64Dtype()
                )
        if use_jax:
            #wrap a version of above in a function
            #jit that function
            #store the func if this is the first time this code is run
            #use the stored or just-constructed jitted f to do the matrix multiplication
            raise NotImplementedError
            
        return model_coeffs.copy()

    #@profile
    def _solve_ivp_parallel(
        self, y0, args, tspan=None, teval=None, fun=None, method=None
    ):
        return solve_ivp(fun, tspan, y0, t_eval=teval, method=method, args=(*args,))

    def _solve_ivp_parallel2(
        self, y0, args, tspan=None, teval=None, ode_class: PKBaseODE = None, method=None
    ):
        pred_obj = solve_ivp(
            ode_class.ode, tspan, y0, t_eval=teval, method=method, args=(*args,)
        )
        pred_obj.y[0] = ode_class.mass_to_depvar(pred_obj.y[0], *args)
        return pred_obj
    
    @staticmethod
    def _solve_augdyn_ivp_jax_worker(y0, args, dose_mass,
                       tspan=None,
                       teval=None,
                       dt0 = None,
                       aug_ode_func = None,
                       mass_to_depvar = None,
                       diffrax_solver=None, 
                       diffrax_step_ctrl = None,    
                       diffrax_max_steps = None, 
                       pop_coeff_for_J_idx = None, 
                       central_volume_param_idx = None,
                       J_update_idx = None,
                       **kwargs,
                       ):
        print("Compiling `_solve_augdyn_ivp_jax_worker`")
        #aug_ode = create_aug_dynamics_ode(ode_func, pop_coeff_for_J_idx)
        num_states = y0.shape[0]
        num_j_params = len(args) # Assuming args is a flat vector of parameters
        S0 = jnp.zeros((num_states, num_j_params))
        augmented_y0 = (y0, S0)
        ode_term = ODETerm(aug_ode_func)
        solution = diffeqsolve(
        terms=ode_term,
        solver=diffrax_solver,
        t0=tspan[0],
        t1=tspan[1],
        dt0=dt0,
        y0=augmented_y0, # Use the augmented initial state
        args=args,
        max_steps=diffrax_max_steps,
        saveat=SaveAt(ts=teval),
        stepsize_controller=diffrax_step_ctrl,
        throw = False,
        )
        
        y_trajectory, J_trajectory = solution.ys
        J_central_mass_wrt_theta = J_trajectory[:,0] 
        central_mass_trajectory = y_trajectory[:, 0]
        concentrations = mass_to_depvar(
            central_mass_trajectory, 
            args
        )
#        jax.debug.print("""Aug Dyn Solver Log (1/n)
#J_central_mass_trajectory:
#{J_central_mass_trajectory}
#
#args:
#{args}
#
#pop_coeff_for_J_idx:
#{pop_coeff_for_J_idx}
#
# 
#                        """,J_central_mass_trajectory = J_central_mass_trajectory, 
#args = args, 
#pop_coeff_for_J_idx = pop_coeff_for_J_idx,  )
        
        vd_param = args[central_volume_param_idx] # Get Vd value from args using its index
        vd_grad_vec = jnp.zeros_like(args).at[central_volume_param_idx].set(1.0)
#        jax.debug.print("vd_param: {vd_param}", vd_param = vd_param)
        # Apply the full quotient rule: d(mass/Vd)/d(theta)
     # J_theta = (J_mass * Vd - mass * d(Vd)/d(theta)) / Vd^2
        J_conc_wrt_theta = (
          (J_central_mass_wrt_theta * vd_param) - # (d(mass)/d(theta)) * Vd
          (central_mass_trajectory[:, None] * vd_grad_vec[None, :]) # mass * (d(Vd)/d(theta))
     ) / (vd_param**2) # Divide ALL columns by Vd
        
        # 1. Slice J_theta to get only the eta-linked columns
        J_conc_wrt_eta_unscaled = J_conc_wrt_theta[:, pop_coeff_for_J_idx]
        
        # 2. Get the scaling factors (true-scale params)
        #    Shape: (n_eta,)
        scaling_factors = args[pop_coeff_for_J_idx]

        # 3. Apply the scaling
        #    Shape: (n_obs, n_eta)
        J_conc_wrt_eta = J_conc_wrt_eta_unscaled * scaling_factors[None, :]
        
        J_conc = {'J_conc_wrt_eta':J_conc_wrt_eta,
                  'J_conc_wrt_theta':J_conc_wrt_theta
                  }
        
        return y_trajectory, concentrations, J_trajectory, J_conc
    
    @staticmethod
    def _solve_augdyn_internalchain_ivp_jax_worker(y0,
                                                    args,
                                                   dose_mass,
                        dep_var_ode_output_idx = None,
                       tspan=None,
                       teval=None,
                       dt0 = None,
                       aug_ode_func = None,
                       get_initial_state_func=None,
                       diffrax_solver=None, 
                       diffrax_step_ctrl = None,    
                       diffrax_max_steps = None, 
                       pop_coeff_for_J_idx = None, 
                       **kwargs,
                       ):
        true_scale_params = args
        y0 = get_initial_state_func(true_scale_params, dose_mass, y0)
        S0_func = jax.jacfwd(get_initial_state_func, argnums=0)
        S0 = S0_func(true_scale_params, dose_mass, y0)
        augmented_y0 = (y0, S0)
        ode_term = ODETerm(aug_ode_func)
        solution = diffeqsolve(
            terms=ode_term,
            solver=diffrax_solver,
            t0=tspan[0],
            t1=tspan[1],
            dt0=dt0,
            y0=augmented_y0, # Use the augmented initial state
            args=true_scale_params,
            max_steps=diffrax_max_steps,
            saveat=SaveAt(ts=teval),
            stepsize_controller=diffrax_step_ctrl,
            throw = False,
            )
        
        y_trajectory, J_wrt_theta = solution.ys
        y_conc_trajectory = y_trajectory[:,dep_var_ode_output_idx]
        J_conc_wrt_theta = J_wrt_theta[:,dep_var_ode_output_idx]
        J_conc_wrt_eta_unscaled = J_conc_wrt_theta[:, pop_coeff_for_J_idx]
        scaling_factors = true_scale_params[pop_coeff_for_J_idx]
        J_conc_wrt_eta = J_conc_wrt_eta_unscaled * scaling_factors[None, :]
        
        J_conc = {'J_conc_wrt_eta':J_conc_wrt_eta,
                  'J_conc_wrt_theta':J_conc_wrt_theta
                  }
        
        return y_trajectory, y_conc_trajectory, J_wrt_theta, J_conc
    
    @staticmethod
    def _solve_augdyn_generic_ivp_jax_worker(
        y0, args, dose_mass, tspan=None, teval=None, dt0=None, 
        aug_ode_func=None, get_initial_state_func=None, calc_observable_func=None, 
        diffrax_solver=None, diffrax_step_ctrl=None, diffrax_max_steps=None, 
        pop_coeff_for_J_idx=None, **kwargs
    ):
        true_scale_params = args
        
        # 1. Calculate Initial States (y0) and Initial Sensitivities (S0)
        y0 = get_initial_state_func(true_scale_params, dose_mass, y0)
        S0_func = jax.jacfwd(get_initial_state_func, argnums=0)
        S0 = S0_func(true_scale_params, dose_mass, y0)
        
        augmented_y0 = (y0, S0)
        ode_term = ODETerm(aug_ode_func)
        
        # 2. Run the Augmented ODE Solver (Pure Physics + Sensitivities)
        solution = diffeqsolve(
            terms=ode_term, solver=diffrax_solver, t0=tspan[0], t1=tspan[1], dt0=dt0, 
            y0=augmented_y0, args=true_scale_params, max_steps=diffrax_max_steps, 
            saveat=SaveAt(ts=teval), stepsize_controller=diffrax_step_ctrl, throw=False
        )
        
        y_trajectory, J_wrt_theta = solution.ys

        # 3. The Universal Chain Rule Block (The "Magic" Step)
        # Define the single-timepoint function for JAX to trace
        def compute_observable_and_jacobian(y_t, S_t, params):
            # Exact partials generated automatically by JAX
            dObs_dy = jax.jacobian(calc_observable_func, argnums=0)(y_t, params)
            dObs_dtheta = jax.jacobian(calc_observable_func, argnums=1)(y_t, params)
            
            # The Total Derivative Chain Rule
            total_J_t = jnp.dot(dObs_dy, S_t) + dObs_dtheta
            obs_val_t = calc_observable_func(y_t, params)
            
            return obs_val_t, total_J_t

        # VMAP it across the time dimension
        vmap_obs_jacobian = jax.vmap(compute_observable_and_jacobian, in_axes=(0, 0, None))
        
        # Apply to the trajectory
        y_conc_trajectory, J_conc_wrt_theta = vmap_obs_jacobian(y_trajectory, J_wrt_theta, true_scale_params)

        # 4. Scale to Eta (for the outer FOCE-I optimizer)
        J_conc_wrt_eta_unscaled = J_conc_wrt_theta[:, pop_coeff_for_J_idx]
        scaling_factors = true_scale_params[pop_coeff_for_J_idx]
        J_conc_wrt_eta = J_conc_wrt_eta_unscaled * scaling_factors[None, :]
        
        J_conc = {'J_conc_wrt_eta': J_conc_wrt_eta, 'J_conc_wrt_theta': J_conc_wrt_theta}
        
        return (y_trajectory, y_conc_trajectory, J_wrt_theta, J_conc)
    
    
    @staticmethod
    def _solve_generic_ivp_jax_worker(
        y0, args, dose_mass, tspan=None, teval=None, dt0=None, 
        ode_func=None, get_initial_state_func=None, calc_observable_func=None, 
        diffrax_solver=None, diffrax_step_ctrl=None, diffrax_max_steps=None, 
        **kwargs
    ):
        true_scale_params = args
        
        # 1. Calculate Initial States (y0)
        # Note: dose_mass is completely purged from the API signature here
        y0 = get_initial_state_func(true_scale_params, dose_mass, y0)
        
        # 2. Run the Pure Physics ODE Solver (No Sensitivities)
        # We pass the raw ode_func, NOT the create_aug_dynamics_ode wrapper
        ode_term = ODETerm(ode_func)
        
        solution = diffeqsolve(
            terms=ode_term, solver=diffrax_solver, t0=tspan[0], t1=tspan[1], dt0=dt0, 
            y0=y0, args=true_scale_params, max_steps=diffrax_max_steps, 
            saveat=SaveAt(ts=teval), stepsize_controller=diffrax_step_ctrl, throw=False
        )
        
        y_trajectory = solution.ys

        # 3. The Universal Observation Block
        # Because we don't need the Jacobian S-matrix here, we just vmap 
        # the raw observable function across the time dimension.
        vmap_observable = jax.vmap(calc_observable_func, in_axes=(0, None))
        
        y_conc_trajectory = vmap_observable(y_trajectory, true_scale_params)

        return (y_trajectory, y_conc_trajectory)
    
    @staticmethod
    def _solve_2ndorder_augdyn_ivp_jax_worker(y0, args, dose_mass,
                       tspan=None,
                       teval=None,
                       dt0 = None,
                       aug_ode_func = None,
                       mass_to_depvar = None,
                       diffrax_solver=None, 
                       diffrax_step_ctrl = None,    
                       diffrax_max_steps = None, 
                       n_states = None,
                       n_params = None
                       ):
        print("Compiling `_solve_2ndorder_augdyn_ivp_jax_worker`")
        
        S0 = jnp.zeros((n_states, n_params))
        H0 = jnp.zeros((n_params, n_states, n_params)) # The 3D tensor for H
        
        augmented_y0 = (y0, S0, H0) 
        ode_term = ODETerm(aug_ode_func)
        
        solution = diffeqsolve(
        terms=ode_term,
        solver=diffrax_solver,
        t0=tspan[0],
        t1=tspan[1],
        dt0=dt0,
        y0=augmented_y0, # Use the augmented initial state
        args=args,
        max_steps=diffrax_max_steps,
        saveat=SaveAt(ts=teval),
        stepsize_controller=diffrax_step_ctrl,
        )
        
        y_trajectory, S_trajectory, H_trajectory = solution.ys
        S_conc = S_trajectory[:, 0, :]   
        H_conc = H_trajectory[:, :, 0, :]
        central_mass_trajectory = y_trajectory[:, 0]
        concentrations = mass_to_depvar(
            central_mass_trajectory, 
            args
        )
        return y_trajectory, concentrations, S_trajectory, S_conc, H_trajectory, H_conc
    
    @staticmethod
    def _solve_ivp_jax_worker(y0, args, dose_mass,
                       tspan=None,
                       teval=None,
                       dt0 = None,
                       ode_func = None,
                       mass_to_depvar = None,
                       diffrax_solver=None, 
                       diffrax_step_ctrl = None,    
                       diffrax_max_steps = None, 
                       **kwargs,
                       ):
        print("Compiling `_solve_ivp_jax_worker`")
        ode_term = ODETerm(ode_func)
        #adjoint = diffrax.ForwardMode()
        #adjoint = diffrax.BacksolveAdjoint()
        #adjoint = diffrax.DirectAdjoint()
        #adjoint = BacksolveAdjoint(solver = diffrax_solver, 
        #                           stepsize_controller=diffrax_step_ctrl, 
        #                           )
        solution = diffeqsolve(
        terms = ode_term,
        solver = diffrax_solver,
        t0 = tspan[0],
        t1 = tspan[1],
        dt0 = dt0,
        y0 = y0,
        args=args,
        max_steps=diffrax_max_steps,
        saveat=SaveAt(ts=teval), # Specify time points for output
        stepsize_controller=diffrax_step_ctrl, 
        throw = False,
        #adjoint=adjoint
        )
        
        central_mass_trajectory = solution.ys[:, 0]
        concentrations = mass_to_depvar(
        central_mass_trajectory, 
        args # Pass the same parameter tuple
    )
        return solution.ys, concentrations
    
    @staticmethod
    def _solve_ivp_internalchain_jax_worker(y0, 
                                            args,
                                            dose_mass,
                                            dep_var_ode_output_idx = None,
                                            get_initial_state_func=None,
                       tspan=None,
                       teval=None,
                       dt0 = None,
                       ode_func = None,
                       diffrax_solver=None, 
                       diffrax_step_ctrl = None,    
                       diffrax_max_steps = None, 
                       **kwargs,
                       ):
        print("Compiling `_solve_ivp_jax_worker`")
        log_params = args
        y0 = get_initial_state_func(log_params, dose_mass, y0)
        ode_term = ODETerm(ode_func)
        #adjoint = diffrax.ForwardMode()
        #adjoint = diffrax.BacksolveAdjoint()
        #adjoint = diffrax.DirectAdjoint()
        #adjoint = BacksolveAdjoint(solver = diffrax_solver, 
        #                           stepsize_controller=diffrax_step_ctrl, 
        #                           )
        solution = diffeqsolve(
        terms = ode_term,
        solver = diffrax_solver,
        t0 = tspan[0],
        t1 = tspan[1],
        y0 = y0,
        dt0 = dt0,
        args=args,
        max_steps=diffrax_max_steps,
        saveat=SaveAt(ts=teval), # Specify time points for output
        stepsize_controller=diffrax_step_ctrl, 
        throw = False,
        #adjoint=adjoint
        )
        
        y_trajectory = solution.ys
        y_conc_trajectory = y_trajectory[:,dep_var_ode_output_idx]
        
        
        return y_trajectory, y_conc_trajectory
    
    @staticmethod
    def _solve_ivp_jax_worker_hybrid(y0,
                                     hybrid_args,
                                     dim_args,
                                     dose_t0,
                       tspan=None,
                       teval=None,
                       dt0 = None,
                       ode_func = None,
                       mass_to_depvar = None,
                       diffrax_solver=None, 
                       diffrax_step_ctrl = None,    
                       diffrax_max_steps = None
                       ):
        
        ode_term = ODETerm(ode_func)
        #adjoint = BacksolveAdjoint(solver = diffrax_solver, 
        #                           stepsize_controller=diffrax_step_ctrl, 
        #                           )
        solution = diffeqsolve(
        terms = ode_term,
        solver = diffrax_solver,
        t0 = tspan[0],
        t1 = tspan[1],
        dt0 = dt0,
        y0 = y0,
        args=hybrid_args,
        max_steps=diffrax_max_steps,
        saveat=SaveAt(ts=teval), # Specify time points for output
        stepsize_controller=diffrax_step_ctrl, 
        #adjoint=adjoint
        )
        
        central_mass_trajectory = solution.ys[:, 0]
        concentrations = mass_to_depvar(
        central_mass_trajectory, 
        dim_args, # Pass the same parameter tuple
        dose_t0
    )
        return solution.ys, concentrations
    
    @staticmethod
    def _solve_ivp_jax_worker_nondim(y0,
                                     nondim_args,
                                     dim_args,
                                     dose_t0, 
                                     teval,
                                     dt0,
                                     t0, 
                                     t1,
                       ode_func = None,
                       mass_to_depvar = None,
                       diffrax_solver=None, 
                       diffrax_step_ctrl = None,    
                       diffrax_max_steps = None, 
                       ):
        #smallest_time_delta = jnp.min(jnp.diff(teval.flatten()))
        #dt0 = smallest_time_delta / 10
        ode_term = ODETerm(ode_func)
        #adjoint = BacksolveAdjoint(solver = diffrax_solver, 
        #                           stepsize_controller=diffrax_step_ctrl, 
        #                           )
        #tspan = teval
        solution = diffeqsolve(
        terms = ode_term,
        solver = diffrax_solver,
        t0 = t0,
        t1 = t1,
        dt0 = dt0,
        y0 = y0,
        args=nondim_args,
        max_steps=diffrax_max_steps,
        saveat=SaveAt(ts=teval), # Specify time points for output
        stepsize_controller=diffrax_step_ctrl, 
        #adjoint=adjoint
        )
        
        central_mass_trajectory = solution.ys[:, 0]
        concentrations = mass_to_depvar(
        central_mass_trajectory, 
        dim_args, # Pass the same parameter tuple
        dose_t0
    )
        return solution.ys, concentrations
    
    
    @staticmethod
    def _solve_ivp_jax_worker_pymc(
        y0, 
        args,
        tspan=None,
        teval=None,
        dt0=None,
        ode_func=None,
        mass_to_depvar=None,
        diffrax_solver=None,
        diffrax_step_ctrl: AbstractStepSizeController = None,
        diffrax_max_steps=None
    ):
        """
        A JAX-based IVP solver worker that fails gracefully for PyMC.

        If the diffeqsolve operation fails (e.g., by hitting max_steps), this
        function does not raise an error. Instead, it returns arrays of the
        correct shape filled with NaNs.

        When PyMC receives a NaN in the `mu` of a likelihood distribution,
        it assigns a log-probability of -inf, correctly rejecting the
        problematic sample without crashing the chain.

        This function is designed to be JIT-compiled with JAX.
        """
        # First, run the solver unconditionally. We will check its result later.
        ode_term = ODETerm(ode_func)
        adjoint = BacksolveAdjoint(
            solver=diffrax_solver,
            stepsize_controller=diffrax_step_ctrl,
        )
        
        solution = diffeqsolve(
            terms=ode_term,
            solver=diffrax_solver,
            t0=tspan[0],
            t1=tspan[1],
            dt0=dt0,
            y0=y0,
            args=args,
            max_steps=diffrax_max_steps,
            saveat=SaveAt(ts=teval),
            stepsize_controller=diffrax_step_ctrl,
            adjoint=adjoint,
        )

        # --- Graceful Failure Logic using jax.lax.cond ---

        def handle_success(operand):
            """Processes a successful solution."""
            sol, op_args = operand
            central_mass_trajectory = sol.ys[:, 0]
            concentrations = mass_to_depvar(
                central_mass_trajectory,
                op_args
            )
            return sol.ys, concentrations

        def handle_failure(operand):
            """Returns NaN arrays with the correct shape on failure."""
            sol, op_args = operand
            # Create NaN arrays with the same shape as the expected output
            nan_ys = jnp.full_like(sol.ys, jnp.nan)
            
            # For concentrations, we need to compute a dummy version to get its shape,
            # then fill it with NaNs.
            dummy_concs = mass_to_depvar(sol.ys[:, 0], op_args)
            nan_concs = jnp.full_like(dummy_concs, jnp.nan)
            
            return nan_ys, nan_concs

        # The predicate checks if the solver result was NOT successful.
        # This handles MaxStepsReached and any other solver failure.
        predicate = solution.result != RESULTS.successful

        # Conditionally execute the appropriate handler.
        # This is the JIT-compatible equivalent of an if/else block.
        return lax.cond(
            predicate,
            handle_failure,
            handle_success,
            operand=(solution, args)
        )
    
    @staticmethod
    def _gen_ode_coeff_solve_ivp_jax(y0, args,
                       tspan=None,
                       teval=None,
                       dt0 = None,
                       ode_func = None,
                       mass_to_depvar = None,
                       diffrax_solver=None, 
                       diffrax_step_ctrl = None,    
                       diffrax_max_steps = None):
        
        pop_coeffs_work, data_contribution = args
    
    @staticmethod
    def _solve_ivp_jax_worker_keys(y0, args,
                       tspan=None,
                       teval=None,
                       dt0 = None,
                       ode_func = None,
                       mass_to_depvar = None,
                       diffrax_solver=None, 
                       diffrax_step_ctrl = None,    
                       diffrax_max_steps = None
                       ):
        
        ode_term = ODETerm(ode_func)
        adjoint = BacksolveAdjoint(solver = diffrax_solver, 
                                   stepsize_controller=diffrax_step_ctrl, 
                                   )
        solution = diffeqsolve(
        terms = ode_term,
        solver = diffrax_solver,
        t0 = tspan[0],
        t1 = tspan[1],
        dt0 = dt0,
        y0 = y0,
        args=args,
        max_steps=diffrax_max_steps,
        saveat=SaveAt(ts=teval), # Specify time points for output
        stepsize_controller=diffrax_step_ctrl, 
        adjoint=adjoint
        )
        
        central_mass_trajectory = solution.ys[:, 0]
        concentrations = mass_to_depvar(
        central_mass_trajectory, 
        args # Pass the same parameter tuple
    )
        return solution.ys, concentrations
    
    
    
    def _compile_jax_ivp_solvers(self,
        ode_t0_vals=None,
        timepoints=None,
        pop_coeffs_for_J_idx = None,
        ode_coeffs_idx_map = None,
        **kwargs):
        
        construct_old_solvers = False
        ivp_solvers = []
        for ode_idx in range(self._n_ode):
            ode_i_t0_vals = self.ode_t0_vals[ode_idx] if ode_t0_vals is None else ode_t0_vals
            ode_i_t0_vals =  ode_i_t0_vals.to_numpy(dtype = np.float64)
            maxsteps = 1000000
            #dose_t0 = jnp.array(self.dose_t0.to_numpy())
            ode_i_tspan_jax = jnp.asarray(self.global_tspan_init[ode_idx])
            ode_i_teval_jax = jnp.asarray(self.global_tp_eval[ode_idx] if timepoints is None else timepoints)
            ode_i_pk_model_class = self.pk_model_class[ode_idx]
                
            ode_i_ivp_solvers = {}  
            if not (self.jax_ivp_nonstiff_solver_is_compiled):
                diffrax_solver = Tsit5()
                #Initial thoughts:
                #when the data is quite noisy to begin with
                #(eg. biomarker or drug level determinations)
                #I bet rtol and atol can be much higher
                #Later conclusion/hypothesis:
                #Upon researching further, this is not where
                #we should comprimise on precision, rather to speed
                #things up the tol of the outer optimizer should be 
                #increased as was done for the profiling optimizer. 
                diffrax_step_ctrl = PIDController(rtol=1e-8, atol=1e-10)
                dt0 = 0.1
                
                partial_solve_ivp = partial(
                    self._solve_ivp_jax_worker,
                    ode_func = ode_i_pk_model_class.diffrax_ode,
                    mass_to_depvar = ode_i_pk_model_class.diffrax_mass_to_depvar,
                    tspan=ode_i_tspan_jax,
                    teval=ode_i_teval_jax,
                    diffrax_solver=diffrax_solver,
                    diffrax_step_ctrl = diffrax_step_ctrl,
                    dt0 = dt0, 
                    diffrax_max_steps = maxsteps
                    
                )
                
                vmapped_solve = jax.vmap(partial_solve_ivp, in_axes=(0, 0,) )
                jit_vmapped_solve = jax.jit(vmapped_solve)
                
                ode_i_ivp_solvers['jax_ivp_nonstiff_jittable_'] = vmapped_solve
                ode_i_ivp_solvers['jax_ivp_nonstiff_compiled_solver_'] = jit_vmapped_solve
                ode_i_ivp_solvers["jax_ivp_nonstiff_solver_is_compiled"] = True
            
            aug_check1 = not self.jax_augdyn_ivp_stiff_solver_is_compiled
            aug_check2 = pop_coeffs_for_J_idx is not None
            if (aug_check1 and aug_check2) and construct_old_solvers:
                
                aug_ode_func = create_aug_dynamics_ode(ode_i_pk_model_class.diffrax_ode, )
                
                diffrax_solver = Kvaerno5()
                #diffrax_solver = Tsit5()
                diffrax_step_ctrl = PIDController(rtol=self.augdyn_ode_solver_rtol, atol=self.augdyn_ode_solver_atol)
                dt0 = 0.1
                central_volume_param_idx = ode_i_pk_model_class.central_compartment_param_idx
                J_update_idx = np.where(pop_coeffs_for_J_idx ==
                                        central_volume_param_idx)[0][0]

                
                partial_solve_ivp = partial(
                    self._solve_augdyn_ivp_jax_worker,
                    aug_ode_func = aug_ode_func,
                    mass_to_depvar = ode_i_pk_model_class.diffrax_mass_to_depvar,
                    tspan=ode_i_tspan_jax,
                    teval=ode_i_teval_jax,
                    diffrax_solver=diffrax_solver,
                    diffrax_step_ctrl = diffrax_step_ctrl,
                    dt0 = dt0, 
                    diffrax_max_steps = maxsteps, 
                    pop_coeff_for_J_idx = pop_coeffs_for_J_idx, 
                    J_update_idx = J_update_idx,
                    central_volume_param_idx = central_volume_param_idx,
                )
                vmapped_solve = jax.vmap(partial_solve_ivp, in_axes=(0, 0, 0) )
                jit_vmapped_solve = jax.jit(vmapped_solve)
                ode_i_ivp_solvers["jax_augdyn_ivp_stiff_jittable_novmap_"] = partial_solve_ivp
                ode_i_ivp_solvers["jax_augdyn_ivp_stiff_jittable_"] = vmapped_solve
                ode_i_ivp_solvers["jax_augdyn_ivp_stiff_compiled_solver_"] = jit_vmapped_solve
                ode_i_ivp_solvers["jax_augdyn_ivp_stiff_solver_is_compiled"] = True
            #### Generic 0th order Solver#########
            
            _get_init_state = partial(ode_i_pk_model_class.get_generic_init_state, args_unpack_dict=ode_coeffs_idx_map)
            _calc_observable = partial(ode_i_pk_model_class.calc_observable_dv, args_unpack_dict=ode_coeffs_idx_map)
            
            _ode_func = partial(ode_i_pk_model_class.diffrax_ode_generic, args_unpack_dict=ode_coeffs_idx_map)

            
            dt0 = 0.1
            diffrax_solver = Kvaerno5()
            diffrax_step_ctrl = PIDController(rtol=self.augdyn_ode_solver_rtol, atol=self.augdyn_ode_solver_atol)
            generic_inner_max_steps = 10000
            partial_solve_ivp_standard = partial(
            self._solve_generic_ivp_jax_worker, 
            ode_func=_ode_func, # Raw physics
            get_initial_state_func=_get_init_state,    # Pre-bound with dict
            calc_observable_func=_calc_observable,     # Pre-bound with dict
            tspan=ode_i_tspan_jax, 
            teval=ode_i_teval_jax, 
            diffrax_solver=diffrax_solver, 
            diffrax_step_ctrl=diffrax_step_ctrl, 
            dt0=dt0, 
            diffrax_max_steps=generic_inner_max_steps
        )
        
            # VMAP across subjects/occasions (batching y0 and args)
            vmapped_solve_standard = jax.vmap(partial_solve_ivp_standard, in_axes=(0, 0, 0,))
            jit_vmapped_solve_standard = jax.jit(vmapped_solve_standard)
            
            # Store alongside your augdyn solvers
            ode_i_ivp_solvers['jax_generic_ivp_stiff_jittable_novmap_'] = partial_solve_ivp_standard
            ode_i_ivp_solvers['jax_generic_ivp_stiff_jittable_'] = vmapped_solve_standard
            ode_i_ivp_solvers['jax_generic_ivp_stiff_compiled_solver_'] = jit_vmapped_solve_standard
            
            
            ########## Generic 1st order Augmented Dynamics ##############
            
            _get_init_state = partial(ode_i_pk_model_class.get_generic_init_state, args_unpack_dict=ode_coeffs_idx_map)
            _calc_observable = partial(ode_i_pk_model_class.calc_observable_dv, args_unpack_dict=ode_coeffs_idx_map)
            
            _ode_func = partial(ode_i_pk_model_class.diffrax_ode_generic, args_unpack_dict=ode_coeffs_idx_map)
            
            aug_ode_func = create_aug_dynamics_ode(_ode_func)
            
            dt0 = 0.1
            diffrax_solver = Kvaerno5()
            diffrax_step_ctrl = PIDController(rtol=self.augdyn_ode_solver_rtol, atol=self.augdyn_ode_solver_atol)
            
            partial_solve_ivp = partial(
                self._solve_augdyn_generic_ivp_jax_worker, 
                aug_ode_func=aug_ode_func, 
                get_initial_state_func=_get_init_state,
                calc_observable_func=_calc_observable,
                tspan=ode_i_tspan_jax, 
                teval=ode_i_teval_jax, 
                diffrax_solver=diffrax_solver, 
                diffrax_step_ctrl=diffrax_step_ctrl, 
                dt0=dt0, 
                diffrax_max_steps=maxsteps, 
                pop_coeff_for_J_idx=pop_coeffs_for_J_idx
            )
            
            vmapped_solve = jax.vmap(partial_solve_ivp, in_axes=(0, 0, 0))
            jit_vmapped_solve = jax.jit(vmapped_solve)
            
            ode_i_ivp_solvers['jax_generic_augdyn_ivp_stiff_jittable_novmap_'] = partial_solve_ivp
            ode_i_ivp_solvers['jax_generic_augdyn_ivp_stiff_jittable_'] = vmapped_solve
            ode_i_ivp_solvers['jax_generic_augdyn_ivp_stiff_compiled_solver_'] = jit_vmapped_solve
            ode_i_ivp_solvers['jax_generic_augdyn_ivp_stiff_solver_is_compiled'] = True
            
            
            ########## 1st order augmented dynamics w/ internal chain rule ##############
            aug_ode_func_internalchain = partial(ode_i_pk_model_class.diffrax_ode_internalchain,args_unpack_dict = ode_coeffs_idx_map)
            aug_ode_func_internalchain = create_aug_dynamics_ode(aug_ode_func_internalchain)
            
            _get_init_state = partial(ode_i_pk_model_class.get_internalchain_init_state, args_unpack_dict = ode_coeffs_idx_map)
            
            diffrax_solver = Kvaerno5()
            #diffrax_solver = Tsit5()
            diffrax_step_ctrl = PIDController(rtol=self.augdyn_ode_solver_rtol, atol=self.augdyn_ode_solver_atol)
            dt0 = 0.1

            #for extracting the value corresponding to the dep var from the ode output
            #in the future this can be updated to construct multiple ivp solvers for 
            #different compartments (eg. central and excretion compartments)
            #for now fixed to the central compartment ode output idx, which is assumed to be zero 
            #by convention. 
            dep_var_ode_output_idx = 0
            partial_solve_ivp = partial(
                self._solve_augdyn_internalchain_ivp_jax_worker,
                get_initial_state_func = _get_init_state,
                aug_ode_func = aug_ode_func_internalchain,
                dep_var_ode_output_idx = dep_var_ode_output_idx,
                tspan=ode_i_tspan_jax,
                teval=ode_i_teval_jax,
                diffrax_solver=diffrax_solver,
                diffrax_step_ctrl = diffrax_step_ctrl,
                dt0 = dt0, 
                diffrax_max_steps = maxsteps, 
                pop_coeff_for_J_idx = pop_coeffs_for_J_idx, 

            )
            #this solver takes `log_params` and `dose_mass`, y0 in its context seen for the other
            # ivp solvers is absorbed with kwargs, but not used. 
            vmapped_solve = jax.vmap(partial_solve_ivp, in_axes=(0, 0, 0) )
            jit_vmapped_solve = jax.jit(vmapped_solve)
            ode_i_ivp_solvers["jax_augdyn_internalchain_ivp_stiff_jittable_novmap_"] = partial_solve_ivp
            ode_i_ivp_solvers["jax_augdyn_internalchain_ivp_stiff_jittable_"] = None
            ode_i_ivp_solvers["jax_augdyn_internalchain_ivp_stiff_compiled_solver_"] = None
            ode_i_ivp_solvers["jax_augdyn_internalchain_ivp_stiff_solver_is_compiled"] = True
            #print('Sucessfully complied 1st order augmented dynamics stiff ODE solver')
            
            if construct_old_solvers:
                ###########second order augmented dynamics ode###############
                aug_dyn_2nd_order_ode = ode_i_pk_model_class.sympy_ode()
                aug_ode_func = generate_aug_dynamcis_ode_sympy(aug_dyn_2nd_order_ode)
                    
                diffrax_solver = Kvaerno5()
                #diffrax_solver = Tsit5()
                adjoint_tol = np.max([1e-4,self.ode_solver_atol/1000 ])
                diffrax_step_ctrl = PIDController(rtol=adjoint_tol, atol=adjoint_tol)
                dt0 = 0.1
                #
                #adjoint_solver = Kvaerno5()
                #adjoint = RecursiveCheckpointAdjoint(
                #    stepsize_controller = PIDController(rtol=adjoint_tol, atol=adjoint_tol),
                #    max_steps = 16**5
                #)
                
                partial_solve_ivp = partial(
                    self._solve_2ndorder_augdyn_ivp_jax_worker,
                    aug_ode_func = aug_ode_func,
                    mass_to_depvar = ode_i_pk_model_class.diffrax_mass_to_depvar,
                    tspan=ode_i_tspan_jax,
                    teval=ode_i_teval_jax,
                    diffrax_solver=diffrax_solver,
                    diffrax_step_ctrl = diffrax_step_ctrl,
                    dt0 = dt0, 
                    diffrax_max_steps = 16**5, 
                    n_states = aug_dyn_2nd_order_ode.n_states,
                    n_params = aug_dyn_2nd_order_ode.n_params, 
                    #adjoint = adjoint
                    
                )
                vmapped_solve = jax.vmap(partial_solve_ivp, in_axes=(0, 0, 0,) )
                jit_vmapped_solve = jax.jit(vmapped_solve)
                ode_i_ivp_solvers["jax_2ndorder_augdyn_ivp_stiff_jittable_novmap_"] = partial_solve_ivp
                ode_i_ivp_solvers["jax_2ndorder_augdyn_ivp_stiff_jittable_"] = vmapped_solve
                ode_i_ivp_solvers["jax_2ndorder_augdyn_ivp_stiff_compiled_solver_"] = jit_vmapped_solve
                ode_i_ivp_solvers["jax_2ndorder_augdyn_ivp_stiff_solver_is_compiled"] = True
            
            
            if not (self.jax_ivp_stiff_solver_is_compiled) and construct_old_solvers:
                diffrax_solver = Kvaerno5()
                #diffrax_solver = Tsit5()
                
                diffrax_step_ctrl = PIDController(rtol=self.ode_solver_rtol, atol=self.ode_solver_atol)
                dt0 = 0.1
                
                partial_solve_ivp = partial(
                    self._solve_ivp_jax_worker,
                    ode_func = ode_i_pk_model_class.diffrax_ode,
                    mass_to_depvar = ode_i_pk_model_class.diffrax_mass_to_depvar,
                    tspan=ode_i_tspan_jax,
                    teval=ode_i_teval_jax,
                    diffrax_solver=diffrax_solver,
                    diffrax_step_ctrl = diffrax_step_ctrl,
                    dt0 = dt0, 
                    diffrax_max_steps = maxsteps
                    
                )
                
                
                vmapped_solve = jax.vmap(partial_solve_ivp, in_axes=(0, 0, 0,) )
                jit_vmapped_solve = jax.jit(vmapped_solve)
                ode_i_ivp_solvers["jax_ivp_stiff_jittable_"] = vmapped_solve
                ode_i_ivp_solvers["jax_ivp_stiff_jittable_novmap_"] = partial_solve_ivp
                ode_i_ivp_solvers["jax_ivp_stiff_compiled_solver_"] = jit_vmapped_solve
                ode_i_ivp_solvers["jax_ivp_stiff_solver_is_compiled"] = True
                
            ##### Internal Chain IVP Solver, no aug dyn ########
            
            diffrax_solver = Kvaerno5()
            #diffrax_solver = Tsit5()
            
            diffrax_step_ctrl = PIDController(rtol=self.ode_solver_rtol, atol=self.ode_solver_atol)
            dt0 = 0.1
            #for extracting the value corresponding to the dep var from the ode output
            #in the future this can be updated to construct multiple ivp solvers for 
            #different compartments (eg. central and excretion compartments)
            #for now fixed to the central compartment ode output idx, which is assumed to be zero 
            #by convention. 
            dep_var_ode_output_idx = 0
            ode_func = partial(ode_i_pk_model_class.diffrax_ode_internalchain,args_unpack_dict = ode_coeffs_idx_map  )
            
            _get_init_state = partial(ode_i_pk_model_class.get_internalchain_init_state, args_unpack_dict = ode_coeffs_idx_map)

            
            
            partial_solve_ivp = partial(
                self._solve_ivp_internalchain_jax_worker,
                ode_func = ode_func,
                get_initial_state_func = _get_init_state,
                dep_var_ode_output_idx = dep_var_ode_output_idx,
                tspan=ode_i_tspan_jax,
                teval=ode_i_teval_jax,
                diffrax_solver=diffrax_solver,
                diffrax_step_ctrl = diffrax_step_ctrl,
                dt0 = dt0, 
                diffrax_max_steps = maxsteps
                
            )
            
            
            vmapped_solve = jax.vmap(partial_solve_ivp, in_axes=(0, 0, 0,) )
            jit_vmapped_solve = jax.jit(vmapped_solve)
            ode_i_ivp_solvers["jax_internalchain_ivp_stiff_jittable_"] = vmapped_solve
            ode_i_ivp_solvers["jax_internalchain_ivp_stiff_jittable_novmap_"] = partial_solve_ivp
            ode_i_ivp_solvers["jax_internalchain_ivp_stiff_compiled_solver_"] = None
            ode_i_ivp_solvers["jax_internalchain_ivp_stiff_solver_is_compiled"] = True
            
            if not (self.jax_ivp_keys_stiff_solver_is_compiled) and construct_old_solvers:
                diffrax_solver = Kvaerno5()
                #diffrax_solver = Tsit5()
                
                diffrax_step_ctrl = PIDController(rtol=1e-8, atol=1e-10)
                dt0 = 0.1
                
                partial_solve_ivp = partial(
                    self._solve_ivp_jax_worker_keys,
                    ode_func = ode_i_pk_model_class.diffrax_ode_keys,
                    mass_to_depvar = ode_i_pk_model_class.diffrax_mass_to_depvar_keys,
                    tspan=ode_i_tspan_jax,
                    teval=ode_i_teval_jax,
                    diffrax_solver=diffrax_solver,
                    diffrax_step_ctrl = diffrax_step_ctrl,
                    dt0 = dt0, 
                    diffrax_max_steps = maxsteps
                    
                )
                
                vmapped_solve = jax.vmap(partial_solve_ivp, in_axes=(0, 0,) )
                jit_vmapped_solve = jax.jit(vmapped_solve)
                #self.jax_ivp_keys_stiff_jittable_ = vmapped_solve
                #self.jax_ivp_keys_stiff_compiled_solver_ = jit_vmapped_solve
                #self.jax_ivp_keys_stiff_solver_is_compiled = True
            
            construct_pymc_solvers = False
            if not (self.jax_ivp_pymcnonstiff_solver_is_compiled) and construct_pymc_solvers:
                diffrax_solver = Tsit5()
                #Initial thoughts:
                #when the data is quite noisy to begin with
                #(eg. biomarker or drug level determinations)
                #I bet rtol and atol can be much higher
                #Later conclusion/hypothesis:
                #Upon researching further, this is not where
                #we should compromise on precision, rather to speed
                #things up the tol of the outer optimizer should be 
                #increased as was done for the profiling optimizer. 
                diffrax_step_ctrl = diffrax.ConstantStepSize()
                dt0 = 0.1
                
                partial_solve_ivp = partial(
                    self._solve_ivp_jax_worker,
                    ode_func = ode_i_pk_model_class.diffrax_ode,
                    mass_to_depvar = ode_i_pk_model_class.diffrax_mass_to_depvar,
                    tspan=ode_i_tspan_jax,
                    teval=ode_i_teval_jax,
                    diffrax_solver=diffrax_solver,
                    diffrax_step_ctrl = diffrax_step_ctrl,
                    dt0 = dt0, 
                    diffrax_max_steps = maxsteps
                    
                )
                
                vmapped_solve = jax.vmap(partial_solve_ivp, in_axes=(0, 0,) )
                jit_vmapped_solve = jax.jit(vmapped_solve)
                ode_i_ivp_solvers["jax_ivp_pymcnonstiff_jittable_"] = vmapped_solve
                ode_i_ivp_solvers["jax_ivp_pymcnonstiff_compiled_solver_"] = jit_vmapped_solve
                ode_i_ivp_solvers["jax_ivp_pymcnonstiff_solver_is_compiled"] = True
            
            if not (self.jax_ivp_pymcnonstiff_hybrid_solver_is_compiled) and construct_pymc_solvers:
                diffrax_solver = Tsit5()
                #Initial thoughts:
                #when the data is quite noisy to begin with
                #(eg. biomarker or drug level determinations)
                #I bet rtol and atol can be much higher
                #Later conclusion/hypothesis:
                #Upon researching further, this is not where
                #we should compromise on precision, rather to speed
                #things up the tol of the outer optimizer should be 
                #increased as was done for the profiling optimizer. 
                diffrax_step_ctrl = diffrax.ConstantStepSize()
                dt0 = 0.1
                
                partial_solve_ivp = partial(
                    self._solve_ivp_jax_worker_hybrid,
                    ode_func = ode_i_pk_model_class.hybrid_nondim_diffrax_ode,
                    mass_to_depvar = ode_i_pk_model_class.nondim_to_concentration,
                    tspan=ode_i_tspan_jax,
                    teval=ode_i_teval_jax,
                    diffrax_solver=diffrax_solver,
                    diffrax_step_ctrl = diffrax_step_ctrl,
                    dt0 = dt0, 
                    diffrax_max_steps = maxsteps
                    
                )
                
                vmapped_solve = jax.vmap(partial_solve_ivp, in_axes=(0, 0,0,0) )
                jit_vmapped_solve = jax.jit(vmapped_solve)
                ode_i_ivp_solvers["jax_ivp_pymcnonstiff_hybrid_jittable_"] = vmapped_solve
                ode_i_ivp_solvers["jax_ivp_pymcnonstiff_hybrid_compiled_solver_"] = jit_vmapped_solve
                ode_i_ivp_solvers["jax_ivp_pymcnonstiff_hybrid_solver_is_compiled"] = True
            
            
            if not (self.jax_ivp_pymcnonstiff_nondim_solver_is_compiled) and construct_pymc_solvers:
                diffrax_solver = Tsit5()
                #Initial thoughts:
                #when the data is quite noisy to begin with
                #(eg. biomarker or drug level determinations)
                #I bet rtol and atol can be much higher
                #Later conclusion/hypothesis:
                #Upon researching further, this is not where
                #we should compromise on precision, rather to speed
                #things up the tol of the outer optimizer should be 
                #increased as was done for the profiling optimizer. 
                diffrax_step_ctrl = diffrax.ConstantStepSize()
                dt0 = 0.1 #dynamically defined within the worker
                
                partial_solve_ivp = partial(
                    self._solve_ivp_jax_worker_nondim,
                    ode_func = ode_i_pk_model_class.nondim_diffrax_ode,
                    mass_to_depvar = ode_i_pk_model_class.nondim_to_concentration,
                    diffrax_solver=diffrax_solver,
                    diffrax_step_ctrl = diffrax_step_ctrl,
                    diffrax_max_steps = maxsteps,
                    #dt0 = dt0, 
                    #tspan=tspan_jax,
                    #teval=teval_jax,
                    
                )
                
                vmapped_solve = jax.vmap(partial_solve_ivp, in_axes=(0, 0, 0, 0,
                                                                    0,0,0,0 ) )
                jit_vmapped_solve = jax.jit(vmapped_solve)
                ode_i_ivp_solvers["jax_ivp_pymcnonstiff_nondim_jittable_"] = vmapped_solve
                ode_i_ivp_solvers["jax_ivp_pymcnonstiff_nondim_compiled_solver_"] = jit_vmapped_solve
                ode_i_ivp_solvers["jax_ivp_pymcnonstiff_nondim_solver_is_compiled"] = True
            
            if not (self.jax_ivp_pymcstiff_nondim_solver_is_compiled) and construct_pymc_solvers:
                diffrax_solver = Kvaerno5()
                #Initial thoughts:
                #when the data is quite noisy to begin with
                #(eg. biomarker or drug level determinations)
                #I bet rtol and atol can be much higher
                #Later conclusion/hypothesis:
                #Upon researching further, this is not where
                #we should compromise on precision, rather to speed
                #things up the tol of the outer optimizer should be 
                #increased as was done for the profiling optimizer. 
                diffrax_step_ctrl = PIDController(rtol=1e-5, atol=1e-5)
                
                partial_solve_ivp = partial(
                    self._solve_ivp_jax_worker_nondim,
                    ode_func = ode_i_pk_model_class.nondim_diffrax_ode,
                    mass_to_depvar = ode_i_pk_model_class.nondim_to_concentration,
                    diffrax_solver=diffrax_solver,
                    diffrax_step_ctrl = diffrax_step_ctrl,
                    diffrax_max_steps = maxsteps,
                    #dt0 = dt0, 
                    #tspan=tspan_jax,
                    #teval=teval_jax,
                    
                )
                
                vmapped_solve = jax.vmap(partial_solve_ivp, in_axes=(0, 0, 0, 0,
                                                                    0,0,0,0 ) )
                jit_vmapped_solve = jax.jit(vmapped_solve)
                ode_i_ivp_solvers["jax_ivp_pymcstiff_nondim_jittable_"] = vmapped_solve
                ode_i_ivp_solvers["jax_ivp_pymcstiff_nondim_compiled_solver_"] = jit_vmapped_solve
                ode_i_ivp_solvers["jax_ivp_pymcstiff_nondim_solver_is_compiled"] = True
            
            if not (self.jax_ivp_pymcstiff_solver_is_compiled) and construct_pymc_solvers:
                diffrax_solver = Kvaerno5()
                
                diffrax_step_ctrl = PIDController(rtol=1e-6, atol=1e-8)
                dt0 = 0.1
                
                partial_solve_ivp = partial(
                    self._solve_ivp_jax_worker_pymc,
                    ode_func = ode_i_pk_model_class.diffrax_ode,
                    mass_to_depvar = ode_i_pk_model_class.diffrax_mass_to_depvar,
                    tspan=ode_i_tspan_jax,
                    teval=ode_i_teval_jax,
                    diffrax_solver=diffrax_solver,
                    diffrax_step_ctrl = diffrax_step_ctrl,
                    dt0 = dt0, 
                    diffrax_max_steps = maxsteps
                    
                )
                
                vmapped_solve = jax.vmap(partial_solve_ivp, in_axes=(0, 0,) )
                jit_vmapped_solve = jax.jit(vmapped_solve)
                ode_i_ivp_solvers["jax_ivp_pymcstiff_jittable_"] = vmapped_solve
                ode_i_ivp_solvers["jax_ivp_pymcstiff_compiled_solver_"] = jit_vmapped_solve
                ode_i_ivp_solvers["jax_ivp_pymcstiff_solver_is_compiled"] = True
            ivp_solvers.append(ode_i_ivp_solvers)
        return ivp_solvers
        
    
    def _solve_ivp_jax(self,
        model_coeffs,
        ode_t0_vals=None,
        time_mask=None,
        timepoints=None,
        **kwargs):
        
        ode_t0_vals = self.ode_t0_vals if ode_t0_vals is None else ode_t0_vals
        time_mask = self.time_mask if time_mask is None else time_mask
        model_coeffs, ode_t0_vals = model_coeffs.to_numpy(), ode_t0_vals.to_numpy()
        maxsteps = 1000000
        
        self._compile_jax_ivp_solvers()
        
        #get the relevant solver
        if self.stiff_ode:
                jit_vmapped_solve = self.jax_ivp_stiff_compiled_solver_
        if not self.stiff_ode:
                jit_vmapped_solve = self.jax_ivp_nonstiff_compiled_solver_


            
        ode_t0_vals = np.array(ode_t0_vals, dtype = np.float64)
        model_coeffs = np.array(model_coeffs, dtype = np.float64)
        all_solutions_masses, all_concentrations = jit_vmapped_solve(
                    ode_t0_vals,
                    model_coeffs
                    )
        
        return all_solutions_masses, all_concentrations
        
        # . . .
        
    
    #@profile
    def _solve_ivp(
        self,
        model_coeffs,
        ode_t0_vals=None,
        time_mask=None,
        parallel=False,
        parallel_n_jobs=None,
        timepoints=None,
    ):
        ode_t0_vals = self.ode_t0_vals if ode_t0_vals is None else ode_t0_vals
        time_mask = self.time_mask if time_mask is None else time_mask
        
        use_jax = True
        parallel = False
        parallel_n_jobs = 3
        if use_jax:
            masses, concs = self._solve_ivp_jax(
                model_coeffs = model_coeffs,
                ode_t0_vals = ode_t0_vals, 
            )
            sol_full = np.array(masses, dtype = np.float64)
            sol_full[:,:,0] = concs
            
            sol_dep_var = concs
            sol_dep_var = np.concatenate(sol_dep_var)
            sol_full = np.vstack(sol_full)
        else:
            iter_obj = zip(model_coeffs.iterrows(), ode_t0_vals.iterrows())
            partial_solve_ivp = partial(
                self._solve_ivp_parallel2,
                ode_class=self.pk_model_class,
                tspan=self.global_tspan_init,
                teval=self.global_tp_eval if timepoints is None else timepoints,
                method=self.ode_solver_method,
            )
            if parallel:
                sol_full = Parallel(n_jobs=parallel_n_jobs)(
                    delayed(partial_solve_ivp)(ode_inits_idx_row[1], coeff_idx_row[1])
                    for coeff_idx_row, ode_inits_idx_row in iter_obj
                )     
            else:
                list_comp = True
                if list_comp:
                    sol_full = [
                        partial_solve_ivp(ode_inits_idx_row[1], coeff_idx_row[1])
                        for coeff_idx_row, ode_inits_idx_row in iter_obj
                    ]

                else:
                    sol_full = []
                    for coeff_idx_row, ode_inits_idx_row in iter_obj:
                        ode_sol = partial_solve_ivp(ode_inits_idx_row[1], coeff_idx_row[1])
                        sol_full.append(ode_sol)
                        
            sol_dep_var = [sol_i.y[0] for sol_i in sol_full]
            sol_dep_var = np.concatenate(sol_dep_var)
            sol_full = np.vstack([i.y.T for i in sol_full])
        if timepoints is None:
            sol_dep_var = sol_dep_var[time_mask.flatten()]
            sol_full = sol_full[time_mask.flatten()]
        return sol_dep_var, sol_full
    
    
    def _objective_function2(
        self,
        params,
        beta_data,
        fixed_params = None,
        opt_params_combined_params_idx = None, 
        fixed_params_combined_params_idx = None,
        total_n_params = None,
        init_params_for_scaling = None,
        subject_level_intercept_init_vals=None,
        parallel=None,
        parallel_n_jobs=None,
        use_full_omega = None, 
        optimize_omega_on_log_scale = None,
        optimize_sigma_on_log_scale = None,
        use_surrogate_neg2ll = None,
        
    ):
        #combine the fixed and unfixed params
        combined_params = np.zeros(total_n_params)
        combined_params[opt_params_combined_params_idx] = params
        combined_params[fixed_params_combined_params_idx] = fixed_params
        params = combined_params + init_params_for_scaling
        # If we do not need to unpack sigma (ie. when the loss is just SSE, MSE, Huber etc)
        if (self.n_subject_level_intercept_sds == 0) and (
            not self.no_me_loss_needs_sigma
        ):
            pop_coeffs = pd.DataFrame(
                params[: self.n_population_coeff].reshape(1, -1),
                dtype=pd.Float64Dtype(),
                columns=self.init_pop_coeffs.columns,
            )
            thetas = pd.DataFrame(
                params[self.n_population_coeff :].reshape(1, -1),
                dtype=pd.Float64Dtype(),
                columns=self.init_thetas.columns,
            )
            model_coeffs = self._generate_pk_model_coeff_vectorized(
                pop_coeffs, thetas, beta_data
            )
            preds, full_preds = self._solve_ivp(
                model_coeffs, parallel=parallel, parallel_n_jobs=parallel_n_jobs,
            )
            error = self.no_me_loss_function(self.y, preds, **self.no_me_loss_params)
        # If we DO need to unpack sigma, even without omegas, the unpacking logic is the same (ie. log-likelihood w/ or w/o mixed effects)
        elif (self.n_subject_level_intercept_sds > 0) or self.no_me_loss_needs_sigma:
            n_pop_c = self.n_population_coeff
            pop_coeffs = pd.DataFrame(
                params[:n_pop_c].reshape(1, -1),
                dtype=pd.Float64Dtype(),
                columns=self.init_pop_coeffs.columns[:n_pop_c],
            )
            start_idx = n_pop_c
            end_idx = start_idx + 1
            sigma = pd.DataFrame(
                params[start_idx:end_idx].reshape(1, -1),
                dtype=pd.Float64Dtype(),
                columns=self.init_pop_coeffs.columns[start_idx:end_idx],
            )
            start_idx = end_idx
            if self.use_full_omega:
                incrmnt = self.n_lower_omega_lower_chol
                omega_labels = self.subject_level_lower_chol.columns
            else:
                incrmnt = self.n_subject_level_intercept_sds
                omega_labels = self.subject_level_intercept_sds.columns
            end_idx = start_idx + incrmnt
            omegas = pd.DataFrame(
                params[start_idx:end_idx].reshape(1, -1),
                dtype=pd.Float64Dtype(),
                columns=omega_labels,
            )
            start_idx = end_idx
            thetas = pd.DataFrame(
                params[start_idx:].reshape(1, -1),
                dtype=pd.Float64Dtype(),
                columns=self.init_thetas.columns,
            )

            if (self.no_me_loss_needs_sigma) and (
                self.n_subject_level_intercept_sds == 0
            ):
                model_coeffs = self._generate_pk_model_coeff_vectorized(
                    pop_coeffs, thetas, beta_data
                )
                preds, full_preds = self._solve_ivp(
                    model_coeffs, parallel=parallel, parallel_n_jobs=parallel_n_jobs,
                )
                error = self.no_me_loss_function(
                    self.y, preds, sigma, **self.no_me_loss_params
                )
            else:
                error, _, preds = self.me_loss_function( #preds is a tuple containing the (dep_var_preds, full_preds)
                    pop_coeffs,
                    sigma,
                    omegas,
                    thetas,
                    beta_data,
                    self,
                    FO_b_i_apprx=subject_level_intercept_init_vals,
                    use_full_omega = use_full_omega, 
                    optimize_omega_on_log_scale = optimize_omega_on_log_scale,
                    optimize_sigma_on_log_scale = optimize_sigma_on_log_scale,
                    use_surrogate_neg2ll = use_surrogate_neg2ll,
                )
        # self.preds_opt_.append(preds)
        return error
    def generate_jb_dumpable_self(self,):
        unpickable_attr = ["_jit_vmapped_solve"]
        dump_obj = deepcopy(self)

        dump_obj.jax_ivp_nonstiff_compiled_solver_ = None
        dump_obj.jax_ivp_nonstiff_jittable_ = None
        dump_obj.jax_ivp_nonstiff_solver_is_compiled = False
        
        dump_obj.jax_ivp_stiff_compiled_solver_ = None
        dump_obj.jax_ivp_stiff_solver_is_compiled = False
        dump_obj.jax_ivp_stiff_jittable_ = None
        
        dump_obj.jax_ivp_pymcstiff_compiled_solver_ = None
        dump_obj.jax_ivp_pymcstiff_solver_is_compiled = False
        dump_obj.jax_ivp_pymcstiff_jittable_ = None
        
        dump_obj.jax_ivp_closed_stiff_compiled_solver_= None
        dump_obj.jax_ivp_closed_stiff_solver_is_compiled = False
        dump_obj.jax_ivp_closed_stiff_jittable_ = None
        

        dump_obj.jax_ivp_pymcnonstiff_compiled_solver_ = None
        dump_obj.jax_ivp_pymcnonstiff_solver_is_compiled = False
        dump_obj.jax_ivp_pymcnonstiff_jittable_ = None
        
        dump_obj.jax_ivp_keys_stiff_solver_is_compiled = False
        dump_obj.jax_ivp_keys_stiff_compiled_solver_ = None
        dump_obj.jax_ivp_keys_stiff_jittable_ = None
        
        dump_obj.jax_ivp_pymcnonstiff_nondim_compiled_solver_ = None
        dump_obj.jax_ivp_pymcnonstiff_nondim_solver_is_compiled = False
        dump_obj.jax_ivp_pymcnonstiff_nondim_jittable_ = None
        
        dump_obj.jax_ivp_pymcnonstiff_hybrid_compiled_solver_ = None
        dump_obj.jax_ivp_pymcnonstiff_hybrid_solver_is_compiled = False
        dump_obj.jax_ivp_pymcnonstiff_hybrid_jittable_ = None
        
        dump_obj.jax_ivp_pymcstiff_nondim_compiled_solver_ = None
        dump_obj.jax_ivp_pymcstiff_nondim_solver_is_compiled = False
        dump_obj.jax_ivp_pymcstiff_nondim_jittable_ = None
        
        return dump_obj
    
    def save_fitted_model(self, jb_file_name: str = None):
        
        dump_obj = self.generate_jb_dumpable_self()
        
        if dump_obj.fit_result_ is None:
            raise ValueError("The Model must be fit before saving a fitted model")
        save_dir = "logs/"
        if not os.path.exists("logs"):
            os.mkdir("logs")
        id_str = (
            jb_file_name
            if jb_file_name is not None
            else dump_obj._generate_fitted_model_name()
        )
        save_path = os.path.join(save_dir, f"fitted_model_{id_str}.jb")
        with open(save_path, "wb") as f:
            jb.dump(dump_obj, f)
        del(dump_obj)

    def _predict_jax(self,
        data,
        params = None,
        predict_all_ode_outputs = False,
        parallel=None,
        parallel_n_jobs=None,
        timepoints=None,
        subject_level_prediction=True,
        predict_unknown_t0=False,
        return_loss = False,):
        
        _, _, _, theta_data = self._assemble_pred_matrices(data)
        params_idx = self._fit_params_idx
        pop_coeffs_for_J_idx = self.loss_static_kwargs_['pop_coeffs_for_J_idx']
        self._compile_jax_ivp_solvers(timepoints=timepoints, pop_coeffs_for_J_idx=pop_coeffs_for_J_idx)
        pred_unpacker_static_kwargs_ = deepcopy(self.unpacker_static_kwargs_)
        pred_loss_static_kwargs_ = deepcopy(self.loss_static_kwargs_)
        #if timepoints is NOT the same as what was fit, need to update AT LEAST padded_y, time_mask_y
        # time_mask_J unpadded_y_len so that there is not padding when predicting at every timepoint for 
        #each subject. 
        _, _jax_objective_function_predict_ = create_jax_objective(unpacker_static_kwargs=pred_unpacker_static_kwargs_, 
                                                        loss_static_kwargs=pred_loss_static_kwargs_,
                                                    jittable_loss = self.jax_loss,
                                                    )
    
    #@profile
    def predict2(
        self,
        data,
        params = None,
        predict_all_ode_outputs = False,
        parallel=None,
        parallel_n_jobs=None,
        timepoints=None,
        subject_level_prediction=True,
        predict_unknown_t0=False,
        return_loss = False,
    ):
        #force recompilation of ivp solver in case the timepoints in the 
        #prediction data are not those the model was trained with
        self.jax_ivp_nonstiff_solver_is_compiled = False
        self.jax_ivp_stiff_solver_is_compiled = False
        self.jax_ivp_pymcstiff_solver_is_compiled = False
        self.jax_augdyn_ivp_stiff_solver_is_compiled = False
        
        self._compile_jax_ivp_solvers(timepoints=timepoints, )
    
        if params is None:
            if self.fit_result_ is None:
                raise ValueError("The Model must be fit before prediction")
            combined_params = np.zeros(self._total_n_params)
            combined_params[self._opt_params_combined_params_idx] = self.fit_result_.x
            combined_params[self._fixed_params_combined_params_idx] = self._fixed_params
            params = combined_params + self._init_params_for_scaling
        else:
            if self.fit_result_ is None:
                self.fit2(data, perform_fit=False)
                
        _, _, _, beta_data = self._assemble_pred_matrices(data)
        ode_t0_vals_are_subject_y0_init_status = deepcopy(
            self.ode_t0_vals_are_subject_y0
        )
        if predict_unknown_t0:
            self.ode_t0_vals_are_subject_y0 = True
        if (self.n_subject_level_intercept_sds == 0) and (
            not self.no_me_loss_needs_sigma
        ):
            pop_coeffs = pd.DataFrame(
                params[: self.n_population_coeff].reshape(1, -1),
                dtype=pd.Float64Dtype(),
                columns=self.init_pop_coeffs.columns,
            )
            thetas = pd.DataFrame(
                params[self.n_population_coeff :].reshape(1, -1),
                dtype=pd.Float64Dtype(),
                columns=self.init_thetas.columns,
            )
            model_coeffs = self._generate_pk_model_coeff_vectorized(
                pop_coeffs, thetas, beta_data
            )
            preds, full_preds = self._solve_ivp(
                model_coeffs,
                parallel=parallel,
                parallel_n_jobs=parallel_n_jobs,
                timepoints=timepoints,
            )
            # hess_objective = self.no_me_loss_function
        elif (self.n_subject_level_intercept_sds > 0) or self.no_me_loss_needs_sigma:
            n_pop_c = self.n_population_coeff
            pop_coeffs = pd.DataFrame(
                params[:n_pop_c].reshape(1, -1),
                dtype=pd.Float64Dtype(),
                columns=self.init_pop_coeffs.columns[:n_pop_c],
            )
            start_idx = n_pop_c
            end_idx = start_idx + 1
            sigma = pd.DataFrame(
                params[start_idx:end_idx].reshape(1, -1),
                dtype=pd.Float64Dtype(),
                columns=self.init_pop_coeffs.columns[start_idx:end_idx],
            )
            if self.use_full_omega:
                incrmnt = self.n_lower_omega_lower_chol
                omega_labels = self.subject_level_lower_chol.columns
            else:
                incrmnt = self.n_subject_level_intercept_sds
                omega_labels = self.subject_level_intercept_sds.columns
            omega_diag_labels = self.subject_level_intercept_sds.columns
            start_idx = end_idx
            end_idx = start_idx + incrmnt
            omegas = pd.DataFrame(
                params[start_idx:end_idx].reshape(1, -1),
                dtype=pd.Float64Dtype(),
                columns=omega_labels,
            )
            start_idx = end_idx
            thetas = pd.DataFrame(
                params[start_idx:].reshape(1, -1),
                dtype=pd.Float64Dtype(),
                columns=self.init_thetas.columns,
            )
            if (self.no_me_loss_needs_sigma) and (
                self.n_subject_level_intercept_sds == 0
            ):
                model_coeffs = self._generate_pk_model_coeff_vectorized(
                    pop_coeffs, thetas, beta_data
                )
                preds, full_preds = self._solve_ivp(
                    model_coeffs, parallel=parallel, parallel_n_jobs=parallel_n_jobs
                )
                subject_coeffs = model_coeffs
                # error = self.no_me_loss_function(self.y, preds, sigma, **self.no_me_loss_params)
            else:
                if (self.b_i_approx is None) or (return_loss):
                    error, b_i_approx, _ = self.me_loss_function(
                        pop_coeffs,
                        sigma,
                        omegas,
                        thetas,
                        beta_data,
                        self,
                        FO_b_i_apprx=self.subject_level_intercept_init_vals,
                        solve_for_omegas=True,
                        use_full_omega = self.use_full_omega,
                        optimize_omega_on_log_scale = self.optimize_omega_on_log_scale,
                        optimize_sigma_on_log_scale = self.optimize_sigma_on_log_scale,
                        loss_is_apprx_neg2ll = True,
                    )
                else:
                    b_i_approx = self.b_i_approx
                b_i_approx = pd.DataFrame(
                    b_i_approx, dtype=pd.Float64Dtype(), columns=omega_diag_labels
                )
                pop_coeffs_i = pd.DataFrame(
                    dtype=pd.Float64Dtype(), columns=pop_coeffs.columns
                )
                assert len(pop_coeffs) == 1
                for c in pop_coeffs_i.columns:
                    if c in b_i_approx.columns and subject_level_prediction:
                        b_i_c = b_i_approx[c].values.flatten()
                        # b_i_c = np.repeat(0.0, len(b_i_approx))
                    else:
                        b_i_c = np.repeat(0.0, len(b_i_approx))
                    pop_coeffs_i[c] = (
                        np.repeat(pop_coeffs[c].values[0], len(b_i_approx)) + b_i_c
                    )
                model_coeffs = self._generate_pk_model_coeff_vectorized(
                    pop_coeffs_i, thetas, beta_data
                )
                preds, full_preds = self._solve_ivp(model_coeffs)
                self.b_i_approx = b_i_approx

            # CI95% construction
        self._fitted_subject_ode_params = model_coeffs.copy()
        
        self.ode_t0_vals_are_subject_y0 = ode_t0_vals_are_subject_y0_init_status
        if predict_all_ode_outputs:
            preds_out = full_preds
        else:
            preds_out = preds
        
        if return_loss:
            out = (preds_out, error)
        else:
            out = preds_out
        return out

    def _validate_data_chronology(
        self, data: pd.DataFrame, update_data_chronology: bool = False
    ):
        if update_data_chronology:
            data = data.sort_values(by=[self.groupby_col, self.time_col]).copy()
            sorted_data = data
        else:
            sorted_data = data.sort_values(by=[self.groupby_col, self.time_col]).copy()
        if not np.all(sorted_data.fillna(0.0).values == data.fillna(0.0).values):
            error_str = f"""Incoming data should be sorted by `groupby_col` ({self.groupby_col}) then `time_col`({self.time_col}).
            Sort your pd.DataFrame data with `data.sort_values(by = [{self.groupby_col}, {self.time_col}])` or set the `fit` method's
            `update_data_chronology` argument to `True`.
            """
            raise ValueError(error_str)
        test_ode_t0_times = data.drop_duplicates(
            subset=self.groupby_col, keep="first"
        ).copy()[self.time_col]
        if isinstance(self.ode_t0_time_val, int) or isinstance(
            self.ode_t0_time_val, float
        ):
            declared_t0 = np.repeat(self.ode_t0_time_val, len(test_ode_t0_times))
        if not np.all(test_ode_t0_times == declared_t0):
            error_str = """The declared initial timepoint values (`ode_t0_time_val`) for ODE solving do not match the first timepoint seen 
            for each subject."""
            raise ValueError(error_str)
        return data
    
    def _record_params_idx(self, params, params_name, params_idx_start:int = None, params_idx:dict = None, ):
        if params_idx is None:
            params_idx = {}
            params_idx_start = 0
            params_idx_end = 0
        params_idx_end = params_idx_start
        params_idx_end = params_idx_end + params.to_numpy().flatten().shape[0]
        params_idx[params_name] = (params_idx_start, params_idx_end)
        return params_idx, params_idx_end
        
        
    #@profile
    def fit2(
        self,
        data,
        parallel=False,
        parallel_n_jobs=-1,
        n_iters_per_checkpoint=0,
        warm_start=False,
        fit_id: uuid.UUID = None,
        ci_level:np.float64 = 0.95, 
        ci_distribution:Literal['t', 'z'] = 't',
        ci_method:Literal['bfgs', 'fd_exactJ', 'fisher_information'] = 'bfgs',
        perform_fit = True,
        debug_fit = False,
    ) -> Self:
        fit_id = uuid.uuid4() if fit_id is None else fit_id
        data = self._validate_data_chronology(data)
        #use the data in combination with the values in self.init_params_pd to create 
        #the initial pop_coeffs, omegas, thetas and generate theta_data
        pop_coeffs, omegas, thetas, theta_data = self._assemble_pred_matrices(data, )
        #litterally init values for the opt of the eta, consider just setting these to zero by default and not allowing user to change?
        subject_level_intercept_init_vals = self.subject_level_intercept_init_vals
        ivc = self.init_vals_pd_cols
        
        _pop_coeffs_fix_status = [self.pop_coeff_fix_status[i] 
                                 for i in self.pop_coeff_fix_status]
        theta_fix_status = [self.theta_fix_status[i] 
                            for i in self.theta_fix_status]
        subject_level_effect_fix_status = [self.subject_level_effect_fix_status[i]
                                           for i in self.subject_level_effect_fix_status]
        
        sigma_check_1 = len(omegas.values) > 0
        sigma_check_2 = self.no_me_loss_needs_sigma
        if hasattr(self, 'sigma_add_unpack_map'):
            n_optd_sigma_add = pd.DataFrame([self.sigma_add_unpack_map[k] for k in self.sigma_add_unpack_map]).drop_duplicates().shape[0]
        else:
            n_optd_sigma_add = 0
        if hasattr(self, 'sigma_prop_unpack_map'):
            n_optd_sigma_prop = pd.DataFrame([self.sigma_prop_unpack_map[k] for k in self.sigma_prop_unpack_map]).drop_duplicates().shape[0]
        else:
            n_optd_sigma_prop = 0
        n_sigma = n_optd_sigma_add + n_optd_sigma_prop
        if sigma_check_1 or sigma_check_2:
            sigma = pop_coeffs.iloc[:, -n_sigma:]
            sigma_fix_status = _pop_coeffs_fix_status[-n_sigma:]
            sigma_fix_status = [sigma_fix_status] if isinstance(sigma_fix_status, bool) else sigma_fix_status
            pop_coeffs = pop_coeffs.iloc[:, :-n_sigma]
            pop_coeffs_fix_status = _pop_coeffs_fix_status[:-n_sigma]
        
        #build up a vector of parameters suitable for input into opt apis like scipy minimize()   
        params_idx, next_start_idx = self._record_params_idx(pop_coeffs, 'pop')
        init_params = [
            pop_coeffs.values,
        ]  # pop coeffs already includes sigma if needed, this is confusing
        init_params_fix_status = pop_coeffs_fix_status
        init_params_jax = pop_coeffs.to_dict(orient = 'list')
        init_params_jax = {i:np.array(init_params_jax[i]) for i in init_params_jax}
        pop_coeffs_jax = deepcopy(init_params_jax)
        param_names = [
            {
                "model_coeff": c[0],
                "log_name":c[1],
                "population_coeff": True,
                "model_error": False,
                "model_error_type":None,
                "model_error_additive":False,
                "model_error_proportional":False,
                "subject_level_intercept": False,
                "coeff_dep_var": False,
                "model_coeff_dep_var": None,
                "subject_level_intercept_name": None,
                "fit_result_summary_name": c[1],
            }
            for c in pop_coeffs.columns
        ]
        if sigma_check_1 or sigma_check_2:
            init_params.append(sigma.values.reshape(1, -1))
            init_params_fix_status.extend(sigma_fix_status)
            sigma_jax = sigma.to_dict(orient = 'list')
            sigma_jax = {(i,i):np.array(sigma_jax[i]) for i in sigma_jax}
            init_params_jax.update(sigma_jax)
            param_names.extend(
                [
                    {
                        "model_coeff": c[0],
                        "log_name":c[0],
                        "population_coeff": False,
                        "model_error": True,
                        "model_error_type":error_type[0],
                        "model_error_additive":error_type[1]["model_error_additive"],
                        "model_error_proportional":error_type[1]["model_error_proportional"],
                        "subject_level_intercept": False,
                        "coeff_dep_var": False,
                        "model_coeff_dep_var": None,
                        "subject_level_intercept_name": None,
                        "fit_result_summary_name": c[0],
                    }
                    for c, error_type in zip(sigma.columns, self._sigma_types_unpack)
                ]
            )
            model_has_subj_level_effects = True
            mlflow_loss = self.me_loss_function
            #will need to account for this change, but there are self.sigma_add_unpack_map
            # and self.sigma_prop_unpack_map to help 
            params_idx, next_start_idx = self._record_params_idx(sigma, 'sigma',
                                            next_start_idx, params_idx)
            
            #sigma_con
            #if "sigma_const" in sigma.columns:
            #    _sigma_tmp = sigma['sigma_const']
            #    params_idx, next_start_idx = self._record_params_idx(_sigma_tmp, 'sigma_const',
            #                                next_start_idx, params_idx)
            #if "sigma_prop" in sigma.columns:
            #    _sigma_tmp = sigma['sigma_prop']
            #    params_idx, next_start_idx = self._record_params_idx(_sigma_tmp, 'sigma_prop',
            #                                next_start_idx, params_idx)
        else:
            mlflow_loss = self.no_me_loss_function
            model_has_subj_level_effects = False
        if len(omegas.values) > 0:
            init_params.append(omegas.values)
            init_params_fix_status.extend(subject_level_effect_fix_status)
            omega_jax = omegas.to_dict(orient = 'list')
            omega_jax = {i:np.array(omega_jax[i]) for i in omega_jax}
            if self.use_full_omega:
                omega_diag_names_jax = [i for i in omegas.columns if i[0] == i[1]]
            else:
                omega_diag_names_jax = [i for i in omegas.columns]
            init_params_jax.update(omega_jax)
            if self.use_full_omega:
                param_names.extend(
                    [
                        {
                            "model_coeff": c_tuple[0][0] if c_tuple[0][1] == c_tuple[1][1]
                                                        else f"{c_tuple[0][0]}_{c_tuple[1][0]}",
                            "log_name": f"lchol_omega_{c_tuple[0][1]}_{c_tuple[1][1]}",
                            "population_coeff": False,
                            "model_error": False,
                            "model_error_type":None,
                            "model_error_additive":False,
                            "model_error_proportional":False,
                            "subject_level_intercept": True,
                            "coeff_dep_var": False,
                            "model_coeff_dep_var": None,
                            "subject_level_intercept_name": f"lchol_omega_{c_tuple[0][1]}_{c_tuple[1][1]}",
                            "fit_result_summary_name":c_tuple[0][1] if c_tuple[0][1] == c_tuple[1][1]
                                                        else f"corr_b_i_{c_tuple[0][0]}_b_i_{c_tuple[1][0]}"
                            ,
                        }
                        for c_tuple in omegas.columns.to_list()
                    ]
                )
            else:
                param_names.extend(
                    [
                        {
                            "model_coeff": c_tuple[0],
                            "log_name": c_tuple[1],
                            "population_coeff": False,
                            "model_error": False,
                            "model_error_type":None,
                            "model_error_additive":False,
                            "model_error_proportional":False,
                            "subject_level_intercept": True,
                            "coeff_dep_var": False,
                            "model_coeff_dep_var": None,
                            "subject_level_intercept_name": c_tuple[1],
                            "fit_result_summary_name": c_tuple[1],
                        }
                        for c_tuple in omegas.columns.to_list()
                    ]
                )
            params_idx, next_start_idx = self._record_params_idx(omegas, 'omega',
                                         next_start_idx, params_idx)
        if len(thetas.values) > 0:
            init_params.append(thetas.values)
            init_params_fix_status.extend(theta_fix_status)
            theta_jax = thetas.to_dict(orient = 'list')
            theta_jax = {i:np.array(theta_jax[i]) for i in theta_jax}
            init_params_jax.update(theta_jax)
            param_names.extend(
                [
                    {
                        "model_coeff": c_tuple[0],
                        "log_name": c_tuple[0] + "__" + c_tuple[1],
                        "population_coeff": False,
                        "model_error": False,
                        "model_error_type":None,
                        "model_error_additive":False,
                        "model_error_proportional":False,
                        "subject_level_intercept": False,
                        "coeff_dep_var": True,
                        "model_coeff_dep_var": c_tuple[1],
                        "subject_level_intercept_name": None,
                        "fit_result_summary_name":c_tuple[1],
                    }
                    for c_tuple in thetas.columns.to_list()
                ]
            )
            params_idx, next_start_idx = self._record_params_idx(thetas, 'theta',
                                         next_start_idx, params_idx)
        else:
            theta_jax = None
        self._fit_params_idx = deepcopy(params_idx)
        #this we will keep in a list of shape ode, this is because if 
        #the ode share different timepoints the data will be a different shape, and since 
        #we need to use 
        theta_data_jax = [_ode_i_theta_data.to_dict(orient = 'list') for _ode_i_theta_data in theta_data]
        theta_data_jax = [{i:np.array(ode_i_theta_data_jax[i]) for i in ode_i_theta_data_jax}
                           for ode_i_theta_data_jax in theta_data_jax
                          ]
        #it would be possible to construct this when the class is initialized from 
        #init vals pd, that would make it much easier to follow. 
        fit_result_summary = pd.DataFrame(
                param_names,
            )
        
        #define some parameters related to reconstructing the to-be-optimized
        #values if they have been centered
        init_params = np.concatenate(init_params, axis=1, dtype=np.float64).flatten()
        if self.center_log_scale_params:
            init_params_for_scaling = np.copy(init_params)
            _init_params = np.zeros_like(init_params)
        else:
            init_params_for_scaling = np.zeros_like(init_params)
            _init_params = np.copy(init_params)
        self._init_params_for_scaling = init_params_for_scaling
        
        #construct idx for composing all ODE coeffs in order within the JAX objective function
        #if some of the ODE params are not being optimized (ie. they are fixed)
        _total_n_params = len(_init_params)
        self._total_n_params = _total_n_params
        init_params_fix_status = np.array(init_params_fix_status)
        _fixed_params = _init_params[init_params_fix_status]
        self._fixed_params = _fixed_params
        _opt_params = _init_params[~init_params_fix_status]
        fixed_params_combined_params_idx = np.argwhere(init_params_fix_status).flatten()
        self._fixed_params_combined_params_idx = fixed_params_combined_params_idx
        opt_params_combined_params_idx = np.argwhere(~init_params_fix_status).flatten()
        self._opt_params_combined_params_idx = opt_params_combined_params_idx
        fit_result_summary['init_val'] = init_params
        
        use_user_bounds = False
        if use_user_bounds:
            _bounds = np.array(self.bounds)
            _opt_bounds = _bounds[~init_params_fix_status]
            _fixed_bounds = _bounds[init_params_fix_status]
            fit_result_summary['lower_bound'] = [i[0] for i in self.bounds]
            fit_result_summary['upper_bound'] = [i[1] for i in self.bounds]
        self.preds_opt_ = []
        
        
        #----------JAX Setup-------------
        debugging_jax = debug_fit
        params_idx_jax = deepcopy(params_idx)
        required_keys = ['pop', "sigma", 'omega', 'theta']
        existing_keys = [i for i in params_idx_jax]
        for k in required_keys:
            if k not in existing_keys:
                params_idx_jax[k] = (0,0)
        if hasattr(self, 'sigma_prop_unpack_map'):
            sigma_prop_unpack = jnp.array([self.sigma_prop_unpack_map[i]['global'] for i in self.sigma_prop_unpack_map])
        else:
            sigma_prop_unpack = None
        if hasattr(self, 'sigma_add_unpack_map'):
            sigma_add_unpack =jnp.array([self.sigma_add_unpack_map[i]['global'] for i in self.sigma_add_unpack_map]), #for example
        else:
            sigma_add_unpack = None
            
        params_idx_struct = ParamsIdx(
            pop=params_idx_jax["pop"],
            sigma_add=sigma_add_unpack,
            sigma_prop=sigma_prop_unpack,
            omega=params_idx_jax['omega'],
            theta=params_idx_jax['theta'],
        )
        
        jax_bundle_out = self._assemble_pred_matrices_jax(init_params_jax, theta_data_jax, params_idx)
        pop_coeff_cols = {c:idx for idx, c in enumerate(pop_coeffs_jax)}
        omega_diag_cols = omega_diag_names_jax
        if self.use_full_omega:
            pop_coeffs_for_J_idx = [pop_coeff_cols[i] for i in pop_coeff_cols if i[0] in [i[0][0] for i in omega_diag_cols]]
        else:
            pop_coeffs_for_J_idx = [pop_coeff_cols[i] for i in pop_coeff_cols if i[0] in [i[0] for i in omega_diag_cols]]

        pop_coeffs_for_J_idx = np.array(pop_coeffs_for_J_idx)
        if theta_jax is not None:
            theta_base_cols = {c:idx for idx, c in enumerate(theta_jax)}
        else:
            theta_base_cols = {}
        theta_data_tensor_cols = jax_bundle_out['td_tensor_cols']
        theta_total_len = len(theta_data_tensor_cols)
        theta_update_to_indices = np.array([
            idx for idx, p in enumerate(theta_data_tensor_cols) 
            if p in theta_base_cols
        ], dtype = np.int32)
        theta_update_from_indices = np.array([
            theta_base_cols[p] for p in theta_data_tensor_cols 
            if p in theta_base_cols
        ], np.int32)
        ode_coeffs_idx_map = {c[0]:idx for idx, c in enumerate(pop_coeffs.columns)}
        ivp_solvers = self._compile_jax_ivp_solvers(pop_coeffs_for_J_idx=pop_coeffs_for_J_idx, 
                                                    ode_coeffs_idx_map = ode_coeffs_idx_map
                                                    )
        unpacker_static_kwargs = {
            "theta_total_len": theta_total_len,
            "params_idx": params_idx_struct,
            "total_n_params": _total_n_params,
            "omega_diag_size": self.n_subject_level_intercept_sds,
            "theta_update_to_indices": theta_update_to_indices,
            "theta_update_from_indices": theta_update_from_indices,
            "fixed_params": _fixed_params,
            "opt_params_combined_params_idx": opt_params_combined_params_idx,
            "fixed_params_combined_params_idx": fixed_params_combined_params_idx,
            "init_params_for_scaling": init_params_for_scaling,
            "omega_lower_chol_idx": list(zip(*self.omega_lower_chol_idx)),
            "use_full_omega": self.use_full_omega,
            "optimize_sigma_on_log_scale":self.optimize_sigma_on_log_scale,
            "optimize_omega_on_log_scale":self.optimize_omega_on_log_scale,
            "optimize_sigma_on_softplus_scale":self.optimize_sigma_on_softplus_scale,
            "optimize_omega_on_softplus_scale":self.optimize_omega_on_softplus_scale,
            "softplus_sigma_stability_floor":self.softplus_sigma_stability_floor,
            "softplus_omega_stability_floor":self.softplus_omega_stability_floor,
            "sigma2_add_extreme_lower_clip":1e-3 if "add" in self.sigma_types else 1e-8,
            "sigma2_add_extreme_upper_clip":1e3,
            "sigma_prop_extreme_lower_clip":1e-3 if "prop" in self.sigma_types else 0,
            "sigma_prop_extreme_upper_clip":1e3,
            "padded_y_len":[ode_i_padded_y.shape[1] for ode_i_padded_y in jax_bundle_out["padded_y"]],
            "omega2_extreme_lower_clip":1e-3,
            "omega2_extreme_upper_clip":1e4,
            "scaling_factor":1.0, 
            "use_additive_sigma": "add" in self.sigma_types, 
            "use_proportional_sigma":"prop" in self.sigma_types,
            }
        use_jax_debug_print = False
        compiled_augdyn_ivp_solver_arr = []
        compiled_augdyn_ivp_solver_novmap_arr = []
        compiled_ivp_solver_arr = []
        compiled_ivp_solver_novmap_arr = []
        for ode_i_ivp_solvers in ivp_solvers:
            if self.internal_chain:
                compiled_augdyn_ivp_solver_arr.append(ode_i_ivp_solvers["jax_augdyn_internalchain_ivp_stiff_jittable_"])
                compiled_augdyn_ivp_solver_novmap_arr.append(ode_i_ivp_solvers["jax_augdyn_internalchain_ivp_stiff_jittable_novmap_"])
                compiled_ivp_solver_arr.append(ode_i_ivp_solvers["jax_internalchain_ivp_stiff_jittable_"])
                compiled_ivp_solver_novmap_arr.append(ode_i_ivp_solvers["jax_internalchain_ivp_stiff_jittable_novmap_"])
            else:
                compiled_augdyn_ivp_solver_arr.append(ode_i_ivp_solvers["jax_generic_augdyn_ivp_stiff_jittable_"])
                compiled_augdyn_ivp_solver_novmap_arr.append(ode_i_ivp_solvers["jax_generic_augdyn_ivp_stiff_jittable_novmap_"])
                compiled_ivp_solver_arr.append(ode_i_ivp_solvers["jax_generic_ivp_stiff_jittable_"])
                compiled_ivp_solver_novmap_arr.append(ode_i_ivp_solvers["jax_generic_ivp_stiff_jittable_novmap_"])
        loss_static_kwargs = {
            "theta_data": jax_bundle_out["td_tensor"],
            "pop_coeff_for_J_idx": pop_coeffs_for_J_idx,
            "padded_y": jax_bundle_out["padded_y"],
            "subject_idx":jnp.array([i for i in range(jax_bundle_out['padded_y'][0].shape[0])], dtype = jnp.int32),
            "use_jax_debug_print":use_jax_debug_print,
            "subject_for_log_idx":jnp.array([0,], dtype = jnp.int32) if use_jax_debug_print else None,
            "time_mask_y": jax_bundle_out["time_mask_y"],
            "time_mask_J": jax_bundle_out["time_mask_J"],
            "unpadded_y_len": jax_bundle_out["unpadded_y_len"],
            "ode_t0_vals": [jnp.array(ode_i_t0_vals.to_numpy(dtype=np.float64), dtype = jnp.float64) for ode_i_t0_vals in self.ode_t0_vals],
            "compiled_augdyn_ivp_solver_arr":compiled_augdyn_ivp_solver_arr,
            "compiled_augdyn_ivp_solver_novmap_arr":compiled_augdyn_ivp_solver_novmap_arr,
            "compiled_2ndorder_augdyn_ivp_solver_arr":  None,
            "compiled_2ndorder_augdyn_ivp_solver_novmap_arr":  None,
            "compiled_ivp_solver_arr":compiled_ivp_solver_arr,
            "compiled_ivp_solver_novmap_arr": compiled_ivp_solver_novmap_arr, 
            "use_surrogate_neg2ll": self.use_surrogate_neg2ll,
            "use_full_omega": self.use_full_omega,
            "optimizer_inner_tol":self.optimizer_inner_gtol, 
            "log_ode_coeff_extreme_upper_clip_outer": 12, 
            "log_ode_coeff_extreme_lower_clip_outer":-12, 
            "log_ode_coeff_extreme_upper_clip_inner": 30, 
            "log_ode_coeff_extreme_lower_clip_inner":-25, 
            "eta_for_log_scale_coeff_upper_clip":10, 
            "eta_for_log_scale_coeff_lower_clip":-10,
            "use_additive_sigma": "add" in self.sigma_types, 
            "use_proportional_sigma":"prop" in self.sigma_types,
            "internal_chain":self.internal_chain,
            "dose_mass":[jnp.array(ode_i_dose_t0.to_numpy(), dtype = jnp.float64) for ode_i_dose_t0 in self.dose_t0],
            "n_ode":self._n_ode,
            "subject_ode_active_status":jnp.array(self._subject_data_lookup['active_status'], dtype = jnp.bool), 
            "objective_regularization_func":self.objective_regularization_func, 
            "ode_coeffs_idx_map":ode_coeffs_idx_map, 
            "estimate_b_i_bool":True, 
            "incoming_b_i":None
            
        }
        
        self.unpacker_static_kwargs_ = unpacker_static_kwargs
        self.loss_static_kwargs_ = loss_static_kwargs
        return_bundle_during_fit = True
        fit_objective_and_grad, predict_objective_and_unpack = create_jax_objective(unpacker_static_kwargs=unpacker_static_kwargs, 
                                                          loss_static_kwargs=loss_static_kwargs,
                                                       jittable_loss = self.jax_loss,
                                                       jit_returns= not debug_fit, 
                                                       return_bundle_during_fit=return_bundle_during_fit
                                                       )
        _jax_objective_function_predict_, predict_unpack =  predict_objective_and_unpack
        _jax_objective_function, _jax_objective_grad, _jax_obj_and_grad = fit_objective_and_grad
        if _jax_objective_grad is None:
            _gradient_is_available = False
        if debugging_jax:
            return _jax_objective_function, _opt_params, loss_static_kwargs, self
        
        
        #--------------------------------
        
        self.fit_id = fit_id
        id_str = self._generate_fitted_model_name(ignore_fit_status=True)
        checkpoint_filename = f"{id_str}.jb"
        # checkpoint_filepath = os.path.join('logs', checkpoint_filename)
        #initalize mlflow
        self._initalize_mlflow_experiment()
        
        with mlflow.start_run(run_name=id_str) as run:
            for ode_idx, ode_i_theta_data in enumerate(theta_data):
                ds = from_pandas(df = ode_i_theta_data)
                mlflow.log_input(dataset=ds, context = f'training_ode_{ode_idx}')
            
            init_mlf = from_pandas(df = fit_result_summary)
            mlflow.log_input(dataset=init_mlf, context = 'init_parms')
            for idx, row in fit_result_summary.iterrows():
                param_name = row['log_name']
                mlflow.log_param(f'{param_name}__idx', idx)
            
            
            init_mlf_alt = from_pandas(df = self.init_vals_pd)
            mlflow.log_input(dataset=init_mlf_alt, context = 'init_parms_alt')
            mlflow.log_table(data = self.init_vals_pd, artifact_file='init_vals_pd.json')
            non_subj_cols = ['init_val',
                             'model_coeff_lower_bound',
                             'model_coeff_upper_bound', 
                             
                             ]
            dep_var_cols = ['allometric', 
                             'allometric_norm_value']
            subj_eff_cols = [
                'subject_level_intercept_name', 
                'subject_level_intercept_sd_init_val', 
                'subject_level_intercept_init_vals_column_name', 
                'subject_level_intercect_sd_lower_bound', 
                'subject_level_intercect_sd_upper_bound'
            ]
            #subj_eff_cols = [i.replace('intercept', 'effect').replace('intercect', 'effect') 
            #                 for i in subj_eff_cols]
            tmp = self.init_vals_pd
            pop_coeffs_df = tmp.loc[tmp['population_coeff'], :]
            sigmas_df = tmp.loc[tmp['model_error'], :]
            dep_vars_df = tmp.loc[tmp['model_coeff_dep_var'].isnull() == False, :]
            subject_level_effect_df = tmp.loc[tmp['subject_level_intercept'], :]
            
            ode_coeffs = []
            dep_vars = []
            subject_level_eff = []
            for idx, row in self.init_vals_pd.iterrows():
                mlflow.log_param(f'opt_param_full_{idx}', row.to_dict())
                #logging if the row corresponds to a dependant variable for a ODE coeff 
                if row['model_coeff_dep_var'] is not None:
                    param_name = row['log_name']
                    loggables = non_subj_cols + dep_var_cols
                    [mlflow.log_param(f"{param_name}__{c}", row[c]) for c in loggables]
                    dep_vars.append(param_name)     
                if row['population_coeff']:
                    param_name = row['log_name']
                    loggables = non_subj_cols
                    [mlflow.log_param(f"{param_name}__{c}", row[c]) for c in loggables]
                    ode_coeffs.append(param_name)
                if row['model_error']:
                    param_name = row['log_name']
                    loggables = non_subj_cols
                    [mlflow.log_param(f"{param_name}__{c}", row[c]) for c in loggables]
                if row['subject_level_intercept']:
                    param_name = row['subject_level_intercept_name']
                    loggables = subj_eff_cols
                    [mlflow.log_param(f"{param_name}__{c}", row[c]) for c in loggables]
                    subject_level_eff.append(param_name)
            
            mlflow.log_param('ode_parameters', ode_coeffs)
            mlflow.log_param('fixed_effects', dep_vars)
            mlflow.log_param('mixed_effects', subject_level_eff)   

            
            ode_class_str = get_class_source_without_docstrings(self._pk_model_class)
            mlflow.log_text(ode_class_str, 'ode_definition.py')
            mlflow.log_param('ode_definition_hash',
                             generate_class_contents_hash(ode_class_str))
            
            for _idx, pk_mod_class in enumerate(self._pk_model_class):
                mlflow.log_param(f'ode{_idx}_class_name', pk_mod_class.__name__)
            
            

            mlflow.log_param('scipy_version', scipy.__version__)
            mlflow.log_param('scipy_minimize_method', self.minimize_method)
            mlflow.log_text(scipy.optimize.show_options('minimize', self.minimize_method, False), 'minimize_options.txt')
            
            mlflow.log_param('outer_optimizer_gtol', self.optimizer_outer_gtol)
            mlflow.log_param('inner_optimizer_gtol', self.optimizer_inner_gtol)
            mlflow.log_param('ODE_solver_atol', self.ode_solver_atol)
            mlflow.log_param('ODE_solver_rtol', self.ode_solver_rtol)
            mlflow.log_param('ODE_augdyn_solver_atol', self.augdyn_ode_solver_atol)
            mlflow.log_param('ODE_augdyn_solver_rtol', self.augdyn_ode_solver_rtol)
            
            mlflow.log_param('n_optimized_params', self.n_optimized_coeff)
            mlflow.log_param('model_has_subj_effects', model_has_subj_level_effects)
            
            if self.fit_jax_objective:
                mlflow_loss = self.jax_loss
                if self.use_surrogate_neg2ll:
                    self.fit_objective_name_ = f"surrogate_{mlflow_loss.__name__}__OBJF"
                else:
                    self.fit_objective_name_ = mlflow_loss.__name__
                
                loss_str = get_function_source_without_docstrings_or_comments(mlflow_loss)
                mlflow.log_text(loss_str, 'loss_definition.py')
                mlflow.log_param('loss_definition_hash',
                                generate_class_contents_hash(loss_str))
                mlflow.log_param('loss_definition_name', mlflow_loss.__name__)
            else:
                self.fit_objective_name_ = mlflow_loss.__name__
                    
                
            mlf_callback = MLflowCallback(objective_name=self.fit_objective_name_, 
                                          parameter_names=fit_result_summary['log_name'].values,
                                          params_idx = params_idx,  
                                          omega_unpack_idx = self.omega_lower_chol_idx , 
                                          omega_diag_size = self.n_subject_level_intercept_sds,
                                          omega_diag_names=self.cb_omega_diag_names,
                                            omega_ltri_nodiag_names= self.cb_omega_ltri_nodiag_names,
                                          optimize_sigma_on_log_scale = self.optimize_sigma_on_log_scale,
                                          optimize_omega_on_log_scale = self.optimize_omega_on_log_scale,
                                          #optimize_sigma_on_softplus_scale = self.optimize_sigma_on_softplus_scale,
                                          #optimize_omega_on_softplus_scale = self.optimize_omega_on_softplus_scale,
                                          use_full_omega=self.use_full_omega,
                                          init_params_for_scaling = init_params_for_scaling,
                                          fixed_params = _fixed_params, 
                                            fixed_params_combined_params_idx = fixed_params_combined_params_idx, 
                                            opt_params_combined_params_idx = opt_params_combined_params_idx, 
                                            total_n_params = _total_n_params
                                          )
            
            JaxCallback = JaxMLflowCallbackFactory.get_class()
            
            jax_mlf_callback = JaxCallback(
                                            objective_fn=_jax_objective_function,
                                            objective_name=self.fit_objective_name_, 
                                          parameter_names=fit_result_summary['log_name'].values,
                                          params_idx = params_idx_struct,  
                                          omega_unpack_idx = list(zip(*self.omega_lower_chol_idx)), 
                                          omega_diag_size = self.n_subject_level_intercept_sds,
                                          omega_diag_names=self.cb_omega_diag_names,
                                            omega_ltri_nodiag_names= self.cb_omega_ltri_nodiag_names,
                                          optimize_sigma_on_log_scale = self.optimize_sigma_on_log_scale,
                                          optimize_omega_on_log_scale = self.optimize_omega_on_log_scale,
                                          optimize_sigma_on_softplus_scale = self.optimize_sigma_on_softplus_scale,
                                          optimize_omega_on_softplus_scale = self.optimize_omega_on_softplus_scale,
                                          softplus_sigma_stability_floor = self.softplus_sigma_stability_floor,
                                          softplus_omega_stability_floor = self.softplus_omega_stability_floor,
                                          use_full_omega=self.use_full_omega,
                                          init_params_for_scaling = init_params_for_scaling,
                                          fixed_params = _fixed_params, 
                                            fixed_params_combined_params_idx = fixed_params_combined_params_idx, 
                                            opt_params_combined_params_idx = opt_params_combined_params_idx, 
                                            total_n_params = _total_n_params, 
                                            return_bundle_during_fit = return_bundle_during_fit,
                                            scaling_factor = 1.0
                                          )
            if perform_fit:
                #self.fit_jax_objective = True
                optimize_with_scipy = True
                use_logger = True
                if use_logger:
                    callback = mlf_callback
                    jax_callback = jax_mlf_callback
                else:
                    callback = None
                    jax_callback = None
                if self.fit_jax_objective:
                    if optimize_with_scipy:
                        def scipy_value_wrapper(numpy_params):
                            """
                            This function is NOT jitted. It's a simple Python function
                            that shields our JAX code from SciPy.
                            """
                            #[print(i) for i in numpy_params]
                            # a. Convert SciPy's NumPy array to a JAX array with a specific dtype
                            jax_params = jnp.asarray(numpy_params, dtype=jnp.float64)

                            # b. Call your already-JIT-compiled objective function
                            loss = _jax_objective_function(jax_params)

                            # c. Return a standard Python float, which optimizers expect
                            return float(loss)
                        if _jax_obj_and_grad is not None:
                            def scipy_value_and_grad_wrapper(numpy_params):
                                jax_params = jnp.asarray(numpy_params, dtype=jnp.float64)
                                loss_and_grad = _jax_obj_and_grad(jax_params)
                            
                                return loss_and_grad
                            minimize_f = scipy_value_and_grad_wrapper
                            minimize_jac = True
                        else:
                            minimize_jac = None
                            minimize_f = scipy_value_wrapper
                        #fit the model                        
                        scipy_opt = False
                        if scipy_opt:
                            fit_result_ = minimize(
                                    minimize_f,
                                    _opt_params,
                                    jac = minimize_jac,
                                    method=self.minimize_method,
                                    tol=self.optimizer_tol,
                                    options={"disp": False, 
                                            },
                                    callback = callback,
                                )
                            self.fit_result_ = FitResult(
                                fit_method = 'scipy', 
                                x = fit_result_.x, 
                                state = fit_result_, 
                                fun = fit_result_.fun,
                                nfev = fit_result_.nfev,
                                nit = fit_result_.nit,
                                success = fit_result_.success
                            )

                        optax_opt = False
                        if optax_opt:
                            def run_optimization(initial_params):
                                # The objective and solver are defined *inside* the function
                                learning_rate = 1e-3  # Tune as needed
                                optimizer = optax.adam(learning_rate)
                                opt_state = optimizer.init(initial_params)
                                
                                
                                value_and_grad_fn = _jax_obj_and_grad

                                
                                def update_step(i, state_tuple):
                                    params, opt_state, _ = state_tuple
                                    loss_val, grads = value_and_grad_fn(params)
                                    #sanitize the grads for the whole inner optmization for the current iteration 
                                    #based on the heuristic calculated above (`omega_is_near_zero`)
                                    updates, opt_state = optimizer.update(grads, opt_state, params)
                                    new_params = optax.apply_updates(params, updates)
                                    return new_params, opt_state, loss_val
                                
                                num_inner_steps = 100 # Tune as needed
                                initial_state = (initial_params, opt_state, 0.0)
                                opt_params, opt_state, loss_val = jax.lax.fori_loop(
                                    0, num_inner_steps, update_step, initial_state
                                )
                                return opt_params, opt_state, loss_val # Return final params and loss
                            
                            jitted_optimization = jax.jit(run_optimization)

                            fitted_params, fitted_state, loss_val = jitted_optimization(jnp.array(_opt_params))
                            self.fit_result_ = FitResult(
                                fit_method = 'optax', 
                                x = fitted_params, 
                                state = fitted_state,
                                fun = fitted_state.fun_val,
                                nfev = fitted_state.num_fun_eval,
                                nit = fitted_state.iter_num,
                                success = fitted_state.success
                            )
                        jaxopt_opt = False
                        if jaxopt_opt:
                            def run_optimization(opt_params, bounds):
                                #bounds = (jnp.full_like(opt_params, -8.0), 
                                #        jnp.full_like(opt_params, 8.0))
                                solver = jaxopt.LBFGSB(fun = _jax_obj_and_grad, 
                                                       maxiter=2000,
                                                       tol=self.optimizer_tol,
                                                    value_and_grad=True, 
                                                    #max_stepsize=0.1, 
                                                    jit = not debug_fit, 
                                                    has_aux=return_bundle_during_fit
                                                    )
                                res = solver.run(init_params = opt_params,
                                                 bounds = bounds, 
                                                 #callback = jax_callback
                                                 )
                                return res
                            extreme_bounds = (np.full_like(_opt_params, -8.0), 
                                        np.full_like(_opt_params, 8.0))
                            extreme_bounds[0][params_idx_jax['sigma'][0]:params_idx_jax['sigma'][1]] = np.log(.1)
                            extreme_bounds = tuple([jnp.array(i, dtype = jnp.float64) for i in extreme_bounds])
                            #run_opt = jax.jit(run_optimization)
                            run_opt = run_optimization
                            res = run_opt(jnp.array(_opt_params), extreme_bounds)
                            fitted_params, fitted_state = res
                            self.fit_result_ = FitResult(
                                fit_method = 'jaxopt', 
                                x = fitted_params, 
                                state = fitted_state, 
                                fun = fitted_state.value,
                                nfev = fitted_state.num_fun_eval,
                                nit = fitted_state.iter_num,
                                success = fitted_state.error < self.optimizer_tol
                            )
                        jaxopt_scipy_opt = True
                        if jaxopt_scipy_opt:
                            use_custom_jaxopt_solver = True
                            if use_custom_jaxopt_solver:
                                solver_obj = LoggingScipyWrapper
                            else:
                                solver_obj = jaxopt.ScipyBoundedMinimize
                            
                            method = 'trust-constr'
                            #method = 'L-BFGS-B'
                            options = {'gtol':self.optimizer_outer_gtol,}

                            if method == 'trust-constr':
                                options.update({'initial_tr_radius':0.1, 
                                                'verbose': 2,  
                                                #'factorization_method': 'QRFactorization', 
                                                })
                            solver = solver_obj(
                                                    #method = 'L-BFGS-B',
                                                    #method = 'BFGS',
                                                    method = method,
                                                    dtype = np.float64,
                                                    fun = _jax_obj_and_grad, 
                                                    maxiter=2000,
                                                    tol=None,
                                                    options = options,
                                                value_and_grad=True, 
                                                #max_stepsize=0.1, 
                                                jit = not debug_fit,
                                                callback = jax_callback, 
                                                has_aux=return_bundle_during_fit,
                                                )


                            #run_opt = jax.jit(run_optimization)
                            log_init_param_metrics = True
                            if log_init_param_metrics:
                                print("\nStarting Loss Estimation w/ initial params")
                                jax_callback.iteration = -1
                                iter0_fun = solver.fun(jnp.array(_opt_params, dtype = jnp.float64))
                                jax_callback(jnp.array(_opt_params), iter0_fun)
                                print("Completed Loss Estimation w/ initial params")
                            bound_lbfgs = False
                            if bound_lbfgs:
                                #There is clipping at these same bounds within the objective, somehow this 
                                #setup results in a loss lower than what nlmixr2 produces for the theoph dataset
                                #Probably has something to do with float64 precision
                                extreme_bounds = (np.full_like(_opt_params, -5.0), 
                                            np.full_like(_opt_params, 5.0))
                                #extreme_bounds[0][params_idx_jax['sigma'][0]:params_idx_jax['sigma'][1]] = np.log(.1)
                                extreme_bounds = tuple([jnp.array(i, dtype = jnp.float64) for i in extreme_bounds])
                                #1 == 1
                            else:
                                extreme_bounds = None
                            
                            print("\nStarting Optimization")
                            res = solver.run(init_params = jnp.array(_opt_params, dtype = jnp.float64),
                                                bounds = extreme_bounds, 
                                                )
                            print("Completed Optimization\n")
                            fitted_params, fitted_state = res
                            bfgs_hess_inv = fitted_state.hess_inv
                            self.fit_result_ = FitResult(
                                fit_method = 'jaxopt-scipy', 
                                x = fitted_params, 
                                state = fitted_state,
                                fun = fitted_state.fun_val,
                                nfev = fitted_state.num_fun_eval,
                                nit = fitted_state.iter_num,
                                success = fitted_state.success
                            )
                        fit_with_optimistix = False
                        if fit_with_optimistix:
                            custom_optx = False
                            if custom_optx:
                                solver = optx.LBFGS(rtol=self.optimizer_outer_gtol,
                                                    atol=self.optimizer_outer_gtol,
                                                    )
                                init_params = jnp.array(_opt_params, dtype = jnp.float64)
                                def optx_loss(params, args):
                                    loss, aux = _jax_objective_function(params)
                                    return loss, aux
                                hessian_tags = frozenset({
                                    lx.symmetric_tag,
                                    lx.positive_semidefinite_tag
                                })
                                chunk_func = jax.jit(partial(run_chunk,
                                                            solver = solver,
                                                            fn = optx_loss, 
                                                            hessian_tags = hessian_tags,
                                                            ))
                                # We create a 'problem' object from this gradient
                                options = {'max_steps': 50} 
                                args = None
                                # --- 2. Define Loop Parameters ---
                                #init_params = jnp.zeros(5)
                                total_iterations = 1000  # Python loop global max
                                chunk_size = 20          # Log every 20 steps
                                run_training_loop_p = partial(run_training_loop, 
                                                            hessian_tags = hessian_tags
                                                            )
                                final_params, final_state, history = run_training_loop_p(
                                    init_params,
                                    total_iterations,
                                    chunk_func,
                                    chunk_size,
                                    solver,
                                    optx_loss, # Pass the loss fn here
                                    args,
                                    options
                                )
                            else:
                                solver = optx.LBFGS(rtol=self.optimizer_outer_gtol,
                                                    atol=self.optimizer_outer_gtol,
                                                    history_length=30
                                                    )
                                init_params = jnp.array(_opt_params, dtype = jnp.float64)
                                scale_params_by_grad = True
                                if scale_params_by_grad:
                                    print("Determining grad scaling factor and regenerating objectives")
                                    grad_f = jax.grad(_jax_objective_function, has_aux=return_bundle_during_fit)
                                    grad, aux = grad_f(init_params, {'unpacker_kwargs':{'scaling_factor':1.0}, 'loss_kwargs':{}})
                                    #grad = _jax_objective_grad(init_params)[0] #
                                    scaling_factor = 1/np.maximum((np.abs(grad) + 1e-10), 1.0)
                                    #scaling_factor = 1/(np.abs(grad) + 1e-10)
                                    init_params = init_params/scaling_factor
                                    
                                    #unpacker_static_kwargs['scaling_factor'] = scaling_factor
                                    #fit_objective_and_grad, predict_objective_and_unpack = create_jax_objective(
                                    #    unpacker_static_kwargs=unpacker_static_kwargs, 
                                    #                      loss_static_kwargs=loss_static_kwargs,
                                    #                   jittable_loss = self.jax_loss,
                                    #                   jit_returns= not debug_fit, 
                                    #                   return_bundle_during_fit=return_bundle_during_fit
                                    #                   )
                                    #_jax_objective_function_predict_, predict_unpack =  predict_objective_and_unpack
                                    #_jax_objective_function, _jax_objective_grad, _jax_obj_and_grad = fit_objective_and_grad
                                    #print("Completed grad scaling factor and objective regeneration")
                                else:
                                    scaling_factor = 1.0
                                #@eqx.filter_jit
                                #def optx_loss(params, args):
                                #    loss, aux = _jax_objective_function(params)
                                #    return loss, aux
                            
                                sol = optx_minimize(_jax_objective_function, 
                                                    solver,
                                                    init_params,
                                                    has_aux = True,
                                                    max_steps = 10000,
                                                    args = {'unpacker_kwargs':{'scaling_factor':scaling_factor}, 'loss_kwargs':{}}
                                                    )
                                self.fit_result_ = FitResult(
                                fit_method = 'optimistix', 
                                x = sol.value, 
                                state = sol.state,
                                fun = sol.aux['outer_objective_loss'],
                                nit = sol.stats['num_steps'],
                                success = sol.state.terminate and (sol.stats['num_steps'] < sol.stats['max_steps']),
                                optx_result = optx.RESULTS[sol.result],
                                optx_sol = sol, 
                                aux = sol.aux
                            )
                        #use fitted params to fit the objective one more time, this time always computing neg2ll
                        #and returning useful things such as the b_i, per subject loss etc
                        #loss_bundle[0] is always the loss, be it neg2ll or surrogate neg2ll
                        #loss bundle[1] is the contents of the `1` index of the tupled returned by
                        #.jax_utils.approx_neg2ll_loss_jax
                        print("Starting Post Fit Methods")
                        #ci_level = 0.95
                        #ci_distribution = 't'
                        #ci_distribution = None
                        if ci_level is not None:
                            self.fit_result_ci_, alpha_info = get_robust_ci_foce_jax(self.fit_result_,
                                                                jax_objective_function_predict = _jax_objective_function, 
                                                                compiled_value_and_grad_fn=_jax_obj_and_grad,
                                                                n_subjects= loss_static_kwargs['time_mask_y'][0].shape[0], 
                                                                ci_level = ci_level,
                                                                ci_dist=ci_distribution,
                                                                ci_method = ci_method,
                                                                bfgs_inv_hess=bfgs_hess_inv,
                                                                #init_params_for_scaling=unpacker_static_kwargs['init_params_for_scaling']
                                                                unpacker_static_kwargs = unpacker_static_kwargs, 
                                                                )
                            alpha, alpha_label = alpha_info
                        else:
                            alpha_label = '95'
                        
                        
                        aux_exists = hasattr(self.fit_result_, 'aux')
                        if aux_exists:
                            if isinstance(self.fit_result_.aux, dict):
                                loss_bundle = self.fit_result_.aux
                                #put the aux into a dict the way the code below expects
                                loss_bundle = (deepcopy(loss_bundle['outer_objective_loss']), deepcopy(loss_bundle))
                            else:
                                loss_bundle, grad = _jax_obj_and_grad(
                                                                self.fit_result_.x,                                         
                                                                )
                        else:
                            loss_bundle, grad = _jax_obj_and_grad(
                                                            self.fit_result_.x, 
                                                            )
                        self.fit_result_.b_i = deepcopy(loss_bundle[1]['b_i'])
                        self.fit_result_.pred_y = deepcopy([loss_bundle[1]['padded_pred_y'][ode_idx][self.time_mask[ode_idx]]
                                                            for ode_idx in range(self._n_ode)
                                                            ])
                        self.fit_result_._loss_bundle = deepcopy(loss_bundle)
                        #self.fit_result_final_objective_val_ = self.fit_result_.fun
                        self.fit_result_.neg2ll = deepcopy(loss_bundle[1]['outer_neg2ll'])
                        #neg2ll_i = per_subject_neg2ll(self.fit_result_.x, loss_bundle=loss_bundle)
                        #`fit_predict_params` is a dict with keys `pop_coeff` sigma2 omega2 `theta`
                        self.fit_result_predict_input_params_ = predict_unpack(self.fit_result_.x)
                        predict_params = deepcopy(loss_static_kwargs)
                        predict_params.update(self.fit_result_predict_input_params_)
                        predict_params['b_i'] = self.fit_result_.b_i
                        me_alt_preds, me_padded_pred_and_mask, me_fitted_subject_coeff_res = predict_with_params(**predict_params)
                        me_fitted_subject_coeff = me_fitted_subject_coeff_res['true_scale']
                        predict_params['b_i'] = None
                        
                        no_me_alt_preds, no_me_padded_pred_and_mask, no_me_fitted_subject_coeff_res = predict_with_params(**predict_params)
                        no_me_fitted_subject_coeff = no_me_fitted_subject_coeff_res['true_scale']
                        #Estimate CPRED and CWRES
                        cpred_padded_list, cwres_padded_list = calculate_cwres_cpred(loss_bundle[1], 
                                                                                     loss_static_kwargs,
                                                                                     )
                        # calculate some useful per prediction summary methods
                        sigma2_add = self.fit_result_predict_input_params_['sigma2_add']
                        sigma_prop = self.fit_result_predict_input_params_['sigma_prop']
                        me_padded_preds, me_mask, me_padded_preds_full = me_padded_pred_and_mask
                        no_me_padded_preds, no_me_mask, no_me_padded_preds_full  = no_me_padded_pred_and_mask
                        _n_ode = predict_params['n_ode']
                        _subject_ode_active_status = predict_params['subject_ode_active_status']
                        pred_df = []
                        for ode_idx in range(_n_ode):
                            _active_status = _subject_ode_active_status[:,ode_idx]
                            _me_mask = me_mask[ode_idx][_active_status]
                            _no_me_mask = no_me_mask[ode_idx][_active_status]
                            _me_padded_preds = me_padded_preds[ode_idx][_active_status][_me_mask]
                            _no_me_padded_preds = no_me_padded_preds[ode_idx][_active_status][_no_me_mask]
                            _cpreds = cpred_padded_list[ode_idx][_active_status][_no_me_mask]
                            _cwres = cwres_padded_list[ode_idx][_active_status][_no_me_mask]
                            _sigma_prop = sigma_prop[ode_idx]
                            _sigma2_add = sigma2_add[ode_idx]
                            _ode_output_names = self.ode_output_names[ode_idx]
                            _me_padded_preds_full = me_padded_preds_full[ode_idx][_active_status][_me_mask]
                            _no_me_padded_preds_full = no_me_padded_preds_full[ode_idx][_active_status][_no_me_mask]
                            
                            
                            _sigma2_combined_me = (_sigma_prop * _me_padded_preds) ** 2 + _sigma2_add
                            #_sigma2_combined_me = _sigma2_combined_me[_me_mask]
                            _sigma2_combined_no_me = (_sigma_prop * _no_me_padded_preds) ** 2 + _sigma2_add
                            #_sigma2_combined_no_me = _sigma2_combined_no_me[_no_me_mask]
                            _dep_var_col = self.dep_var_cols[ode_idx]
                            #sigma2_combined = 
                            weight = np.sqrt(_sigma2_combined_no_me)
                            fit_preds_df = self.ode_data[ode_idx]['data'].copy()
                            #fit_preds_df = data[[self.groupby_col, self.time_col, _dep_var_col]]
                            #fit_preds_df = fit_preds_df.loc[~fit_preds_df[_dep_var_col].isnull(), :].copy()
                            PRED_col = f"pop_pred_{_dep_var_col}__PRED"
                            fit_preds_df[PRED_col] = _no_me_padded_preds
                            fit_preds_df["pop_pred_resid__RES"] = fit_preds_df[_dep_var_col] - fit_preds_df[PRED_col]
                            fit_preds_df["weighted_pop_pred_resid__WRES"] = (fit_preds_df["pop_pred_resid__RES"] 
                                                                                / weight)
                            CPRED_col = f"conditional_pred_{_dep_var_col}__CPRED"
                            fit_preds_df[CPRED_col] = _cpreds
                            fit_preds_df["conditional_pred_resid__CRES"] = fit_preds_df[_dep_var_col] - fit_preds_df[CPRED_col]
                            fit_preds_df["weighted_conditional_pred_resid__CWRES"] = _cwres
                            
                            weight = np.sqrt(_sigma2_combined_me)
                            IPRED_col = f"indiv_pred_{_dep_var_col}__IPRED"
                            fit_preds_df[IPRED_col] = _me_padded_preds
                            fit_preds_df["indiv_pred_resid__IRES"] = fit_preds_df[_dep_var_col] - fit_preds_df[IPRED_col]
                            fit_preds_df["weighted_indiv_pred_resid__IWRES"] = (fit_preds_df["indiv_pred_resid__IRES"] 
                                                                                / weight)
                            
                            _me_ode_output_cols = [f"pop_pred_{i}" for i in _ode_output_names]
                            fit_preds_df[_me_ode_output_cols] = _me_padded_preds_full
                            
                            _no_me_ode_output_cols = [f"indiv_pred_{i}" for i in _ode_output_names]
                            fit_preds_df[_no_me_ode_output_cols] = _no_me_padded_preds_full
                            #for _ode_output_idx, _raw_preds in enumerate(zip(_me_padded_preds_full, _no_me_padded_preds_full)):
                                
                            pred_df.append(fit_preds_df.copy())
                        
                        self.fit_result_.pred_df = pred_df
                        
                        
                        
                        #the pop coeffs have already been uncentered, but are still on log scale
                        frs_params = self.fit_result_predict_input_params_['pop_coeff'].tolist()
                        
                        #convert the sigma2_add to sigma_add
                        
                        if unpacker_static_kwargs['use_additive_sigma']:
                            sigma_add_condense = [None for i in self.sigma_add_unpack_map]
                            report_sigma2_add = self.fit_result_predict_input_params_['sigma2_add'].tolist()
                            report_sigma_add = np.sqrt(report_sigma2_add)
                            for _idx in self.sigma_add_unpack_map:
                                condense_idx = self.sigma_add_unpack_map[_idx]['local']
                                sigma_add_condense[condense_idx] = report_sigma_add[_idx]
                            sigma_add_condense = [i for i in sigma_add_condense if i is not None]
                            frs_params.extend(sigma_add_condense)
                        
                        if unpacker_static_kwargs['use_proportional_sigma']:
                            sigma_prop_condense = [None for i in self.sigma_prop_unpack_map]
                            report_sigma_prop = self.fit_result_predict_input_params_['sigma_prop'].tolist()
                            for _idx in self.sigma_prop_unpack_map:
                                condense_idx = self.sigma_prop_unpack_map[_idx]['local']
                                sigma_prop_condense[condense_idx] = report_sigma_prop[_idx]
                            sigma_prop_condense = [i for i in sigma_prop_condense if i is not None]
                            frs_params.extend(sigma_prop_condense)
                        
                        #construct the 'reportable' omega related metrics
                        #the sqrt of the diag of omega2, the SD of the omega distributions
                        #the correlations between the b_i drawn from those omega dists
                        report_omega2 = self.fit_result_predict_input_params_['omega2']
                        omega_diag = np.sqrt(np.diag(report_omega2))
                        if self.use_full_omega:
                            sd_matrix = np.outer(omega_diag, omega_diag)
                            corr_matrix = np.copy(report_omega2 / (sd_matrix + 1e-9))
                            frs_omega_corr = np.copy(report_omega2)
                            np.fill_diagonal(frs_omega_corr, omega_diag)
                            corr_idx = np.tril_indices_from(corr_matrix, k = -1)
                            frs_omega_corr[corr_idx] = corr_matrix[corr_idx]
                            omega_corr_idx = np.tril_indices_from(frs_omega_corr)
                            frs_omega_corr = frs_omega_corr[omega_corr_idx].flatten()
                            frs_params.extend(frs_omega_corr.tolist())
                        else:
                            frs_params.extend(omega_diag.tolist())
                        
                        #the theta coeffs have already been uncentered, but are still on log scale
                        frs_params.extend(self.fit_result_predict_input_params_['theta'].tolist())
                        
                        mlflow.log_metric(f"final_{self.fit_objective_name_}", self.fit_result_.fun)
                        mlflow.log_metric(f"final_{self.loss_summary_name}", self.fit_result_.neg2ll)
                        if self.fit_result_.nfev is not None:
                            mlflow.log_metric('final_nfev', self.fit_result_.nfev)
                        mlflow.log_metric('final_nit', self.fit_result_.nit)
                        mlflow.log_metric('final_success', bool(self.fit_result_.success))
                        mlflow.log_text(str(self.fit_result_.state), 'OptimizeResult.txt')
                        fit_result_summary_data = {
                            'fitted_param_val':frs_params, 
                            #"fitted_param_val_alt":self.fit_result_ci_['log_params'] if ci_level is not None else None,
                            "fitted_param_sd":self.fit_result_ci_['log_std_errors'] if ci_level is not None else None,
                            "fitted_param_rse":(np.abs(self.fit_result_ci_['log_std_errors'] / frs_params)*100  
                                                if ci_level is not None else None),
                            f"fitted_params_lower_ci{alpha_label}":self.fit_result_ci_[f"log_lower_ci{alpha_label}"] if ci_level is not None else None,
                            f"fitted_params_upper_ci{alpha_label}":self.fit_result_ci_[f"log_upper_ci{alpha_label}"] if ci_level is not None else None,
                        }
                        for k in fit_result_summary_data:
                            fit_result_summary[k] = pd.NA
                            fit_result_summary[k] = fit_result_summary[
                                k
                            ].astype(pd.Float64Dtype())
                            fit_result_summary[k] = fit_result_summary_data[k]
                        filt1 = fit_result_summary['population_coeff']
                        filt2 = fit_result_summary["coeff_dep_var"]
                        display_all_ci = False
                        if display_all_ci:
                            filt = np.repeat(True, fit_result_summary.shape[0])
                        else:
                            filt = filt1 | filt2
                        fit_result_summary.loc[filt, "back_transformed_param_val"] = (
                            np.exp(fit_result_summary.loc[filt, "fitted_param_val"])
                        )
                        fit_result_summary.loc[filt, f"back_transformed_lower_ci{alpha_label}"] = (
                            np.exp(
                                fit_result_summary.loc[filt, f"fitted_params_lower_ci{alpha_label}"]
                            )
                        ) if ci_level is not None else None
                        fit_result_summary.loc[filt, f"back_transformed_upper_ci{alpha_label}"] = (
                            np.exp(
                                fit_result_summary.loc[filt, f"fitted_params_upper_ci{alpha_label}"]
                            )
                        ) if ci_level is not None else None
                        #When the loss is not FOCEi the cols in this for omega related rows and sigma should be 
                        #set to None as they are not reliable and not worth thinking about deeply 
                        self.fit_result_summary_ = fit_result_summary.copy()
                        self.fit_result_.param_summary = fit_result_summary.copy()
                        
                        mlflow.log_table(self.fit_result_summary_, 'fit_result_summary.json')
                        
                        #self.ode
                        fitted_subject_ode_params = {
                            "no_me": pd.DataFrame(dtype = pd.Float64Dtype()), 
                            "with_me": pd.DataFrame(dtype = pd.Float64Dtype())
                        }

                        fitted_subject_ode_params["no_me"][self.pk_args_diffeq] = no_me_fitted_subject_coeff[:,0,:]
                        fitted_subject_ode_params["with_me"][self.pk_args_diffeq] = me_fitted_subject_coeff[:,0,:]
                        self.fit_result_subject_ode_params_ = deepcopy(fitted_subject_ode_params)
                        self.fit_result_.subject_ode_params_PRED = fitted_subject_ode_params["no_me"].copy()
                        self.fit_result_.subject_ode_params_IPRED = fitted_subject_ode_params["with_me"].copy()
                        
                        estimate_summary_stats = False
                        if estimate_summary_stats:
                            summary_pk_stats = {
                                "no_me": (self.fit_result_.subject_ode_params_PRED
                                    .apply(self.pk_model_class.summary_calculations,
                                                                            axis = 1, result_type = 'expand')), 
                                "with_me": (self.fit_result_.subject_ode_params_IPRED
                                    .apply(self.pk_model_class.summary_calculations,
                                                                            axis = 1, result_type = 'expand'))
                            }
                            self.fit_result_summary_pk_stats_ = deepcopy(summary_pk_stats)
                            self.fit_result_.subject_pk_params_PRED = summary_pk_stats["no_me"].copy()
                            self.fit_result_.subject_pk_params_IPRED = summary_pk_stats["with_me"].copy()
                        
                        
                        n_p = len(self.fit_result_.x)
                        self.fit_result_.aic = self.fit_result_.neg2ll + 2*(n_p)
                        total_y_true_len = np.sum([np.sum(me_mask[i][_subject_ode_active_status[:,i]]) for i in range(_n_ode)])
                        self.fit_result_.bic = self.fit_result_.neg2ll + (n_p) * total_y_true_len
                        
                        run_summary = pd.Series(dtype = pd.Float64Dtype())
                        run_summary['OBJF'] = self.fit_result_.fun
                        run_summary['Negative 2 Log-Likelihood'] =  self.fit_result_.neg2ll
                        run_summary['Log-Likelihood'] = self.fit_result_.neg2ll / -2.0
                        run_summary['AIC'] = self.fit_result_.aic
                        run_summary['BIC'] = self.fit_result_.bic
                        self.fit_result_.metrics = run_summary.copy()
                else:
                    objective_function = partial(
                        self._objective_function2,
                        init_params_for_scaling = init_params_for_scaling,
                        subject_level_intercept_init_vals=subject_level_intercept_init_vals,
                        parallel=parallel,
                        parallel_n_jobs=parallel_n_jobs,
                        use_full_omega = self.use_full_omega,
                        optimize_omega_on_log_scale = self.optimize_omega_on_log_scale,
                        optimize_sigma_on_log_scale = self.optimize_sigma_on_log_scale,
                        use_surrogate_neg2ll = self.use_surrogate_neg2ll,
                        fixed_params = _fixed_params, 
                        fixed_params_combined_params_idx = fixed_params_combined_params_idx, 
                        opt_params_combined_params_idx = opt_params_combined_params_idx, 
                        total_n_params = _total_n_params
                    )
                    
                    self.fit_result_ = optimize_with_checkpoint_joblib(
                        objective_function,
                        _opt_params,
                        n_checkpoint=n_iters_per_checkpoint,
                        checkpoint_filename=checkpoint_filename,
                        args=(theta_data,),
                        warm_start=warm_start,
                        minimize_method=self.minimize_method,
                        tol=self.optimizer_tol,
                        bounds=_opt_bounds,
                        callback = callback
                        
                    )
                # hess_fun = nd.Hessian()
                    log_postfit_metrics = True
                    if log_postfit_metrics:
                        mlflow.log_metric(f"final_{mlflow_loss.__name__}", self.fit_result_.fun)
                        mlflow.log_metric(f"final_{self.loss_summary_name}", self.fit_result_.fun)
                        mlflow.log_metric('final_nfev', self.fit_result_.nfev)
                        mlflow.log_metric('final_nit', self.fit_result_.nit)
                        mlflow.log_metric('final_success', bool(self.fit_result_.success))
                        mlflow.log_text(str(self.fit_result_), 'OptimizeResult.txt')
                        
                        
                        
                        fit_result_summary["best_fit_param_val"] = pd.NA
                        fit_result_summary["best_fit_param_val"] = fit_result_summary[
                            "best_fit_param_val"
                        ].astype(pd.Float64Dtype())
                        combined_params = np.zeros(_total_n_params)
                        combined_params[opt_params_combined_params_idx] = self.fit_result_.x
                        combined_params[fixed_params_combined_params_idx] = _fixed_params
                        final_params = combined_params + init_params_for_scaling
                        fit_result_summary["best_fit_param_val"] = final_params
                        if ci_level is not None:
                            ci_df = self._generate_profile_ci(data=data)
                            fit_result_summary = fit_result_summary.merge(
                                ci_df, how = 'left', right_index=True, left_index=True
                            )
                            ci_re = re.compile('^ci[0-9]{1,2}')
                            ci_cols = [i for i in fit_result_summary.columns if bool(re.search(ci_re, i))]
                            for idx, row in fit_result_summary.iterrows():
                                for c in ci_cols:
                                    log_str = f"param_{row['log_name']}_{c}"
                                    mlflow.log_metric(log_str, row[c])
                        
                        self.fit_result_summary_ = fit_result_summary.copy()
                        mlflow.log_table(self.fit_result_summary_, 'fit_result_summary.json')
                        
                        # after fitting, predict2 to set self.ab_i_approx if the model was mixed effects
                        #
                        preds, apprx_neg2ll = self.predict2(data, parallel=parallel, parallel_n_jobs=parallel_n_jobs, return_loss = True)
                        mlflow.log_metric('final_apprx_neg2ll', apprx_neg2ll)
                        pred_loss_sigma = (fit_result_summary
                                        .loc[fit_result_summary['model_error'], 'best_fit_param_val'])
                        if self.optimize_sigma_on_log_scale:
                            pred_loss_sigma = np.exp(pred_loss_sigma)
                        elif self.optimize_sigma_on_softplus_scale:
                            #function below expects SD not variance
                            pred_loss_sigma = np.sqrt(jax.nn.softplus(sigma) + self.softplus_sigma_stability_floor)
                        pred_loss = neg2_log_likelihood_loss(self.y, preds, pred_loss_sigma)
                        mlflow.log_metric('fit_predict_neg2ll', pred_loss)
                        if len(omegas.values) > 0:
                            mlflow.log_table(self.b_i_approx, 'subject_level_effects.json')

            
                        mlflow.log_table(self._fitted_subject_ode_params, 'fitted_subject_ode_params_base.json')
                        
                        self._summary_pk_stats = (self._fitted_subject_ode_params
                                                .apply(self.pk_model_class.summary_calculations,
                                                                                        axis = 1, result_type = 'expand'))
                        #For some reason this writing and reloading is required to get the df to be serializable.
                        #Related to: https://github.com/pandas-dev/pandas/issues/55490
                        with BytesIO() as f:
                            self._summary_pk_stats.to_csv(f,index=False)
                            f.seek(0)
                            self._summary_pk_stats = pd.read_csv(f, dtype = pd.Float64Dtype())
                        mlflow.log_table(self._summary_pk_stats, 'fitted_subject_ode_params.json')
                        self._summary_pk_stats_descr = self._summary_pk_stats.describe()
                        mlflow.log_table(self._summary_pk_stats_descr, 'fitted_subject_ode_params_descr.json')
                        for c in self._summary_pk_stats_descr.columns:
                            tmp = self._summary_pk_stats_descr[c]
                            [mlflow.log_metric(f"fitted_subject_{c}_{idx.replace('%', 'quantile')}", tmp[idx])
                            for idx in tmp.index[1:]] 
            
        try:
            out = deepcopy(self)
        except TypeError as e:
            print(f"Returning `CompartmentalModel` without `deepcopy` due to:\n{e}") 
            out = self
        return out

    def _generate_profile_ci(self,data, parallel = True  ):
        if parallel:
            dump_obj = self.generate_jb_dumpable_self()
            n_jobs = int(np.min([multiprocessing.cpu_count(), len(dump_obj.fit_result_.x)]))
            res_list = Parallel(n_jobs=n_jobs)(delayed(construct_profile_ci)(dump_obj, data, idx,)
                                          for idx, val in enumerate(dump_obj.fit_result_.x))
            res_list = [i[0] for i in res_list]
        else:
            res_list = []
            for param_idx, param_val in enumerate(self.fit_result_.x):
                print(f"Profiling parameter:{param_idx}")
                res_list = construct_profile_ci(model_obj = self,
                                                        df = data,
                                                        param_index=param_idx,
                                                        result_list = res_list
                                                        )
            
        return pd.DataFrame(res_list,)
    
    def _generate_fitted_model_name(self, ignore_fit_status=False):
        if (self.fit_result_ is None) and not ignore_fit_status:
            raise ValueError(
                "The Model must be fit before generating a fitted model id"
            )
        else:
            return f"b-{str(self.batch_id)}_m-{str(self.model_name)}_f-{str(self.fit_id)}"


def fit_indiv_models(compartmental_model: CompartmentalModel, df: pd.DataFrame):
    df = df.copy()
    fits = []
    fit_res_dfs = []
    for sub in df["SUBJID"].unique():
        fit_df = df.loc[df["SUBJID"] == sub, :].copy()
        fit = compartmental_model.fit2(
            fit_df,
            checkpoint_filename=f"mod_fo_abs_indv{sub}_{now_str}.jb",
            n_iters_per_checkpoint=1,
            parallel=False,
            parallel_n_jobs=4,
        )
        fit_df["pred_y"] = fit.predict2(fit_df)
        fits.append(fit.fit_result_)
        fit_res_dfs.append(fit_df.copy())
    fit_res_df = pd.concat(fit_res_dfs)
