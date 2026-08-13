# %%
import rpy2.robjects as ro
from rpy2.robjects import pandas2ri
from rpy2.robjects.conversion import localconverter
import joblib as jb
import sys
from niceode.jax_utils import objective_l2_passthrough
import numpy as np
import rpy2.robjects as ro
from rpy2.robjects import default_converter
from rpy2.robjects.numpy2ri import converter as numpy_converter
import os

sys.path.append("/workspaces/PK-Analysis/method_comparison")
from eval_utils import (
    compare_framework_preds_3panel,
    compare_dv_vs_preds_3panel,
    compare_residual_statistics,
)
from copy import deepcopy
import pandas as pd
import numpy as np
import joblib as jb

# --- Control Flag ---
USE_GPU = False
# --------------------

if USE_GPU:
    # Set JAX to use the GPU. The device number (0) is for the first GPU.
    os.environ["JAX_PLATFORMS"] = "cuda,cpu"
    # Optional: Pin JAX to a specific GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
else:
    os.environ["JAX_PLATFORMS"] = "cpu"

from niceode.diffeqs import NimotuzumabTMDD, NimotuzumabTMDDLogPred
from niceode.utils import (
    CompartmentalModel,
    PopulationCoeffcient,
)
from niceode.jax_utils import FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER
import jax.numpy as jnp
import jax

load_data_from_R = False
# %%

ro.r("""
    library(dplyr)
    library(nlmixr2)
    """)
if load_data_from_R:
    ro.r("""
        nimo_occ1 <- nimoData[nimoData$OCC == 1 & (nimoData$TIME != 0 | nimoData$EVID != 0), ]
        """)

    with localconverter(ro.default_converter + pandas2ri.converter):
        nimo_r_base = ro.conversion.rpy2py(ro.r("nimoData"))
        nimo_r_occ1 = ro.conversion.rpy2py(ro.r("nimo_occ1"))
else:
    nimo_r_base = None
    nimo_r_occ1 = None

nimo_r_base_path = [
    (
        "/workspaces/PK-Analysis/method_comparison/nimo_physio/pub_archive/nimo_r_base.jb",
        nimo_r_base,
    ),
    (
        "/workspaces/PK-Analysis/method_comparison/nimo_physio/pub_archive/nimo_r_occ1.jb",
        nimo_r_occ1,
    ),
]

if load_data_from_R:
    for _path, _df in nimo_r_base_path:
        if not os.path.exists(_path):
            with open(_path, "wb") as f:
                jb.dump(_df, f)
    nimo_occ1 = nimo_r_occ1.copy()
    nimo_base = nimo_r_base.copy()

else:
    with open(nimo_r_base_path[1][0], "rb") as f:
        nimo_occ1 = jb.load(f)
    with open(nimo_r_base_path[0][0], "rb") as f:
        nimo_base = jb.load(f)

with (ro.default_converter + pandas2ri.converter).context():
    _nimo_occ1 = ro.conversion.get_conversion().py2rpy(nimo_occ1)
    _nimo_base = ro.conversion.get_conversion().py2rpy(nimo_base)
ro.r.assign("nimo_occ1_from_py", _nimo_occ1)
ro.r.assign("nimo_base_from_py", _nimo_base)
# %%
eval_options = [
    "nlmixr2_default_44",
    "biological_ic_no_prior",
    "biological_ic_yes_prior",
]

v2_init = 5

nlmixr2_method = "FOCEi"
r_str_setup = f"""

library(dplyr)
library(nlmixr2)

nimo_occ1 <- nimo_occ1_from_py
nimoData <- nimo_base_from_py

"""

r_str = f"""
print({v2_init})

nimo_prop_focei <- function() {{
  ini({{

    tcl <- log(0.01)
    tv1 <- log(3.5)
    tQ <- log(0.01)
    tv2 <- log(5) 
    tkss <- log(1.0)
    tkint <- log(0.3)
    tksyn <- log(0.2)
    tkdeg <- log(0.1)
    
    eta.cl  ~ .3
    eta.v1  ~ .1
    eta.kss ~ .5
    eta.ksyn ~ .5

    add.err <- 0.5
  }})
  model({{
    cl <- exp(tcl + eta.cl)
    v1 <- exp(tv1 + eta.v1)
    Q  <- exp(tQ)
    v2 <- exp(tv2)
    kss <- exp(tkss + eta.kss)
    kint <- exp(tkint)
    ksyn <- exp(tksyn + eta.ksyn)
    kdeg <- exp(tkdeg)

    k <- cl/v1
    k12 <- Q/v1
    k21 <- Q/v2

    eff(0) <- ksyn/kdeg ##initializing compartment

    ## Concentration is calculated
    conc = 0.5*(central/v1-eff-kss)+0.5*sqrt((central/v1-eff-kss)**2+4*kss*central/v1)

    d/dt(central)  = -(k+k12)*conc*v1+k21*peripheral-kint*eff*conc*v1/(kss+conc)
    d/dt(peripheral) = k12*conc*v1-k21*peripheral  ##Free Drug second compartment amount
    d/dt(eff) = ksyn - kdeg*eff - (kint-kdeg)*conc*eff/(kss+conc)

    IPRED=log(conc)

    IPRED ~ add(add.err)
  }})
}}

report_mod <- nimo_prop_focei

nimo_prop_saem <- report_mod |>
  ini({{

    
    # Variances: exp(x)^2
    eta.cl ~ 2
    eta.kss ~ 2
    eta.ksyn ~2
    eta.v1  ~ 2
    
    # Residual Error SDs: exp(x)
    add.err   <- 10
  }})

fit_base_logprop_saem <- nlmixr(nimo_prop_saem, nimoData, est="saem")
fit_base_logprop_focei <-nlmixr(nimo_prop_focei, nimoData, est="focei")

#nimo_occ1 <- nimoData[nimoData$OCC == 1 & (nimoData$TIME != 0 | nimoData$EVID != 0), ]
fit_base_logprop_occ1 <- nlmixr(nimo_prop_focei, nimo_occ1, est="focei")
fit_base_logprop_occ1_saem <- nlmixr(nimo_prop_saem, nimo_occ1, est="saem")

report_fit <- fit_base_logprop_occ1
print(report_fit)
print(fit_base_logprop_saem)
print(fit_base_logprop_focei)
"""

ro.r(r_str_setup)
ro.r(r_str)


# %%


nimo_occ1_py = nimo_occ1.copy()
nimo_occ1_py["solve_ode_at_time"] = nimo_occ1_py["EVID"] == 0
nimo_occ1_py["IC_C1_C3"] = 0.0
# %%

import jax.numpy as jnp


def objective_regularization_func(
    total_loss, log_pop_coeff, pop_coeff_unpack_map, omega2, sigma2_add, sigma_prop
):
    """
    Applies weakly informative physiological L2 priors to the FOCE-I objective function.
    Lambda weights are derived mathematically from the expected variance of the prior.
    """
    penalty = 0.0

    # =========================================================================
    # 1. POPULATION FIXED EFFECTS (THETA) PRIORS
    # =========================================================================
    # Dictionary format: 'param_name': (True_Scale_Mean, Log_Scale_Standard_Deviation)
    priors = {
        "v1": (3.0, 0.1),  # Plasma volume is strongly conserved
        "v2": (2.75, 0.2),  # Interstitial volume
        "cl": (0.008, 0.1),  # Background clearance (0.008 L/hr)
        "Q": (0.03, 0.2),  # Distribution clearance (0.03 L/hr)
        "kss": (0.5, 0.5),  # Equilibrium dissociation constant
        "kint": (0.35, 0.2),  # Internalization rate
        "ksyn": (0.1, 0.5),  # Receptor synthesis
        "kdeg": (0.06, 0.2),  # Receptor degradation
    }

    pop_coeff_penalty_array = jnp.zeros_like(log_pop_coeff)

    for param_name, (true_mean, log_sd) in priors.items():
        if param_name in pop_coeff_unpack_map:
            idx = pop_coeff_unpack_map[param_name]
            current_log_val = log_pop_coeff[idx]
            prior_log_mean = jnp.log(true_mean)

            # Lambda weight = 1 / (2 * sigma^2)
            lambda_weight = 1.0 / (2.0 * (log_sd**2))

            _penalty = lambda_weight * (current_log_val - prior_log_mean) ** 2
            penalty += _penalty
            pop_coeff_penalty_array = pop_coeff_penalty_array.at[idx].set(_penalty)

    # =========================================================================
    # 2. BETWEEN-SUBJECT VARIABILITY (OMEGA) PRIORS
    # =========================================================================
    # The omega2 order is strictly: omega2_cl, omega2_kss, omega2_v1
    # We penalize the standard deviation (omega), not the variance (omega^2),
    # to maintain intuitive physiological scaling.
    omega = jnp.sqrt(jnp.diag(omega2))

    # List format: (Prior_Mean_BSV, Prior_Standard_Deviation)
    omega_priors = [
        (0.30, 0.15),  # idx 0: omega_cl  (~30% BSV, moderate prior)
        (0.50, 0.20),  # idx 1: omega_kss (~50% BSV, weak prior)
        (0.60, 0.30),  # idx 1: omega_ksyn (~50% BSV, weak prior)
        (0.10, 0.05),  # idx 2: omega_v1  (~20% BSV, strong prior)
    ]

    omega_penalty_array = jnp.zeros(len(omega_priors))

    for i, (prior_mean, prior_sd) in enumerate(omega_priors):
        lambda_weight = 1.0 / (2.0 * (prior_sd**2))

        _penalty = lambda_weight * (omega[i] - prior_mean) ** 2
        penalty += _penalty
        omega_penalty_array = omega_penalty_array.at[i].set(_penalty)

    # =========================================================================
    # 3. RESIDUAL ERROR (SIGMA) PRIORS
    # =========================================================================
    # Currently unpenalized, but padded to length 2 (add and prop)
    sigma_penalty_array = jnp.zeros(2)
    sigma = [jnp.sqrt(sigma2_add[0]), sigma_prop[0]]
    use_sigma_prior = True
    if use_sigma_prior:
        sigma_priors = [
            (0.20, 1.0),
            # (0.1, .2)
        ]
        for i, (prior_mean, prior_sd) in enumerate(sigma_priors):
            lambda_weight = 1.0 / (2.0 * (prior_sd**2))

            _penalty = lambda_weight * (sigma[i] - prior_mean) ** 2
            penalty += _penalty
            sigma_penalty_array = sigma_penalty_array.at[i].set(_penalty)

    # =========================================================================
    # 4. CONSTRUCT COMPLETE PENALTY ARRAY
    # =========================================================================
    # Order: pop_coeffs -> sigmas -> omegas
    full_penalty_array = jnp.concatenate(
        [pop_coeff_penalty_array, sigma_penalty_array, omega_penalty_array]
    )

    return total_loss + penalty, (penalty, full_penalty_array)


# %%


eval_name = "biological_ic_yes_prior"

prior_func = objective_regularization_func


_ = ["cl", "v1", "Q", "v2", "kss", "kint", "ksyn", "kdeg"]
me_mod_focei_omegadiag = CompartmentalModel(
    model_name=eval_name,
    ode_t0_cols=["AMT", "IC_C1_C3", "IC_C1_C3"],
    conc_at_time_col="DV",
    dep_var_cols="DV",
    dep_var_cols_src="DV",
    dep_var_cols_ode_output_idx=0,
    subject_id_col="ID",
    time_col="TIME",
    solve_ode_at_time_col="solve_ode_at_time",
    objective_regularization_func=prior_func,
    population_coeff=[
        PopulationCoeffcient(
            "cl",
            optimization_init_val=0.01,
            subject_level_intercept=True,
            subject_level_intercept_sd_init_val=0.3,
        ),
        PopulationCoeffcient(
            "v1",
            optimization_init_val=3.5,
            subject_level_intercept=True,
            subject_level_intercept_sd_init_val=0.1,
        ),
        PopulationCoeffcient(
            "Q",
            optimization_init_val=0.01,
            subject_level_intercept=False,
        ),
        PopulationCoeffcient(
            "v2",
            optimization_init_val=5.0,
            subject_level_intercept=False,
        ),
        PopulationCoeffcient(
            "kss",
            optimization_init_val=1.0,
            subject_level_intercept=True,
            subject_level_intercept_sd_init_val=0.5,
        ),
        PopulationCoeffcient(
            "kint",
            optimization_init_val=0.3,
            subject_level_intercept=False,
        ),
        PopulationCoeffcient(
            "ksyn",
            optimization_init_val=0.2,
            subject_level_intercept=True,
            subject_level_intercept_sd_init_val=0.5,
        ),
        PopulationCoeffcient(
            "kdeg",
            optimization_init_val=0.1,
            subject_level_intercept=False,
        ),
    ],
    pk_model_class=NimotuzumabTMDDLogPred,
    model_error_sigma=PopulationCoeffcient(
        "sigma", log_transform_init_val=False, optimization_init_val=0.5
    ),
    batch_id="NimotuzumabTMDD_publication",
    dep_vars=None,
    significant_digits=6,
    jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
    use_full_omega=False,
    use_surrogate_neg2ll=True,
    fit_jax_objective=True,
    internal_chain=False,
)
me_mod_focei_omegadiag_test = deepcopy(me_mod_focei_omegadiag)
me_mod_focei_omegadiag_noreg = deepcopy(me_mod_focei_omegadiag)
me_mod_focei_omegadiag_noreg.objective_regularization_func = objective_l2_passthrough
me_mod_focei_omegadiag_noreg = me_mod_focei_omegadiag_noreg.fit2(
    nimo_occ1_py,
    ci_level=0.95,
    ci_distribution="z",
    ci_method="fisher_information",
    debug_fit=False,
)
me_mod_focei_omegadiag = me_mod_focei_omegadiag.fit2(
    nimo_occ1_py,
    ci_level=0.95,
    ci_distribution="z",
    ci_method="fisher_information",
    debug_fit=False,
)

# %%
eval_name = eval_name + "_ksyn" + "_nlmixr2_" + nlmixr2_method


# %%
def estimate_shinkage(mod):
    eta_sd = np.std(mod.fit_result_.b_i, axis=0)
    _df = mod.fit_result_.param_summary
    pop_omegas = _df.loc[_df["subject_level_intercept"], "fitted_param_val"]
    shrinkage = 1.0 - (eta_sd / (pop_omegas + 1e-12))
    shrinkage_pct = shrinkage * 100.0
    return shrinkage_pct


shinkage_pct = {
    "no_reg": estimate_shinkage(me_mod_focei_omegadiag_noreg),
    "reg": estimate_shinkage(me_mod_focei_omegadiag),
}


# %%
def get_final_params(mod):
    init_scale_params = mod.unpacker_static_kwargs_["init_params_for_scaling"]
    final_params = jnp.array(mod.fit_result_.x + init_scale_params)
    return final_params


# %%
test_r_vs_jax_optima = True
if test_r_vs_jax_optima:
    from niceode.jax_utils import create_jax_objective
    from niceode.jax_utils import objective_l2_passthrough

    me_mod_focei_omegadiag_fix_bi_jax = deepcopy(me_mod_focei_omegadiag_test)
    me_mod_focei_omegadiag_fix_bi_jax = me_mod_focei_omegadiag_fix_bi_jax.fit2(
        nimo_occ1_py,
        ci_distribution="z",
        ci_method="fisher_information",
        debug_fit=True,
    )
    me_mod_focei_omegadiag_fix_bi_jax_noreg = deepcopy(me_mod_focei_omegadiag_test)
    me_mod_focei_omegadiag_fix_bi_jax_noreg = (
        me_mod_focei_omegadiag_fix_bi_jax_noreg.fit2(
            nimo_occ1_py,
            ci_distribution="z",
            ci_method="fisher_information",
            debug_fit=True,
        )
    )

    me_mod_focei_omegadiag_fix_bi_r = deepcopy(me_mod_focei_omegadiag_test)
    me_mod_focei_omegadiag_fix_bi_r = me_mod_focei_omegadiag_fix_bi_r.fit2(
        nimo_occ1_py,
        ci_distribution="z",
        ci_method="fisher_information",
        debug_fit=True,
    )
    me_mod_focei_omegadiag_fix_bi_r_saem = deepcopy(me_mod_focei_omegadiag_test)
    me_mod_focei_omegadiag_fix_bi_r_saem = me_mod_focei_omegadiag_fix_bi_r_saem.fit2(
        nimo_occ1_py,
        ci_distribution="z",
        ci_method="fisher_information",
        debug_fit=True,
    )
    me_mod_focei_omegadiag_fix_bi_r_saem_full = deepcopy(me_mod_focei_omegadiag_test)
    me_mod_focei_omegadiag_fix_bi_r_saem_full = (
        me_mod_focei_omegadiag_fix_bi_r_saem_full.fit2(
            nimo_occ1_py,
            ci_distribution="z",
            ci_method="fisher_information",
            debug_fit=True,
        )
    )
    me_mod_focei_omegadiag_fix_bi_r_focei_full = deepcopy(me_mod_focei_omegadiag_test)
    me_mod_focei_omegadiag_fix_bi_r_focei_full = (
        me_mod_focei_omegadiag_fix_bi_r_focei_full.fit2(
            nimo_occ1_py,
            ci_distribution="z",
            ci_method="fisher_information",
            debug_fit=True,
        )
    )

    _me_mod_focei_omegadiag_test = me_mod_focei_omegadiag_test.fit2(
        nimo_occ1_py,
        ci_distribution="z",
        ci_method="fisher_information",
        debug_fit=True,
    )

    model_obj = _me_mod_focei_omegadiag_test[3]
    # model_obj = me_mod_focei_omegadiag

    unpacker_static_kwargs = model_obj.unpacker_static_kwargs_
    loss_static_kwargs = model_obj.loss_static_kwargs_
    loss_static_kwargs["objective_regularization_func"] = objective_l2_passthrough
    jax_loss = model_obj.jax_loss

    current_init = unpacker_static_kwargs["init_params_for_scaling"]
    new_init = jnp.zeros_like(current_init)
    unpacker_static_kwargs["init_params_for_scaling"] = new_init

    fit_objective_and_grad, predict_objective_and_unpack = create_jax_objective(
        unpacker_static_kwargs=unpacker_static_kwargs,
        loss_static_kwargs=loss_static_kwargs,
        jittable_loss=jax_loss,
        jit_returns=True,
    )
    _jax_objective_function_predict_, predict_unpack = predict_objective_and_unpack
    _jax_objective_function, _jax_objective_grad, _jax_obj_and_grad = (
        fit_objective_and_grad
    )

    model_obj = me_mod_focei_omegadiag_fix_bi_jax[3]
    # model_obj = me_mod_focei_omegadiag

    unpacker_static_kwargs = model_obj.unpacker_static_kwargs_
    loss_static_kwargs = model_obj.loss_static_kwargs_
    jax_loss = model_obj.jax_loss

    current_init = unpacker_static_kwargs["init_params_for_scaling"]
    new_init = jnp.zeros_like(current_init)
    unpacker_static_kwargs["init_params_for_scaling"] = new_init
    loss_static_kwargs["estimate_b_i_bool"] = False
    loss_static_kwargs["incoming_b_i"] = me_mod_focei_omegadiag.fit_result_.b_i
    loss_static_kwargs["objective_regularization_func"] = objective_l2_passthrough

    fit_objective_and_grad, predict_objective_and_unpack = create_jax_objective(
        unpacker_static_kwargs=unpacker_static_kwargs,
        loss_static_kwargs=loss_static_kwargs,
        jittable_loss=jax_loss,
        jit_returns=True,
    )
    _jax_objective_function_predict_, predict_unpack_fix_b_i_jax = (
        predict_objective_and_unpack
    )
    _jax_objective_function_fix_b_i_jax_reg, _jax_objective_grad, _jax_obj_and_grad = (
        fit_objective_and_grad
    )

    model_obj = me_mod_focei_omegadiag_fix_bi_jax_noreg[3]
    # model_obj = me_mod_focei_omegadiag

    unpacker_static_kwargs = model_obj.unpacker_static_kwargs_
    loss_static_kwargs = model_obj.loss_static_kwargs_
    jax_loss = model_obj.jax_loss

    current_init = unpacker_static_kwargs["init_params_for_scaling"]
    new_init = jnp.zeros_like(current_init)
    unpacker_static_kwargs["init_params_for_scaling"] = new_init
    loss_static_kwargs["estimate_b_i_bool"] = False
    loss_static_kwargs["incoming_b_i"] = me_mod_focei_omegadiag_noreg.fit_result_.b_i
    loss_static_kwargs["objective_regularization_func"] = objective_l2_passthrough

    fit_objective_and_grad, predict_objective_and_unpack = create_jax_objective(
        unpacker_static_kwargs=unpacker_static_kwargs,
        loss_static_kwargs=loss_static_kwargs,
        jittable_loss=jax_loss,
        jit_returns=True,
    )
    _jax_objective_function_predict_, predict_unpack_fix_b_i_jax = (
        predict_objective_and_unpack
    )
    (
        _jax_objective_function_fix_b_i_jax_noreg,
        _jax_objective_grad,
        _jax_obj_and_grad,
    ) = fit_objective_and_grad


# %%
with localconverter(ro.default_converter + pandas2ri.converter):
    r_param_df = ro.conversion.rpy2py(ro.r("report_fit$parFixedDf"))
    r_param_df_saem = ro.conversion.rpy2py(
        ro.r("fit_base_logprop_occ1_saem$parFixedDf")
    )
    r_param_df_full_saem = ro.conversion.rpy2py(
        ro.r("fit_base_logprop_saem$parFixedDf")
    )
    r_param_df_full_focei = ro.conversion.rpy2py(
        ro.r("fit_base_logprop_focei$parFixedDf")
    )

with localconverter(ro.default_converter + pandas2ri.converter):
    r_omega_base = ro.r("report_fit$omegaR")
    r_omega_base_saem = ro.r("fit_base_logprop_occ1_saem$omegaR")
    r_omega_base_full_saem = ro.r("fit_base_logprop_saem$omegaR")
    r_omega_base_full_focei = ro.r("fit_base_logprop_focei$omegaR")


# %%
def r_params_to_py(
    r_params,
    r_omegaR,
    r_to_py_params_idx=[2, 0, 7, 5, 4, 6, 1, 3, 8],
    r_to_py_omega_idx=[0, 2, 3, 1],
):
    r_omega = pd.Series(np.log(np.diag(r_omegaR)[r_to_py_omega_idx]))

    r_params = r_params["Estimate"].iloc[r_to_py_params_idx]
    r_params.iloc[-1:] = np.log(r_params.iloc[-1:])  # .to_array()
    r_params = jnp.array(pd.concat([r_params, r_omega]))
    return r_params


r_params = r_params_to_py(r_param_df, r_omega_base)
r_params_saem = r_params_to_py(r_param_df_saem, r_omega_base_saem)
r_params_full_saem = r_params_to_py(r_param_df_full_saem, r_omega_base_full_saem)
r_params_full_focei = r_params_to_py(r_param_df_full_focei, r_omega_base_full_focei)


# %%
def create_fixed_eta_cross_optima_r(model_obj, r_fit_name):
    with localconverter(ro.default_converter + pandas2ri.converter):
        r_eta = ro.conversion.rpy2py(ro.r(f"{r_fit_name}$eta"))

    unpacker_static_kwargs = model_obj.unpacker_static_kwargs_
    loss_static_kwargs = model_obj.loss_static_kwargs_
    jax_loss = model_obj.jax_loss

    current_init = unpacker_static_kwargs["init_params_for_scaling"]
    new_init = jnp.zeros_like(current_init)
    unpacker_static_kwargs["init_params_for_scaling"] = new_init
    loss_static_kwargs["estimate_b_i_bool"] = False
    loss_static_kwargs["incoming_b_i"] = jnp.array(
        r_eta.iloc[:, 1:].iloc[:, [0, 2, 3, 1]].to_numpy()
    )
    loss_static_kwargs["objective_regularization_func"] = objective_l2_passthrough

    fit_objective_and_grad, predict_objective_and_unpack = create_jax_objective(
        unpacker_static_kwargs=unpacker_static_kwargs,
        loss_static_kwargs=loss_static_kwargs,
        jittable_loss=jax_loss,
        jit_returns=True,
    )
    _jax_objective_function_predict_, predict_unpack_fix_b_i_r = (
        predict_objective_and_unpack
    )
    _jax_objective_function_fix_b_i_r, _jax_objective_grad, _jax_obj_and_grad = (
        fit_objective_and_grad
    )
    return _jax_objective_function_fix_b_i_r


_jax_objective_function_fix_b_i_r = create_fixed_eta_cross_optima_r(
    me_mod_focei_omegadiag_fix_bi_r[3], "report_fit"
)
_jax_objective_function_fix_b_i_r_saem = create_fixed_eta_cross_optima_r(
    me_mod_focei_omegadiag_fix_bi_r_saem[3], "fit_base_logprop_occ1_saem"
)
_jax_objective_function_fix_b_i_r_saem_full = create_fixed_eta_cross_optima_r(
    me_mod_focei_omegadiag_fix_bi_r_saem_full[3], "fit_base_logprop_saem"
)
_jax_objective_function_fix_b_i_r_focei_full = create_fixed_eta_cross_optima_r(
    me_mod_focei_omegadiag_fix_bi_r_focei_full[3], "fit_base_logprop_focei"
)

# %%
cross_platform_optima_res = pd.DataFrame(
    columns=[
        "Unreguarized OCC1 NiceODE-JAX FOCEi OBJF (Estimate eta)",
        "Unreguarized OCC1 NiceODE-JAX FOCEi OBJF (Pre-Estimated eta)",
        "nlmixr2-R OCC1 FOCEi OBJF (Estimate eta)",
        "nlmixr2-R OCC1 FOCEi OBJF (Pre-Estimated eta)",
    ],
    index=[
        "Regularized NiceODE-JAX OCC1 FOCEi Optimum",
        "Unregularized NiceODE-JAX OCC1 FOCEi Optimum",
        "nlmixr2-R OCC1 FOCEi Optimum",
        "nlmixr2-R OCC1 SAEM Optimum",
        "nlmixr2-R All OCC SAEM Optimum",
        "nlmixr2-R All OCC FOCEi Optimum",
    ],
    dtype=np.float64,
)

if test_r_vs_jax_optima:
    jax_opt_params = get_final_params(me_mod_focei_omegadiag)
    jax_opt_params_no_reg = get_final_params(me_mod_focei_omegadiag_noreg)
    r_opt_params = jnp.array(r_params)
    jax_jax = _jax_objective_function(jax_opt_params)
    cross_platform_optima_res.iloc[0, 0] = jax_jax
    cross_platform_optima_res.iloc[1, 0] = _jax_objective_function(
        jax_opt_params_no_reg
    )

    jax_r = _jax_objective_function(r_opt_params)
    cross_platform_optima_res.iloc[2, 0] = jax_r
    cross_platform_optima_res.iloc[3, 0] = _jax_objective_function(r_params_saem)
    cross_platform_optima_res.iloc[4, 0] = _jax_objective_function(r_params_full_saem)
    cross_platform_optima_res.iloc[5, 0] = _jax_objective_function(r_params_full_focei)

    cross_platform_optima_res.iloc[0, 1] = _jax_objective_function_fix_b_i_jax_reg(
        jax_opt_params
    )
    cross_platform_optima_res.iloc[1, 1] = _jax_objective_function_fix_b_i_jax_noreg(
        jax_opt_params_no_reg
    )
    cross_platform_optima_res.iloc[2, 1] = _jax_objective_function_fix_b_i_r(
        r_opt_params
    )
    cross_platform_optima_res.iloc[3, 1] = _jax_objective_function_fix_b_i_r_saem(
        r_params_saem
    )
    cross_platform_optima_res.iloc[4, 1] = _jax_objective_function_fix_b_i_r_saem_full(
        r_params_full_saem
    )
    cross_platform_optima_res.iloc[5, 1] = _jax_objective_function_fix_b_i_r_focei_full(
        r_params_full_focei
    )


# %%
def generate_py_param_summary(mod, shrinkage_pct, framework_name):
    py_param_summary = mod.fit_result_.param_summary.copy()
    py_param_summary = py_param_summary[
        [
            "log_name",
            "fitted_param_val",
            "fitted_param_sd",
            "fitted_param_rse",
            "back_transformed_param_val",
            "back_transformed_lower_ci95",
            "back_transformed_upper_ci95",
        ]
    ].copy()
    py_param_summary.columns = [
        "Parameter",
        "Estimate",
        "SE",
        "%RSE",
        "Back-transformed",
        "CI Lower",
        "CI Upper",
    ]
    shrinkage_array_py = shrinkage_pct.to_numpy()
    py_bsv = (
        100 * np.sqrt(np.exp(py_param_summary.iloc[-4:, :]["Estimate"] ** 2) - 1)
    ).to_numpy()
    py_param_summary["BSV(CV%)"] = np.concatenate(
        [
            [np.nan],
            [py_bsv[0]],
            [np.nan, np.nan],
            [py_bsv[1], py_bsv[2], py_bsv[3]],
            [
                np.nan,
                np.nan,
                np.nan,
                np.nan,
                np.nan,
                np.nan,
            ],
        ]
    )
    py_param_summary["Shrink(SD)%"] = np.concatenate(
        [
            [np.nan],
            [shrinkage_array_py[0]],
            [np.nan, np.nan],
            [shrinkage_array_py[1], shrinkage_array_py[2], shrinkage_array_py[3]],
            [
                np.nan,
                np.nan,
                np.nan,
                np.nan,
                np.nan,
                np.nan,
            ],
        ]
    )
    param_names_1 = [
        "Q",
        "cl",
        "kdeg",
        "kint",
        "kss",
        "ksyn",
        "v1",
        "v2",
        "add_sd",
    ]
    param_names_2 = ["omega_cl", "omega_kss", "omega_ksyn", "omega_v1"]
    py_param_summary["Parameter"] = param_names_1 + param_names_2
    py_param_summary.iloc[-5:, [2, 3]] = np.nan
    py_param_summary["Framework"] = framework_name
    return py_param_summary


py_param_summary_reg = generate_py_param_summary(
    me_mod_focei_omegadiag,
    shrinkage_pct=shinkage_pct["reg"],
    framework_name="Regularized OCC1 NiceODE-Jax FOCEi",
)
py_param_summary_noreg = generate_py_param_summary(
    me_mod_focei_omegadiag_noreg,
    shrinkage_pct=shinkage_pct["no_reg"],
    framework_name="Unregularized OCC1 NiceODE-Jax FOCEi",
)
# %%


def generate_r_param_summary(
    r_params,
    r_omega,
    framework_name,
    r_to_py_params_idx=[2, 0, 7, 5, 4, 6, 1, 3, 8],
    param_names=[
        "Q",
        "cl",
        "kdeg",
        "kint",
        "kss",
        "ksyn",
        "v1",
        "v2",
        "add_sd",
    ],
    r_to_py_omega_idx=[0, 2, 3, 1],
    omega_names=["omega_cl", "omega_kss", "omega_ksyn", "omega_v1"],
):

    r_param_summary = r_params.reset_index().copy()
    r_param_summary = r_param_summary.iloc[r_to_py_params_idx].reset_index(drop=True)
    r_param_summary["Parameter"] = param_names
    r_param_summary = r_param_summary[
        [
            "Parameter",
            "Estimate",
            "SE",
            "%RSE",
            "Back-transformed",
            "CI Lower",
            "CI Upper",
            "BSV(CV%)",
            "Shrink(SD)%",
        ]
    ]
    _r_omega = pd.Series(np.diag(r_omega)[r_to_py_omega_idx])
    r_omega_df = pd.DataFrame()
    r_omega_df["Parameter"] = omega_names
    r_omega_df["Estimate"] = _r_omega
    r_param_summary = pd.concat([r_param_summary, r_omega_df])
    r_param_summary["Framework"] = framework_name
    return r_param_summary


r_param_summary = generate_r_param_summary(
    r_param_df, r_omega_base, framework_name="OCC1 nlmixr2-R FOCEi"
)
r_param_summary_saem = generate_r_param_summary(
    r_param_df_saem, r_omega_base_saem, framework_name="OCC1 nlmixr2-R SAEM"
)
r_param_summary_full_saem = generate_r_param_summary(
    r_param_df_full_saem,
    r_omega_base_full_saem,
    framework_name="All OCC nlmixr2-R SAEM",
)
r_param_summary_full_focei = generate_r_param_summary(
    r_param_df_full_focei,
    r_omega_base_full_focei,
    framework_name="ALL OCC nlmixr2-R FOCEi",
)

# %%
merged_param_summary = pd.concat(
    [
        py_param_summary_reg,
        py_param_summary_noreg,
        r_param_summary,
        r_param_summary_saem,
        r_param_summary_full_saem,
        r_param_summary_full_focei,
    ]
)  # .melt(id_vars = ['Parameter'], )

param_order = [
    "Q",
    "cl",
    "kdeg",
    "kint",
    "kss",
    "ksyn",
    "v1",
    "v2",
    "omega_cl",
    "omega_kss",
    "omega_ksyn",
    "omega_v1",
    "add_sd",
]
merged_param_summary["Parameter"] = pd.Categorical(
    merged_param_summary["Parameter"], categories=param_order, ordered=True
)

# 2. Select the most important metrics to display side-by-side
metrics_to_keep = ["Estimate", "%RSE", "BSV(CV%)", "Shrink(SD)%"]
log_scale_params = [
    "Q",
    "cl",
    "kdeg",
    "kint",
    "kss",
    "ksyn",
    "v1",
    "v2",
]
f = merged_param_summary["Parameter"].isin(log_scale_params)
merged_param_summary.loc[f, "Estimate"] = np.exp(
    merged_param_summary.loc[f, "Estimate"]
)

# 3. Pivot the table
analytical_table = merged_param_summary.pivot(
    index="Parameter", columns="Framework", values=metrics_to_keep
)

# 4. Swap levels so Framework is the top-level column, and sort the index
analytical_table = analytical_table.swaplevel(0, 1, axis=1).sort_index(axis=1)
analytical_table = analytical_table.sort_index()

# 5. Optional: Round to 3 decimal places for readability
analytical_table = analytical_table.round(3)

# %%
_df = merged_param_summary.copy()
_df.loc[_df["CI Upper"] > 1e6, "CI Upper"] = np.inf
param_order = param_order
_df["Parameter"] = pd.Categorical(
    _df["Parameter"], categories=param_order, ordered=True
)

# log_scale_params = [ "Q", 'cl', 'kdeg', 'kint', 'kss', 'ksyn', 'v1', 'v2',]
# f = _df['Parameter'].isin(log_scale_params)
# _df.loc[f, 'Estimate'] = np.exp(_df.loc[f, 'Estimate'])


# 2. Create formatted string columns
# Format Estimate and %RSE: e.g., "1.02 (14.8%)"
_df["Est (%RSE)"] = _df.apply(
    lambda x: (
        f"{x['Estimate']:.3f} ({x['%RSE']:.1f}%)"
        if pd.notnull(x["%RSE"])
        else f"{x['Estimate']:.3f}"
    ),
    axis=1,
)

# Format BSV and Shrinkage: e.g., "25.9% (5.7%)"
_df["BSV (Shrink%)"] = _df.apply(
    lambda x: (
        f"{x['BSV(CV%)']:.1f}% ({x['Shrink(SD)%']:.1f}%)"
        if pd.notnull(x["BSV(CV%)"])
        else "-"
    ),
    axis=1,
)

# Format the 95% Confidence Interval for the back-transformed structural parameters
_df["95% CI"] = _df.apply(
    lambda x: (
        f"[{x['CI Lower']:.3f} - {x['CI Upper']:.3f}]"
        if pd.notnull(x["CI Lower"])
        else "-"
    ),
    axis=1,
)

# 3. Filter down to just our new formatted columns and the pivot keys
df_formatted = _df[["Parameter", "Framework", "Est (%RSE)", "BSV (Shrink%)", "95% CI"]]

# 4. Melt and Pivot to create the final side-by-side structure
melted = df_formatted.melt(
    id_vars=["Parameter", "Framework"], var_name="Metric", value_name="Value"
)
pub_table = melted.pivot_table(
    index=["Parameter", "Metric"], columns="Framework", values="Value", aggfunc="first"
)

# 5. Sort the Parameter index based on the Categorical order we defined earlier
pub_table = pub_table.sort_index(level=0)
from eval_utils import (
    write_csv_if_not_exists,
    write_md_if_not_exists,
    write_tex_if_not_exists,
)

write_csv_if_not_exists(
    pub_table,
    f"pub_archive/nimo_{eval_name}_param_summary_log.csv",
    force_overwrite=True,
)
write_md_if_not_exists(
    pub_table[~pub_table.eq("-").all(axis=1)].iloc[:, 2:],
    f"pub_archive/nimo_{eval_name}_param_summary_log.md",
    force_overwrite=True,
)
write_tex_if_not_exists(
    pub_table[~pub_table.eq("-").all(axis=1)].iloc[:, 2:],
    f"pub_archive/nimo_{eval_name}_param_summary_log.tex",
    force_overwrite=True,
)

# %%
with localconverter(ro.default_converter + pandas2ri.converter):
    r_eta_base = ro.conversion.rpy2py(ro.r(f"report_fit$eta"))

fixed_r_bi_pyreg = r_eta_base.copy()
fixed_r_bi_pyunreg = r_eta_base.copy()


py_bi_reg = me_mod_focei_omegadiag.fit_result_.b_i
py_bi_unreg = me_mod_focei_omegadiag_noreg.fit_result_.b_i

fixed_r_bi_pyreg.iloc[:, 1:] = py_bi_reg[:, [0, 3, 1, 2]]
fixed_r_bi_pyunreg.iloc[:, 1:] = py_bi_unreg[:, [0, 3, 1, 2]]

with (ro.default_converter + pandas2ri.converter).context():
    fixed_r_bi_pyreg = ro.conversion.get_conversion().py2rpy(fixed_r_bi_pyreg)
ro.r.assign("fixed_r_bi_pyreg", fixed_r_bi_pyreg)

with (ro.default_converter + pandas2ri.converter).context():
    fixed_r_bi_pyunreg = ro.conversion.get_conversion().py2rpy(fixed_r_bi_pyunreg)
ro.r.assign("fixed_r_bi_pyunreg", fixed_r_bi_pyunreg)


# %%
def python_array_to_r(np_array, arr_name=None):
    pure_np_array = np.asarray(np_array, dtype=np.float64)
    if arr_name is not None:
        with localconverter(default_converter + numpy_converter):
            ro.globalenv[arr_name] = pure_np_array


def test_occ1_r_focei_objf(opt_params, fixed_eta=None):
    python_array_to_r(opt_params, "opt_params")
    if fixed_eta is None:
        fixed_eta_str = ""
    else:
        fixed_eta_str = f"""maxInnerIterations = 0,
    etaMat = as.matrix({fixed_eta}[,c(2, 3, 4, 5)]),"""
    r_str = f"""
    nlmixr2_eval_model <- report_mod |>
    ini({{
        # Fixed Effects (Raw log scale)
        #tQ <- {opt_params[0]}
        #tcl <- {opt_params[1]}
        #tkdeg  <- {opt_params[2]}
        #tkint  <- {opt_params[3]}
        #tkss  <- {opt_params[4]}
        #tksyn  <- {opt_params[5]}
        #tv1  <- {opt_params[6]}
        #tv2  <- {opt_params[7]}
        #
        ## Variances: exp(x)^2
        #eta.cl ~ {np.exp(opt_params[9]) ** 2}   
        #eta.kss ~ {np.exp(opt_params[10]) ** 2}   
        #eta.ksyn ~{np.exp(opt_params[11]) ** 2}
        #eta.v1  ~ {np.exp(opt_params[12]) ** 2}   
        #
        ## Residual Error SDs: exp(x)
        #add.err   <- {np.exp(opt_params[8])}  
        ##prop.err <- {np.exp(opt_params[9])}
        
        # Fixed Effects (Raw log scale)
        tQ <- opt_params[0+1]
        tcl <- opt_params[1+1]
        tkdeg  <- opt_params[2+1]
        tkint  <- opt_params[3+1]
        tkss  <- opt_params[4+1]
        tksyn  <- opt_params[5+1]
        tv1  <- opt_params[6+1]
        tv2  <- opt_params[7+1]
        
        # Variances: exp(x)^2
        eta.cl ~ exp(opt_params[9+1])**2   
        eta.kss ~ exp(opt_params[10+1])**2   
        eta.ksyn ~exp(opt_params[11+1])**2
        eta.v1  ~ exp(opt_params[12+1])**2   
        
        # Residual Error SDs: exp(x)
        add.err   <- exp(opt_params[8+1]) 
        #prop.err <- exp(opt_params[9]) 
    }})

    crossplatform_fit <- nlmixr2(
    nlmixr2_eval_model,
    data = nimo_occ1, # Replace with your dataset variable
    est = "focei",
    control = foceiControl(maxOuterIterations = 0,
    {fixed_eta_str}
    print = 1)
    )

    cat("\n=========================================\n")
    cat("Sanity Check OFV:", crossplatform_fit$objf, "\n")
    cat("=========================================\n\n")
    """

    ro.r(r_str)

    with localconverter(ro.default_converter + pandas2ri.converter):
        r_objf = ro.r("crossplatform_fit$objf")
    return r_objf[0]


# %%

cross_platform_optima_res.iloc[0, 2] = test_occ1_r_focei_objf(jax_opt_params)
cross_platform_optima_res.iloc[1, 2] = test_occ1_r_focei_objf(jax_opt_params_no_reg)
cross_platform_optima_res.iloc[2, 2] = test_occ1_r_focei_objf(r_opt_params)
cross_platform_optima_res.iloc[3, 2] = test_occ1_r_focei_objf(r_params_saem)
cross_platform_optima_res.iloc[4, 2] = test_occ1_r_focei_objf(r_params_full_saem)
cross_platform_optima_res.iloc[5, 2] = test_occ1_r_focei_objf(r_params_full_focei)

# %%
cross_platform_optima_res.iloc[0, 3] = test_occ1_r_focei_objf(
    jax_opt_params, fixed_eta="fixed_r_bi_pyreg"
)
cross_platform_optima_res.iloc[1, 3] = test_occ1_r_focei_objf(
    jax_opt_params_no_reg, fixed_eta="fixed_r_bi_pyunreg"
)
cross_platform_optima_res.iloc[2, 3] = test_occ1_r_focei_objf(
    r_opt_params, fixed_eta="report_fit$eta"
)
cross_platform_optima_res.iloc[3, 3] = test_occ1_r_focei_objf(
    r_params_saem, fixed_eta="fit_base_logprop_occ1_saem$eta"
)

# %%
cross_platform_optima_res = cross_platform_optima_res.round(4).copy()
write_csv_if_not_exists(
    cross_platform_optima_res,
    f"pub_archive/nimo_cross_platform_eval_{eval_name}.csv",
    force_overwrite=True,
)
write_md_if_not_exists(
    cross_platform_optima_res.iloc[:-2, :],
    f"pub_archive/nimo_cross_platform_eval_{eval_name}.md",
    force_overwrite=True,
)
write_tex_if_not_exists(
    cross_platform_optima_res.iloc[:-2, :],
    f"pub_archive/nimo_cross_platform_eval_{eval_name}.tex",
    force_overwrite=True,
)


# %%
import seaborn as sns
import matplotlib.pyplot as plt


def generate_py_plot_df(mod, origin_name):
    all_pred_df = []
    pred_df = pd.concat(mod.fit_result_.pred_df).copy()
    plot_df = pred_df.copy()
    plot_df["DV"] = plot_df["DV"]
    plot_df["indiv_pred_DV__IPRED"] = plot_df["indiv_pred_DV__IPRED"]
    plot_df["pop_pred_DV__PRED"] = plot_df["pop_pred_DV__PRED"]
    plot_df["conditional_pred_DV__CPRED"] = plot_df["conditional_pred_DV__CPRED"]
    cat_keep_cols = [
        "ID",
        "TIME",
        "indiv_pred_DV__IPRED",
        "pop_pred_DV__PRED",
        "conditional_pred_DV__CPRED",
        "weighted_indiv_pred_resid__IWRES",
        "weighted_conditional_pred_resid__CWRES",
        "DV",
        "conditional_pred_resid__CRES",
    ]
    plot_df = plot_df[cat_keep_cols].copy()
    plot_df["origin"] = origin_name
    pred_cols = {
        "pop_pred_DV__PRED": "PRED_diag_omega",
        "indiv_pred_DV__IPRED": "IPRED_diag_omega",
    }
    pred_df = pred_df.rename(columns=pred_cols)
    value_vars = ["DV"] + list(pred_cols.values())
    pred_df = pred_df.melt(
        id_vars=["ID", "TIME"],
        value_vars=value_vars,
        var_name="DV_and_PREDs",
        value_name="Conc",
    )
    all_pred_df.append(pred_df.copy())
    return plot_df


plot_df = generate_py_plot_df(
    me_mod_focei_omegadiag, origin_name="Regularized OCC1 NiceODE-Jax FOCEi"
)
plot_df_noreg = generate_py_plot_df(
    me_mod_focei_omegadiag_noreg, origin_name="Unregularized OCC1 NiceODE-Jax FOCEi"
)


# %%


def organize_r_preds(r_fit_obj, fit_is_saem, framework, allowed_occ=1):
    with localconverter(ro.default_converter + pandas2ri.converter):
        if fit_is_saem:
            ro.r(f"{r_fit_obj} <- {r_fit_obj} |> addCwres()")
        r_pred_df = ro.conversion.rpy2py(ro.r[f"{r_fit_obj}"])

    r_pred_df = r_pred_df.loc[r_pred_df["dosenum"] == allowed_occ]
    _pred_df = r_pred_df.copy()
    _pred_df[
        [
            "indiv_pred_DV__IPRED",
            "weighted_indiv_pred_resid__IWRES",
            "pop_pred_DV__PRED",
            "weighted_conditional_pred_resid__CWRES",
            "conditional_pred_DV__CPRED",
            "conditional_pred_resid__CRES",
        ]
    ] = r_pred_df[
        [
            "IPRED",
            "IWRES",
            "PRED",
            "CWRES",
            "CPRED",
            "CRES",
        ]
    ]
    cat_keep_cols = [
        "ID",
        "TIME",
        "indiv_pred_DV__IPRED",
        "pop_pred_DV__PRED",
        "conditional_pred_DV__CPRED",
        "weighted_indiv_pred_resid__IWRES",
        "weighted_conditional_pred_resid__CWRES",
        "DV",
        "conditional_pred_resid__CRES",
    ]
    r_plot_df = _pred_df[cat_keep_cols]
    r_plot_df["origin"] = framework
    return r_plot_df


r_plot_df = organize_r_preds(
    "report_fit", fit_is_saem=False, framework="OCC1 nlmixr2-R FOCEi"
)
r_plot_df_saem = organize_r_preds(
    "fit_base_logprop_occ1_saem", fit_is_saem=True, framework="OCC1 nlmixr2-R SAEM"
)
r_plot_df_full_saem = organize_r_preds(
    "fit_base_logprop_saem", fit_is_saem=True, framework="All OCC nlmixr2-R SAEM"
)
r_plot_df_full_focei = organize_r_preds(
    "fit_base_logprop_focei", fit_is_saem=False, framework="All OCC nlmixr2-R FOCEi"
)
# %%

compare_framework_preds_3panel(
    py_df=plot_df,
    r_dfs=[
        plot_df_noreg,
        r_plot_df,
        r_plot_df_saem,
    ],
    x="IPRED",
    y="IWRES",
    eval_name=eval_name,
    textwrap_kwargs={"width": 18},
    write_path_prefix="pub_archive",
)

compare_framework_preds_3panel(
    py_df=plot_df,
    r_dfs=[
        plot_df_noreg,
        r_plot_df,
        r_plot_df_saem,
    ],
    x="CPRED",
    y="CWRES",
    eval_name=eval_name,
    textwrap_kwargs={"width": 18},
    write_path_prefix="pub_archive",
)

# %%
compare_dv_vs_preds_3panel(
    py_df=plot_df, r_df=r_plot_df, eval_name=eval_name, write_path_prefix="pub_archive"
)
compare_dv_vs_preds_3panel(
    py_df=plot_df_noreg,
    r_df=r_plot_df,
    eval_name=eval_name,
    write_path_prefix="pub_archive",
)

compare_dv_vs_preds_3panel(
    py_df=plot_df_noreg,
    r_df=r_plot_df_saem,
    eval_name=eval_name,
    write_path_prefix="pub_archive",
)

compare_dv_vs_preds_3panel(
    py_df=plot_df,
    r_df=r_plot_df_full_saem,
    eval_name=eval_name,
    write_path_prefix="pub_archive",
)
compare_dv_vs_preds_3panel(
    py_df=plot_df,
    r_df=r_plot_df_full_focei,
    eval_name=eval_name,
    write_path_prefix="pub_archive",
)
# %%
from eval_utils import compare_dv_vs_preds_3panel_greyscale

compare_dv_vs_preds_3panel_greyscale(
    py_df=plot_df, r_df=r_plot_df, eval_name=eval_name, write_path_prefix="pub_archive"
)
compare_dv_vs_preds_3panel_greyscale(
    py_df=plot_df_noreg,
    r_df=r_plot_df,
    eval_name=eval_name,
    write_path_prefix="pub_archive",
)
compare_dv_vs_preds_3panel_greyscale(
    py_df=plot_df,
    r_df=r_plot_df_full_saem,
    eval_name=eval_name,
    write_path_prefix="pub_archive",
)
compare_dv_vs_preds_3panel_greyscale(
    py_df=plot_df,
    r_df=r_plot_df_full_focei,
    eval_name=eval_name,
    write_path_prefix="pub_archive",
)
# %%
# Example Execution for all three metrics:
df_cres_stats = compare_residual_statistics(plot_df, r_df=r_plot_df, res_type="CRES")
df_cwres_stats = compare_residual_statistics(plot_df, r_df=r_plot_df, res_type="CWRES")
df_iwres_stats = compare_residual_statistics(plot_df, r_df=r_plot_df, res_type="IWRES")

res_stats = pd.concat([df_cres_stats, df_cwres_stats, df_iwres_stats])
write_csv_if_not_exists(res_stats, f"pub_archive/nimo_residual_stats_{eval_name}.csv", force_overwrite = True)
write_tex_if_not_exists(res_stats, f"pub_archive/nimo_residual_stats_{eval_name}.tex", force_overwrite = True)
write_md_if_not_exists(res_stats, f"pub_archive/nimo_residual_stats_{eval_name}.md", force_overwrite = True)


#%% compute unregularized stats

# Example Execution for all three metrics:
df_cres_stats = compare_residual_statistics(plot_df_noreg, r_df=r_plot_df, res_type="CRES")
df_cwres_stats = compare_residual_statistics(plot_df_noreg, r_df=r_plot_df, res_type="CWRES")
df_iwres_stats = compare_residual_statistics(plot_df_noreg, r_df=r_plot_df, res_type="IWRES")

res_stats = pd.concat([df_cres_stats, df_cwres_stats, df_iwres_stats])
write_csv_if_not_exists(res_stats, f"pub_archive/nimo_residual_stats_{eval_name}_unregularized.csv", force_overwrite = True)
write_tex_if_not_exists(res_stats, f"pub_archive/nimo_residual_stats_{eval_name}_unregularized.tex", force_overwrite = True)
write_md_if_not_exists(res_stats, f"pub_archive/nimo_residual_stats_{eval_name}_unregularized.md", force_overwrite = True)
# %%
