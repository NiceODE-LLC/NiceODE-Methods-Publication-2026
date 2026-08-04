# %%
# Set the devices which Jax should use.
# This must be done before importing jax
import os
from copy import deepcopy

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
#    import numpyro
#    numpyro.set_host_device_count(4)

# os.environ['JAX_DISABLE_JIT'] = '1'
# os.environ['EQX_ON_ERROR'] = 'breakpoint'
import sys
import jax.numpy as jnp
import jax

jnp.set_printoptions(threshold=jnp.inf)
print(f"JAX is running on: {jax.default_backend()}")
print(f"JAX devices: {jax.devices()}")

import finitediffx as fdx
import pandas as pd
import numpyro
from niceode.pymc_utils import make_pymc_model
import pymc as pm
from niceode.utils import (
    CompartmentalModel,
    ODEInitVals,
    PopulationCoeffcient,
    neg2_log_likelihood_loss,
    ObjectiveFunctionColumn,
    FOCE_approx_ll_loss,
    FOCEi_approx_ll_loss,
    FO_approx_ll_loss,
)
from niceode.diffeqs import OneCompartmentAbsorption
import numpy as np
import joblib as jb
from niceode.jax_utils import (
    FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
    FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_UNSAFE,
)
import rpy2.robjects as ro
from rpy2.robjects import pandas2ri
from rpy2.robjects.conversion import localconverter

sys.path.append("/workspaces/PK-Analysis/method_comparison")

# %%

ro.r("""
    library(dplyr)
    library(nlmixr2)   
    """)
with localconverter(ro.default_converter + pandas2ri.converter):
    theo_r_base = ro.conversion.rpy2py(ro.r("theo_sd"))
theo_r_base_path = (
    "/workspaces/PK-Analysis/method_comparison/theoph/pub_archive/theo_r_base.jb"
)
if not os.path.exists(theo_r_base_path):
    with open(theo_r_base_path, "wb") as f:
        jb.dump(theo_r_base, f)

# %%
load_r_data = True
if load_r_data:
    df = theo_r_base.copy()
else:
    with open(theo_r_base_path, "rb") as f:
        df = jb.load(f)

with (ro.default_converter + pandas2ri.converter).context():
    _df = ro.conversion.get_conversion().py2rpy(df)
ro.r.assign("theo_from_py", _df)

df.loc[df["AMT"] == 0.0, "AMT"] = pd.NA
df["AMT"] = df["AMT"].ffill()
df = df.loc[df["EVID"] == 0, :].copy()
df["within_subj_dose_occ".upper()] = 0
# %%
create_second_ode = False
if create_second_ode:
    df_tmp = df.loc[df["ID"].astype(float) % 2 == 0, :].copy()

    generate_new_pertubation = False
    if generate_new_pertubation:
        noise_pertubation = np.random.randn(len(df_tmp))
        jb.dump(
            noise_pertubation, "/workspaces/PK-Analysis/debug/_pertubation_array.jb"
        )
    else:
        noise_pertubation = jb.load(
            "/workspaces/PK-Analysis/debug/_pertubation_array.jb"
        )
    percent_pertubation = 1 + (
        (noise_pertubation / np.abs(noise_pertubation).max()) * 0.1
    )
    df_tmp["DV_alt"] = df_tmp["DV"] * percent_pertubation
    df_tmp["DV"] = np.nan
    df = pd.concat([df, df_tmp], ignore_index=True).sort_values(by=["ID", "TIME"])

split_ds_mod2 = True
if split_ds_mod2:
    df_evens = df.loc[df["ID"].astype(float) % 2 == 0, :].copy()
    df_evens["DV_alt"] = df_evens["DV"].copy()
    df_evens["DV"] = np.nan
    df_odds = df.loc[df["ID"].astype(float) % 2 != 0, :].copy()
    df = pd.concat([df_odds, df_evens], ignore_index=True).sort_values(
        by=["ID", "TIME"]
    )

force_ic_zero = True
if force_ic_zero:
    df["IC_0"] = 0.0
# %%
exclude_t0_from_solve = True
if exclude_t0_from_solve:
    df.loc[df["TIME"] != 0.0, "solve_ode_at_time"] = True
    df.loc[df["TIME"] == 0.0, "solve_ode_at_time"] = False

eval_options = [
    "fix_ic_pred_t0_omegafull_add_prop",
    "fix_ic_NOpred_t0_omegadiag_add_prop",
    "fix_ic_pred_t0_omegadiag_add_prop",
    "true_ic_pred_t0_omegadiag_add_prop",
    "true_ic_NOpred_t0_omegadiag_add_prop",
]
eval_name = eval_options[2]
print(eval_name)
true_ic_options = eval_options[:3]
pred_t0_options = [eval_options[0], eval_options[2], eval_options[3]]
if eval_name in true_ic_options:
    ode_t0_cols = [
        [
            "IC_0",
            "AMT",
        ],
        ["IC_0", "AMT"],
    ]
else:
    ode_t0_cols = [
        [
            "DV",
            "AMT",
        ],
        ["DV_alt", "AMT"],
    ]

if eval_name in pred_t0_options:
    solve_ode_at_time_col = None
else:
    solve_ode_at_time_col = "solve_ode_at_time"
print(eval_name)
# %%
me_mod_focei_omegadiag = CompartmentalModel(
    model_name=eval_name,
    # fix ic at 0
    ode_t0_cols=ode_t0_cols,
    # true IC
    # ode_t0_cols=[[ 'DV', 'AMT',], ['DV_alt', 'AMT']],
    conc_at_time_col="DV",
    dep_var_cols=["DV", "DV_alt"],
    dep_var_cols_src=["DV", "DV"],
    dep_var_cols_ode_output_idx=[0, 0],
    subject_id_col="ID",
    time_col="TIME",
    # pred t0
    # solve_ode_at_time_col=None,
    # do not pred t0
    solve_ode_at_time_col=solve_ode_at_time_col,
    population_coeff=[
        PopulationCoeffcient(
            "ka",
            optimization_init_val=1.6,
            subject_level_intercept=True,
            subject_level_intercept_sd_init_val=0.6,
        ),
        PopulationCoeffcient(
            "cl",
            optimization_init_val=3,
            subject_level_intercept=True,
            subject_level_intercept_sd_init_val=0.3,
        ),
        PopulationCoeffcient(
            "vd",
            optimization_init_val=35,
            subject_level_intercept=True,
            subject_level_intercept_sd_init_val=0.1,
        ),
    ],
    pk_model_class=[OneCompartmentAbsorption, OneCompartmentAbsorption],
    model_error_sigma=[
        PopulationCoeffcient(
            "sigma", log_transform_init_val=False, optimization_init_val=0.7
        ),
        None,
    ],
    model_error_sigma_prop=[
        PopulationCoeffcient(
            "sigma", log_transform_init_val=False, optimization_init_val=0.5
        ),
        None,
    ],
    batch_id="theoph_publication",
    dep_vars=None,
    significant_digits=6,
    jax_loss=FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER,
    use_full_omega=False,
    use_surrogate_neg2ll=True,
    fit_jax_objective=True,
    internal_chain=False,
)
_me_mod_focei_omegadiag_test = deepcopy(me_mod_focei_omegadiag)
me_mod_focei_omegadiag_unsafe = deepcopy(me_mod_focei_omegadiag)
me_mod_focei_omegadiag = me_mod_focei_omegadiag.fit2(
    df,
    ci_distribution="z",
    ci_method="fisher_information",
    debug_fit=False,
)
me_mod_focei_omegadiag_unsafe.jax_loss = (
    FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_UNSAFE
)
me_mod_focei_omegadiag_unsafe = me_mod_focei_omegadiag_unsafe.fit2(
    df,
    ci_distribution="z",
    ci_method="fisher_information",
    debug_fit=False,
)
# %%
debug_opt = False


# %%
def estimate_shinkage(mod):
    eta_sd = np.std(mod.fit_result_.b_i, axis=0)
    _df = mod.fit_result_.param_summary
    pop_omegas = _df.loc[_df["subject_level_intercept"], "fitted_param_val"]
    shrinkage = 1.0 - (eta_sd / (pop_omegas + 1e-12))
    shrinkage_pct = shrinkage * 100.0
    return shrinkage_pct


shinkage_pct = {
    "safe": estimate_shinkage(me_mod_focei_omegadiag),
    "unsafe": estimate_shinkage(me_mod_focei_omegadiag_unsafe),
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

    me_mod_focei_omegadiag_fix_bi_jax = deepcopy(_me_mod_focei_omegadiag_test)
    me_mod_focei_omegadiag_fix_bi_jax = me_mod_focei_omegadiag_fix_bi_jax.fit2(
        df,
        ci_distribution="z",
        ci_method="fisher_information",
        debug_fit=True,
    )
    me_mod_focei_omegadiag_fix_bi_r = deepcopy(_me_mod_focei_omegadiag_test)
    me_mod_focei_omegadiag_fix_bi_r = me_mod_focei_omegadiag_fix_bi_r.fit2(
        df,
        ci_distribution="z",
        ci_method="fisher_information",
        debug_fit=True,
    )

    me_mod_focei_omegadiag_test = _me_mod_focei_omegadiag_test.fit2(
        df,
        ci_distribution="z",
        ci_method="fisher_information",
        debug_fit=True,
    )

    model_obj = me_mod_focei_omegadiag_test[3]
    # model_obj = me_mod_focei_omegadiag

    unpacker_static_kwargs = model_obj.unpacker_static_kwargs_
    loss_static_kwargs = model_obj.loss_static_kwargs_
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

    fit_objective_and_grad, predict_objective_and_unpack = create_jax_objective(
        unpacker_static_kwargs=unpacker_static_kwargs,
        loss_static_kwargs=loss_static_kwargs,
        jittable_loss=jax_loss,
        jit_returns=True,
    )
    _jax_objective_function_predict_, predict_unpack_fix_b_i_jax = (
        predict_objective_and_unpack
    )
    _jax_objective_function_fix_b_i_jax, _jax_objective_grad, _jax_obj_and_grad = (
        fit_objective_and_grad
    )

# %%

if eval_name == eval_options[2]:
    r_str = """
  library(nlmixr2)

  theo_df <- theo_from_py

  one.cmt <- function() {
    ini({
      ## Typical Values (THETA)
      tka <- 0.45 # Log Ka
      tcl <- log(c(0, 2.7, 100)) # Log Cl
      tv <- 3.45; label("log V")
      
      eta.ka ~ 0.6
      eta.cl ~ 0.3
      eta.v ~ 0.1
      
      add.sd <- 0.7
      prop.err <- 0.5
    })
    model({
      ka <- exp(tka + eta.ka)
      cl <- exp(tcl + eta.cl)
      v <- exp(tv + eta.v)
      
      linCmt() ~ add(add.sd) + prop(prop.err)
    })
  }

  fit <- nlmixr(one.cmt, theo_df, est="focei",
                    control=foceiControl(interaction=TRUE, print=1))
  print(fit)
  """

    ro.r(r_str)

# %%

with localconverter(ro.default_converter + pandas2ri.converter):
    r_param_df = ro.conversion.rpy2py(ro.r("fit$parFixedDf"))

with localconverter(ro.default_converter + pandas2ri.converter):
    r_omega_base = ro.r("fit$omegaR")
    r_omega = pd.Series(np.log(np.diag(r_omega_base)[[1, 0, 2]]))

r_params = r_param_df["Estimate"].iloc[[1, 0, 2, 3, 4]]
r_params.iloc[-2:] = np.log(r_params.iloc[-2:])  # .to_array()
r_params = jnp.array(pd.concat([r_params, r_omega]))

# %%

with localconverter(ro.default_converter + pandas2ri.converter):
    r_eta = ro.conversion.rpy2py(ro.r("fit$eta"))

model_obj = me_mod_focei_omegadiag_fix_bi_r[3]
# model_obj = me_mod_focei_omegadiag

unpacker_static_kwargs = model_obj.unpacker_static_kwargs_
loss_static_kwargs = model_obj.loss_static_kwargs_
jax_loss = model_obj.jax_loss

current_init = unpacker_static_kwargs["init_params_for_scaling"]
new_init = jnp.zeros_like(current_init)
unpacker_static_kwargs["init_params_for_scaling"] = new_init
loss_static_kwargs["estimate_b_i_bool"] = False
loss_static_kwargs["incoming_b_i"] = jnp.array(
    r_eta.iloc[:, 1:].iloc[:, [1, 0, 2]].to_numpy()
)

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

# %%
cross_platform_optima_res = pd.DataFrame(
    columns=[
        "NiceODE-JAX FOCEi OBJF (Estimate Eta)",
        "NiceODE-JAX FOCEi OBJF (Pre-Estimated Eta)",
        "nlmixr2-R (Estimate Eta)",
        "nlmixr2-R (Pre-Estimated Eta)",
    ],
    index=[
        "NiceODE-JAX Optimum Stopped Grad",
        "NiceODE-JAX Optimum Full Grad",
        "nlmixr2-R Optimum",
    ],
    dtype=np.float64,
)

if test_r_vs_jax_optima:
    # jax_opt_params = jb.load(f"final_jax_params__{eval_name}.jb")
    jax_opt_params = get_final_params(me_mod_focei_omegadiag)
    jax_opt_params_unsafe = get_final_params(me_mod_focei_omegadiag_unsafe)
    r_opt_params_focei = jnp.array(r_params)
    # NiceODE partial FOCE-I gradient Objective via NiceODE, estimate eta
    jax_jax = _jax_objective_function(jax_opt_params)
    cross_platform_optima_res.iloc[0, 0] = jax_jax
    print(jax_jax)
    # NiceODE full FOCE-I gradient Objective via NiceODE, estimate eta
    cross_platform_optima_res.iloc[1, 0] = _jax_objective_function(
        jax_opt_params_unsafe
    )
    # nlmixr2 FOCE-I objective via NiceODE, estimate eta
    jax_r = _jax_objective_function(r_opt_params_focei)
    cross_platform_optima_res.iloc[2, 0] = jax_r
    print(jax_r)
    # NiceODE partial FOCE-I gradient Objective via NiceODE, pre-estimated eta
    jax_jax_fix = _jax_objective_function_fix_b_i_jax(jax_opt_params)
    cross_platform_optima_res.iloc[0, 1] = jax_jax_fix
    # nlmixr2 FOCE-I objective via NiceODE, , pre-estimated eta
    jax_r_fix = _jax_objective_function_fix_b_i_r(r_opt_params_focei)
    cross_platform_optima_res.iloc[2, 1] = jax_r_fix
    # NiceODE ful FOCE-I gradient Objective via NiceODE, pre-estimated eta
    cross_platform_optima_res.iloc[1, 1] = cross_platform_optima_res.iloc[1, 0]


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
    py_bsv = 100 * np.sqrt(np.exp(py_param_summary.iloc[-3:, :]["Estimate"] ** 2) - 1)
    py_param_summary["BSV(CV%)"] = np.concatenate([py_bsv, np.repeat(np.nan, 5)])
    py_param_summary["Shrink(SD)%"] = np.concatenate(
        [shrinkage_pct, np.repeat(np.nan, 5)]
    )
    py_param_summary["Parameter"] = [
        "cl",
        "ka",
        "vd",
        "add_sd",
        "prop_err",
        "omega_cl",
        "omega_ka",
        "omega_vd",
    ]
    py_param_summary.iloc[-5:, [2, 3]] = np.nan
    py_param_summary["Framework"] = framework_name
    return py_param_summary


# %%
py_param_summary = generate_py_param_summary(
    me_mod_focei_omegadiag,
    shrinkage_pct=shinkage_pct["safe"],
    framework_name="NiceODE-Jax Safe",
)
py_param_summary_unsafe = generate_py_param_summary(
    me_mod_focei_omegadiag_unsafe,
    shrinkage_pct=shinkage_pct["unsafe"],
    framework_name="NiceODE-Jax Unsafe",
)
# %%
r_param_summary = r_param_df.reset_index().copy()
r_param_summary = r_param_summary.iloc[[1, 0, 2, 3, 4]].reset_index(drop=True)
r_param_summary["Parameter"] = ["cl", "ka", "vd", "add_sd", "prop_err"]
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
_r_omega = pd.Series(np.diag(r_omega_base)[[1, 0, 2]])
r_omega_df = pd.DataFrame()
r_omega_df["Parameter"] = ["omega_cl", "omega_ka", "omega_vd"]
r_omega_df["Estimate"] = _r_omega
r_param_summary = pd.concat([r_param_summary, r_omega_df])
r_param_summary["Framework"] = "nlmixr2-R"
# %%
merged_param_summary = pd.concat(
    [py_param_summary, py_param_summary_unsafe, r_param_summary]
)  # .melt(id_vars = ['Parameter'], )

param_order = [
    "cl",
    "vd",
    "ka",
    "omega_cl",
    "omega_vd",
    "omega_ka",
    "add_sd",
    "prop_err",
]
merged_param_summary["Parameter"] = pd.Categorical(
    merged_param_summary["Parameter"], categories=param_order, ordered=True
)

# 2. Select the most important metrics to display side-by-side
metrics_to_keep = ["Estimate", "%RSE", "BSV(CV%)", "Shrink(SD)%"]
log_scale_params = [
    "cl",
    "vd",
    "ka",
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
param_order = [
    "cl",
    "vd",
    "ka",
    "omega_cl",
    "omega_vd",
    "omega_ka",
    "add_sd",
    "prop_err",
]
_df["Parameter"] = pd.Categorical(
    _df["Parameter"], categories=param_order, ordered=True
)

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
        f"[{x['CI Lower']:.2f} - {x['CI Upper']:.2f}]"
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
    index=["Parameter", "Metric"],
    columns="Framework",
    values="Value",
    aggfunc="first",
    observed=False,
)

# 5. Sort the Parameter index based on the Categorical order we defined earlier
pub_table = pub_table.sort_index(level=0)
# %%
from eval_utils import (
    write_csv_if_not_exists,
    write_md_if_not_exists,
    write_tex_if_not_exists,
)

write_csv_if_not_exists(
    pub_table, f"pub_archive/theoph_{eval_name}_param_summary_log.csv"
)
write_md_if_not_exists(
    pub_table, f"pub_archive/theoph_{eval_name}_param_summary_log.md"
)
write_tex_if_not_exists(
    pub_table, f"pub_archive/theoph_{eval_name}_param_summary_log.tex"
)
# %%
# import numpy as np
# import rpy2.robjects as ro
from rpy2.robjects import default_converter
from rpy2.robjects.conversion import localconverter
from rpy2.robjects.numpy2ri import converter as numpy_converter


def python_array_to_r(np_array, arr_name=None):
    pure_np_array = np.asarray(np_array, dtype=np.float64)
    if arr_name is not None:
        with localconverter(default_converter + numpy_converter):
            ro.globalenv[arr_name] = pure_np_array


# %%

python_array_to_r(r_opt_params_focei, "r_opt_params_focei")
r_str = f"""
nlmixr2_eval_model <- one.cmt %>%
  ini({{
    # Fixed Effects (Raw log scale)
    #tcl <- {r_opt_params_focei[0]}
    #tka <- {r_opt_params_focei[1]}
    #tv  <- {r_opt_params_focei[2]}
    
    tcl <- r_opt_params_focei[0+1]
    tka <- r_opt_params_focei[1+1]
    tv  <- r_opt_params_focei[2+1]
    
    # Variances: exp(x)^2
    #eta.cl ~ {np.exp(r_opt_params_focei[5]) ** 2}  
    #eta.ka ~ {np.exp(r_opt_params_focei[6]) ** 2}   
    #eta.v  ~ {np.exp(r_opt_params_focei[7]) ** 2}   
    
    eta.cl ~ exp(r_opt_params_focei[5+1])**2  
    eta.ka ~ exp(r_opt_params_focei[6+1])**2   
    eta.v  ~ exp(r_opt_params_focei[7+1])**2
    
    # Residual Error SDs: exp(x)
    #add.sd   <- {np.exp(r_opt_params_focei[3])}  
    #prop.err <- {np.exp(r_opt_params_focei[4])} 
    
    add.sd   <- exp(r_opt_params_focei[3+1]) 
    prop.err <- exp(r_opt_params_focei[4+1]) 
  }})

sanity_fit <- nlmixr2(
  nlmixr2_eval_model,
  data = theo_df, # Replace with your dataset variable
  est = "focei",
  control = foceiControl(maxOuterIterations = 0, print = 1)
)

cat("\n=========================================\n")
cat("Sanity Check OFV (Should be ~104):", sanity_fit$objf, "\n")
cat("=========================================\n\n")
"""

ro.r(r_str)

with localconverter(ro.default_converter + pandas2ri.converter):
    r_r = ro.r("sanity_fit$objf")
cross_platform_optima_res.iloc[2, 2] = r_r[0]
# %%
python_array_to_r(jax_opt_params_unsafe, "tmp_py_to_r_params")
r_str = f"""
nlmixr2_eval_model <- one.cmt %>%
  ini({{
    # Fixed Effects (Raw log scale)
    #tcl <- {jax_opt_params_unsafe[0]}
    #tka <- {jax_opt_params_unsafe[1]}
    #tv  <- {jax_opt_params_unsafe[2]}
    
    # Variances: exp(x)^2
    #eta.cl ~ {np.exp(jax_opt_params_unsafe[5]) ** 2}   # exp(-1.37444297)^2
    #eta.ka ~ {np.exp(jax_opt_params_unsafe[6]) ** 2}   # exp(-0.46789425)^2
    #eta.v  ~ {np.exp(jax_opt_params_unsafe[7]) ** 2}   # exp(-2.05951308)^2
    
    # Residual Error SDs: exp(x)
    #add.sd   <- {np.exp(jax_opt_params_unsafe[3])}  # exp(-1.29412099)
    #prop.err <- {np.exp(jax_opt_params_unsafe[4])}  # exp(-2.01215818)
    
    tcl <- tmp_py_to_r_params[0+1]
    tka <- tmp_py_to_r_params[1+1]
    tv  <- tmp_py_to_r_params[2+1]
    eta.cl ~ exp(tmp_py_to_r_params[5+1])**2  
    eta.ka ~ exp(tmp_py_to_r_params[6+1])**2   
    eta.v  ~ exp(tmp_py_to_r_params[7+1])**2
    add.sd   <- exp(tmp_py_to_r_params[3+1]) 
    prop.err <- exp(tmp_py_to_r_params[4+1])
  }})

sanity_fit <- nlmixr2(
  nlmixr2_eval_model,
  data = theo_df, # Replace with your dataset variable
  est = "focei",
  control = foceiControl(maxOuterIterations = 0, print = 1)
)

cat("\n=========================================\n")
cat("Sanity Check OFV (Should be ~104):", sanity_fit$objf, "\n")
cat("=========================================\n\n")
"""

ro.r(r_str)

with localconverter(ro.default_converter + pandas2ri.converter):
    r_r = ro.r("sanity_fit$objf")
cross_platform_optima_res.iloc[1, 2] = r_r[0]

# %%
python_array_to_r(jax_opt_params, "tmp_py_to_r_params")
r_str = f"""
jax_eval_model <- one.cmt %>%
  ini({{
    # Fixed Effects (Raw log scale)
    #tcl <- {jax_opt_params[0]}
    #tka <- {jax_opt_params[1]}
    #tv  <- {jax_opt_params[2]}
    
    # Variances: exp(x)^2
    #eta.cl ~ {np.exp(jax_opt_params[5]) ** 2}   # exp(-1.37444297)^2
    #eta.ka ~ {np.exp(jax_opt_params[6]) ** 2}   # exp(-0.46789425)^2
    #eta.v  ~ {np.exp(jax_opt_params[7]) ** 2}   # exp(-2.05951308)^2
    
    # Residual Error SDs: exp(x)
    #add.sd   <- {np.exp(jax_opt_params[3])}  # exp(-1.29412099)
    #prop.err <- {np.exp(jax_opt_params[4])}  # exp(-2.01215818)
    
    tcl <- tmp_py_to_r_params[0+1]
    tka <- tmp_py_to_r_params[1+1]
    tv  <- tmp_py_to_r_params[2+1]
    eta.cl ~ exp(tmp_py_to_r_params[5+1])**2  
    eta.ka ~ exp(tmp_py_to_r_params[6+1])**2   
    eta.v  ~ exp(tmp_py_to_r_params[7+1])**2
    add.sd   <- exp(tmp_py_to_r_params[3+1]) 
    prop.err <- exp(tmp_py_to_r_params[4+1])
  }})

jax_test_fit <- nlmixr2(
  jax_eval_model,
  data = theo_sd, # Replace with your dataset variable
  est = "focei",
  control = foceiControl(maxOuterIterations = 0, print = 1)
)


cat("\n=========================================\n")
cat("nlmixr2 evaluating JAX OFV:", jax_test_fit$objf, "\n")
cat("=========================================\n")
"""

ro.r(r_str)
with localconverter(ro.default_converter + pandas2ri.converter):
    r_jax = ro.r("jax_test_fit$objf")
cross_platform_optima_res.iloc[0, 2] = r_jax[0]
# %%
fixed_r_bi_safe = r_eta.copy()
fixed_r_bi_unsafe = r_eta.copy()

py_bi_safe = me_mod_focei_omegadiag.fit_result_.b_i
py_bi_unsafe = me_mod_focei_omegadiag_unsafe.fit_result_.b_i

fixed_r_bi_safe.iloc[:, 1:] = py_bi_safe[:, [1, 0, 2]]
fixed_r_bi_unsafe.iloc[:, 1:] = py_bi_unsafe[:, [1, 0, 2]]
# %%
with (ro.default_converter + pandas2ri.converter).context():
    fixed_r_bi_safe = ro.conversion.get_conversion().py2rpy(fixed_r_bi_safe)
ro.r.assign("fixed_r_bi_safe", fixed_r_bi_safe)

with (ro.default_converter + pandas2ri.converter).context():
    fixed_r_bi_unsafe = ro.conversion.get_conversion().py2rpy(fixed_r_bi_unsafe)
ro.r.assign("fixed_r_bi_unsafe", fixed_r_bi_unsafe)
# %%
python_array_to_r(jax_opt_params_unsafe, "tmp_py_to_r_params")
r_str = f"""
nlmixr2_eval_model <- one.cmt %>%
  ini({{
    # Fixed Effects (Raw log scale)
    #tcl <- {jax_opt_params_unsafe[0]}
    #tka <- {jax_opt_params_unsafe[1]}
    #tv  <- {jax_opt_params_unsafe[2]}
    #
    ## Variances: exp(x)^2
    #eta.cl ~ {np.exp(jax_opt_params_unsafe[5]) ** 2}   # exp(-1.37444297)^2
    #eta.ka ~ {np.exp(jax_opt_params_unsafe[6]) ** 2}   # exp(-0.46789425)^2
    #eta.v  ~ {np.exp(jax_opt_params_unsafe[7]) ** 2}   # exp(-2.05951308)^2
    #
    ## Residual Error SDs: exp(x)
    #add.sd   <- {np.exp(jax_opt_params_unsafe[3])}  # exp(-1.29412099)
    #prop.err <- {np.exp(jax_opt_params_unsafe[4])}  # exp(-2.01215818)
    
    tcl <- tmp_py_to_r_params[0+1]
    tka <- tmp_py_to_r_params[1+1]
    tv  <- tmp_py_to_r_params[2+1]
    eta.cl ~ exp(tmp_py_to_r_params[5+1])**2  
    eta.ka ~ exp(tmp_py_to_r_params[6+1])**2   
    eta.v  ~ exp(tmp_py_to_r_params[7+1])**2
    add.sd   <- exp(tmp_py_to_r_params[3+1]) 
    prop.err <- exp(tmp_py_to_r_params[4+1])
  }})

unsafe_jax_fixeta_fit <- nlmixr2(
  nlmixr2_eval_model,
  data = theo_df, # Replace with your dataset variable
  est = "focei",
  control = foceiControl(maxOuterIterations = 0,
    maxInnerIterations = 0,
    etaMat = as.matrix(fixed_r_bi_unsafe[,c(2, 3, 4)]),
  print = 1)
)

cat("\n=========================================\n")
cat("Sanity Check OFV (Should be ~104):", unsafe_jax_fixeta_fit$objf, "\n")
cat("=========================================\n\n")
"""

ro.r(r_str)

with localconverter(ro.default_converter + pandas2ri.converter):
    r_jax_fix_etaunsafe = ro.r("unsafe_jax_fixeta_fit$objf")
cross_platform_optima_res.iloc[1, 3] = r_jax_fix_etaunsafe[0]
# %%
python_array_to_r(jax_opt_params, "tmp_py_to_r_params")
r_str = f"""
jax_eval_model <- one.cmt %>%
  ini({{
    # Fixed Effects (Raw log scale)
    #tcl <- {jax_opt_params[0]}
    #tka <- {jax_opt_params[1]}
    #tv  <- {jax_opt_params[2]}
    #
    ## Variances: exp(x)^2
    #eta.cl ~ {np.exp(jax_opt_params[5]) ** 2}   # exp(-1.37444297)^2
    #eta.ka ~ {np.exp(jax_opt_params[6]) ** 2}   # exp(-0.46789425)^2
    #eta.v  ~ {np.exp(jax_opt_params[7]) ** 2}   # exp(-2.05951308)^2
    #
    ## Residual Error SDs: exp(x)
    #add.sd   <- {np.exp(jax_opt_params[3])}  # exp(-1.29412099)
    #prop.err <- {np.exp(jax_opt_params[4])}  # exp(-2.01215818)
    
    tcl <- tmp_py_to_r_params[0+1]
    tka <- tmp_py_to_r_params[1+1]
    tv  <- tmp_py_to_r_params[2+1]
    eta.cl ~ exp(tmp_py_to_r_params[5+1])**2  
    eta.ka ~ exp(tmp_py_to_r_params[6+1])**2   
    eta.v  ~ exp(tmp_py_to_r_params[7+1])**2
    add.sd   <- exp(tmp_py_to_r_params[3+1]) 
    prop.err <- exp(tmp_py_to_r_params[4+1])
  }})

jax_test_fit <- nlmixr2(
  jax_eval_model,
  data = theo_sd, # Replace with your dataset variable
  est = "focei",
  control = foceiControl(maxOuterIterations = 0,
  maxInnerIterations = 0,
    etaMat = as.matrix(fixed_r_bi_safe[,c(2, 3, 4)]),
  print = 1)
)


cat("\n=========================================\n")
cat("nlmixr2 evaluating JAX OFV:", jax_test_fit$objf, "\n")
cat("=========================================\n")
"""

ro.r(r_str)
with localconverter(ro.default_converter + pandas2ri.converter):
    r_jax = ro.r("jax_test_fit$objf")
cross_platform_optima_res.iloc[0, 3] = r_jax[0]
# %%
python_array_to_r(r_opt_params_focei, "tmp_py_to_r_params")
r_str = f"""
nlmixr2_eval_model <- one.cmt %>%
  ini({{
    # Fixed Effects (Raw log scale)
    #tcl <- {r_opt_params_focei[0]}
    #tka <- {r_opt_params_focei[1]}
    #tv  <- {r_opt_params_focei[2]}
    #
    ## Variances: exp(x)^2
    #eta.cl ~ {np.exp(r_opt_params_focei[5]) ** 2}   # exp(-1.37444297)^2
    #eta.ka ~ {np.exp(r_opt_params_focei[6]) ** 2}   # exp(-0.46789425)^2
    #eta.v  ~ {np.exp(r_opt_params_focei[7]) ** 2}   # exp(-2.05951308)^2
    #
    ## Residual Error SDs: exp(x)
    #add.sd   <- {np.exp(r_opt_params_focei[3])}  # exp(-1.29412099)
    #prop.err <- {np.exp(r_opt_params_focei[4])}  # exp(-2.01215818)
    
    tcl <- tmp_py_to_r_params[0+1]
    tka <- tmp_py_to_r_params[1+1]
    tv  <- tmp_py_to_r_params[2+1]
    eta.cl ~ exp(tmp_py_to_r_params[5+1])**2  
    eta.ka ~ exp(tmp_py_to_r_params[6+1])**2   
    eta.v  ~ exp(tmp_py_to_r_params[7+1])**2
    add.sd   <- exp(tmp_py_to_r_params[3+1]) 
    prop.err <- exp(tmp_py_to_r_params[4+1])
  }})

sanity_fit <- nlmixr2(
  nlmixr2_eval_model,
  data = theo_df, # Replace with your dataset variable
  est = "focei",
  control = foceiControl(maxOuterIterations = 0,
  maxInnerIterations = 0,
    etaMat = as.matrix(fit$eta[,c(2, 3, 4)]),
  print = 1)
)

cat("\n=========================================\n")
cat("Sanity Check OFV (Should be ~104):", sanity_fit$objf, "\n")
cat("=========================================\n\n")
"""

ro.r(r_str)

with localconverter(ro.default_converter + pandas2ri.converter):
    r_r = ro.r("sanity_fit$objf")
cross_platform_optima_res.iloc[2, 3] = r_r[0]
# %%
cross_platform_optima_res = cross_platform_optima_res.round(4).copy()

# %%
write_csv_if_not_exists(
    cross_platform_optima_res, f"pub_archive/theoph_cross_platform_eval_{eval_name}.csv"
)
write_md_if_not_exists(
    cross_platform_optima_res, f"pub_archive/theoph_cross_platform_eval_{eval_name}.md"
)
write_tex_if_not_exists(
    cross_platform_optima_res, f"pub_archive/theoph_cross_platform_eval_{eval_name}.tex"
)
# %%


def generate_py_plot_df(mod, origin_name):
    all_pred_df = []
    pred_df = pd.concat(mod.fit_result_.pred_df).copy()
    plot_df = pred_df.copy()
    plot_df["DV"] = plot_df["DV"]
    plot_df["indiv_pred_DV__IPRED"] = plot_df["indiv_pred_DV__IPRED"].fillna(
        plot_df["indiv_pred_DV_alt__IPRED"]
    )
    plot_df["pop_pred_DV__PRED"] = plot_df["pop_pred_DV__PRED"].fillna(
        plot_df["pop_pred_DV_alt__PRED"]
    )
    plot_df["conditional_pred_DV__CPRED"] = plot_df[
        "conditional_pred_DV__CPRED"
    ].fillna(plot_df["conditional_pred_DV_alt__CPRED"])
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


plot_df_safe = generate_py_plot_df(me_mod_focei_omegadiag, "NiceODE-Jax Safe")
plot_df_unsafe = generate_py_plot_df(
    me_mod_focei_omegadiag_unsafe, "NiceODE-Jax Unsafe"
)
# %%
all_pred_df = []
pred_df = pd.concat(me_mod_focei_omegadiag.fit_result_.pred_df).copy()
plot_df = pred_df.copy()
plot_df["DV"] = plot_df["DV"].fillna(plot_df["DV_alt"])
plot_df["indiv_pred_DV__IPRED"] = plot_df["indiv_pred_DV__IPRED"].fillna(
    plot_df["indiv_pred_DV_alt__IPRED"]
)
plot_df["pop_pred_DV__PRED"] = plot_df["pop_pred_DV__PRED"].fillna(
    plot_df["pop_pred_DV_alt__PRED"]
)
plot_df["conditional_pred_DV__CPRED"] = plot_df["conditional_pred_DV__CPRED"].fillna(
    plot_df["conditional_pred_DV_alt__CPRED"]
)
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
plot_df["origin"] = "Jax"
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
# %%
import seaborn as sns
import matplotlib.pyplot as plt

with localconverter(ro.default_converter + pandas2ri.converter):
    r_pred_df = ro.conversion.rpy2py(ro.r["fit"])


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
] = r_pred_df[["IPRED", "IWRES", "PRED", "CWRES", "CPRED", "CRES"]]
r_plot_df = _pred_df[cat_keep_cols]
r_plot_df["origin"] = "R"
combined_plot = pd.concat([plot_df, r_plot_df])

# %%

from eval_utils import (
    compare_framework_preds_3panel,
    compare_dv_vs_preds_3panel,
    compare_residual_statistics,
    compare_dv_vs_preds_3panel_greyscale,
)

# %%
plot_df_safe["origin"] = plot_df_safe["origin"] + " FOCE-I"
plot_df_unsafe["origin"] = plot_df_unsafe["origin"] + " FOCE-I"
r_plot_df["origin"] = "nlmixr2-R FOCE-I"
# %%
compare_framework_preds_3panel(
    py_df=plot_df_safe,
    r_dfs=[
        plot_df_unsafe,
        r_plot_df,
    ],
    x="IPRED",
    y="IWRES",
    eval_name=eval_name,
    textwrap_kwargs={"width": 18},
    write_path_prefix="pub_archive",
)

compare_framework_preds_3panel(
    py_df=plot_df_safe,
    r_dfs=[
        plot_df_unsafe,
        r_plot_df,
    ],
    x="CPRED",
    y="CWRES",
    eval_name=eval_name,
    textwrap_kwargs={"width": 18},
    write_path_prefix="pub_archive",
)
# %%
compare_dv_vs_preds_3panel(
    py_df=plot_df_safe, r_df=r_plot_df, write_path_prefix="pub_archive"
)
compare_dv_vs_preds_3panel(
    py_df=plot_df_unsafe, r_df=r_plot_df, write_path_prefix="pub_archive"
)

compare_dv_vs_preds_3panel_greyscale(
    py_df=plot_df_safe, r_df=r_plot_df, write_path_prefix="pub_archive"
)
compare_dv_vs_preds_3panel_greyscale(
    py_df=plot_df_unsafe, r_df=r_plot_df, write_path_prefix="pub_archive"
)
# %%

df_cres_stats = compare_residual_statistics(
    plot_df_safe, r_df=r_plot_df, res_type="CRES"
)
df_cwres_stats = compare_residual_statistics(
    plot_df_safe, r_df=r_plot_df, res_type="CWRES"
)
df_iwres_stats = compare_residual_statistics(
    plot_df_safe, r_df=r_plot_df, res_type="IWRES"
)

res_stats = pd.concat([df_cres_stats, df_cwres_stats, df_iwres_stats])
write_csv_if_not_exists(res_stats, "pub_archive/theoph_residual_stats.csv")
write_md_if_not_exists(res_stats, "pub_archive/theoph_residual_stats.md")
write_tex_if_not_exists(res_stats, "pub_archive/theoph_residual_stats.tex")
# %%
