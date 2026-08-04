import numpy as np
import jax.numpy as jnp
import jax
from functools import partial
import numdifftools as nd
import optax
import finitediffx as fdx
import warnings
import jaxopt
from copy import deepcopy
import optimistix as optx
from optimistix import minimise as optx_minimize
from typing import TypedDict


@jax.jit
def run_chunk(init_carry, num_steps, solver):
  
  def optimization_step(carry, _):
    params, solver_state = carry
    # This update will set state.done=True when it finishes
    new_params, new_solver_state = solver.update(params, state=solver_state)
    new_carry = (new_params, new_solver_state)
    history_slice = {'error': new_solver_state.error, 'iter_num': new_solver_state.iter_num, 'state':new_solver_state}
    return new_carry, history_slice

  (final_carry, history_chunk) = jax.lax.scan(
      optimization_step,
      init_carry,
      xs=None,
      length=num_steps
  )
  return final_carry, history_chunk

def run_training_loop(init_params, total_iterations, chunk_size, log_dir, solver,):
  
  
  history_list = []
  # Initialize state
  init_solver_state = solver.init_state(init_params)
  current_carry = (init_params, init_solver_state)
  
  # We'll use total_iterations as the *absolute maximum*,
  # but we expect the solver to stop itself earlier.
  num_chunks = total_iterations // chunk_size
  if total_iterations % chunk_size != 0:
    num_chunks += 1
  
  for i in range(num_chunks):
    steps_in_this_chunk = chunk_size
    print(f"--- Running JIT'ted chunk {i+1}/{num_chunks} (for {steps_in_this_chunk} steps) ---")
    
    # 1. Run the compiled chunk
    final_carry, history_chunk = run_chunk(current_carry, steps_in_this_chunk)
    
    # 2. "Dump the log"
    history_list.append(history_chunk)
    
    # 3. "Pick up where we left off"
    current_carry = final_carry
    _final_params, final_state = final_carry
    
    # 4. *** THE NEW STOP CONDITION CHECK ***
    # We must use jax.device_get() to copy the boolean `done`
    # flag from the device (GPU/TPU) back to the host (CPU)
    # so Python can read it for its `if` statement.
    if jax.device_get(final_state.done):
      print(f"\n--- Solver signaled 'done' (e.g., maxiter/tol reached) at iteration {final_state.iter_num}. ---")
      print("--- Stopping main Python loop. ---")
      break
    
    # Also stop if we hit the global maxiter
    if final_state.iter_num >= total_iterations:
        print(f"\n--- Reached global max iterations ({total_iterations}). ---")
        print("--- Stopping main Python loop. ---")
        break


  print("\n--- Main loop finished ---")
  final_params, final_state = current_carry
  return final_params, final_state, history_list


def _predict_jax_jacobian(
    jac_pop_coeff_values, # Differentiable argument: A tuple of JAX arrays
    pop_coeff_for_J_idx,   # Static argument: A tuple of string keys
    pop_coeffs,
    #pop_coeffs_order,
    data_contribution,
    #thetas,
    #theta_data,
    ode_t0_vals,
    #gen_coeff_jit,
    compiled_ivp_solver_arr,
):
    """
    Prediction function refactored for stable nested differentiation.
    It takes coefficient VALUES as the primary differentiable argument and rebuilds
    the dictionary internally from the static keys.
    """
    # Reconstruct the dictionary from the static keys and differentiable values.
    # This keeps the non-differentiable structure separate from the values being traced.
    #jac_pop_coeffs = dict(zip(jac_pop_coeff_keys, jac_pop_coeff_values))

    # The rest of the function proceeds as before.
    #combined_pop_coeffs = {**pop_coeffs, **jac_pop_coeffs}
    #arrays_to_stack = tuple(combined_pop_coeffs[k] for k in pop_coeffs_order)
    #pop_coeffs_work = jnp.stack(arrays_to_stack).flatten()
    #model_coeffs_jit = gen_coeff_jit(
    #    pop_coeffs, thetas, theta_data,
    #)
    pop_coeffs_work = pop_coeffs.at[pop_coeff_for_J_idx].set(jac_pop_coeff_values)
    
    model_coeffs_i = jnp.exp(data_contribution + pop_coeffs_work)# + 1e-6
    #model_coeffs_jit = {i: model_coeffs_jit[i[0]] for i in pop_coeffs_order}
    #model_coeffs_jit_a = jnp.vstack([model_coeffs_jit[i] for i in model_coeffs_jit]).T
    
    # --- DEBUGGING ---
    # Print the shapes and dtypes of the arguments going into the solver.
    # The label is important for finding the output in the console.
    #jax.debug.print("--- Jacobian's diffeqsolve input ---")
    #jax.debug.print("y0 shape: {x}", x=ode_t0_vals.shape)
    #jax.debug.print("args (model_coeffs_i) shape: {x}", x=model_coeffs_i.shape)
    # --- END DEBUGGING ---
    
    
    _full_preds, pred_y = compiled_ivp_solver_arr(
        ode_t0_vals,
        model_coeffs_i
    )
    return pred_y

#@partial(jax.jit, static_argnames=(
#    "pop_coeffs_order", "gen_coeff_jit", "compiled_ivp_solver_arr"
#)) #this decorator was from the old function, possibly not relevant to the new one
def _estimate_jacobian_jax(
    jac_pop_coeffs,
    pop_coeffs,
    pop_coeff_for_J_idx,
    ode_t0_vals,
    compiled_ivp_solver_arr,
    data_contribution,
):
    """
    Estimates the Jacobian and stops its gradient for the FO approximation.
    """
    # 1. Use functools.partial to create a clean function of only the
    #    variable we want to differentiate. This does NOT create a leaky closure.
    predict_fn_with_baked_args = partial(
        _predict_jax_jacobian,
        pop_coeff_for_J_idx=pop_coeff_for_J_idx,
        pop_coeffs=pop_coeffs,
        data_contribution=data_contribution,
        ode_t0_vals=ode_t0_vals,
        compiled_ivp_solver_arr=compiled_ivp_solver_arr,
    )

    # 2. Calculate the Jacobian of this simplified function.
    J = jax.jacobian(predict_fn_with_baked_args)(jac_pop_coeffs)

    # 3. Use stop_gradient to ensure no gradients flow back through J.
    #    This achieves the goal of the custom_vjp in a much clearer way.
    return jax.lax.stop_gradient(J)

def _estimate_jacobian_finite_diff(
    jac_pop_coeffs,
    pop_coeffs,
    pop_coeffs_order,
    thetas,
    theta_data,
    ode_t0_vals,
    gen_coeff_jit,
    compiled_ivp_solver_arr,
    data_contribution,
    time_mask_y,
):
    """
    Final, correct version using finite differences and a non-recursive custom_jvp.
    """
    # 1. Define a function that computes the Jacobian using pure_callback.
    def get_jacobian_value(jac_values_tuple):
        pred_shape = (ode_t0_vals.shape[0], time_mask_y.shape[1])
        result_shape_dtype = jax.tree.map(
            lambda x: jax.ShapeDtypeStruct(shape=pred_shape, dtype=x.dtype),
            jac_pop_coeffs
        )

        def get_jacobian_via_numpy(jac_values_tuple_np):
            def func_for_fd(x_vector):
                params_as_tuple = tuple(jnp.array(val) for val in x_vector)
                pred_y = _predict_jax_jacobian(
                    jac_pop_coeff_values=params_as_tuple,
                    jac_pop_coeff_keys=tuple(jac_pop_coeffs.keys()),
                    pop_coeffs=pop_coeffs, pop_coeffs_order=pop_coeffs_order,
                    thetas=thetas, theta_data=theta_data, ode_t0_vals=ode_t0_vals,
                    gen_coeff_jit=gen_coeff_jit, compiled_ivp_solver_arr=compiled_ivp_solver_arr,
                    data_contribution=data_contribution
                )
                return np.array(pred_y.flatten())

            jac_values_np_vector = np.array([v.item() for v in jac_values_tuple_np])
            full_jacobian_matrix_np = nd.Jacobian(func_for_fd)(jac_values_np_vector)
            reshaped_jacobians = tuple(
                col.reshape(pred_shape) for col in full_jacobian_matrix_np.T
            )
            return reshaped_jacobians

        return jax.pure_callback(
            get_jacobian_via_numpy, result_shape_dtype, jac_values_tuple
        )

    # 2. Define the VJP-wrapped function.
    @jax.custom_jvp
    def jacobian_fd_with_fo_grad(jac_values_tuple):
        # The primal is still defined by calling the underlying implementation.
        return get_jacobian_value(jac_values_tuple)

    # 3. Define the JVP rule for this function.
    @jacobian_fd_with_fo_grad.defjvp
    def jacobian_fd_jvp_rule(primals, tangents):
        jac_values_tuple, = primals
        
        # --- THE FIX ---
        # Calculate the primal output by calling the NON-DECORATED logic directly.
        primal_out = get_jacobian_value(jac_values_tuple)

        # For the FO method, the derivative of the Jacobian is zero.
        # The output tangent is a pytree of zeros with the same structure as the output.
        tangent_out = jax.tree.map(jnp.zeros_like, primal_out)
        
        return primal_out, tangent_out

    # 4. Execute the final, fully-defined function.
    jac_values_jax = tuple(jac_pop_coeffs.values())
    # This call will now trigger the corrected JVP rule during the grad trace.
    jacobian_dict = jacobian_fd_with_fo_grad(jac_values_jax)

    return jacobian_dict


def _calculate_per_subject_likelihood_terms(
    J_sub, residuals_sub, time_mask_y_sub, padded_pred_conc_masked_i, sigma2_add, sigma_prop, omega2
):
    """
    Calculates likelihood components for a single subject on dense/padded arrays.

    Args:
      J_sub: Dense Jacobian for one subject. Shape: (max_obs, num_effects)
      residuals_sub: Dense residuals for one subject. Shape: (max_obs,)
      mask_sub: Boolean mask for one subject. Shape: (max_obs,)
      sigma2: Scalar variance of the residual error.
      omegas2: Dense covariance matrix of random effects. Shape: (num_effects, num_effects)
    """
    # Get the maximum number of observations for padding purposes.
    max_obs = J_sub.shape[0]

    # Construct the dense covariance matrix V_i for this subject.
    # The padded sections will contain garbage values, but we will fix this.
    R_i_diag_vector = (sigma_prop * padded_pred_conc_masked_i) ** 2 + sigma2_add
    R_i_dense = jnp.diag(R_i_diag_vector)
    V_i_dense = R_i_dense + J_sub @ omega2 @ J_sub.T
    neg2ll_scaler_i = jnp.sum(jnp.where(time_mask_y_sub, jnp.log(2 * jnp.pi), 0.0))

    # To handle the variable number of observations, we create a "masked" V_i.
    # Where the mask is False (i.e., for padded data), we want V_i to be
    # the identity matrix. This ensures that its log-determinant is 0
    # and it doesn't affect the Cholesky solve for the valid data.
    identity_matrix = jnp.eye(max_obs)
    
    # Create a 2D mask for the matrix from the 1D time mask
    # This is True where both the row and column correspond to real observations.
    mask_2d = time_mask_y_sub[:, None] & time_mask_y_sub[None, :]

    V_i_masked = jnp.where(mask_2d, V_i_dense, identity_matrix)

    # Now perform the Cholesky decomposition on the stabilized, dense matrix.
    # We add a small "jitter" for numerical stability, preventing errors
    # if the matrix is not perfectly positive definite.
    jitter = 1e-6
    L_i, lower = jax.scipy.linalg.cho_factor(V_i_masked + identity_matrix * jitter, lower=True)

    # The log-determinant is now correctly calculated on the dense matrix.
    # The identity part contributes log(1) = 0 to the sum.
    log_det_Vi = 2 * jnp.sum(jnp.log(jnp.diag(L_i)))

    # Use the Cholesky factor to solve V_i * x = residuals_sub.
    # Since residuals_sub is already masked with zeros in the padded section,
    # this solve will produce the correct result for the valid data.
    V_inv_residuals_i = jax.scipy.linalg.cho_solve((L_i, lower), residuals_sub)

    # Calculate the quadratic form: residuals.T @ V_inv @ residuals
    quadratic_term_i = residuals_sub.T @ V_inv_residuals_i

    return log_det_Vi, quadratic_term_i, neg2ll_scaler_i

#@jax.jit
def outer_neg2ll_chol_jit(
    J,           # Shape: (n_subjects, max_obs, n_effects)
    masked_residuals,  # Shape: (n_subjects, max_obs)
    pred_y_masked,
    time_mask_y,              # Shape: (n_subjects, max_obs)
    sigma2_add,
    sigma_prop,
    # Shape: scalar
    omega2,           # Shape: (n_effects, n_effects)
    num_total_obs,     # Static integer: total number of actual observations
    use_surrogate_neg2ll,
    **kwargs,
):
    """
    Calculates the negative 2 log-likelihood using a batched Cholesky decomposition.
    """
    # Vmap the per-subject function over the subjects axis (axis 0).
    # `in_axes` tells vmap how to handle each argument:
    #   0: Map over the first axis of J_dense, masked_residuals, and mask.
    #   None: Do not map over sigma2 and omegas2; broadcast them to every call.
    vmapped_calculator = jax.vmap(
        _calculate_per_subject_likelihood_terms, in_axes=(0, 0, 0, 0, None, None, None)
    )

    # Run the vmapped function. It returns two arrays, one for each value returned
    # by the helper function.
    all_log_dets, all_quadratic_terms, all_neg2ll_scaler = vmapped_calculator(
        J, masked_residuals, time_mask_y, pred_y_masked,
        sigma2_add, sigma_prop, omega2
    )

    # Aggregate the results from all subjects using jnp.sum
    #total_log_det = jnp.sum(all_log_dets)
    #total_quadratic = jnp.sum(all_quadratic_terms)
    neg2ll_scaler = num_total_obs * jnp.log(2 * jnp.pi)
#     jax.debug.print("""Final Outer Loss
# total_log_det:
# {total_log_det}

# total_quadratic:
# {total_quadratic}

#                     """,total_log_det = total_log_det,
# total_quadratic = total_quadratic,)
    surrogate_loss_i = all_log_dets + all_quadratic_terms
    surrogate_outer_loss = jnp.sum(surrogate_loss_i)
    #surrogate_outer_loss = total_log_det + total_quadratic
    
    neg2ll_outer_loss_i = surrogate_loss_i + all_neg2ll_scaler
    neg2ll_outer_loss = jnp.sum(neg2ll_outer_loss_i)
    # Final likelihood calculation
    if use_surrogate_neg2ll:
        #calculate surrogate neg2ll
        outer_loss = surrogate_outer_loss
    else:
        #calculate neg2ll
        outer_loss = neg2ll_outer_loss
    LP_placeholder_vector = jnp.zeros_like(all_log_dets)
    return ({'outer_loss': outer_loss, 'outer_neg2ll':neg2ll_outer_loss},
            {'surrogate_loss_i':surrogate_loss_i,
             'neg2ll_loss_i':neg2ll_outer_loss_i,
             'LB_log_det_term_i':all_log_dets,
             'LB_quadratic_term_i':all_quadratic_terms,
             'LP_log_det_omega2_i':LP_placeholder_vector,
             'LP_prior_penalty_i':LP_placeholder_vector,
             'LP_loss_data_i':LP_placeholder_vector,
             'LP_curvature_penalty_i':LP_placeholder_vector,
             'scaler_term_i':all_neg2ll_scaler, 
             })

def surrogate_neg2_ll_chol_jit(
    J_dense,           # Shape: (n_subjects, max_obs, n_effects)
    masked_residuals,  # Shape: (n_subjects, max_obs)
    mask,              # Shape: (n_subjects, max_obs)
    sigma2,            # Shape: scalar
    omegas2,           # Shape: (n_effects, n_effects)
    num_total_obs,     # Static integer: total number of actual observations
):
    """
    Calculates the negative 2 log-likelihood using a batched Cholesky decomposition.
    """
    # Vmap the per-subject function over the subjects axis (axis 0).
    # `in_axes` tells vmap how to handle each argument:
    #   0: Map over the first axis of J_dense, masked_residuals, and mask.
    #   None: Do not map over sigma2 and omegas2; broadcast them to every call.
    vmapped_calculator = jax.vmap(
        _calculate_per_subject_likelihood_terms, in_axes=(0, 0, 0, None, None)
    )

    # Run the vmapped function. It returns two arrays, one for each value returned
    # by the helper function.
    all_log_dets, all_quadratic_terms = vmapped_calculator(
        J_dense, masked_residuals, mask, sigma2, omegas2
    )

    # Aggregate the results from all subjects using jnp.sum
    total_log_det = jnp.sum(all_log_dets)
    total_quadratic = jnp.sum(all_quadratic_terms)

    # Final likelihood calculation
    neg2_ll = total_log_det + total_quadratic

    return neg2_ll


def estimate_ebes_jax(
    padded_J, padded_residuals, time_mask, omegas2, sigma2, **kwargs
):
    """
    Calculates the Empirical Bayes Estimates (EBEs) for all subjects in parallel.

    Args:
        padded_J: Padded Jacobian matrix.
                  Shape: (n_individuals, max_obs, n_random_effects)
        padded_residuals: Padded residuals.
                          Shape: (n_individuals, max_obs)
        time_mask: Boolean mask indicating valid (not padded) observations.
                   Shape: (n_individuals, max_obs)
        omegas2: Covariance matrix of the random effects (shared).
                 Shape: (n_random_effects, n_random_effects)
        sigma2: Variance of the residual error (shared).
                Shape: scalar

    Returns:
        b_i_approx: The estimated EBEs for each individual.
                    Shape: (n_individuals, n_random_effects)
    """

    # 1. Pre-calculate the inverse of omega^2 once (it's shared across all subjects)
    # Using the pseudo-inverse (pinv) is more numerically stable than inv.
    omega_inv = jnp.linalg.pinv(omegas2)

    # 2. Define the estimation function for a SINGLE individual
    def _calculate_single_b_i(J_sub, residuals_sub, mask_sub):
        """Performs the EBE calculation for one subject."""
        # Zero out the padded values to exclude them from calculations
        J_masked = jnp.where(mask_sub[:, None], J_sub, 0)
        residuals_masked = jnp.where(mask_sub, residuals_sub, 0)

        # A = J'J + sigma^2 * Omega^-1
        A = J_masked.T @ J_masked + sigma2 * omega_inv
        # rhs = J' * residuals
        rhs = J_masked.T @ residuals_masked

        # Solve for b_i: A * b_i = rhs
        b_i = jnp.linalg.solve(A, rhs)
        return b_i

    # 3. Use jax.vmap to apply the single-subject function to all subjects
    # The in_axes argument tells vmap to map over the first axis of the
    # padded arrays and the mask.
    b_i_approx = jax.vmap(
        _calculate_single_b_i, in_axes=(0, 0, 0)
    )(padded_J, padded_residuals, time_mask)

    return b_i_approx

def estimate_ebes_jax_vectorized(
    padded_J: jnp.ndarray,
    padded_residuals: jnp.ndarray,
    time_mask: jnp.ndarray,
    omegas2: jnp.ndarray,
    sigma2: float,
    jitter: float = 1e-6,
) -> jnp.ndarray:
    """
    Calculates Empirical Bayes Estimates (EBEs) in a fully vectorized way.

    Args:
        padded_J: Padded Jacobian matrix.
                  Shape: (n_individuals, max_obs, n_random_effects)
        padded_residuals: Padded residuals.
                          Shape: (n_individuals, max_obs)
        time_mask: Boolean mask indicating valid observations.
                   Shape: (n_individuals, max_obs)
        omegas2: Covariance matrix of the random effects.
                 Shape: (n_random_effects, n_random_effects)
        sigma2: Variance of the residual error.
                Shape: scalar
        jitter: Small value added to the diagonal of omega for numerical stability.

    Returns:
        The estimated EBEs for each individual.
        Shape: (n_individuals, n_random_effects)
    """
    n_effects = omegas2.shape[-1]

    # 1. Calculate the inverse of omega^2 using Cholesky decomposition.
    # This is more numerically stable than a direct inverse.
    # Add jitter to the diagonal to ensure the matrix is positive-definite.
    omega_stable = omegas2 + jnp.eye(n_effects) * jitter
    C, low = jax.scipy.linalg.cho_factor(omega_stable, lower=True)
    omega_inv = jax.scipy.linalg.cho_solve((C, low), jnp.eye(n_effects))

    # 2. Mask the padded values in the batched inputs.
    # `jnp.where` is vectorized by default. `[:, :, None]` broadcasts the mask
    # correctly over the last dimension of the Jacobian.
    J_masked = jnp.where(time_mask[:, :, None], padded_J, 0.0)
    residuals_masked = jnp.where(time_mask, padded_residuals, 0.0)

    # 3. Calculate the left-hand side (A) and right-hand side (rhs)
    #    for all subjects at once using batched matrix multiplication.

    # Transpose the last two dimensions of J_masked for matmul.
    # Shape becomes (n_individuals, n_random_effects, max_obs).
    J_masked_T = jnp.swapaxes(J_masked, -1, -2)

    # Batched matrix-matrix multiplication: (B, N, M) @ (B, M, N) -> (B, N, N)
    A_J = J_masked_T @ J_masked

    # Batched matrix-vector multiplication: (B, N, M) @ (B, M, 1) -> (B, N, 1)
    # We add a dimension to the residuals and squeeze it out after.
    rhs = (J_masked_T @ residuals_masked[..., None]).squeeze(axis=-1)

    # 4. Construct the full A matrix for the linear system.
    # The (sigma2 * omega_inv) term is automatically broadcast across the
    # batch dimension of A_J.
    A = A_J + sigma2 * omega_inv

    # 5. Solve the batched linear system A * b_i = rhs.
    # `jnp.linalg.solve` automatically maps over the leading batch dimension.
    b_i_approx = jnp.linalg.solve(A, rhs)

    return b_i_approx


def _jittable_param_unpack(opt_params, #parameters being optmized by something like scipy's minimize
                            
                            
                            theta_update_to_indices,
                            theta_update_from_indices,
                            theta_total_len,

                            params_idx,
                            
                            optimize_sigma_on_log_scale,
                            optimize_omega_on_log_scale,
                            optimize_sigma_on_softplus_scale,
                            optimize_omega_on_softplus_scale,
                            softplus_sigma_stability_floor,
                            softplus_omega_stability_floor,
                            
                            sigma2_add_extreme_lower_clip,
                            sigma2_add_extreme_upper_clip,
                            sigma_prop_extreme_lower_clip,
                            sigma_prop_extreme_upper_clip,
                            padded_y_len,
                            omega2_extreme_lower_clip,
                            omega2_extreme_upper_clip,
                            
                            use_additive_sigma, 
                            use_proportional_sigma,
                            
                            fixed_params = None,
                            opt_params_combined_params_idx = None, 
                            fixed_params_combined_params_idx = None,
                            total_n_params = None,
                            init_params_for_scaling = None,

                            use_full_omega = None, 
                            omega_lower_chol_idx = None,
                            omega_diag_size = None,

                            scaling_factor = None,
                            
                            ):
    
    #pop_coeffs_for_J_idx = [pop_coeff_cols[i] for i in pop_coeff_cols if i[0] in [i[0][0] for i in omega_diag_cols]]
    
    combined_params = jnp.zeros(total_n_params)
    
    #combined_params[opt_params_combined_params_idx] = opt_params
    combined_params = combined_params.at[opt_params_combined_params_idx].set(opt_params)
    #combined_params[fixed_params_combined_params_idx] = fixed_params
    combined_params = combined_params.at[fixed_params_combined_params_idx].set(fixed_params)
    params = (combined_params * scaling_factor) + init_params_for_scaling

    #unpack pop coeffs
    pop_coeffs = params[params_idx.pop[0]:params_idx.pop[-1]]
    
    #unpack sigma for each ODE, assume opt on log scale
    if use_additive_sigma:
        sigma_add = params[params_idx.sigma_add]
        if optimize_sigma_on_log_scale:
            #presently passed in as sd
            sigma2_add = jnp.exp(sigma_add)**2
        elif optimize_sigma_on_softplus_scale:
            #passed in as variance
            sigma2_add = jax.nn.softplus(sigma_add) + softplus_sigma_stability_floor
            
        sigma2_add = jnp.clip(sigma2_add, sigma2_add_extreme_lower_clip, sigma2_add_extreme_upper_clip)
        use_full_sigma_add = False
        if use_full_sigma_add:
            #this is not correct when sigma2_add is already an array (that is, when there are multiple odes)
            sigma2_add = jnp.diag(jnp.repeat(sigma2_add, padded_y_len))
        else:
            #has shape (n_ode), intended to be unpacked for each ode to estimate the loss for each ode
            sigma2_add = sigma2_add
    else:
        sigma2_add = jnp.repeat(1e-6, len(params_idx.sigma_prop))
        
        
        
    
    
    #for now sigma_prop will not be optimizable, but this is a placeholder for when it is
    #importantly, sigma_prop is passed out as an SD, while sigma_add is passed out as sigma2_add (variance)
    if use_proportional_sigma:
        sigma_prop = params[params_idx.sigma_prop]
        if optimize_sigma_on_log_scale:
            #presently passed in as sd
            sigma_prop = jnp.exp(sigma_prop)
        elif optimize_sigma_on_softplus_scale:
            #passed in as SD
            sigma_prop = jax.nn.softplus(sigma_prop) + softplus_sigma_stability_floor
    else:
        sigma_prop = jnp.repeat(0.0, sigma2_add.shape[-1])
        sigma_prop_extreme_lower_clip = 0.0
        
    sigma_prop = jnp.clip(sigma_prop, sigma_prop_extreme_lower_clip, sigma_prop_extreme_upper_clip)
    
    use_full_sigma_prop = False
    if use_full_sigma_prop:
        sigma_prop = jnp.diag(jnp.repeat(sigma_prop, padded_y_len))
    else:
        sigma_prop = sigma_prop
    
    #unpack omega, assume opt on log scale
    omega = params[params_idx.omega[0]:params_idx.omega[-1]]

    if use_full_omega:
        rows, cols = omega_lower_chol_idx
        omega_lchol = jnp.zeros((omega_diag_size, omega_diag_size), dtype = np.float64)
        omega_lchol = omega_lchol.at[rows, cols].set(omega)
        omegas_diag = jnp.diag(omega_lchol)
        if optimize_omega_on_log_scale:
            omegas_diag = jnp.exp(omegas_diag)
        elif optimize_omega_on_softplus_scale:
            omegas_diag = jax.nn.softplus(omegas_diag) + softplus_omega_stability_floor
        
        omegas_diag_max = jnp.sqrt(omega2_extreme_upper_clip)
        omegas_diag_min = jnp.sqrt(omega2_extreme_lower_clip)
        omega_lchol_max = omegas_diag_max
        omega_lchol_min = - omega_lchol_max
        omega_lchol = jnp.clip(omega_lchol, omega_lchol_min, omega_lchol_max)
        omegas_diag = jnp.clip(omegas_diag, omegas_diag_min, omegas_diag_max)
        
        omega_lchol = omega_lchol.at[jnp.diag_indices_from(omega_lchol)].set(omegas_diag)
        
        omega2 = omega_lchol @ omega_lchol.T
    else:
        if optimize_omega_on_log_scale:
            omega = jnp.exp(omega)
        elif optimize_omega_on_softplus_scale:
            omega = jax.nn.softplus(omega) + softplus_omega_stability_floor
        omega2 = omega**2
        omega2 = jnp.clip(omega2, omega2_extreme_lower_clip, omega2_extreme_upper_clip)  
        omega2 = jnp.diag(omega2)
    
       
    
    #unpack theta
    theta = params[params_idx.theta[0]:params_idx.theta[-1]]
    thetas_work = jnp.zeros(theta_total_len)
    thetas_work = thetas_work.at[theta_update_to_indices].set(theta[theta_update_from_indices])
    
    dynamic_loss_kwargs = {
        'pop_coeff':pop_coeffs, 
        'sigma2_add':sigma2_add,
        'sigma_prop':sigma_prop, 
        'omega2':omega2, 
        'theta':thetas_work, 
        "raw_incoming_optimizer_vals":opt_params
        
    } 

    return dynamic_loss_kwargs

def predict_with_params(pop_coeff, 
    sigma2_add,
    sigma_prop, 
    omega2, 
    theta, 
    theta_data,
    padded_y,
    unpadded_y_len,
    time_mask_y,
    time_mask_J,
    compiled_augdyn_ivp_solver_arr,
    compiled_augdyn_ivp_solver_novmap_arr,
    compiled_2ndorder_augdyn_ivp_solver_arr,
    compiled_2ndorder_augdyn_ivp_solver_novmap_arr,
    compiled_ivp_solver_arr,
    compiled_ivp_solver_novmap_arr,
    ode_t0_vals, 
    pop_coeff_for_J_idx,
    use_surrogate_neg2ll,
    b_i, 
    raw_incoming_optimizer_vals, 
    use_additive_sigma, 
    use_proportional_sigma,
    internal_chain,
    dose_mass,
    n_ode,
    subject_ode_active_status,
    **kwargs):

    n_subjects = time_mask_y[0].shape[0]
    n_coeffs = pop_coeff.shape[0]
    n_subject_level_eff = pop_coeff_for_J_idx.shape[0]
    
    if theta.shape[0] == 0:
        data_contribution = jnp.zeros((n_subjects, n_ode, n_coeffs))
    else:
        data_contribution = theta @ theta_data
    
    if b_i is None:
        b_i = jnp.zeros((n_subjects, n_subject_level_eff))
        
    b_i_work = jnp.zeros((n_subjects, n_ode, n_coeffs))
    b_i_work = b_i_work.at[:,:,pop_coeff_for_J_idx].set(b_i[:, None, :])
    subject_coeff = b_i_work + pop_coeff
    log_model_coeffs_i = data_contribution + subject_coeff
    solver_coeffs = prepare_log_coeffs_for_solver(log_coeffs=log_model_coeffs_i,
                                  internal_chain=False)
    padded_pred_y = []
    preds_out = []
    full_padded_pred_y = []
    
    for ode_idx in range(n_ode):
        ode_i_ode_t0_vals = ode_t0_vals[ode_idx]
        ode_i_solver_coeffs = solver_coeffs[:, ode_idx, :]
        ode_i_dose_mass = dose_mass[ode_idx]
        ode_i_time_mask_y = time_mask_y[ode_idx]
        ode_i_subject_active_status = subject_ode_active_status[:, ode_idx].astype(np.bool)
        ode_i_compiled_ivp_solver_arr = compiled_ivp_solver_arr[ode_idx]
        ode_i_padded_full_preds, ode_i_padded_pred_y = ode_i_compiled_ivp_solver_arr(ode_i_ode_t0_vals,
            ode_i_solver_coeffs,
            ode_i_dose_mass)
        ode_i_preds_out = ode_i_padded_pred_y[ode_i_time_mask_y]
        padded_pred_y.append(ode_i_padded_pred_y)
        full_padded_pred_y.append(ode_i_padded_full_preds)
        preds_out.append(ode_i_preds_out)
    internal_chain = False
    if internal_chain:
        true_scale_coeffs = jnp.exp(log_model_coeffs_i)
    else:
        true_scale_coeffs = solver_coeffs
    
    return preds_out, (padded_pred_y, time_mask_y, full_padded_pred_y), {'log_scale':log_model_coeffs_i, 'true_scale':true_scale_coeffs}
    
    
    

def create_jax_objective(
                         unpacker_static_kwargs, 
                         loss_static_kwargs,
                         jittable_loss, 
                         return_bundle_during_fit = False,
                         jit_returns = True,
                         
                         ):
    initial_loss_surrogate_status = deepcopy(loss_static_kwargs["use_surrogate_neg2ll"])
    initialized_loss = jittable_loss() 
    grad_is_fdx = initialized_loss.grad_is_fdx
    jittable_loss_fn = initialized_loss.loss_fn
    _grad ,_value_and_grad = initialized_loss.grad_method()       
    
    #the predict version of this will be called post fit to generate the fitted set of b_i, the neg2ll for reporting/model comparison, and a set of "fit preds"
    loss_static_kwargs["use_surrogate_neg2ll"] = False

    loss_static_kwargs["use_surrogate_neg2ll"] = initial_loss_surrogate_status
    
    ObjectiveArgs = TypedDict('ObjectiveArgs', {'unpacker_kwargs': dict, 'loss_kwargs': dict})
    if return_bundle_during_fit:
        def _jax_objective_function(opt_params, args:ObjectiveArgs = None):
            
            unpacker_kwargs = unpacker_static_kwargs.copy()
            loss_kwargs = loss_static_kwargs.copy()
            if args:
                unpacker_kwargs.update(args['unpacker_kwargs'])
                loss_kwargs.update(args['loss_kwargs'])
                
            dynamic_loss_kwargs = _jittable_param_unpack(opt_params=opt_params,
                                                              **unpacker_kwargs
                                                                            )
            
            #jittable_loss_p = partial(jittable_loss, **static_loss_kwargs)
            loss, loss_bundle = jittable_loss_fn(
                    **dynamic_loss_kwargs, 
                    **loss_kwargs,
                )
            
            return loss, loss_bundle
    
    else:
        def _jax_objective_function(opt_params, args:ObjectiveArgs = None):
            unpacker_kwargs = unpacker_static_kwargs.copy()
            loss_kwargs = loss_static_kwargs.copy()
            if args:
                unpacker_kwargs.update(args['unpacker_kwargs'])
                loss_kwargs.update(args['loss_kwargs'])
                
            dynamic_loss_kwargs = _jittable_param_unpack(opt_params=opt_params,
                                                              **unpacker_kwargs
                                                                            )
            
            #jittable_loss_p = partial(jittable_loss, **static_loss_kwargs)
            loss, loss_bundle = jittable_loss_fn(
                    **dynamic_loss_kwargs, 
                    **loss_kwargs,
                )
            
            return loss
    
    
    
    def _jax_objective_function_predict(opt_params, args:ObjectiveArgs = None):
        
        unpacker_kwargs = unpacker_static_kwargs.copy()
        loss_kwargs = loss_static_kwargs.copy()
        if args:
            unpacker_kwargs.update(args['unpacker_kwargs'])
            loss_kwargs.update(args['loss_kwargs'])
            
        dynamic_loss_kwargs = _jittable_param_unpack(opt_params=opt_params,
                                                            **unpacker_kwargs
                                                                        )
        
        #jittable_loss_p = partial(jittable_loss, **static_loss_kwargs)
        loss, loss_bundle = jittable_loss_fn(
                **dynamic_loss_kwargs, 
                **loss_kwargs,
            )
        
        return (loss, loss_bundle)
    
    def jittable_param_unpack(opt_params, args:ObjectiveArgs = None):
        
        unpacker_kwargs = unpacker_static_kwargs.copy()
        if args:
            unpacker_kwargs.update(args['unpacker_kwargs'])

        dynamic_loss_kwargs = _jittable_param_unpack(opt_params=opt_params,
                                                            **unpacker_kwargs
                                                                        )
        
        return dynamic_loss_kwargs
        

    
    if jit_returns:
        fit_obj = jax.jit(_jax_objective_function)
        predict_objective = jax.jit(_jax_objective_function_predict)
        if return_bundle_during_fit:
            _grad = partial(_grad, has_aux = True) if _grad is not None else None
            _value_and_grad = partial(_value_and_grad, has_aux = True) if _grad is not None else None
        if grad_is_fdx:
            fit_grad = _grad(fit_obj) if _grad is not None else None
            fit_obj_and_grad = _value_and_grad(fit_obj) if _grad is not None else None
        else:
            fit_grad = jax.jit(_grad(fit_obj)) if _grad is not None else None
            fit_obj_and_grad = jax.jit(_value_and_grad(fit_obj)) if _grad is not None else None
        predict_unpack = jax.jit(jittable_param_unpack)
        
    else:
        if return_bundle_during_fit:
            _grad = partial(_grad, has_aux = True) if _grad is not None else None
            _value_and_grad = partial(_value_and_grad, has_aux = True) if _grad is not None else None
        fit_obj = _jax_objective_function
        fit_grad = _grad(fit_obj) if _grad is not None else None
        fit_obj_and_grad = _value_and_grad(fit_obj) if _grad is not None else None
        predict_objective = _jax_objective_function_predict

        
        
        predict_unpack = jittable_param_unpack
    return (fit_obj, fit_grad, fit_obj_and_grad), (predict_objective, predict_unpack)
    #return _jax_objective_function, _jax_objective_function_predict

#@partial(jax.jit, static_argnames = (
#                                    "compiled_ivp_solver_arr",
#
# ))
def create_aug_dynamics_ode(diffrax_ode,  ):
    
    def aug_dynamics_ode(t, aug_y, args):
        y, S = aug_y 
        j_args = args
        
        j_ode = lambda y_in, j_args_in: diffrax_ode(t, y_in, j_args_in)
            
        
        jac_f_wrt_y = jax.jacobian(j_ode, argnums=0)(y, j_args)
        jac_f_wrt_p = jax.jacobian(j_ode, argnums=1)(y, j_args)

        
        dydt = diffrax_ode(t, y, args)
        
        dSdt = jac_f_wrt_y @ S + jac_f_wrt_p 

        return (dydt, dSdt)
    
    return aug_dynamics_ode


def estimate_b_i_vmapped_fdx(
    initial_b_i_batch,
    padded_y_batch,
    data_contribution_batch,
    ode_t0_vals_batch,
    time_mask_y_batch,
    pop_coeff,
    sigma2,
    omega2,
    n_random_effects,
    compiled_ivp_solver,
    compiled_augdyn_ivp_solver,
    pop_coeff_w_bi_idx,
    use_surrogate_neg2ll,
    **kwargs,  # Absorb unused kwargs
):
    """Estimates b_i for all subjects by vmapping the custom VJP function."""
    print('Compiling `estimate_b_i_vmapped` with custom VJP')

    # Vmap the single-subject optimization function with the custom VJP.
    # `in_axes` specifies which arguments to map over (0) vs. broadcast (None).
    
    @jax.jit
    def estimate_single_b_i_impl(
    initial_b_i,
    padded_y_i,
    data_contrib_i,
    ode_t0_i,
    time_mask_y_i,
    # Shared parameters we want to differentiate with respect to
    pop_coeff,
    sigma2,
    omega2,
    # Other static arguments
    #n_random_effects,
    #compiled_ivp_solver,
    #compiled_augdyn_ivp_solver,
    pop_coeff_w_bi_idx,
    #use_surrogate_neg2ll,
    ):
        """The implementation of the optimization for one subject."""
        obj_fn = lambda b_i: FOCE_inner_loss_fn_unsafe(
            b_i=b_i,
            padded_y_i=padded_y_i,
            pop_coeff_i=pop_coeff,
            data_contribution_i=data_contrib_i,
            sigma2=sigma2,
            omega2=omega2,
            ode_t0_val_i=ode_t0_i,
            time_mask_y_i=time_mask_y_i,
            n_random_effects=n_random_effects,
            compiled_ivp_solver=compiled_ivp_solver,
            pop_coeff_w_bi_idx=pop_coeff_w_bi_idx,
            use_surrogate_neg2ll=use_surrogate_neg2ll,
        )

        optimizer = optax.adam(learning_rate=0.1)
        opt_state = optimizer.init(initial_b_i)
        grad_fn = jax.grad(obj_fn)
        omega_is_near_zero = jnp.diag(jnp.sqrt(omega2)) < 1e-5

        def update_step(i, state_tuple):
            params, opt_state = state_tuple
            grads = grad_fn(params)
            safe_grads = jnp.where(omega_is_near_zero, 0.0, grads)
            updates, opt_state = optimizer.update(safe_grads, opt_state, params)
            new_params = optax.apply_updates(params, updates)
            return new_params, opt_state

        estimated_b_i, _ = jax.lax.fori_loop(0, 100, update_step, (initial_b_i, opt_state))
        final_inner_loss_value = obj_fn(estimated_b_i)

        # --- Hessian Approximation ---
        def predict_fn(b_i_for_pred):
                # This logic is copied from your FOCE_inner_loss_fn
                b_i_work = jnp.zeros_like(pop_coeff)
                b_i_work = b_i_work.at[pop_coeff_w_bi_idx].set(b_i_for_pred)
                combined_coeffs = pop_coeff + b_i_work
                model_coeffs_i = jnp.exp(data_contrib_i + combined_coeffs)
                
                # We don't need the "safe_coeffs" logic here, as we're already at the optimum
                _, _, _, J_conc_full = compiled_augdyn_ivp_solver(ode_t0_i, model_coeffs_i)
                
                # We need the elements in J corresponding to the mask, implemented below
                return  J_conc_full

        J = predict_fn(estimated_b_i)
        mask_expanded = time_mask_y_i[:, None]
        J_masked = J * mask_expanded
        #mask J here, but what shape is it, how should `time_mask_y_i` be reshaped/tiled?
        _sigma2 = sigma2[0]
        H_approx = (J_masked.T @ J_masked) / _sigma2
        
                
        L, _ = jax.scipy.linalg.cho_factor(omega2, lower=True)

        # 2. Create an identity matrix of the same size
        identity = jnp.eye(omega2.shape[0], dtype=omega2.dtype)

        # 3. Efficiently solve for the inverse using the Cholesky factor
        inv_omega2 = jax.scipy.linalg.cho_solve((L, True), identity)

        # 4. Compute the full Hessian needed for the FOCEi term
        H_foce = H_approx + 2 * inv_omega2

        return estimated_b_i, H_foce, final_inner_loss_value
    
    def _estimate_single_b_i_fwd(*args):
        # args now only contains the 9 JAX array arguments
        outputs = estimate_single_b_i_impl(*args)
        residuals = args # Save all array args as residuals
        return outputs, residuals
    
    def _estimate_single_b_i_bwd(residuals, g):
        (initial_b_i, padded_y_i, data_contrib_i, ode_t0_i, time_mask_y_i,
         pop_coeff, sigma2, omega2, pop_coeff_w_bi_idx) = residuals
        g_b_i, g_H, g_loss = g

        # This helper function automatically closes over the static arguments
        def f(dc, pc, s2, o2):
            return estimate_single_b_i_impl(
                initial_b_i, padded_y_i, dc, ode_t0_i, time_mask_y_i,
                pc, s2, o2, pop_coeff_w_bi_idx
            )

        def scalar_loss(dc, pc, s2, o2):
            y_b_i, y_H, y_loss = f(dc, pc, s2, o2)
            return (jnp.sum(g_b_i * y_b_i) +
                    jnp.sum(g_H * y_H) +
                    jnp.sum(g_loss * y_loss))

        grad_fn = fdx.fgrad(scalar_loss, argnums=(0, 1, 2, 3), offsets=fdx.Offset(accuracy=2))
        grads_tuple = grad_fn(data_contrib_i, pop_coeff, sigma2, omega2)
        grad_data_contrib, grad_pop_coeff, grad_sigma2, grad_omega2 = grads_tuple

        # Return tuple matches the new, shorter signature of `estimate_single_b_i`
        return (None, None, grad_data_contrib, None, None,
                grad_pop_coeff, grad_sigma2, grad_omega2, None)
    
    @jax.custom_vjp
    def estimate_single_b_i(
        initial_b_i, padded_y_i, data_contrib_i, ode_t0_i, time_mask_y_i,
        pop_coeff, sigma2, omega2, pop_coeff_w_bi_idx
    ):
        return estimate_single_b_i_impl(
            initial_b_i, padded_y_i, data_contrib_i, ode_t0_i, time_mask_y_i,
            pop_coeff, sigma2, omega2, pop_coeff_w_bi_idx
        )
        
    estimate_single_b_i.defvjp(_estimate_single_b_i_fwd, _estimate_single_b_i_bwd)
    
    vmapped_optimizer = jax.vmap(
        estimate_single_b_i,
        in_axes=(0, 0, 0, 0, 0, None, None, None, None),
        out_axes=0
    )

    # Execute the vmapped function
    all_b_i_estimates, all_hessians, all_final_inner_loss = vmapped_optimizer(
        initial_b_i_batch,
        padded_y_batch,
        data_contribution_batch,
        ode_t0_vals_batch,
        time_mask_y_batch,
        pop_coeff,
        sigma2,
        omega2,
        pop_coeff_w_bi_idx
    )

    return all_b_i_estimates, all_hessians, all_final_inner_loss

def estimate_b_i_vmapped_ift_ALT(
    initial_b_i_batch,
    padded_y_batch,
    data_contribution_batch,
    ode_t0_vals_batch,
    time_mask_y_batch,
    pop_coeff,
    sigma2,
    omega2,
    n_random_effects,
    compiled_ivp_solver,
    compiled_augdyn_ivp_solver,
    pop_coeff_w_bi_idx,
    use_surrogate_neg2ll,
    **kwargs,  # Absorb unused kwargs
):
    """Estimates b_i for all subjects by vmapping the custom VJP function."""
    print('Compiling `estimate_b_i_vmapped` with custom VJP')

    # Vmap the single-subject optimization function with the custom VJP.
    # `in_axes` specifies which arguments to map over (0) vs. broadcast (None).
    
    def update_step(i, state_tuple):
        # Unpack everything from the state
        params_b_i, opt_state, padded_y_i, pop_coeff, data_contrib_i, \
        sigma2, omega2, ode_t0_i, time_mask_y_i, pop_coeff_w_bi_idx = state_tuple

        omega_is_near_zero = jnp.diag(jnp.sqrt(omega2)) < 1e-5
        
        # Reconstruct the loss function call for this step
        loss, grads = jax.value_and_grad(FOCE_inner_loss_fn_unsafe)(
            params_b_i, padded_y_i=padded_y_i, pop_coeff_i=pop_coeff,
            data_contribution_i=data_contrib_i, sigma2=sigma2, omega2=omega2,
            ode_t0_val_i=ode_t0_i, time_mask_y_i=time_mask_y_i,
            n_random_effects=n_random_effects,
            compiled_ivp_solver=compiled_ivp_solver,
            pop_coeff_w_bi_idx=pop_coeff_w_bi_idx,
            use_surrogate_neg2ll=use_surrogate_neg2ll
        )
        safe_grads = jnp.where(omega_is_near_zero, 0.0, grads)
        # The optimizer logic is the same
        updates, opt_state = optimizer.update(safe_grads, opt_state, params_b_i)
        new_params_b_i = optax.apply_updates(params_b_i, updates)
        
        # Repack the state for the next iteration
        return (new_params_b_i, opt_state, padded_y_i, pop_coeff, data_contrib_i,
                sigma2, omega2, ode_t0_i, time_mask_y_i, pop_coeff_w_bi_idx)
    
    optimizer = optax.adam(learning_rate=0.1)
    
    #@jax.jit
    def estimate_single_b_i_impl(
        initial_b_i, padded_y_i, data_contrib_i, ode_t0_i, time_mask_y_i,
        pop_coeff, sigma2, omega2, pop_coeff_w_bi_idx
    ):
        opt_state = optimizer.init(initial_b_i)

        # The state tuple now includes ALL data needed by the update_step
        initial_state = (initial_b_i, opt_state, padded_y_i, pop_coeff,
                         data_contrib_i, sigma2, omega2, ode_t0_i,
                         time_mask_y_i, pop_coeff_w_bi_idx)
        #jax.debug.print("Starting Inner Optimization")
        # Run the loop with the static update function
        final_state = jax.lax.fori_loop(0, 100, update_step, initial_state)
        #jax.debug.print("Completed Inner Optimization")
        estimated_b_i = final_state[0] # Unpack the final b_i
        
        final_inner_loss_value = FOCE_inner_loss_fn_unsafe(
            b_i=estimated_b_i, padded_y_i=padded_y_i, data_contribution_i=data_contrib_i, 
            ode_t0_val_i=ode_t0_i, time_mask_y_i=time_mask_y_i, pop_coeff_i=pop_coeff,
            sigma2=sigma2, omega2=omega2, pop_coeff_w_bi_idx=pop_coeff_w_bi_idx, 
            n_random_effects=n_random_effects, compiled_ivp_solver=compiled_ivp_solver, 
            use_surrogate_neg2ll=use_surrogate_neg2ll
        )
        #jax.debug.print("Completed Estimation of Final Inner Optimization Loss")
        # --- Hessian Approximation ---
        def predict_fn(b_i_for_pred):
                # This logic is copied from your FOCE_inner_loss_fn
                b_i_work = jnp.zeros_like(pop_coeff)
                b_i_work = b_i_work.at[pop_coeff_w_bi_idx].set(b_i_for_pred)
                combined_coeffs = pop_coeff + b_i_work
                model_coeffs_i = jnp.exp(data_contrib_i + combined_coeffs)
                
                # We don't need the "safe_coeffs" logic here, as we're already at the optimum
                _, _, _, J_conc_full = compiled_augdyn_ivp_solver(ode_t0_i, model_coeffs_i)
                
                # We need the elements in J corresponding to the mask, implemented below
                return  J_conc_full

        J = predict_fn(estimated_b_i)
        mask_expanded = time_mask_y_i[:, None]
        J_masked = J * mask_expanded
        #mask J here, but what shape is it, how should `time_mask_y_i` be reshaped/tiled?
        _sigma2 = sigma2[0]
        H_approx = (J_masked.T @ J_masked) / _sigma2
        
                
        L, _ = jax.scipy.linalg.cho_factor(omega2, lower=True)

        # 2. Create an identity matrix of the same size
        identity = jnp.eye(omega2.shape[0], dtype=omega2.dtype)

        # 3. Efficiently solve for the inverse using the Cholesky factor
        inv_omega2 = jax.scipy.linalg.cho_solve((L, True), identity)

        # 4. Compute the full Hessian needed for the FOCEi term
        H_foce = H_approx + 2 * inv_omega2

        return estimated_b_i, H_foce, final_inner_loss_value
    
    def _estimate_single_b_i_fwd(*args):
        # args now only contains the 9 JAX array arguments
        outputs = estimate_single_b_i_impl(*args)
        estimated_b_i, H_foce, _ = outputs

        residuals = (estimated_b_i, H_foce) + args
        return outputs, residuals
    
    def _estimate_single_b_i_bwd(residuals, g):
        (estimated_b_i, H_foce, initial_b_i, padded_y_i, data_contrib_i, ode_t0_i, time_mask_y_i,
         pop_coeff, sigma2, omega2, pop_coeff_w_bi_idx) = residuals
        g_b_i, g_H, g_loss = g
        #jax.debug.print("Starting Reverse Pass")
        def grad_inner_loss_fn(b_i, dc, pc, s2, o2):
            return jax.grad(FOCE_inner_loss_fn_unsafe, argnums=0)(
                b_i, padded_y_i=padded_y_i, pop_coeff_i=pc,
                data_contribution_i=dc, sigma2=s2, omega2=o2,
                ode_t0_val_i=ode_t0_i, time_mask_y_i=time_mask_y_i,
                n_random_effects=n_random_effects,
                compiled_ivp_solver=compiled_ivp_solver,
                pop_coeff_w_bi_idx=pop_coeff_w_bi_idx,
                use_surrogate_neg2ll=use_surrogate_neg2ll
            )

        # 3. Solve the core linear system of the IFT: H^T @ v = g
        #    Since H is symmetric, this is just H @ v = g.
        #    We only use g_b_i, the cotangent for the optimized parameters.
        #H_foce_analytical = jax.jacobian(grad_inner_loss_fn, argnums=0)(
        #    estimated_b_i, data_contrib_i, pop_coeff, sigma2, omega2
        #)
        v = jax.scipy.linalg.solve(H_foce, g_b_i,)# sym_pos=True)
        
        # 4. Compute the cross-term Jacobians and final gradients.
        #    This tells us how the inner gradient changes w.r.t. outer parameters.
        
        # Gradient w.r.t. data_contrib_i
        J_cross_dc = jax.jacfwd(grad_inner_loss_fn, argnums=1)(
            estimated_b_i, data_contrib_i, pop_coeff, sigma2, omega2
        )
        grad_data_contrib = -v @ J_cross_dc
        
        # Gradient w.r.t. pop_coeff
        J_cross_pc = jax.jacobian(grad_inner_loss_fn, argnums=2)(
            estimated_b_i, data_contrib_i, pop_coeff, sigma2, omega2
        )
        grad_pop_coeff = -v @ J_cross_pc

        # Gradient w.r.t. sigma2
        J_cross_s2 = jax.jacobian(grad_inner_loss_fn, argnums=3)(
            estimated_b_i, data_contrib_i, pop_coeff, sigma2, omega2
        )
        grad_sigma2 = -v @ J_cross_s2

        # Gradient w.r.t. omega2
        J_cross_o2 = jax.jacobian(grad_inner_loss_fn, argnums=4)(
            estimated_b_i, data_contrib_i, pop_coeff, sigma2, omega2
        )
        grad_omega2 = -v @ J_cross_o2

        # Note: A complete implementation would also add the gradient contributions
        # from g_H and g_loss. This version includes the main IFT path, which is
        # the most significant and complex part.
        
        # Return tuple matches the new, shorter signature of `estimate_single_b_i`
        return (None, None, grad_data_contrib, None, None,
                grad_pop_coeff, grad_sigma2, grad_omega2, None)
    
    @jax.custom_vjp
    def estimate_single_b_i(
        initial_b_i, padded_y_i, data_contrib_i, ode_t0_i, time_mask_y_i,
        pop_coeff, sigma2, omega2, pop_coeff_w_bi_idx
    ):
        return estimate_single_b_i_impl(
            initial_b_i, padded_y_i, data_contrib_i, ode_t0_i, time_mask_y_i,
            pop_coeff, sigma2, omega2, pop_coeff_w_bi_idx
        )
        
    estimate_single_b_i.defvjp(_estimate_single_b_i_fwd, _estimate_single_b_i_bwd)
    
    vmapped_optimizer = jax.vmap(
        estimate_single_b_i,
        in_axes=(0, 0, 0, 0, 0, None, None, None, None),
        out_axes=0
    )

    # Execute the vmapped function
    all_b_i_estimates, all_hessians, all_final_inner_loss = vmapped_optimizer(
        initial_b_i_batch,
        padded_y_batch,
        data_contribution_batch,
        ode_t0_vals_batch,
        time_mask_y_batch,
        pop_coeff,
        sigma2,
        omega2,
        pop_coeff_w_bi_idx
    )

    return all_b_i_estimates, all_hessians, all_final_inner_loss

def prior_penalty_chol(b_i, omega2):
    """Calculates the prior penalty using stable Cholesky decomposition."""
    # 1. Decompose: O = L @ L.T
    L, _ = jax.scipy.linalg.cho_factor(omega2, lower=True)
    
    # 2. Quadratic form: b.T @ inv(O) @ b = ||inv(L) @ b||^2
    #    Solve L @ x = b for x, then compute x.T @ x
    x = jax.scipy.linalg.solve_triangular(L, b_i, lower=True)
    quadratic_term = x.T @ x

    # 3. Log-determinant: log(det(O)) = 2 * sum(log(diag(L)))
    log_det_term = 2 * jnp.sum(jnp.log(jnp.diag(L)))

    return quadratic_term + log_det_term

def explicit_fo_foce_objective(omega2, J, residuals, sigma2):
    """Calculates the FO or FOCE -2LL objective from its components."""
    # This is a simplified version of your `_calculate_per_subject_likelihood_terms`
    V_i = J @ omega2 @ J.T + sigma2 * jnp.eye(J.shape[0])
    
    # Using properties of MVN likelihood
    log_det_V = jnp.linalg.slogdet(V_i)[1]
    quad_term = residuals.T @ jnp.linalg.solve(V_i, residuals)
    
    # The part of the -2LL that depends on omega2
    return log_det_V + quad_term

def interaction_term_objective_chol(H_foce):
    """
    Calculates the interaction term log(det(H)) from the final H_foce matrix
    using a stable Cholesky decomposition. This should only be included in the outer
    loss when using finite differences, estimating the contribution of H_foce to the 
    gradient via ift requires 3rd order dynamics. 
    """
    # 1. Decompose: H = L @ L.T
    # We add a small jitter for numerical stability, ensuring the matrix is
    # strictly positive-definite before decomposition.
    jitter = 1e-6
    L = jnp.linalg.cholesky(H_foce + jnp.eye(H_foce.shape[0]) * jitter)

    # 2. Calculate using the identity: log(det(H)) = 2 * sum(log(diag(L)))
    log_det_H = 2 * jnp.sum(jnp.log(jnp.diag(L)))
    
    return log_det_H

def interaction_term_objective_passthrough(H_foce):
    return 0.0

def estimate_b_i_vmapped_focei_ift(
    initial_b_i_batch,
    padded_y_batch,
    ode_t0_vals_batch,
    time_mask_y_batch,
    subject_coeff_w_fe,
    sigma2_add,
    sigma_prop,
    omega2,
    n_random_effects,
    compiled_ivp_solver,
    compiled_augdyn_ivp_solver,
    compiled_2ndorder_augdyn_ivp_solver,
    pop_coeff_w_bi_idx,
    use_surrogate_neg2ll,
    interaction_term_objective,
    use_full_omega,
    optimizer_inner_tol,
    estimate_safe_log_coeffs_inner,
    
    log_ode_coeff_extreme_upper_clip_inner,
    log_ode_coeff_extreme_lower_clip_inner,
    eta_for_log_scale_coeff_upper_clip,
    eta_for_log_scale_coeff_lower_clip,
    
    subject_idx,
    use_jax_debug_print,
    subject_for_log_idx,
    
    use_additive_sigma, 
    use_proportional_sigma,
    
    dose_mass_batch, 
    internal_chain,
    
    subject_ode_active_status_batch,
    
    use_focei = True,
    
    **kwargs,  # Absorb unused kwargs
):
    """Estimates b_i for all subjects by vmapping the custom VJP function."""
    print('Compiling `estimate_b_i_vmapped` with custom VJP')

    # Vmap the single-subject optimization function with the custom VJP.
    # `in_axes` specifies which arguments to map over (0) vs. broadcast (None).
    
    #@jax.jit
    def estimate_single_b_i_impl(
    initial_b_i,
    padded_y_i,
    subject_coeff_w_fe_i,
    ode_t0_i,
    time_mask_y_i,
    subject_idx_i,
    dose_mass_i,
    subject_ode_active_status_i,
    # Shared parameters we want to differentiate with respect to

    sigma2_add,
    sigma_prop,
    omega2,
    # Other static arguments
    #n_random_effects,
    #compiled_ivp_solver,
    #compiled_augdyn_ivp_solver,
    pop_coeff_w_bi_idx,
    #use_surrogate_neg2ll,
    ):
        """The implementation of the optimization for one subject."""
        
        use_jaxopt = False
        

        if use_jaxopt:
            obj_fn = lambda b_i: FOCE_inner_loss_fn(
            b_i=b_i,
            padded_y_i=padded_y_i,
            subject_coeff_w_fe_i = subject_coeff_w_fe_i,
            sigma2_add=sigma2_add,
            sigma_prop=sigma_prop,
            omega2=omega2,
            ode_t0_val_i=ode_t0_i,
            time_mask_y_i=time_mask_y_i,
            n_random_effects=n_random_effects,
            compiled_ivp_solver=compiled_ivp_solver,
            pop_coeff_w_bi_idx=pop_coeff_w_bi_idx,
            use_surrogate_neg2ll=use_surrogate_neg2ll,
            estimate_safe_log_coeffs_inner = estimate_safe_log_coeffs_inner, 
            
            log_ode_coeff_extreme_upper_clip = log_ode_coeff_extreme_upper_clip_inner,
            log_ode_coeff_extreme_lower_clip = log_ode_coeff_extreme_lower_clip_inner,
            eta_for_log_scale_coeff_upper_clip = eta_for_log_scale_coeff_upper_clip,
            eta_for_log_scale_coeff_lower_clip = eta_for_log_scale_coeff_lower_clip,
            
            subject_idx_i=subject_idx_i,
            use_jax_debug_print = use_jax_debug_print,
            subject_for_log_idx = subject_for_log_idx,
            
            optimistix_inner_opt=False,
            )
            b_i_lower_bound = -8
            b_i_upper_bound = 8
            #one_bound = jnp.array([b_i_lower_bound,b_i_upper_bound])
            bounds_b_i = (b_i_lower_bound * jnp.ones_like(initial_b_i),
                    b_i_upper_bound * jnp.ones_like(initial_b_i))
            solver = jaxopt.LBFGSB(fun=obj_fn, tol=optimizer_inner_tol, maxiter=500)
            solution = solver.run(initial_b_i, 
                                bounds = bounds_b_i
                            )
            #print(solution)
            estimated_b_i = solution.params
            s_history = solution.state.s_history
            y_history = solution.state.y_history
        
        else:
            def inner_loss_for_optx(b_i, args):
                # Unpack the static arguments
                (padded_y_i, subject_coeff_w_fe_i, sigma2_add, sigma_prop, omega2, 
                ode_t0_i, time_mask_y_i, subject_idx_i, n_random_effects, 
                compiled_ivp_solver, pop_coeff_w_bi_idx, 
                use_surrogate_neg2ll, estimate_safe_log_coeffs_inner) = args

                # Call your original loss function
                return FOCE_inner_loss_fn(
                    b_i=b_i, #shared across ODES shape: (n_eta)
                    padded_y_i=padded_y_i, #one set of y_i per ode, list n_ode log, each entry with shape (ode_i_global_n_timepoints)
                    subject_coeff_w_fe_i=subject_coeff_w_fe_i, #shape (n_ode, n_fixed_effects)
                    sigma2_add=sigma2_add, #shape (n_ode)
                    sigma_prop=sigma_prop, #shape (n_ode)
                    omega2=omega2,
                    ode_t0_val_i=ode_t0_i,
                    time_mask_y_i=time_mask_y_i,
                    n_random_effects=n_random_effects,
                    compiled_ivp_solver=compiled_ivp_solver,
                    pop_coeff_w_bi_idx=pop_coeff_w_bi_idx,
                    use_surrogate_neg2ll=use_surrogate_neg2ll,
                    estimate_safe_log_coeffs_inner=estimate_safe_log_coeffs_inner, 
                    
                    log_ode_coeff_extreme_upper_clip_inner = log_ode_coeff_extreme_upper_clip_inner,
                    log_ode_coeff_extreme_lower_clip_inner = log_ode_coeff_extreme_lower_clip_inner,
                    eta_for_log_scale_coeff_upper_clip = eta_for_log_scale_coeff_upper_clip,
                    eta_for_log_scale_coeff_lower_clip = eta_for_log_scale_coeff_lower_clip,
                    
                    subject_idx_i=subject_idx_i,
                    use_jax_debug_print = use_jax_debug_print,
                    subject_for_log_idx = subject_for_log_idx,
                    
                    internal_chain=internal_chain,
                    dose_mass_i=dose_mass_i,
                    
                    subject_ode_active_status_i=subject_ode_active_status_i,
                    
                    optimistix_inner_opt=True,
                )
            optx_args = (
                padded_y_i, subject_coeff_w_fe_i, sigma2_add, sigma_prop, omega2, 
                ode_t0_i, time_mask_y_i, subject_idx_i, n_random_effects, 
                compiled_ivp_solver, pop_coeff_w_bi_idx, 
                use_surrogate_neg2ll, estimate_safe_log_coeffs_inner
            )
            root_find = False
            solver = optx.LBFGS(rtol=optimizer_inner_tol, atol=optimizer_inner_tol)
            if root_find:
                grad_fn = jax.grad(inner_loss_for_optx)
                
                sol = optx.root_find(grad_fn, solver, initial_b_i, args = optx_args)
            else:
                sol = optx_minimize(inner_loss_for_optx, solver, initial_b_i, args = optx_args, throw = False)
            
            is_unconverged = (sol.result != optx.RESULTS.successful)
            estimated_b_i = sol.value
            if use_jax_debug_print:
                jax.debug.print("""
Subject {subject_idx_i}:

estimated_b_i (b_i_for_pred):
{estimated_b_i}

status_code:
{status_code}

is_converged"
{is_unconverged}

subject_coeff_w_fe_i:
{subject_coeff_w_fe_i}

pop_coeff_w_bi_idx:
{pop_coeff_w_bi_idx}



""", 
                            subject_idx_i = subject_idx_i,
                            estimated_b_i = estimated_b_i, 
                            status_code = sol.result, 
                            subject_coeff_w_fe_i = subject_coeff_w_fe_i,
                            pop_coeff_w_bi_idx = pop_coeff_w_bi_idx,
                            is_unconverged = is_unconverged
                            
                            
                            
                            )
        
        # --- Hessian Approximation ---
        def predict_fn(b_i_for_pred):
            #jax.debug.print("Post fit b_i: {bi}", )
            b_i_work = jnp.zeros_like(subject_coeff_w_fe_i)
            b_i_work = b_i_work.at[:, pop_coeff_w_bi_idx].set(b_i_for_pred[None, :])
            log_coeffs = subject_coeff_w_fe_i + b_i_work
            model_coeffs_i = jnp.exp(log_coeffs)
            is_bad_state = jnp.any(~jnp.isfinite(model_coeffs_i)) | jnp.any(model_coeffs_i < 1e-9)
            #jax.debug.print("""Post Fit Inner Bad State Status: {s}
            #                
            #                Post fit b_i: {bi}
            #                
            #                model_coeffs_i: {mci}
            #                
            #                t0: {t0}
            #                """, s = is_bad_state, bi = b_i_for_pred, mci = model_coeffs_i, t0 = ode_t0_i)
            #safe_coeffs = jnp.ones_like(model_coeffs_i)
            #solver_coeffs = jnp.where(is_bad_state, safe_coeffs, model_coeffs_i)
            #jax.debug.print("Solving Post fit 0th order IVP")
            #_ = compiled_ivp_solver(ode_t0_i, model_coeffs_i)
            #jax.debug.print("Solving Post fit 2nd order IVP")
            #_, pred_conc, _, S_conc_full, _, H_conc_full = compiled_2ndorder_augdyn_ivp_solver(ode_t0_i, model_coeffs_i)
            list_padded_pred_conc = []
            list_J_conc = []
            list_model_coeffs_i = []
            for ode_idx, _ode_i_augdyn_ivp_solver in enumerate(compiled_augdyn_ivp_solver):
                
                ode_i_subject_is_active_tracer = subject_ode_active_status_i[ode_idx]
                
                target_y_shape = padded_y_i[ode_idx].shape
                n_t = target_y_shape[0]
                n_theta_i = model_coeffs_i.shape[1]
                
                def compute_inactive_ode_zeros(operands):
                    # Return zeros with the exact shape of the active output
                    
                    # Preds: (N_t,)
                    z_pred = jnp.zeros(target_y_shape, dtype=jnp.float64)
                    
                    # Jacobian Dict: Match keys and shapes
                    # J_eta: (N_t, N_eta)
                    # J_theta: (N_t, N_theta)
                    z_J = {
                        "J_conc_wrt_eta": jnp.zeros((n_t, n_random_effects), dtype=jnp.float64),
                        "J_conc_wrt_theta": jnp.zeros((n_t, n_theta_i), dtype=jnp.float64)
                    }
                    
                    # Model Coeffs: (N_theta,)
                    z_coeffs = jnp.zeros((n_theta_i,), dtype=jnp.float64)
                    
                    return (z_pred, z_J, z_coeffs)
                
                def compute_active_ode_augdyn(operands):
                    
                    (_ode_i_t0_i, 
                     _ode_i_model_coeffs_i, 
                     _ode_i_dose_mass_i
                     ) = operands
                    padded_full_preds, padded_pred_conc, J_full, J_conc = _ode_i_augdyn_ivp_solver(
                    _ode_i_t0_i,
                    _ode_i_model_coeffs_i,
                    _ode_i_dose_mass_i
                    )
                    return padded_pred_conc, J_conc, _ode_i_model_coeffs_i
                operand_tuple = (
                    ode_t0_i[ode_idx], 
                    model_coeffs_i[ode_idx, :], 
                    dose_mass_i[ode_idx]
                )
                
                (_ode_i_padded_pred_conc,
                 _ode_i_J_conc,
                 _ode_i_model_coeffs_i) = jax.lax.cond(
                ode_i_subject_is_active_tracer,         # The boolean tensor
                compute_active_ode_augdyn,  # Function to run if True
                compute_inactive_ode_zeros,            # Function to run if False
                operand_tuple             # Argument passed to both functions
                )
                list_padded_pred_conc.append(_ode_i_padded_pred_conc)
                list_J_conc.append(_ode_i_J_conc)
                list_model_coeffs_i.append(_ode_i_model_coeffs_i)
            # We need the elements in J corresponding to the mask, implemented below
            return  list_padded_pred_conc, list_J_conc, list_model_coeffs_i
        if use_jaxopt:
            final_inner_loss_value = obj_fn(estimated_b_i)
        else:
            final_inner_loss_value = inner_loss_for_optx(estimated_b_i, args = optx_args)
        
        list_padded_pred_conc, list_J_conc, model_coeffs_at_opt = predict_fn(estimated_b_i)
        bwd_storage = {
            'residuals_masked': [],
            'sigma2_combined': [],
            'inv_sigma2_combined': [],
            'J_conc_masked': [],
            'c_eta_eta': [],
            'dR_df': [],
            'padded_pred_conc_masked': [],
            'is_unconverged':None
        }
        
        H_data_total = jnp.zeros((n_random_effects, n_random_effects))
        H_extra_total = jnp.zeros((n_random_effects, n_random_effects))
        
        for ode_idx in range(len(compiled_ivp_solver)):
            _ode_i_is_active = subject_ode_active_status_i[ode_idx]
            _ode_i_mask_y_i = time_mask_y_i[ode_idx]
            _ode_i_y_i = padded_y_i[ode_idx]
            _ode_i_sigma_prop = sigma_prop[ode_idx]
            _ode_i_sigma2_add = sigma2_add[ode_idx]
            
            _ode_i_mask_y_i = jnp.where(_ode_i_is_active, _ode_i_mask_y_i, 0.0)
            
            _ode_i_padded_pred_conc = list_padded_pred_conc[ode_idx]
            _ode_i_J_conc = list_J_conc[ode_idx]
            
            pred_conc_masked_i = jnp.where(_ode_i_mask_y_i, _ode_i_padded_pred_conc, 0.0)
            residuals_masked_i = jnp.where(_ode_i_mask_y_i, _ode_i_y_i - _ode_i_padded_pred_conc, 0.0)
            
            sigma2_combined = ((_ode_i_sigma_prop * pred_conc_masked_i)**2)  + _ode_i_sigma2_add
            inv_sigma2_combined_i = jnp.where(_ode_i_mask_y_i, 1.0 / sigma2_combined, 0.0)
            
            J_conc_wrt_eta = _ode_i_J_conc['J_conc_wrt_eta']
            J_conc_wrt_eta_masked = J_conc_wrt_eta * _ode_i_mask_y_i[:, None]
            
            J_conc_wrt_theta = _ode_i_J_conc['J_conc_wrt_theta']
            J_conc_wrt_theta_masked = J_conc_wrt_theta * _ode_i_mask_y_i[:, None]
            
            H_data_i = 2 * (J_conc_wrt_eta_masked.T @ (inv_sigma2_combined_i[:, None] * J_conc_wrt_eta_masked))
            dR_df = 2 * (_ode_i_sigma_prop**2) * pred_conc_masked_i
            
            if use_focei:
                dR_deta_i = dR_df[:, None] * J_conc_wrt_eta_masked
                c_eta_eta_i = dR_deta_i * inv_sigma2_combined_i[:, None] # Element-wise
                H_extra_i = c_eta_eta_i.T @ c_eta_eta_i
            else:
                dR_deta_i = 0.0
                c_eta_eta_i = 0.0
                H_extra_i = 0.0
            
            H_data_total += jnp.where(_ode_i_is_active, H_data_i, 0.0)
            H_extra_total += jnp.where(_ode_i_is_active, H_extra_i, 0.0)
            
            bwd_storage['residuals_masked'].append(residuals_masked_i)
            bwd_storage['sigma2_combined'].append(sigma2_combined)
            bwd_storage['inv_sigma2_combined'].append(inv_sigma2_combined_i)
            bwd_storage['J_conc_masked'].append({
                'J_conc_wrt_eta_masked': J_conc_wrt_eta_masked, 
                'J_conc_wrt_theta_masked': J_conc_wrt_theta_masked
            })
            bwd_storage['c_eta_eta'].append(c_eta_eta_i)
            bwd_storage['dR_df'].append(dR_df)
            bwd_storage['padded_pred_conc_masked'].append(pred_conc_masked_i)
            
        
        #GN Approx of H_conc_wrt_eta
        L_omega2, _ = jax.scipy.linalg.cho_factor(omega2, lower=True)
        # 2. Create an identity matrix of the same size
        identity = jnp.eye(omega2.shape[0], dtype=omega2.dtype)
        # 3. Efficiently solve for the inverse using the Cholesky factor
        inv_omega2 = jax.scipy.linalg.cho_solve((L_omega2, True), identity)

        H_prior = 2 * inv_omega2
        H_eta_wrt_eta_masked = H_data_total + H_prior + H_extra_total
        bwd_storage['is_unconverged'] = is_unconverged

        return (estimated_b_i,
                H_eta_wrt_eta_masked,
                final_inner_loss_value,
                bwd_storage, 
                inv_omega2,
                )
    
    def _estimate_single_b_i_fwd(*args):
        # args now only contains the 9 JAX array arguments
        outputs = estimate_single_b_i_impl(*args)
        (estimated_b_i,
         H_eta_wrt_eta_masked,
         final_inner_loss,
         bwd_storage,
         inv_omega2,
         ) = outputs
        
        fwd_output = estimated_b_i, H_eta_wrt_eta_masked, final_inner_loss, bwd_storage['is_unconverged']
        residuals = (estimated_b_i,
                     H_eta_wrt_eta_masked,
                     bwd_storage, 
                     inv_omega2,
                     ) + args
        return fwd_output, residuals
    
    def _estimate_single_b_i_bwd(residuals, g):
        # =========================================================================
        # 1. UNPACKING STATE & GRADIENTS
        # residuals: Cached states from the converged inner optimization (forward pass).
        # g: Upstream gradients from the outer objective (e.g., population likelihood).
        #    g_b_i is ∂L_outer / ∂η_i*
        # =========================================================================
        estimated_b_i, H_eta_wrt_eta_masked, bwd_storage, inv_omega2, initial_b_i, padded_y_i, subject_coeff_w_fe_i, ode_t0_i, time_mask_y_i, subject_idx_i, dose_mass_i, subject_ode_active_status_i, sigma2_add, sigma_prop, omega2, pop_coeff_w_bi_idx = residuals
        g_b_i, g_H_foce, g_loss, g_unconverged = g
        
        # Regularize the inner FOCE Hessian (H_ηη) to ensure positive-definiteness 
        # and invertibility for the IFT linear solve.
        lambda_regularization = 1e-06
        H_foce_regularized = H_eta_wrt_eta_masked + lambda_regularization * jnp.eye(H_eta_wrt_eta_masked.shape[0])
        
        # =========================================================================
        # 2. THE BLONDEL IFT SOLVE
        # v = [∇²_ηη l_i]⁻¹ * (∂L / ∂η_i*)
        # =========================================================================
        v = jax.scipy.linalg.solve(H_foce_regularized, g_b_i, assume_a='pos')
        
        ode_bad_state_list = [jnp.any(~jnp.isfinite(H_foce_regularized)) | jnp.any(~jnp.isfinite(v)), bwd_storage['is_unconverged']]
        grad_subj_coeff_w_fe_list = []
        grad_sigma2_add_list = []
        grad_sigma_prop_list = []
        n_odes = len(bwd_storage['residuals_masked'])
        
        # Iterate over observation types / ODE blocks
        for ode_idx in range(n_odes):
            is_active = subject_ode_active_status_i[ode_idx]
            
            # J_conc_wrt_eta_masked: S^η (Sensitivities wrt random effects) -> Almquist Eq. 32
            # J_conc_wrt_theta_masked: S^θ (Sensitivities wrt fixed effects)
            J_conc_masked = bwd_storage['J_conc_masked'][ode_idx]
            J_conc_wrt_eta_masked = J_conc_masked['J_conc_wrt_eta_masked']
            J_conc_wrt_theta_masked = J_conc_masked['J_conc_wrt_theta_masked']
            
            residuals_masked = bwd_storage['residuals_masked'][ode_idx]
            sigma2_combined = bwd_storage['sigma2_combined'][ode_idx]
            inv_sigma2_combined = bwd_storage['inv_sigma2_combined'][ode_idx] # R⁻¹
            c_eta_eta = bwd_storage['c_eta_eta'][ode_idx] # R⁻¹ * ∂R/∂η
            dR_df = bwd_storage['dR_df'][ode_idx] # ∂R/∂ŷ
            padded_pred_conc_masked = bwd_storage['padded_pred_conc_masked'][ode_idx]
            ode_i_sigma_prop = sigma_prop[ode_idx]
            
            # =========================================================================
            # 3. GAUSS-NEWTON CROSS HESSIAN (FIXED EFFECTS)
            # Note the `2 *` multiplier: NONMEM OFV is defined as -2 log(L). 
            # The derivative of (y-ŷ)ᵀ R⁻¹ (y-ŷ) yields a factor of 2.
            # H_GN = 2 * J_ηᵀ * R⁻¹ * J_θ 
            # =========================================================================
            H_eta_theta_GN = 2 * (J_conc_wrt_eta_masked.T @ (inv_sigma2_combined[:, None] * J_conc_wrt_theta_masked))
            
            is_bad_state = jnp.any(~jnp.isfinite(H_eta_theta_GN)) | jnp.any(~jnp.isfinite(J_conc_wrt_theta_masked)) | jnp.any(~jnp.isfinite(J_conc_wrt_eta_masked))
            ode_bad_state_list.append(is_bad_state)
            
            # =========================================================================
            # 4. FOCEI INTERACTION TERMS (FIXED EFFECTS)
            # In FOCEi, the variance R is a function of predictions ŷ, so R depends on θ.
            # dR_dtheta computes ∂R/∂θ via chain rule: (∂R/∂ŷ) * (∂ŷ/∂θ)
            # =========================================================================
            dR_dtheta = dR_df[:, None] * J_conc_wrt_theta_masked
            c_theta = dR_dtheta * inv_sigma2_combined[:, None] # R⁻¹ * ∂R/∂θ
            
            if use_focei:
                # Reconstructs the trace term: Tr( R⁻¹ (∂R/∂η) R⁻¹ (∂R/∂θ) ) 
                # Because these are pointwise diagonal variance vectors, a simple dot product suffices.
                H_eta_theta_interaction = c_eta_eta.T @ c_theta
            else:
                H_eta_theta_interaction = 0.0
                
            H_eta_theta_total = H_eta_theta_GN + H_eta_theta_interaction
            
            # Blondel's VJP applied: ∇θ_implicit = -vᵀ @ ∇²_ηθ
            implicit_grad_subj_coeff_w_fe = -v @ H_eta_theta_total
            
            # Explicit grad is 0 because this VJP's solely calculates the gradient flowing
            # *through* the b_i argmin node. Direct gradients of the outer loss wrt θ 
            # are handled separately by JAX's broader AD graph.
            explicit_grad_subj_coeff_w_fe = 0.0 
            grad_subj_coeff_w_fe_analytical = implicit_grad_subj_coeff_w_fe + explicit_grad_subj_coeff_w_fe
            grad_subj_coeff_w_fe_analytical = jnp.where(is_active, grad_subj_coeff_w_fe_analytical, 0.0)
            grad_subj_coeff_w_fe_list.append(grad_subj_coeff_w_fe_analytical)
            
            # =========================================================================
            # 5. VARIANCE PARAMETERS: SIGMA_ADD
            # ∇_η OFV contains: -2 J_ηᵀ R⁻¹ ε
            # Derivative wrt σ²_add (where ∂R/∂σ²_add = 1): 
            # = -2 J_ηᵀ (-R⁻² * 1) ε = 2 J_ηᵀ R⁻² ε
            # =========================================================================
            term_resid_add = residuals_masked * inv_sigma2_combined ** 2
            H_eta_sigma2_add_resid = 2 * (J_conc_wrt_eta_masked.T @ term_resid_add)
            grad_sigma2_add_resid = -v @ H_eta_sigma2_add_resid
            
            explicit_grad_s2_add_scalar = 0.0
            use_sigma_full = False
            
            if use_focei:
                dR_dsigma2_add = 1.0
                if use_sigma_full:
                    c_sigma2_add = inv_sigma2_combined @ dR_dsigma2_add
                else:
                    c_sigma2_add = (inv_sigma2_combined * dR_dsigma2_add)[:, None]
                
                # FOCEi Trace Interaction for Sigma Additive
                H_eta_sigma2_add_interaction = c_eta_eta.T @ c_sigma2_add
                grad_sigma2_add_trace = -v @ H_eta_sigma2_add_interaction
            else:
                grad_sigma2_add_trace = 0.0
                
            grad_s2_add_analytical = (grad_sigma2_add_resid + grad_sigma2_add_trace + explicit_grad_s2_add_scalar).flatten()[0]
            grad_sigma2_add_list.append(jnp.where(is_active, grad_s2_add_analytical.flatten()[0], 0.0))
            
            # =========================================================================
            # 6. VARIANCE PARAMETERS: SIGMA_PROP
            # R = σ²_add + σ_prop² * ŷ²
            # ∂R / ∂σ_prop = 2 * σ_prop * ŷ² (Implemented in dR_dsigma_prop)
            # =========================================================================
            if use_sigma_full:
                1 == 1
            else:
                dR_dsigma_prop = 2 * ode_i_sigma_prop * padded_pred_conc_masked ** 2
                term_vector = dR_dsigma_prop * residuals_masked * inv_sigma2_combined ** 2
                H_eta_sigma_prop_resid = 2 * (J_conc_wrt_eta_masked.T @ term_vector)
                
                if use_focei:
                    c_sigma_prop = (inv_sigma2_combined * dR_dsigma_prop)[:, None]
                    H_eta_sigma_prop_trace = c_eta_eta.T @ c_sigma_prop
                    grad_sigma_prop_trace = -v @ H_eta_sigma_prop_trace
                else:
                    grad_sigma_prop_trace = 0.0
                    
                grad_sigma_prop_resid = -v @ H_eta_sigma_prop_resid
                grad_sigma_prop_analytical = (grad_sigma_prop_trace + grad_sigma_prop_resid).flatten()[0]
            grad_sigma_prop_list.append(jnp.where(is_active, grad_sigma_prop_analytical.flatten()[0], 0.0))

        # Mask out bad ODE states (e.g. stiffness causing Inf/NaN) to preserve the batch
        global_bad_state = jnp.any(jnp.array(ode_bad_state_list))
        grad_subj_coeff_w_fe_analytical = jnp.where(global_bad_state, jnp.zeros_like(jnp.stack(grad_subj_coeff_w_fe_list)), jnp.stack(grad_subj_coeff_w_fe_list))
        grad_s2_add_analytical = jnp.where(global_bad_state, jnp.zeros_like(jnp.stack(grad_sigma2_add_list)), jnp.stack(grad_sigma2_add_list))
        grad_sigma_prop_analytical = jnp.where(global_bad_state, jnp.zeros_like(jnp.stack(grad_sigma_prop_list)), jnp.stack(grad_sigma_prop_list))
        
        # =========================================================================
        # 7. RANDOM EFFECTS COVARIANCE MATRIX (OMEGA)
        # The OFV penalty is: ηᵀ Ω⁻¹ η. 
        # ∇_η (OFV) = 2 Ω⁻¹ η (again, due to the -2 log L scale)
        # ∇_Ω (vᵀ ∇_η OFV) = ∇_Ω (2 vᵀ Ω⁻¹ η)
        # Using matrix calculus: d(Ω⁻¹) = -Ω⁻¹ dΩ Ω⁻¹
        # ∇_Ω = -2 Ω⁻¹ (η vᵀ) Ω⁻¹
        #
        # Symmetrizing yields: -Ω⁻¹ (η vᵀ + v ηᵀ) Ω⁻¹ (the 2 is absorbed by division)
        # Since the Blondel formula is dL = -vᵀ @ H, the two negatives cancel out!
        # Resulting in the strictly positive addition implemented below.
        # =========================================================================
        term1 = inv_omega2 @ jnp.outer(v, estimated_b_i) @ inv_omega2
        term2 = inv_omega2 @ jnp.outer(estimated_b_i, v) @ inv_omega2
        implicit_grad_o2_prior_symm = term1 + term2
        
        explicit_grad_o2 = 0.0
        grad_omega2_analytical_prior_symm = implicit_grad_o2_prior_symm + explicit_grad_o2
        grad_omega2_analytical_prior_symm = jnp.where(global_bad_state, jnp.zeros_like(grad_omega2_analytical_prior_symm), grad_omega2_analytical_prior_symm)
        
        if use_full_omega:
            grad_omega2_final = grad_omega2_analytical_prior_symm
        else:
            grad_omega2_final = jnp.diag(jnp.diag(grad_omega2_analytical_prior_symm))
            
        list_placeholder = [None for i in range(n_odes)]
        
        # Return gradients mapped exactly to the signature of the forward function inputs
        return (None, list_placeholder, grad_subj_coeff_w_fe_analytical, list_placeholder, list_placeholder, None, list_placeholder, None, grad_s2_add_analytical, grad_sigma_prop_analytical, grad_omega2_final, None)
    
    @jax.custom_vjp
    def estimate_single_b_i(
        initial_b_i, padded_y_i, subject_coeff_w_fe_i, ode_t0_i, time_mask_y_i, subject_idx_i, dose_mass_i, subject_ode_active_status_i,
        sigma2_add, sigma_prop, omega2, pop_coeff_w_bi_idx
    ):
        (estimated_b_i,
         H_eta_wrt_eta_masked,
         final_inner_loss_value,
         
        bwd_storage, 
        inv_omega2,
            ) = estimate_single_b_i_impl(
            initial_b_i, padded_y_i, subject_coeff_w_fe_i, ode_t0_i, time_mask_y_i, subject_idx_i, dose_mass_i, subject_ode_active_status_i,
            sigma2_add, sigma_prop, omega2, pop_coeff_w_bi_idx
        )
        
        return estimated_b_i, H_eta_wrt_eta_masked, final_inner_loss_value, bwd_storage['is_unconverged']
        
    estimate_single_b_i.defvjp(_estimate_single_b_i_fwd, _estimate_single_b_i_bwd)
    
    
    
    vmapped_optimizer = jax.vmap(
        estimate_single_b_i,
        in_axes=(0, 0, 0, 0, 0, 0, 0, 0, None, None, None, None),
        out_axes=0
    )
    if use_jax_debug_print:
        jax.debug.print("""
                    Starting Inner Optimization
initial_b_i_batch:
{initial_b_i_batch}

padded_y_batch:
{padded_y_batch}

subject_coeff_w_fe:
{subject_coeff_w_fe}

ode_t0_vals_batch:
{ode_t0_vals_batch}

time_mask_y_batch:
{time_mask_y_batch}

dose_mass_batch:
{dose_mass_batch}

sigma2_add:
{sigma2_add}

sigma_prop:
{sigma_prop}


omega2:
{omega2}

pop_coeff_w_bi_idx:
{pop_coeff_w_bi_idx}

subject_ode_active_status_batch:
{subject_ode_active_status_batch}


                    """, initial_b_i_batch = initial_b_i_batch,
padded_y_batch = padded_y_batch,
subject_coeff_w_fe = subject_coeff_w_fe,
ode_t0_vals_batch = ode_t0_vals_batch,
time_mask_y_batch = time_mask_y_batch,
dose_mass_batch = dose_mass_batch,
sigma2_add = sigma2_add,
sigma_prop = sigma_prop,
omega2 = omega2,
pop_coeff_w_bi_idx = pop_coeff_w_bi_idx,
subject_ode_active_status_batch = subject_ode_active_status_batch
)
    # Execute the vmapped function
    all_b_i_estimates, all_H_eta_wrt_eta_masked, all_final_inner_loss, all_is_unconverged = vmapped_optimizer(
        initial_b_i_batch,
        padded_y_batch,
        subject_coeff_w_fe,
        ode_t0_vals_batch,
        time_mask_y_batch,
        subject_idx,
        dose_mass_batch,
        subject_ode_active_status_batch,
        
        sigma2_add,
        sigma_prop,
        omega2,
        pop_coeff_w_bi_idx
    )
    if use_jax_debug_print:
        jax.debug.print("""Completed Inner Optimization
                    
all_b_i_estimates:
{all_b_i_estimates}

all_hessians:
{all_hessians}

all_final_inner_loss:
{all_final_inner_loss}

                    """, all_b_i_estimates = all_b_i_estimates,
all_hessians = all_H_eta_wrt_eta_masked,
all_final_inner_loss = all_final_inner_loss,)

    return (all_b_i_estimates, all_H_eta_wrt_eta_masked, all_final_inner_loss, all_is_unconverged)

def estimate_b_i_vmapped_foce_ift(**kwargs):
    _estimate_b_i_vmapped_foce_ift = partial(estimate_b_i_vmapped_focei_ift, 
                                             use_focei = False,
                                             )
    return _estimate_b_i_vmapped_foce_ift(**kwargs)
    

def estimate_b_i_vmapped_foce_ift_fast(
    initial_b_i_batch,
    padded_y_batch,
    ode_t0_vals_batch,
    time_mask_y_batch,
    subject_coeff_w_fe,
    sigma2,
    omega2,
    n_random_effects,
    compiled_ivp_solver,
    compiled_augdyn_ivp_solver,
    compiled_2ndorder_augdyn_ivp_solver,
    pop_coeff_w_bi_idx,
    use_surrogate_neg2ll,
    interaction_term_objective,
    use_full_omega,
    **kwargs,  # Absorb unused kwargs
):
    """Estimates b_i for all subjects by vmapping the custom VJP function."""
    print('Compiling `estimate_b_i_vmapped` with custom VJP')

    # Vmap the single-subject optimization function with the custom VJP.
    # `in_axes` specifies which arguments to map over (0) vs. broadcast (None).
    
    #@jax.jit
    def estimate_single_b_i_impl(
    initial_b_i,
    padded_y_i,
    subject_coeff_w_fe_i,
    ode_t0_i,
    time_mask_y_i,
    # Shared parameters we want to differentiate with respect to

    sigma2,
    omega2,
    # Other static arguments
    #n_random_effects,
    #compiled_ivp_solver,
    #compiled_augdyn_ivp_solver,
    pop_coeff_w_bi_idx,
    #use_surrogate_neg2ll,
    ):
        """The implementation of the optimization for one subject."""
        obj_fn = lambda b_i: FOCE_inner_loss_fn_lax(
            b_i=b_i,
            padded_y_i=padded_y_i,
            subject_coeff_w_fe_i = subject_coeff_w_fe_i,
            sigma2=sigma2,
            omega2=omega2,
            ode_t0_val_i=ode_t0_i,
            time_mask_y_i=time_mask_y_i,
            n_random_effects=n_random_effects,
            compiled_ivp_solver=compiled_ivp_solver,
            pop_coeff_w_bi_idx=pop_coeff_w_bi_idx,
            use_surrogate_neg2ll=use_surrogate_neg2ll,
        )
       
        b_i_lower_bound = -8
        b_i_upper_bound = 8
        #one_bound = jnp.array([b_i_lower_bound,b_i_upper_bound])
        bounds_b_i = (b_i_lower_bound * jnp.ones_like(initial_b_i),
                  b_i_upper_bound * jnp.ones_like(initial_b_i))
        solver = jaxopt.LBFGSB(fun=obj_fn, tol=1e-5, maxiter=500)
        solution = solver.run(initial_b_i, 
                              bounds = bounds_b_i
                          )
        #print(solution)
        estimated_b_i = solution.params
        s_history = solution.state.s_history
        y_history = solution.state.y_history
        
        
        # --- Hessian Approximation ---
        def predict_fn(b_i_for_pred):
            #jax.debug.print("Post fit b_i: {bi}", )
            b_i_work = jnp.zeros_like(subject_coeff_w_fe_i)
            b_i_work = b_i_work.at[pop_coeff_w_bi_idx].set(b_i_for_pred)
            log_coeffs = subject_coeff_w_fe_i + b_i_work
            model_coeffs_i = jnp.exp(log_coeffs)
            is_bad_state = jnp.any(~jnp.isfinite(model_coeffs_i)) | jnp.any(model_coeffs_i < 1e-9)
            #jax.debug.print("""Post Fit Inner Bad State Status: {s}
            #                
            #                Post fit b_i: {bi}
            #                
            #                model_coeffs_i: {mci}
            #                
            #                t0: {t0}
            #                """, s = is_bad_state, bi = b_i_for_pred, mci = model_coeffs_i, t0 = ode_t0_i)
            #safe_coeffs = jnp.ones_like(model_coeffs_i)
            #solver_coeffs = jnp.where(is_bad_state, safe_coeffs, model_coeffs_i)
            #jax.debug.print("Solving Post fit 0th order IVP")
            #_ = compiled_ivp_solver(ode_t0_i, model_coeffs_i)
            #jax.debug.print("Solving Post fit 2nd order IVP")
            #_, pred_conc, _, S_conc_full, _, H_conc_full = compiled_2ndorder_augdyn_ivp_solver(ode_t0_i, model_coeffs_i)
            padded_full_preds, padded_pred_conc, J_full, J_conc_wrt_eta = compiled_augdyn_ivp_solver(
            ode_t0_i,
            model_coeffs_i
        )
            H_conc_wrt_eta = None
            # We need the elements in J corresponding to the mask, implemented below
            return  padded_pred_conc, J_conc_wrt_eta, H_conc_wrt_eta, model_coeffs_i
        
        final_inner_loss_value = obj_fn(estimated_b_i)
        
        padded_pred_conc, J_conc_wrt_eta, _, model_coeffs_at_opt = predict_fn(estimated_b_i)
        
        residuals_masked = jnp.where(time_mask_y_i, padded_y_i - padded_pred_conc, 0.0)
        
        #H_masked = H * time_mask_y_i[:, None, None]
        
        J_conc_wrt_eta_masked = J_conc_wrt_eta * time_mask_y_i[:, None]
        
        
        #estimate the H_foce needed for calculating the interaction term in FOCEi
        #scaling_factors_b = model_coeffs_at_opt[pop_coeff_w_bi_idx]
        #jax.debug.print("""
        #                -----------------
        #                S shape: {ss}
        #                
        #                pop_coeff_w_bi_idx shape: {ps}
        #                
        #                scaling_factors_b shape: {bs}
        #                -----------------
        #                """, ss = S.shape, ps = pop_coeff_w_bi_idx.shape, bs = scaling_factors_b.shape)

        
        #GN Approx of H_conc_wrt_eta
        L, _ = jax.scipy.linalg.cho_factor(omega2, lower=True)
        # 2. Create an identity matrix of the same size
        identity = jnp.eye(omega2.shape[0], dtype=omega2.dtype)
        # 3. Efficiently solve for the inverse using the Cholesky factor
        inv_omega2 = jax.scipy.linalg.cho_solve((L, True), identity)
        # 4. Compute the full Hessian needed for the FOCEi term and the bwd pass
        
        H_data = 2 * (J_conc_wrt_eta_masked.T @ J_conc_wrt_eta_masked) / sigma2[0]
        #inv_omega2 = jnp.linalg.inv(omega2)
        H_prior = 2 * inv_omega2
        H_conc_wrt_eta_masked = H_data + H_prior

        return estimated_b_i, H_conc_wrt_eta_masked, final_inner_loss_value, J_conc_wrt_eta_masked, H_conc_wrt_eta_masked, residuals_masked
    
    def _estimate_single_b_i_fwd(*args):
        # args now only contains the 9 JAX array arguments
        outputs = estimate_single_b_i_impl(*args)
        estimated_b_i, H_conc_wrt_eta_masked, final_inner_loss, J_conc_wrt_eta_masked, H_conc_wrt_eta_masked, residuals_masked = outputs
        fwd_output = estimated_b_i, H_conc_wrt_eta_masked, final_inner_loss
        residuals = (estimated_b_i, H_conc_wrt_eta_masked, J_conc_wrt_eta_masked, H_conc_wrt_eta_masked, residuals_masked,) + args
        return fwd_output, residuals
    
    def _estimate_single_b_i_bwd(residuals, g):
        (estimated_b_i, H_conc_wrt_eta_masked, J_conc_wrt_eta_masked, H_conc_wrt_eta_masked, residuals_masked, 
         initial_b_i, padded_y_i, subject_coeff_w_fe_i, ode_t0_i, time_mask_y_i,
         sigma2, omega2, pop_coeff_w_bi_idx) = residuals
        g_b_i, g_H_foce, g_loss = g

        grad_subj_coeff_w_fe_analytical = None
        grad_s2_analytical = None
        grad_omega2_final = None

        
        
        
        return (None, None, grad_subj_coeff_w_fe_analytical, None, None,
                 grad_s2_analytical, grad_omega2_final, None)
    
    @jax.custom_vjp
    def estimate_single_b_i(
        initial_b_i, padded_y_i, subject_coeff_w_fe_i, ode_t0_i, time_mask_y_i,
        sigma2, omega2, pop_coeff_w_bi_idx
    ):
        (estimated_b_i,
         H_conc_wrt_eta_masked,
         final_inner_loss_value,
         J_conc_wrt_eta_masked,
         _,
         residuals_masked,
            ) = estimate_single_b_i_impl(
            initial_b_i, padded_y_i, subject_coeff_w_fe_i, ode_t0_i, time_mask_y_i,
            sigma2, omega2, pop_coeff_w_bi_idx
        )
        
        return estimated_b_i, H_conc_wrt_eta_masked, final_inner_loss_value,
        
    estimate_single_b_i.defvjp(_estimate_single_b_i_fwd, _estimate_single_b_i_bwd)
    
    vmapped_optimizer = jax.vmap(
        estimate_single_b_i,
        in_axes=(0, 0, 0, 0, 0, None, None, None),
        out_axes=0
    )
    
#     jax.debug.print("""
#                     Starting Inner Optimization
# initial_b_i_batch:
# {initial_b_i_batch}

# padded_y_batch:
# {padded_y_batch}

# subject_coeff_w_fe:
# {subject_coeff_w_fe}

# ode_t0_vals_batch:
# {ode_t0_vals_batch}

# time_mask_y_batch:
# {time_mask_y_batch}

# sigma2:
# {sigma2}

# omega2:
# {omega2}

# pop_coeff_w_bi_idx:
# {pop_coeff_w_bi_idx}


#                     """, initial_b_i_batch = initial_b_i_batch,
# padded_y_batch = padded_y_batch,
# subject_coeff_w_fe = subject_coeff_w_fe,
# ode_t0_vals_batch = ode_t0_vals_batch,
# time_mask_y_batch = time_mask_y_batch,
# sigma2 = sigma2,
# omega2 = omega2,
# pop_coeff_w_bi_idx = pop_coeff_w_bi_idx,)

    # Execute the vmapped function
    all_b_i_estimates, all_H_conc_wrt_eta_masked, all_final_inner_loss = vmapped_optimizer(
        initial_b_i_batch,
        padded_y_batch,
        subject_coeff_w_fe,
        ode_t0_vals_batch,
        time_mask_y_batch,
        sigma2,
        omega2,
        pop_coeff_w_bi_idx
    )
    
#     jax.debug.print("""Completed Inner Optimization
                    
# all_b_i_estimates:
# {all_b_i_estimates}

# all_hessians:
# {all_hessians}

# all_final_inner_loss:
# {all_final_inner_loss}

#                     """, all_b_i_estimates = all_b_i_estimates,
# all_hessians = all_H_conc_wrt_eta_masked,
# all_final_inner_loss = all_final_inner_loss,)

    return all_b_i_estimates, all_H_conc_wrt_eta_masked, all_final_inner_loss

def estimate_b_i_vmapped(
    # Batched inputs (one entry per subject)
    initial_b_i_batch,
    padded_y_batch,
    data_contribution_batch,
    ode_t0_vals_batch,
    time_mask_y_batch,
    #unpadded_y_len_batch,
    # Shared inputs (same for all subjects)
    pop_coeff,
    sigma2,
    omega2,
    n_random_effects,
    compiled_ivp_solver,
    compiled_augdyn_ivp_solver,
    pop_coeff_w_bi_idx,
    use_surrogate_neg2ll,
    **kwargs
):
    """
    Estimates b_i for all subjects in parallel using a vmapped Optax optimizer.
    """
    print('Compiling `estimate_b_i_vmapped`')
    #jax.debug.print("""
    #                initial_b_i_batch = {initial_b_i_batch}
    #                padded_y_batch = {padded_y_batch}
    #                data_contribution_batch = {data_contribution_batch}
    #                ode_t0_vals_batch = {ode_t0_vals_batch}
    #                time_mask_y_batch = {time_mask_y_batch}
    #                pop_coeff = {pop_coeff}
    #                sigma2 = {sigma2}
    #                omega2 = {omega2}
    #                n_random_effects = {n_random_effects}
    #                compiled_ivp_solver = {compiled_ivp_solver}
    #                pop_coeff_w_bi_idx = {pop_coeff_w_bi_idx}
    #                """, 
    #                initial_b_i_batch = initial_b_i_batch.shape,
    #                padded_y_batch = padded_y_batch.shape,
    #                data_contribution_batch = data_contribution_batch.shape,
    #                ode_t0_vals_batch = ode_t0_vals_batch.shape,
    #                time_mask_y_batch = time_mask_y_batch.shape,
    #                pop_coeff = pop_coeff.shape,
    #                sigma2 = sigma2.shape,
    #                omega2 = omega2.shape,
    #                n_random_effects = n_random_effects,
    #                compiled_ivp_solver = compiled_ivp_solver,
    #                pop_coeff_w_bi_idx = pop_coeff_w_bi_idx.shape,
    #                )
    # Define the optimization for a single subject
    def _estimate_single_b_i(initial_b_i,
                             padded_y_i,
                             data_contrib_i,
                             ode_t0_i,
                             time_mask_y_i,
                             #unpadded_y_i_len,
                             ):
        
        # The objective function with data for this subject closed over
        obj_fn = lambda b_i: FOCE_inner_loss_fn_unsafe(
            b_i = b_i, 
            padded_y_i = padded_y_i,
            pop_coeff_i=pop_coeff,
            data_contribution_i = data_contrib_i,
            sigma2 = sigma2,
            omega2 = omega2,
            ode_t0_val_i = ode_t0_i,
            time_mask_y_i=time_mask_y_i,
            n_random_effects=n_random_effects, 
            compiled_ivp_solver=compiled_ivp_solver,
            pop_coeff_w_bi_idx = pop_coeff_w_bi_idx,
            use_surrogate_neg2ll = use_surrogate_neg2ll,
            
        )

        # 2. Set up an optax optimizer
        learning_rate = 0.08  # Tune as needed
        num_inner_steps = 200 # Tune as needed
        lr_schedule = optax.exponential_decay(
        init_value=learning_rate,
        transition_steps=num_inner_steps,
        decay_rate=0.1 
    )
        optimizer = optax.adam(learning_rate=lr_schedule)
        opt_state = optimizer.init(initial_b_i)
        
        
        grad_fn = jax.grad(obj_fn)
        #if omega is near zero, then optimzing b_i will probably lead to 
        #very large pop coeffs w/ very small b_i, effectively canceling 
        #eachother out in a mathematically valid, but practicaly invalid way
        omega_is_near_zero = jnp.diag(jnp.sqrt(omega2)) < 1e-5 
        
        def update_step(i, state_tuple):
            params, opt_state, has_converged, loss_history, norm_history = state_tuple
            
            def do_update(operand):
                params, opt_state, lh, nh = operand
                grads = grad_fn(params)
                
                #sanitize the grads for the whole inner optmization for the current iteration 
                #based on the heuristic calculated above (`omega_is_near_zero`)
                safe_grads = jnp.where(omega_is_near_zero, 0.0, grads)
                grad_norm = jnp.linalg.norm(safe_grads)
                converged = grad_norm < 1e-2
                updates, opt_state = optimizer.update(safe_grads, opt_state, params)
                new_params = optax.apply_updates(params, updates)
                
                current_loss = obj_fn(new_params)
                new_lh = lh.at[i].set(current_loss)
                new_nh = nh.at[i].set(grad_norm)
                return new_params, opt_state, converged, new_lh, new_nh
            def do_nothing(operand):
                params, opt_state, lh, nh = operand
                #current_loss = obj_fn(params)
                new_lh = lh.at[i].set(0.0)
                new_nh = nh.at[i].set(0.0)
                #jax.debug.print("Inner Optmizer Converged")
                return params, opt_state, True, new_lh, new_nh
            
            return jax.lax.cond(has_converged,
                do_nothing,
                do_update,
                (params, opt_state, loss_history, norm_history))
            
        
        loss_history_init = jnp.zeros(num_inner_steps)
        gradnorm_history_init = jnp.zeros(num_inner_steps)
        initial_state = (initial_b_i, opt_state, False, loss_history_init, gradnorm_history_init)
        estimated_b_i, opt_state, has_converged, loss_history, norm_history = jax.lax.fori_loop(
            0, num_inner_steps, update_step, initial_state
        )
        #jax.debug.print("""Inner Optimization finished with convergence status: {s}
        #                loss history: {h}
        #                norm history: {n}
        #                """, s = has_converged, h = loss_history, n = norm_history)
        
        def predict_fn(b_i_for_pred):
            # This logic is copied from your FOCE_inner_loss_fn
            b_i_work = jnp.zeros_like(pop_coeff)
            b_i_work = b_i_work.at[pop_coeff_w_bi_idx].set(b_i_for_pred)
            combined_coeffs = pop_coeff + b_i_work
            model_coeffs_i = jnp.exp(data_contrib_i + combined_coeffs)
            
            # We don't need the "safe_coeffs" logic here, as we're already at the optimum
            _, _, _, J_conc_full = compiled_augdyn_ivp_solver(ode_t0_i, model_coeffs_i)
            
            # We need the predictions corresponding to the mask
            return  J_conc_full
        
        final_inner_loss_value = obj_fn(estimated_b_i)

        J = predict_fn(estimated_b_i)
        mask_expanded = time_mask_y_i[:, None]
        J_masked = J * mask_expanded
        #mask J here, but what shape is it, how should `time_mask_y_i` be reshaped/tiled?
        _sigma2 = sigma2[0]
        H_approx = 2*((J_masked.T @ J_masked) / _sigma2)
        
        L, _ = jax.scipy.linalg.cho_factor(omega2, lower=True)

        # 2. Create an identity matrix of the same size
        identity = jnp.eye(omega2.shape[0], dtype=omega2.dtype)

        # 3. Efficiently solve for the inverse using the Cholesky factor
        inv_omega2 = jax.scipy.linalg.cho_solve((L, True), identity)

        # 4. Compute the full Hessian needed for the FOCEi term
        H_foce = H_approx + (2 * inv_omega2)
        
        
        #hessian_matrix = jnp.ones_like(estimated_b_i)
        # Return the optimized parameters
        return estimated_b_i, H_foce, final_inner_loss_value

    # Vmap the single-subject optimization function
    # `in_axes` specifies which arguments to map over. `None` means broadcast.
    vmapped_optimizer = jax.vmap(
        _estimate_single_b_i,
        in_axes=(0, 0, 0, 0, 0, ),  # Map over all batched inputs
    )
    
    # Execute the vmapped function
    all_b_i_estimates, all_hessians, all_final_inner_loss = vmapped_optimizer(
        initial_b_i_batch,
        padded_y_batch,
        data_contribution_batch,
        ode_t0_vals_batch,
        time_mask_y_batch,
        #unpadded_y_len_batch
    )
    
    return all_b_i_estimates, all_hessians, all_final_inner_loss

def estimate_outer_laplace_neg2ll_i(
    #variable inputs
    masked_residuals_i,
    pred_y_masked_i,
    b_i,
    time_mask_y_i,
    #constant inputs
    sigma2_add,
    sigma_prop,
    omega2,
    use_surrogate_neg2ll,
    n_random_effects,
):
    #sum_sq_residuals = jnp.sum(masked_residuals_i**2)
    #jax.debug.print("sum_sq_residuals shape: {s}", s = sum_sq_residuals.shape)
    
    #sigma2_combined is either a vector of shape n, in which case sigma_prop and sigma2_add are floats
    # or matrix of shape nxn, in which case sigma_prop and sigma2_add are nxn matrices
    #the following operations are ONLY for the vector case
    _sigma2_combined = ((sigma_prop * pred_y_masked_i)**2) + (sigma2_add)

    log_likelihood_constant =  jnp.log(_sigma2_combined)
    #tmp_ll_const = jnp.repeat(log_likelihood_constant, time_mask_y_i.shape[0])
    n_t_term = jnp.sum(jnp.where(time_mask_y_i, log_likelihood_constant, 0.0))
    neg2ll_scaler = jnp.sum(jnp.where(time_mask_y_i, jnp.log(2 * jnp.pi), 0.0))
    weighted_sq_resid = (masked_residuals_i ** 2) / _sigma2_combined
    residuals_term = jnp.sum(jnp.where(time_mask_y_i, weighted_sq_resid, 0.0))
    loss_data = n_t_term + residuals_term
    
    #below does not work when n_t is different for each subject
    #apparently this litteraly lays out a loop like 'sum jnp.log( . . . ) n_t times'
    #which means this line has a different length when n_t is not the same for all subs
    #neg2_ll_data = (n_t * jnp.log(2 * jnp.pi) 
    #                + n_t * jnp.log(_sigma2) 
    #                + sum_sq_residuals / _sigma2)

    # --- Prior Penalty Part ---
    # Calculate the penalty from the random effects distribution
    # b_i.T @ inv(omega2) @ b_i + log(det(omega2))
    L, low = jax.scipy.linalg.cho_factor(omega2, lower=True)
    log_det_omega2 = 2 * jnp.sum(jnp.log(jnp.diag(L)))
    
    # Use Cholesky solve for stability and efficiency
    prior_penalty = b_i @ jax.scipy.linalg.cho_solve((L, True), b_i)
    
    surrogate_loss_prior = log_det_omega2 + prior_penalty
    surrogate_loss = surrogate_loss_prior + loss_data
    #neg2ll_loss_prior = surrogate_loss_prior + (n_random_effects * jnp.log(2 * jnp.pi))
    neg2ll_loss_prior = surrogate_loss_prior + neg2ll_scaler
    neg2ll_loss = neg2ll_loss_prior + loss_data
    
    #jax.debug.print("neg2ll_prior shape: {s}", s = neg2ll_prior.shape)
    #jax.debug.print("neg2_ll_data shape: {s}", s = neg2_ll_data.shape)
    #loss =  loss_data + loss_prior
    return log_det_omega2, prior_penalty, loss_data, neg2ll_scaler, neg2ll_loss, surrogate_loss
    

def estimate_outer_laplace_neg2ll(masked_residuals,
                                  pred_y_masked,
    b_i, 
    time_mask_y,
    
    
    sigma2_add,
    sigma_prop,
    omega2,
    use_surrogate_neg2ll,
    n_random_effects,
    log_det_h_i,
    **kwargs,
    ):
    
    vmapped_calculator = jax.vmap(
        estimate_outer_laplace_neg2ll_i,
        in_axes=(0, 0, 0, 0, None, None, None, None, None ),  # Map over all batched inputs
    )
    
    (log_det_omega2_i, prior_penalty_i, loss_data_i,
     neg2ll_scaler_i, neg2ll_loss_i_tmp, surrogate_loss_i_tmp ) = vmapped_calculator(
        #variable inputs
        masked_residuals,
        pred_y_masked,
        b_i,
        time_mask_y,
        #constant inputs
        sigma2_add,
        sigma_prop,
        omega2,
        use_surrogate_neg2ll,
        n_random_effects,
        #unpadded_y_len_batch
    )

    
    surrogate_loss_i = log_det_omega2_i + prior_penalty_i + loss_data_i + log_det_h_i
    neg2ll_loss_i = surrogate_loss_i + neg2ll_scaler_i
    
  
    
    total_surrogate_loss = jnp.sum(surrogate_loss_i)
    total_neg2ll_loss = jnp.sum(neg2ll_loss_i)
    
    if use_surrogate_neg2ll:
        loss = total_surrogate_loss
    else:
        loss = total_neg2ll_loss
    
    LB_placeholder_vector = jnp.zeros_like(neg2ll_loss_i)
    
#    jax.debug.print("""
#                    
#log_det_omega2_i:
#{log_det_omega2_i}
#
#prior_penalty_i:
#{prior_penalty_i}
#
#loss_data_i:
#{loss_data_i}
#
#log_det_h_i:
#{log_det_h_i}
#
#neg2ll_scaler_i:
#{neg2ll_scaler_i}
#
#                    
#surrogate_loss_i:
#{surrogate_loss_i}
#
#neg2ll_loss_i:
#{neg2ll_loss_i}
#
#neg2ll_loss_i_tmp:
#{neg2ll_loss_i_tmp}
#
#surrogate_loss_i_tmp:
#{surrogate_loss_i_tmp}
#
#total_surrogate_loss:
#{total_surrogate_loss}
#
#total_neg2ll_loss:
#{total_neg2ll_loss}
#
#use_surrogate_neg2ll:
#{use_surrogate_neg2ll}
#
#returned loss:
#{loss}
#                    """, 
#log_det_omega2_i = log_det_omega2_i,
#prior_penalty_i = prior_penalty_i,
#loss_data_i = loss_data_i,
#log_det_h_i = log_det_h_i,
#neg2ll_scaler_i = neg2ll_scaler_i,
#                    surrogate_loss_i = surrogate_loss_i,
#neg2ll_loss_i = neg2ll_loss_i,
#neg2ll_loss_i_tmp = neg2ll_loss_i_tmp,
#surrogate_loss_i_tmp = surrogate_loss_i_tmp + log_det_h_i,
#total_surrogate_loss = total_surrogate_loss,
#total_neg2ll_loss = total_neg2ll_loss,
#use_surrogate_neg2ll = use_surrogate_neg2ll,
#loss = loss
#                    )
    return ({'outer_loss':loss, 'outer_neg2ll':total_neg2ll_loss},
            {'surrogate_loss_i':surrogate_loss_i,
             'neg2ll_loss_i':neg2ll_loss_i,
             'LB_log_det_term_i':LB_placeholder_vector,
             'LB_quadratic_term_i':LB_placeholder_vector,
             'LP_log_det_omega2_i':log_det_omega2_i,
             'LP_prior_penalty_i':prior_penalty_i,
             'LP_loss_data_i':loss_data_i,
             'LP_curvature_penalty_i':log_det_h_i,
             'scaler_term_i':neg2ll_scaler_i,
             })
    
def ensure_log_coeffs_are_safe(log_coeffs):  
    log_coeffs_safe = jnp.tanh(log_coeffs/700)*700
    return log_coeffs_safe

def ensure_log_coeffs_are_safe_passthrough(log_coeffs, **kwargs):
    
    return log_coeffs

def FOCE_inner_loss_fn_lax(
    b_i,  # The parameters we are optimizing (random effects)
    # --- Static data for this subject (won't change during inner opt) ---
    padded_y_i,
    #unpadded_y_i_len,
    subject_coeff_w_fe_i,
    sigma2,
    omega2,
    ode_t0_val_i,
    time_mask_y_i,
    n_random_effects,
    compiled_ivp_solver,
    pop_coeff_w_bi_idx,
    use_surrogate_neg2ll,
    **kwargs,
    ):
    """
    Calculates the conditional negative 2 log-likelihood for a single subject.
    This function is pure and written entirely in JAX.
    """
    
    print("Compiling `FOCE_inner_loss_fn`")
    # Combine population and random effects to get subject-specific coefficients
    # This assumes b_i are additive adjustments on the log-scale
    b_i_work = jnp.zeros(subject_coeff_w_fe_i.shape[0])
    b_i_work = b_i_work.at[pop_coeff_w_bi_idx].set(b_i)
    #jax.debug.print("pop_coeff_i shape: {s}", s = pop_coeff_i.shape)
    #jax.debug.print("pop_coeff_i val: {s}", s = pop_coeff_i)
    #jax.debug.print("b_i_work shape: {s}", s = b_i_work.shape)
    #jax.debug.print("b_i_work val: {s}", s = b_i_work)
    log_coeffs = subject_coeff_w_fe_i + b_i_work
    
    #jax.debug.print("model_coeffs_i shape: {s}", s = model_coeffs_i.shape)
    #jax.debug.print("model_coeffs_i val: {s}", s = model_coeffs_i)
    #jax.debug.print("combined_coeffs calc: {s} + {x} = {y}", s = pop_coeff_i, x = b_i_work, y = combined_coeffs)
    is_bad_state = jnp.any(log_coeffs > 700) | jnp.any(log_coeffs < -20)
    #jax.lax.cond(is_bad_state, true_branch, false_branch )
    #jax.debug.print("No EXP Inner Bad State Status: {s}", s = is_bad_state)
    def good_path(operands):
        #solver_coeffs = jnp.where(is_bad_state, safe_coeffs, model_coeffs_i)
        model_coeffs_i = jnp.exp(log_coeffs)
        #jax.debug.print("POST EXP Inner Bad State Status: {s}", s = is_bad_state)
        solver_coeffs = model_coeffs_i
        # --- Data Likelihood Part ---
        # Solve the ODE for this individual with the current b_i guess
        #jax.debug.print("model_coeffs_i shape: {s}", s = model_coeffs_i.shape)
        #jax.debug.print("ode_t0_val_i shape: {s}", s = ode_t0_val_i.shape)
        
        #_solver_model_coeffs_i = jnp.reshape(solver_coeffs, (1, -1))
        #_ode_t0_val_i = jnp.reshape(ode_t0_val_i, (1, -1))
        #jax.debug.print("model_coeffs_i shape: {s}", s = model_coeffs_i.shape)
        #jax.debug.print("ode_t0_val_i shape: {s}", s = ode_t0_val_i.shape)
        #jax.debug.print("Solving Inner Optmizer IVP . . .")
        padded_full_preds_i, padded_pred_y_i = compiled_ivp_solver( ode_t0_val_i, solver_coeffs,)
        #jax.debug.print("padded_preds_i shape: {s}", s = padded_pred_y_i.shape)
        #jax.debug.print("time_mask_y_i shape: {s}", s = time_mask_y_i.shape)
        #jax.debug.print("padded_y_i shape: {s}", s = padded_y_i.shape)
        masked_residuals_i = jnp.where(time_mask_y_i, padded_y_i - padded_pred_y_i, 0.0).flatten()
        # Compute residuals only for observed time points
        #jax.debug.print("masked_residuals_i shape: {s}", s = masked_residuals_i.shape)
        #n_t = unpadded_y_i_len # Number of actual observations for subject i
        #jax.debug.print("unpadded_y_i_len shape: {s}", s = unpadded_y_i_len.shape)
        sum_sq_residuals = jnp.sum(masked_residuals_i**2)
        #jax.debug.print("sum_sq_residuals shape: {s}", s = sum_sq_residuals.shape)
        # This assumes an additive error model, as in the original code
        _sigma2 = sigma2[0]
        if use_surrogate_neg2ll:
            log_likelihood_constant = jnp.log(_sigma2)
        else:
            log_likelihood_constant = jnp.log(2 * jnp.pi) + jnp.log(_sigma2)
        #tmp_ll_const = jnp.repeat(log_likelihood_constant, time_mask_y_i.shape[0])
        n_t_term = jnp.sum(jnp.where(time_mask_y_i, log_likelihood_constant, 0.0))
        residuals_term = sum_sq_residuals / _sigma2
        loss_data = n_t_term + residuals_term
        
        #below does not work when n_t is different for each subject
        #apparently this litteraly lays out a loop like 'sum jnp.log( . . . ) n_t times'
        #which means this line has a different length when n_t is not the same for all subs
        #neg2_ll_data = (n_t * jnp.log(2 * jnp.pi) 
        #                + n_t * jnp.log(_sigma2) 
        #                + sum_sq_residuals / _sigma2)

        # --- Prior Penalty Part ---
        # Calculate the penalty from the random effects distribution
        # b_i.T @ inv(omega2) @ b_i + log(det(omega2))
        L, low = jax.scipy.linalg.cho_factor(omega2, lower=True)
        log_det_omega2 = 2 * jnp.sum(jnp.log(jnp.diag(L)))
        
        # Use Cholesky solve for stability and efficiency
        prior_penalty = b_i @ jax.scipy.linalg.cho_solve((L, True), b_i)
        if use_surrogate_neg2ll:
            loss_prior = log_det_omega2 + prior_penalty
        else:
            neg2ll_prior = (n_random_effects * jnp.log(2 * jnp.pi) 
                            + log_det_omega2 
                            + prior_penalty)
            loss_prior = neg2ll_prior
        #jax.debug.print("neg2ll_prior shape: {s}", s = neg2ll_prior.shape)
        #jax.debug.print("neg2_ll_data shape: {s}", s = neg2_ll_data.shape)
        loss =  loss_data + loss_prior
        return loss
    
    def bad_path(operands):
        (log_coeffs,
         ode_t0_val_i,
         time_mask_y_i,
         padded_y_i,
         sigma2,
         omega2,b_i  ) = operands
        #jax.debug.print("INNER OPT BAD PATH TRIGGERED: {s}", s = is_bad_state)
        large_penalty = 1e12
        loss = large_penalty + jnp.sum(b_i.flatten()**2)
        
        return loss
        
    operands = (log_coeffs, ode_t0_val_i, time_mask_y_i,
                padded_y_i, sigma2, omega2, b_i   )
    
    
    loss_out = jax.lax.cond(is_bad_state, bad_path, good_path, operands)
    
    #jax.debug.print("""
    #                -----
    #                b_i: {b_i}
    #                -----
    #                b_i_work: {b_i_work}
    #                -----
    #                model_coeffs_i: {model_coeffs_i}
    #                -----
    #                solver_coeffs: {solver_coeffs}
    #                -----
    #                padded_pred_y_i: {padded_pred_y_i}
    #                -----
    #                masked_residuals_i: {masked_residuals_i}
    #                -----
    #                sum_sq_residuals: {sum_sq_residuals}
    #                -----
    #                log_likelihood_constant: {log_likelihood_constant}
    #                -----
    #                neg2_ll_data: {neg2_ll_data}
    #                -----
    #                loss: {loss}
    #                -----
    #                loss_out: {loss_out}
    #                
    #                """,
    #                b_i = b_i.shape,
    #                b_i_work = b_i_work.shape, 
    #                model_coeffs_i = model_coeffs_i.shape, 
    #                solver_coeffs = solver_coeffs.shape, 
    #                padded_pred_y_i = padded_pred_y_i.shape, 
    #                masked_residuals_i = masked_residuals_i.shape, 
    #                sum_sq_residuals = sum_sq_residuals.shape, 
    #                log_likelihood_constant = log_likelihood_constant.shape, 
    #                neg2_ll_data = neg2_ll_data.shape, 
    #                loss = loss,
    #                loss_out = loss_out
    #                
    #                
    #                )
    #jax.debug.print("model_coeffs_i coeffs calc AND state: EXP( {s} + {x} ) = {y}, State: {z}, Loss: {l}",
    #                s = data_contribution_i,
    #                x = combined_coeffs,
    #                y = model_coeffs_i,
    #                z = is_bad_state, 
    #                l = loss_out
    #                )

    #jax.debug.print("Inner Loss Out val: {s}", s = loss_out)
    return loss_out

def FOCE_inner_loss_fn(
    b_i,  # The parameters we are optimizing (random effects)
    # --- Static data for this subject (won't change during inner opt) ---
    padded_y_i,
    #unpadded_y_i_len,
    subject_coeff_w_fe_i,
    sigma2_add,
    sigma_prop,
    omega2,
    ode_t0_val_i,
    time_mask_y_i,
    n_random_effects,
    compiled_ivp_solver,
    pop_coeff_w_bi_idx,
    use_surrogate_neg2ll,
    estimate_safe_log_coeffs_inner,
    
    log_ode_coeff_extreme_upper_clip_inner,
    log_ode_coeff_extreme_lower_clip_inner,
    eta_for_log_scale_coeff_upper_clip,
    eta_for_log_scale_coeff_lower_clip,
    
    subject_idx_i,
    use_jax_debug_print,
    subject_for_log_idx,
    
    internal_chain, 
    dose_mass_i,
    subject_ode_active_status_i,
    
    optimistix_inner_opt = True,
    
    
    ):
    """
    Calculates the conditional negative 2 log-likelihood for a single subject.
    This function is pure and written entirely in JAX.
    """
    
    print("Compiling `FOCE_inner_loss_fn`")
    # Combine population and random effects to get subject-specific coefficients
    # This assumes b_i are additive adjustments on the log-scale
    b_i_unsafe = b_i
    if optimistix_inner_opt:
        b_i_is_unsafe = jnp.any(b_i_unsafe > eta_for_log_scale_coeff_upper_clip) | jnp.any(b_i_unsafe < eta_for_log_scale_coeff_lower_clip)
        b_i_safe = jnp.clip(b_i_unsafe,
                            eta_for_log_scale_coeff_lower_clip,
                            eta_for_log_scale_coeff_upper_clip)
    b_i_work = jnp.zeros(subject_coeff_w_fe_i.shape[-1])
    b_i_work = b_i_work.at[pop_coeff_w_bi_idx].set(b_i_safe)
    #jax.debug.print("pop_coeff_i shape: {s}", s = pop_coeff_i.shape)
    #jax.debug.print("pop_coeff_i val: {s}", s = pop_coeff_i)
    #jax.debug.print("b_i_work shape: {s}", s = b_i_work.shape)
    #jax.debug.print("b_i_work val: {s}", s = b_i_work)
    
    log_coeffs_unsafe = subject_coeff_w_fe_i + b_i_work
    
    #jax.debug.print("model_coeffs_i shape: {s}", s = model_coeffs_i.shape)
    #jax.debug.print("model_coeffs_i val: {s}", s = model_coeffs_i)
    #jax.debug.print("combined_coeffs calc: {s} + {x} = {y}", s = pop_coeff_i, x = b_i_work, y = combined_coeffs)
    
    log_coeffs_are_unsafe = jnp.any(b_i_unsafe > log_ode_coeff_extreme_upper_clip_inner) | jnp.any(b_i_unsafe < log_ode_coeff_extreme_lower_clip_inner)
    log_coeffs = jnp.clip(log_coeffs_unsafe, 
                          log_ode_coeff_extreme_lower_clip_inner, 
                          log_ode_coeff_extreme_upper_clip_inner,
                          )
    
    
    #jax.lax.cond(is_bad_state, true_branch, false_branch )
    #jax.debug.print("No EXP Inner Bad State Status: {s}", s = is_bad_state)
    
    #solver_coeffs = jnp.where(is_bad_state, safe_coeffs, model_coeffs_i)
    solver_coeffs = prepare_log_coeffs_for_solver(log_coeffs=log_coeffs, internal_chain=False)
    # --- Data Likelihood Part ---
    # Solve the ODE for this individual with the current b_i guess
    #jax.debug.print("model_coeffs_i shape: {s}", s = model_coeffs_i.shape)
    #jax.debug.print("ode_t0_val_i shape: {s}", s = ode_t0_val_i.shape)
    
    #_solver_model_coeffs_i = jnp.reshape(solver_coeffs, (1, -1))
    #_ode_t0_val_i = jnp.reshape(ode_t0_val_i, (1, -1))
    #jax.debug.print("model_coeffs_i shape: {s}", s = model_coeffs_i.shape)
    #jax.debug.print("ode_t0_val_i shape: {s}", s = ode_t0_val_i.shape)
    #jax.debug.print("Solving Inner Optmizer IVP . . .")
    inner_debug_print = False
    if use_jax_debug_print and inner_debug_print:
        jax.debug.print("""
Subject {subject_idx_i} ===========

ode_active_status:
{subject_ode_active_status_i}

solver_coeffs:
{solver_coeffs}


ode_t0_val_i:
{ode_t0_val_i}

dose_mass_i:
{dose_mass_i}

time_mask_y_i:
{time_mask_y_i}

padded_y_i:
{padded_y_i}

sigma2_add:
{sigma2_add}

sigma_prop:
{sigma_prop}

End Subject {subject_idx_i} =============
                    """,
            subject_ode_active_status_i = subject_ode_active_status_i,
            subject_idx_i = subject_idx_i,
            solver_coeffs = solver_coeffs,
            ode_t0_val_i = ode_t0_val_i,
            dose_mass_i = dose_mass_i,
            time_mask_y_i = time_mask_y_i,
            padded_y_i = padded_y_i,
            sigma2_add = sigma2_add,
            sigma_prop = sigma_prop,
                    
                    )
    #for ode_i_ivp_solver in compiled_ivp_solver:
    total_data_loss = 0.0
    any_ode_failed = False
    ode_data_loss = jnp.zeros(subject_ode_active_status_i.shape[-1])
    for ode_idx, _ode_i_ivp_solver in enumerate(compiled_ivp_solver):
        #this control statements should be jax.lax.cond
        ode_i_subject_is_active_tracer = subject_ode_active_status_i[ode_idx]

        def compute_active_ode_loss(operands):
            
            (_ode_i_ode_t0_val_i,
            _ode_i_solver_coeffs,
            _ode_i_dose_mass_i,
            _ode_i_time_mask_y_i,
            _ode_i_padded_y_i,
            _ode_i_sigma2_add,
            _ode_i_sigma_prop,) = operands
            
            _ode_i_ode_t0_val_i = jnp.where(ode_i_subject_is_active_tracer, _ode_i_ode_t0_val_i, 0.0) 
            #_ode_i_solver_coeffs = jnp.where(ode_i_subject_is_active_tracer, _ode_i_solver_coeffs, 0.0) 
            _ode_i_dose_mass_i = jnp.where(ode_i_subject_is_active_tracer, _ode_i_dose_mass_i, 0.0)
            _ode_i_time_mask_y_i = jnp.where(ode_i_subject_is_active_tracer, _ode_i_time_mask_y_i, 0.0)
            
            _ode_i_padded_full_preds_i, ode_i_padded_pred_y_i = _ode_i_ivp_solver( _ode_i_ode_t0_val_i,
                                                                    _ode_i_solver_coeffs, 
                                                                    _ode_i_dose_mass_i
                                                                    )
            #jax.debug.print("padded_preds_i shape: {s}", s = padded_pred_y_i.shape)
            #jax.debug.print("time_mask_y_i shape: {s}", s = time_mask_y_i.shape)
            #jax.debug.print("padded_y_i shape: {s}", s = padded_y_i.shape)
            
            is_nan_pred = jnp.isnan(ode_i_padded_pred_y_i).any() | jnp.isinf(ode_i_padded_pred_y_i).any() | ~jnp.isfinite(ode_i_padded_pred_y_i).any()
            ode_i_padded_pred_y_i = jnp.where(is_nan_pred, 0.0, ode_i_padded_pred_y_i)
            
            _ode_i_masked_residuals_i = jnp.where(_ode_i_time_mask_y_i, _ode_i_padded_y_i - ode_i_padded_pred_y_i, 0.0).flatten()
            # Compute residuals only for observed time points
            #jax.debug.print("masked_residuals_i shape: {s}", s = masked_residuals_i.shape)
            #n_t = unpadded_y_i_len # Number of actual observations for subject i
            #jax.debug.print("unpadded_y_i_len shape: {s}", s = unpadded_y_i_len.shape)

            #sigma2_combined is either a vector of shape n, in which case sigma_prop and sigma2_add are floats
            # or matrix of shape nxn, in which case sigma_prop and sigma2_add are nxn matrices
            #the following operations are ONLY for the vector case
            _sigma2_combined = ((_ode_i_sigma_prop * ode_i_padded_pred_y_i)**2) + (_ode_i_sigma2_add)
            #pretty sure the jnp.where clip below cannot come into play because of the clipping I do 
            #during the unpacking phase. 
            _sigma2_combined = jnp.where(_sigma2_combined < 1e-12, 1e-12, _sigma2_combined)
            
            if use_surrogate_neg2ll:
                log_likelihood_constant = jnp.log(_sigma2_combined)
            else:
                log_likelihood_constant = jnp.log(2 * jnp.pi) + jnp.log(_sigma2_combined)
            #tmp_ll_const = jnp.repeat(log_likelihood_constant, time_mask_y_i.shape[0])
            n_t_term = jnp.sum(jnp.where(_ode_i_time_mask_y_i, log_likelihood_constant, 0.0))
            
            weighted_sq_resid = (_ode_i_masked_residuals_i ** 2) / _sigma2_combined
            residuals_term = jnp.sum(jnp.where(_ode_i_time_mask_y_i, weighted_sq_resid, 0.0))
            loss_data = n_t_term + residuals_term
            #loss_data = jnp.where(is_nan_pred, 1e12, loss_data)
            
            #below does not work when n_t is different for each subject
            #apparently this litteraly lays out a loop like 'sum jnp.log( . . . ) n_t times'
            #which means this line has a different length when n_t is not the same for all subs
            #neg2_ll_data = (n_t * jnp.log(2 * jnp.pi) 
            #                + n_t * jnp.log(_sigma2) 
            #                + sum_sq_residuals / _sigma2)
            if use_jax_debug_print and inner_debug_print:
                jax.debug.print("Subject {subject_idx_i} ODE{ode_idx} Inner Loss: {loss_data}", loss_data = loss_data, subject_idx_i = subject_idx_i,ode_idx=ode_idx )
            return loss_data, is_nan_pred

        operand_tuple =  (ode_t0_val_i[ode_idx],
         solver_coeffs[ode_idx, :],
         dose_mass_i[ode_idx],
         time_mask_y_i[ode_idx],
         padded_y_i[ode_idx],
        sigma2_add[ode_idx],
         sigma_prop[ode_idx],)
        if use_jax_debug_print and inner_debug_print:
            jax.debug.print(
                        """
INNER PER ODE LOOP Subject {subject_idx_i} ===========

ode_idx:
{ode_idx}

ode_i_subject_is_active_tracer
{ode_i_subject_is_active_tracer}



END Subject {subject_idx_i} ===========
                        """,
                        subject_idx_i = subject_idx_i,
                        ode_idx = ode_idx, 
                        ode_i_subject_is_active_tracer = ode_i_subject_is_active_tracer,
                        
                        
                        )
        
        #ode_i_data_loss = jax.lax.cond(
        #    ode_i_subject_is_active_tracer,         # The boolean tensor
        #    compute_active_ode_loss,  # Function to run if True
        #    lambda x: 0.0,            # Function to run if False
        #    operand_tuple             # Argument passed to both functions
        #)
        ode_i_data_loss, is_nan_pred = compute_active_ode_loss(operand_tuple)
        if use_jax_debug_print and inner_debug_print:
            jax.debug.print("""
SUBJECT {subject_idx_i} Completed Opt for ODE {ode_idx}
ode_i_data_loss:
{ode_i_data_loss}                       
                        """, 
                        subject_idx_i = subject_idx_i,
                        ode_idx = ode_idx, 
                        ode_i_data_loss = ode_i_data_loss,
                        )
        ode_data_loss = ode_data_loss.at[ode_idx].set(ode_i_data_loss)
        total_data_loss = total_data_loss + ode_i_data_loss
        any_ode_failed = any_ode_failed | is_nan_pred
    # --- Prior Penalty Part ---
    #Estimate 1x regardless the # of odes because there is only ONE omega2 matrix
    # Calculate the penalty from the random effects distribution
    # b_i.T @ inv(omega2) @ b_i + log(det(omega2))
    L, low = jax.scipy.linalg.cho_factor(omega2, lower=True)
    log_det_omega2 = 2 * jnp.sum(jnp.log(jnp.diag(L)))
    
    # Use Cholesky solve for stability and efficiency
    prior_penalty = b_i_safe @ jax.scipy.linalg.cho_solve((L, True), b_i_safe)
    if use_surrogate_neg2ll:
        loss_prior = log_det_omega2 + prior_penalty
    else:
        neg2ll_prior = (n_random_effects * jnp.log(2 * jnp.pi) 
                        + log_det_omega2 
                        + prior_penalty)
        loss_prior = neg2ll_prior
    #jax.debug.print("neg2ll_prior shape: {s}", s = neg2ll_prior.shape)
    #jax.debug.print("neg2_ll_data shape: {s}", s = neg2_ll_data.shape)
    loss =  total_data_loss + loss_prior
    is_invalid_inner_state = b_i_is_unsafe | log_coeffs_are_unsafe | any_ode_failed
    loss = jnp.where(is_invalid_inner_state, 1000000000000.0, loss)
    
    if use_jax_debug_print and inner_debug_print:

        jax.debug.print("""
subject_idx_i:
{subject_idx_i}                            

subject_coeff_w_fe_i:
{subject_coeff_w_fe_i}

b_i:
{b_i}

b_i_unsafe:
{b_i_unsafe}

b_i_safe:
{b_i_safe}

b_i_work:
{b_i_work}

log_coeffs_unsafe:
{log_coeffs_unsafe}

log_coeffs:
{log_coeffs}

loss:
{loss}

total_loss_data:
{total_data_loss}

ode_data_loss:
{ode_data_loss}

loss_prior:
{loss_prior}


        
                   """, 
    subject_idx_i = subject_idx_i,
   subject_coeff_w_fe_i = subject_coeff_w_fe_i,
log_coeffs_unsafe = log_coeffs_unsafe,
log_coeffs = log_coeffs,  
b_i = b_i,
b_i_unsafe = b_i_unsafe,
b_i_work = b_i_work,
b_i_safe = b_i_safe, 
loss = loss,
total_data_loss = total_data_loss,
loss_prior = loss_prior,    
ode_data_loss = ode_data_loss         
   )
    
    
    return loss

def FOCE_inner_loss_fn_unsafe(
    b_i,  # The parameters we are optimizing (random effects)
    # --- Static data for this subject (won't change during inner opt) ---
    padded_y_i,
    #unpadded_y_i_len,
    pop_coeff_i,
    data_contribution_i,
    sigma2,
    omega2,
    ode_t0_val_i,
    time_mask_y_i,
    n_random_effects,
    compiled_ivp_solver,
    pop_coeff_w_bi_idx,
    use_surrogate_neg2ll,
    ):
    """
    Calculates the conditional negative 2 log-likelihood for a single subject.
    This function is pure and written entirely in JAX.
    """
    
    print("Compiling `FOCE_inner_loss_fn` WITHOUT LAX")
    # Combine population and random effects to get subject-specific coefficients
    # This assumes b_i are additive adjustments on the log-scale
    b_i_work = jnp.zeros(pop_coeff_i.shape[0])
    b_i_work = b_i_work.at[pop_coeff_w_bi_idx].set(b_i)
    #jax.debug.print("pop_coeff_i shape: {s}", s = pop_coeff_i.shape)
    #jax.debug.print("pop_coeff_i val: {s}", s = pop_coeff_i)
    #jax.debug.print("b_i_work shape: {s}", s = b_i_work.shape)
    #jax.debug.print("b_i_work val: {s}", s = b_i_work)
    combined_coeffs = pop_coeff_i + b_i_work
    log_coeffs = data_contribution_i + combined_coeffs
    is_bad_state_log = jnp.any(log_coeffs > 700) | jnp.any(log_coeffs < -20)
    #jax.debug.print("No EXP Inner Bad State Status: {s}", s = is_bad_state_log)
    #model_coeffs_i = jnp.exp(log_coeffs)
    model_coeffs_i = jnp.exp(data_contribution_i + combined_coeffs)
    #jax.debug.print("model_coeffs_i shape: {s}", s = model_coeffs_i.shape)
    #jax.debug.print("model_coeffs_i val: {s}", s = model_coeffs_i)
    #jax.debug.print("combined_coeffs calc: {s} + {x} = {y}", s = pop_coeff_i, x = b_i_work, y = combined_coeffs)
    is_bad_state = jnp.any(~jnp.isfinite(model_coeffs_i)) | jnp.any(model_coeffs_i < 1e-9)
    #jax.debug.print("Inner Bad State Status: {s}", s = is_bad_state)
    safe_coeffs = jnp.ones_like(model_coeffs_i)
    solver_coeffs = jnp.where(is_bad_state, safe_coeffs, model_coeffs_i)
    #solver_coeffs = model_coeffs_i
    # --- Data Likelihood Part ---
    # Solve the ODE for this individual with the current b_i guess
    #jax.debug.print("model_coeffs_i shape: {s}", s = model_coeffs_i.shape)
    #jax.debug.print("ode_t0_val_i shape: {s}", s = ode_t0_val_i.shape)
    
    #_solver_model_coeffs_i = jnp.reshape(solver_coeffs, (1, -1))
    #_ode_t0_val_i = jnp.reshape(ode_t0_val_i, (1, -1))
    #jax.debug.print("model_coeffs_i shape: {s}", s = model_coeffs_i.shape)
    #jax.debug.print("ode_t0_val_i shape: {s}", s = ode_t0_val_i.shape)
    #jax.debug.print("Solving Inner Optmizer IVP . . .")
    padded_full_preds_i, padded_pred_y_i = compiled_ivp_solver( ode_t0_val_i, solver_coeffs,)
    #jax.debug.print("padded_preds_i shape: {s}", s = padded_pred_y_i.shape)
    #jax.debug.print("time_mask_y_i shape: {s}", s = time_mask_y_i.shape)
    #jax.debug.print("padded_y_i shape: {s}", s = padded_y_i.shape)
    masked_residuals_i = jnp.where(time_mask_y_i, padded_y_i - padded_pred_y_i, 0.0).flatten()
    # Compute residuals only for observed time points
    #jax.debug.print("masked_residuals_i shape: {s}", s = masked_residuals_i.shape)
    #n_t = unpadded_y_i_len # Number of actual observations for subject i
    #jax.debug.print("unpadded_y_i_len shape: {s}", s = unpadded_y_i_len.shape)
    sum_sq_residuals = jnp.sum(masked_residuals_i**2)
    #jax.debug.print("sum_sq_residuals shape: {s}", s = sum_sq_residuals.shape)
    # This assumes an additive error model, as in the original code
    _sigma2 = sigma2[0]
    if use_surrogate_neg2ll:
        log_likelihood_constant = jnp.log(_sigma2)
    else:
        log_likelihood_constant = jnp.log(2 * jnp.pi) + jnp.log(_sigma2)
    #tmp_ll_const = jnp.repeat(log_likelihood_constant, time_mask_y_i.shape[0])
    n_t_term = jnp.sum(jnp.where(time_mask_y_i, log_likelihood_constant, 0.0))
    residuals_term = sum_sq_residuals / _sigma2
    loss_data = n_t_term + residuals_term
    
    #below does not work when n_t is different for each subject
    #apparently this litteraly lays out a loop like 'sum jnp.log( . . . ) n_t times'
    #which means this line has a different length when n_t is not the same for all subs
    #neg2_ll_data = (n_t * jnp.log(2 * jnp.pi) 
    #                + n_t * jnp.log(_sigma2) 
    #                + sum_sq_residuals / _sigma2)

    # --- Prior Penalty Part ---
    # Calculate the penalty from the random effects distribution
    # b_i.T @ inv(omega2) @ b_i + log(det(omega2))
    L, low = jax.scipy.linalg.cho_factor(omega2, lower=True)
    log_det_omega2 = 2 * jnp.sum(jnp.log(jnp.diag(L)))
    
    # Use Cholesky solve for stability and efficiency
    prior_penalty = b_i @ jax.scipy.linalg.cho_solve((L, True), b_i)
    if use_surrogate_neg2ll:
        loss_prior = log_det_omega2 + prior_penalty
    else:
        neg2ll_prior = (n_random_effects * jnp.log(2 * jnp.pi) 
                        + log_det_omega2 
                        + prior_penalty)
        loss_prior = neg2ll_prior
    #jax.debug.print("neg2ll_prior shape: {s}", s = neg2ll_prior.shape)
    #jax.debug.print("neg2_ll_data shape: {s}", s = neg2_ll_data.shape)
    loss =  loss_data + loss_prior
    
    large_penalty = 1e12
    loss_out = jnp.where(is_bad_state, large_penalty, loss)
    #jax.debug.print("""
    #                -----
    #                b_i: {b_i}
    #                -----
    #                b_i_work: {b_i_work}
    #                -----
    #                model_coeffs_i: {model_coeffs_i}
    #                -----
    #                solver_coeffs: {solver_coeffs}
    #                -----
    #                padded_pred_y_i: {padded_pred_y_i}
    #                -----
    #                masked_residuals_i: {masked_residuals_i}
    #                -----
    #                sum_sq_residuals: {sum_sq_residuals}
    #                -----
    #                log_likelihood_constant: {log_likelihood_constant}
    #                -----
    #                neg2_ll_data: {neg2_ll_data}
    #                -----
    #                loss: {loss}
    #                -----
    #                loss_out: {loss_out}
    #                
    #                """,
    #                b_i = b_i.shape,
    #                b_i_work = b_i_work.shape, 
    #                model_coeffs_i = model_coeffs_i.shape, 
    #                solver_coeffs = solver_coeffs.shape, 
    #                padded_pred_y_i = padded_pred_y_i.shape, 
    #                masked_residuals_i = masked_residuals_i.shape, 
    #                sum_sq_residuals = sum_sq_residuals.shape, 
    #                log_likelihood_constant = log_likelihood_constant.shape, 
    #                neg2_ll_data = neg2_ll_data.shape, 
    #                loss = loss,
    #                loss_out = loss_out
    #                
    #                
    #                )
    #jax.debug.print("model_coeffs_i coeffs calc AND state: EXP( {s} + {x} ) = {y}, State: {z}, Loss: {l}",
    #                s = data_contribution_i,
    #                x = combined_coeffs,
    #                y = model_coeffs_i,
    #                z = is_bad_state, 
    #                l = loss_out
    #                )

    #jax.debug.print("Inner Loss Out val: {s}", s = loss_out)
    return loss_out

def foc_interaction_term(all_hessians: jnp.ndarray, jitter: float = 1e-6) -> jnp.ndarray:
    """
    Calculates the FOCEi interaction term in a vectorized manner.

    Args:
        all_hessians: A batched array of Hessian matrices, with shape
                      (num_subjects, n_params, n_params).
        jitter: A small value added to the diagonal for numerical stability.

    Returns:
        A scalar JAX array containing the interaction term.
    """
    # 1. Add a small "jitter" to the diagonal of each Hessian.
    # This improves numerical stability and helps ensure the matrices are
    # positive-definite, preventing the Cholesky decomposition from failing.
    num_params = all_hessians.shape[-1]
    jitter_matrix = jnp.eye(num_params) * jitter
    stable_hessians = all_hessians + jitter_matrix

    # 2. Perform Cholesky decomposition on the entire batch of Hessians at once.
    # `cholesky` will operate on the last two dimensions.
    try:
        L = jnp.linalg.cholesky(stable_hessians)
    except Exception as e:
        # This will only be caught in eager mode, but it's good for debugging.
        print("Cholesky decomposition failed. Hessians may not be positive-definite.")
        raise e

    # 3. Extract the diagonal elements from each matrix in the batch.
    # The result `diags` will have a shape of (num_subjects, n_params).
    diags = jnp.diagonal(L, axis1=-2, axis2=-1)
    
    # 4. Calculate the log-determinant for each subject.
    # This sums the log-diagonals over the last axis. The result is a
    # vector of shape (num_subjects,).
    # We use nan_to_num to handle cases where a diagonal is zero or negative.
    log_determinants = 2 * jnp.sum(jnp.nan_to_num(jnp.log(diags), nan=0.0, neginf=-1e6), axis=-1)

    # 5. Sum the log-determinants across all subjects for the final term.
    interaction_term = jnp.sum(log_determinants)
    
    return interaction_term

def estimate_foce_curvature_penalty_chol(all_hessians: jnp.ndarray,omega2:jnp.ndarray ,jitter: float = 1e-6, **kwargs) -> jnp.ndarray:
    """
    Calculates the FOCEi interaction term using a stable Cholesky decomposition.

    Args:
        all_hessians: A batched array of Hessian matrices, with shape
                      (num_subjects, n_params, n_params).
        jitter: A small value added to the diagonal for numerical stability.

    Returns:
        A scalar JAX array containing the interaction term.
    """
    #estimate inv(omega2)
    L, _ = jax.scipy.linalg.cho_factor(omega2, lower=True)
    # 2. Create an identity matrix of the same size
    identity = jnp.eye(omega2.shape[0], dtype=omega2.dtype)
    # 3. Efficiently solve for the inverse using the Cholesky factor
    inv_omega2 = jax.scipy.linalg.cho_solve((L, True), identity)
    
    # 1. Stabilize: Add jitter to the diagonal of each Hessian to ensure
    #    they are all strictly positive-definite.
    num_params = all_hessians.shape[-1]
    jitter_matrix = jnp.eye(num_params) * jitter
    stable_hessians = all_hessians + jitter_matrix
    
    inner_term = (stable_hessians/2.0) + inv_omega2

    # 2. Calculate: Perform Cholesky decomposition on the stabilized matrices.
    #    This is now guaranteed to be safe.
    L = jnp.linalg.cholesky(inner_term)

    # 3. Extract the diagonal elements from each Cholesky factor `L`.
    diags = jnp.diagonal(L, axis1=-2, axis2=-1)
    
    # 4. Compute the log-determinant from the diagonals.
    #    The log-determinant of H is 2 * sum(log(diag(L))).
    #    We use nan_to_num as a final safeguard against log(0) if jitter is
    #    insufficient, preventing NaNs from poisoning the entire loss.
    curvature_penalty_i = 2 * jnp.sum(jnp.nan_to_num(jnp.log(diags), nan=0.0, neginf=0.0), axis=-1)

    # 5. Sum across all subjects for the final interaction term.
    curvature_penalty = jnp.sum(curvature_penalty_i)

    return curvature_penalty, curvature_penalty_i

def estimate_GN_H_FOCEi_outer_i(J_i, pred_masked_y_i, sigma2_add, sigma_prop, use_unsafe_curvature_grad ):
    if use_unsafe_curvature_grad:
        J_i_stopped = J_i
    else:
        J_i_stopped = jax.lax.stop_gradient(J_i)
    sigma2_combined = ((sigma_prop * pred_masked_y_i)**2) + sigma2_add
    use_sigma2_full = False
    if use_sigma2_full:
        L_sigma2_combined, _ = jax.scipy.linalg.cho_factor(sigma2_combined, lower=True)
        identity = jnp.eye(sigma2_combined.shape[0], dtype=sigma2_combined.dtype)
        inv_sigma2_combined = jax.scipy.linalg.cho_solve((L_sigma2_combined, True), identity)
    else:
        inv_sigma2_combined = jnp.diag(1.0/sigma2_combined)
        
    H_data = 2 * (J_i_stopped.T @ inv_sigma2_combined @ J_i_stopped)
    dR_df = 2 * (sigma_prop**2) * pred_masked_y_i
    dR_deta = dR_df[:, None] * J_i_stopped
    if use_sigma2_full:
        # Matrix multiplication for the correlated case
        c_eta_eta = inv_sigma2_combined @ dR_deta
    else:
        # Element-wise division for the independent case (Faster)
        c_eta_eta = dR_deta / sigma2_combined[:, None]
    H_extra = c_eta_eta.T @ c_eta_eta
    
    H = H_data + H_extra
    
    return H

def estimate_GN_H_FOCEi_outer(J, sigma2_add, sigma_prop, pred_y_masked, use_unsafe_curvature_grad, **kwargs):

    #why not also bake in sigma and omega?
    est_fun = partial(estimate_GN_H_FOCEi_outer_i, use_unsafe_curvature_grad = use_unsafe_curvature_grad)
    vmapped_estimator = jax.vmap(est_fun, in_axes=(0, 0, None, None))
    
    H = vmapped_estimator(J, pred_y_masked, sigma2_add, sigma_prop)
    
    return H

def estimate_GN_H_FOCE_outer_i(J_i, pred_masked_y_i, sigma2_add, sigma_prop, use_unsafe_curvature_grad):
    if use_unsafe_curvature_grad:
        J_i_stopped = J_i
    else:
        J_i_stopped = jax.lax.stop_gradient(J_i)
    sigma2_combined = ((sigma_prop * pred_masked_y_i)**2) + sigma2_add
    
    use_sigma2_full = False
    if use_sigma2_full:
        L_sigma2_combined, _ = jax.scipy.linalg.cho_factor(sigma2_combined, lower=True)
        identity = jnp.eye(sigma2_combined.shape[0], dtype=sigma2_combined.dtype)
        inv_sigma2_combined = jax.scipy.linalg.cho_solve((L_sigma2_combined, True), identity)
    else:
        inv_sigma2_combined = jnp.diag(1.0/sigma2_combined)
    
    H_data = 2 * (J_i_stopped.T @ inv_sigma2_combined @ J_i_stopped)

    H = H_data
    
    return H

def estimate_GN_H_FOCE_outer(J, sigma2_add, sigma_prop, pred_y_masked,use_unsafe_curvature_grad, **kwargs):
    est_fun = partial(estimate_GN_H_FOCE_outer_i, use_unsafe_curvature_grad = use_unsafe_curvature_grad)
    vmapped_estimator = jax.vmap(est_fun, in_axes=(0, 0, None, None))
    
    H = vmapped_estimator(J, pred_y_masked, sigma2_add, sigma_prop,)
    
    return H

def estimate_GN_H_passthrough(H, **kwargs):
    return H


def estimate_log_det_h_passthrough(all_hessians, n_subjects, **kwargs):
    log_det_h_placeholder = 0.0
    log_det_h_i_placeholder = jnp.zeros(n_subjects)
    return log_det_h_placeholder, log_det_h_i_placeholder

def estimate_b_i_foce_passthrough(initial_b_i_batch, **kwargs):
    hessian_placeholder = 0.0
    inner_loss_placeholder = 0.0
    return initial_b_i_batch, hessian_placeholder, inner_loss_placeholder

def estimate_b_i_fo_passthrough(b_i, **kwargs):
    return b_i

def sum_neg2ll_terms_passthrough(neg2ll, **kwargs):
    grad_objective = neg2ll
    loss_objective = neg2ll
    return grad_objective, loss_objective

def focei_sum_neg2ll_terms(neg2ll, interaction_term, **kwargs):
    grad_objective = neg2ll + interaction_term
    loss_objective = neg2ll
    return grad_objective, loss_objective

class FOCEi_approx_neg2ll_loss_jax():
    """FOCEi loss for use as the `jax_loss` init argument for `CompartmentalModel`. 
    This version DOES NOT support `jax.grad` or finite differences via `finitediffx.fgrad`
    
    """
    def __init__(self):
        warnings.warn(f"""The `jax_loss` {self.__name__} only supports gradient estimation with Scipy's finite difference.
                      `FOCEi_approx_neg2ll_loss_jax_fdxOUTER` supports gradient estimation with finitediffx. There is 
                      currently no implementation of FOCEi supporting jax.grad and thus this objective is quite slow. 
                      You may be better off simply fitting a fully bayesian pymc model. The time to fit with pymc
                      will be about the same as this objective, and the richness of the pymc result is much greater.
                      """)
        self.loss_val_idx = 0
        self.grad_val_idx = 1
        self.grad_is_fdx = True
    
    @staticmethod
    def loss_fn(
    pop_coeff, 
    sigma2, 
    omega2, 
    theta, 
    theta_data,
    padded_y,
    unpadded_y_len,
    time_mask_y,
    time_mask_J,
    compiled_augdyn_ivp_solver_arr,
    compiled_augdyn_ivp_solver_novmap_arr,
    compiled_2ndorder_augdyn_ivp_solver_arr,
    compiled_2ndorder_augdyn_ivp_solver_novmap_arr,
    compiled_ivp_solver_arr,
    compiled_ivp_solver_novmap_arr,
    ode_t0_vals,
    pop_coeff_for_J_idx,
    use_surrogate_neg2ll,
    optimizer_inner_tol = None, 
    inner_optimizer_maxiter = None,
    **kwargs,
    ):
        print("Compiling `FOCEi_approx_neg2ll_loss_jax`")
        loss = approx_neg2ll_loss_jax(
            pop_coeff = pop_coeff, 
            sigma2 = sigma2, 
            omega2 = omega2, 
            theta = theta, 
            theta_data = theta_data,
            padded_y = padded_y,
            unpadded_y_len = unpadded_y_len,
            time_mask_y = time_mask_y,
            time_mask_J = time_mask_J,
            compiled_augdyn_ivp_solver_arr = compiled_augdyn_ivp_solver_arr,
            compiled_augdyn_ivp_solver_novmap_arr = compiled_augdyn_ivp_solver_novmap_arr,
            compiled_2ndorder_augdyn_ivp_solver_arr = compiled_2ndorder_augdyn_ivp_solver_arr,
            compiled_2ndorder_augdyn_ivp_solver_novmap_arr = compiled_2ndorder_augdyn_ivp_solver_novmap_arr,
            compiled_ivp_solver_arr = compiled_ivp_solver_arr,
            compiled_ivp_solver_novmap_arr = compiled_ivp_solver_novmap_arr,
            ode_t0_vals = ode_t0_vals,
            pop_coeff_for_J_idx = pop_coeff_for_J_idx,
            compiled_estimate_b_i_foce = estimate_b_i_vmapped,
            compiled_estimate_b_i_fo = estimate_b_i_fo_passthrough, 
            jittable_estimate_curvature_penalty=estimate_foce_curvature_penalty_chol, 
            jittable_sum_neg2ll_terms=focei_sum_neg2ll_terms,
            use_surrogate_neg2ll = use_surrogate_neg2ll,
            optimizer_inner_tol = optimizer_inner_tol, 
            inner_optimizer_maxiter = inner_optimizer_maxiter,
            
        )
        
        return loss
    @staticmethod
    def grad_method():
        return None, None

class FOCE_approx_neg2ll_loss_jax_iftINNER_ALT():
    """FOCE loss for debugging ONLY. You should not use this loss. 
    
    """
    def __init__(self, bypass_notimplemented = False):

        if bypass_notimplemented:
            self.loss_val_idx = 0
            self.grad_val_idx = 0
            self.grad_is_fdx = False
        else:
            raise NotImplementedError(f"{self.__name__} is for debugging only. Use `FOCE_approx_neg2ll_loss_jax_fdxOUTER` or `FOCE_approx_neg2ll_loss_jax`")
    
    @staticmethod
    def loss_fn(
    pop_coeff, 
    sigma2, 
    omega2, 
    theta, 
    theta_data,
    padded_y,
    unpadded_y_len,
    time_mask_y,
    time_mask_J,
    compiled_augdyn_ivp_solver_arr,
    compiled_augdyn_ivp_solver_novmap_arr,
    compiled_2ndorder_augdyn_ivp_solver_arr,
    compiled_2ndorder_augdyn_ivp_solver_novmap_arr,
    compiled_ivp_solver_arr,
    compiled_ivp_solver_novmap_arr,
    ode_t0_vals,
    pop_coeff_for_J_idx,
    use_surrogate_neg2ll,
    optimizer_inner_tol = None, 
    inner_optimizer_maxiter = None,
    **kwargs,
    ):
        print("Compiling `FOCE_approx_neg2ll_loss_jax`")
        loss = approx_neg2ll_loss_jax(
            pop_coeff = pop_coeff, 
            sigma2 = sigma2, 
            omega2 = omega2, 
            theta = theta, 
            theta_data = theta_data,
            padded_y = padded_y,
            unpadded_y_len = unpadded_y_len,
            time_mask_y = time_mask_y,
            time_mask_J = time_mask_J,
            compiled_augdyn_ivp_solver_arr = compiled_augdyn_ivp_solver_arr,
            compiled_augdyn_ivp_solver_novmap_arr = compiled_augdyn_ivp_solver_novmap_arr,
            compiled_2ndorder_augdyn_ivp_solver_arr = compiled_2ndorder_augdyn_ivp_solver_arr,
            compiled_2ndorder_augdyn_ivp_solver_novmap_arr = compiled_2ndorder_augdyn_ivp_solver_novmap_arr,
            compiled_ivp_solver_arr = compiled_ivp_solver_arr,
            compiled_ivp_solver_novmap_arr = compiled_ivp_solver_novmap_arr,
            ode_t0_vals = ode_t0_vals,
            pop_coeff_for_J_idx = pop_coeff_for_J_idx,
            compiled_estimate_b_i_foce = estimate_b_i_vmapped_ift_ALT,
            compiled_estimate_b_i_fo = estimate_b_i_fo_passthrough, 
            jittable_estimate_curvature_penalty=estimate_log_det_h_passthrough, 
            jittable_sum_neg2ll_terms=sum_neg2ll_terms_passthrough,
            use_surrogate_neg2ll = use_surrogate_neg2ll,
            optimizer_inner_tol = optimizer_inner_tol, 
            inner_optimizer_maxiter = inner_optimizer_maxiter,
            
        )
        
        return loss
    @staticmethod
    def grad_method():
        return jax.grad, jax.value_and_grad

class FOCEi_LindstromBates_approx_neg2ll_loss_jax_iftINNER():
    """FOCE loss for debugging ONLY. You should not use this loss. 
    
    """
    def __init__(self, bypass_notimplemented = False):
        #if bypass_notimplemented:
        self.loss_val_idx = 0
        self.grad_val_idx = 0
        self.grad_is_fdx = False
        #else:
        #    raise NotImplementedError(f"{self.__name__} is for debugging only. Use `FOCE_approx_neg2ll_loss_jax_fdxOUTER` or `FOCE_approx_neg2ll_loss_jax`")
    @staticmethod
    def loss_fn(
    pop_coeff, 
    sigma2, 
    omega2, 
    theta, 
    theta_data,
    padded_y,
    unpadded_y_len,
    time_mask_y,
    time_mask_J,
    compiled_augdyn_ivp_solver_arr,
    compiled_augdyn_ivp_solver_novmap_arr,
    compiled_2ndorder_augdyn_ivp_solver_arr,
    compiled_2ndorder_augdyn_ivp_solver_novmap_arr,
    compiled_ivp_solver_arr,
    compiled_ivp_solver_novmap_arr,
    ode_t0_vals,
    pop_coeff_for_J_idx,
    use_surrogate_neg2ll,
    use_full_omega,
    raw_incoming_optimizer_vals,
    
    log_ode_coeff_extreme_upper_clip,
    log_ode_coeff_extreme_lower_clip,
    eta_for_log_scale_coeff_upper_clip,
    eta_for_log_scale_coeff_lower_clip,
    
    optimizer_inner_tol = None, 
    inner_optimizer_maxiter = None,
    **kwargs,
    ):
        
        print("Compiling `FOCE_approx_neg2ll_loss_jax`")
        
        estimate_b_i_vmapped_ift_FOCEi = partial(estimate_b_i_vmapped_focei_ift,
                                                interaction_term_objective = interaction_term_objective_passthrough,
                                                )
        loss = approx_neg2ll_loss_jax(
            pop_coeff = pop_coeff, 
            sigma2 = sigma2, 
            omega2 = omega2, 
            theta = theta, 
            theta_data = theta_data,
            padded_y = padded_y,
            unpadded_y_len = unpadded_y_len,
            time_mask_y = time_mask_y,
            time_mask_J = time_mask_J,
            compiled_augdyn_ivp_solver_arr = compiled_augdyn_ivp_solver_arr,
            compiled_augdyn_ivp_solver_novmap_arr = compiled_augdyn_ivp_solver_novmap_arr,
            compiled_2ndorder_augdyn_ivp_solver_arr = compiled_2ndorder_augdyn_ivp_solver_arr,
            compiled_2ndorder_augdyn_ivp_solver_novmap_arr = compiled_2ndorder_augdyn_ivp_solver_novmap_arr,
            compiled_ivp_solver_arr = compiled_ivp_solver_arr,
            compiled_ivp_solver_novmap_arr = compiled_ivp_solver_novmap_arr,
            ode_t0_vals = ode_t0_vals,
            pop_coeff_for_J_idx = pop_coeff_for_J_idx,
            compiled_estimate_b_i_foce = estimate_b_i_vmapped_ift_FOCEi,
            compiled_estimate_b_i_fo = estimate_b_i_fo_passthrough, 
            jittable_estimate_curvature_penalty=estimate_log_det_h_passthrough, 
            jittable_estimate_outer_loss=outer_neg2ll_chol_jit,
            use_surrogate_neg2ll = use_surrogate_neg2ll,
            estimate_H_conc_wrt_eta = estimate_GN_H_passthrough,
            estimate_safe_log_coeffs_inner=ensure_log_coeffs_are_safe, 
            estimate_safe_log_coeffs_outer=ensure_log_coeffs_are_safe,
            optimizer_inner_tol = optimizer_inner_tol, 
            inner_optimizer_maxiter = inner_optimizer_maxiter,
            raw_incoming_optimizer_vals = raw_incoming_optimizer_vals,
            use_full_omega=use_full_omega, 
            
            log_ode_coeff_extreme_upper_clip = log_ode_coeff_extreme_upper_clip,
            log_ode_coeff_extreme_lower_clip = log_ode_coeff_extreme_lower_clip,
            eta_for_log_scale_coeff_upper_clip = eta_for_log_scale_coeff_upper_clip,
            eta_for_log_scale_coeff_lower_clip = eta_for_log_scale_coeff_lower_clip,
            
        )
        
        return loss
    @staticmethod
    def grad_method():
        return jax.grad, jax.value_and_grad
    
class FOCE_LindstromBates_approx_neg2ll_loss_jax_iftINNER():
    """FOCE loss for debugging ONLY. You should not use this loss. 
    
    """
    def __init__(self, bypass_notimplemented = False):
        #if bypass_notimplemented:
        self.loss_val_idx = 0
        self.grad_val_idx = 0
        self.grad_is_fdx = False
        #else:
        #    raise NotImplementedError(f"{self.__name__} is for debugging only. Use `FOCE_approx_neg2ll_loss_jax_fdxOUTER` or `FOCE_approx_neg2ll_loss_jax`")
    @staticmethod
    def loss_fn(
    pop_coeff, 
    sigma2, 
    omega2, 
    theta, 
    theta_data,
    padded_y,
    unpadded_y_len,
    time_mask_y,
    time_mask_J,
    compiled_augdyn_ivp_solver_arr,
    compiled_augdyn_ivp_solver_novmap_arr,
    compiled_2ndorder_augdyn_ivp_solver_arr,
    compiled_2ndorder_augdyn_ivp_solver_novmap_arr,
    compiled_ivp_solver_arr,
    compiled_ivp_solver_novmap_arr,
    ode_t0_vals,
    pop_coeff_for_J_idx,
    use_surrogate_neg2ll,
    use_full_omega,
    raw_incoming_optimizer_vals,
    
    log_ode_coeff_extreme_upper_clip,
    log_ode_coeff_extreme_lower_clip,
    eta_for_log_scale_coeff_upper_clip,
    eta_for_log_scale_coeff_lower_clip,
    
    optimizer_inner_tol = None, 
    inner_optimizer_maxiter = None,
    **kwargs,
    ):
        
        print("Compiling `FOCE_approx_neg2ll_loss_jax`")
        
        estimate_b_i_vmapped_ift_FOCE = partial(estimate_b_i_vmapped_foce_ift,
                                                interaction_term_objective = interaction_term_objective_passthrough,
                                                )
        loss = approx_neg2ll_loss_jax(
            pop_coeff = pop_coeff, 
            sigma2 = sigma2, 
            omega2 = omega2, 
            theta = theta, 
            theta_data = theta_data,
            padded_y = padded_y,
            unpadded_y_len = unpadded_y_len,
            time_mask_y = time_mask_y,
            time_mask_J = time_mask_J,
            compiled_augdyn_ivp_solver_arr = compiled_augdyn_ivp_solver_arr,
            compiled_augdyn_ivp_solver_novmap_arr = compiled_augdyn_ivp_solver_novmap_arr,
            compiled_2ndorder_augdyn_ivp_solver_arr = compiled_2ndorder_augdyn_ivp_solver_arr,
            compiled_2ndorder_augdyn_ivp_solver_novmap_arr = compiled_2ndorder_augdyn_ivp_solver_novmap_arr,
            compiled_ivp_solver_arr = compiled_ivp_solver_arr,
            compiled_ivp_solver_novmap_arr = compiled_ivp_solver_novmap_arr,
            ode_t0_vals = ode_t0_vals,
            pop_coeff_for_J_idx = pop_coeff_for_J_idx,
            compiled_estimate_b_i_foce = estimate_b_i_vmapped_ift_FOCE,
            compiled_estimate_b_i_fo = estimate_b_i_fo_passthrough, 
            jittable_estimate_curvature_penalty=estimate_log_det_h_passthrough, 
            jittable_estimate_outer_loss=outer_neg2ll_chol_jit,
            use_surrogate_neg2ll = use_surrogate_neg2ll,
            estimate_H_conc_wrt_eta = estimate_GN_H_passthrough,
            estimate_safe_log_coeffs_inner=ensure_log_coeffs_are_safe, 
            estimate_safe_log_coeffs_outer=ensure_log_coeffs_are_safe,
            optimizer_inner_tol = optimizer_inner_tol, 
            inner_optimizer_maxiter = inner_optimizer_maxiter,
            raw_incoming_optimizer_vals = raw_incoming_optimizer_vals,
            use_full_omega=use_full_omega,
            
            log_ode_coeff_extreme_upper_clip = log_ode_coeff_extreme_upper_clip,
            log_ode_coeff_extreme_lower_clip = log_ode_coeff_extreme_lower_clip,
            eta_for_log_scale_coeff_upper_clip = eta_for_log_scale_coeff_upper_clip,
            eta_for_log_scale_coeff_lower_clip = eta_for_log_scale_coeff_lower_clip,
            
        )
        
        return loss
    @staticmethod
    def grad_method():
        return jax.grad, jax.value_and_grad

class FOCE_Laplace_approx_neg2ll_loss_jax_iftINNER():
    """FOCE loss for debugging ONLY. You should not use this loss. 
    
    """
    def __init__(self, bypass_notimplemented = False):
        #if bypass_notimplemented:
        self.loss_val_idx = 0
        self.grad_val_idx = 0
        self.grad_is_fdx = False
        #else:
        #    raise NotImplementedError(f"{self.__name__} is for debugging only. Use `FOCE_approx_neg2ll_loss_jax_fdxOUTER` or `FOCE_approx_neg2ll_loss_jax`")
    @staticmethod
    def loss_fn(
    pop_coeff, 
    sigma2_add,
    sigma_prop, 
    omega2, 
    theta, 
    theta_data,
    padded_y,
    unpadded_y_len,
    time_mask_y,
    time_mask_J,
    compiled_augdyn_ivp_solver_arr,
    compiled_augdyn_ivp_solver_novmap_arr,
    compiled_2ndorder_augdyn_ivp_solver_arr,
    compiled_2ndorder_augdyn_ivp_solver_novmap_arr,
    compiled_ivp_solver_arr,
    compiled_ivp_solver_novmap_arr,
    ode_t0_vals,
    pop_coeff_for_J_idx,
    use_surrogate_neg2ll,
    use_full_omega,
    raw_incoming_optimizer_vals,
    
    log_ode_coeff_extreme_upper_clip_outer,
    log_ode_coeff_extreme_lower_clip_outer,
    log_ode_coeff_extreme_upper_clip_inner,
    log_ode_coeff_extreme_lower_clip_inner,
    eta_for_log_scale_coeff_upper_clip,
    eta_for_log_scale_coeff_lower_clip,
    
    subject_idx,
    use_jax_debug_print,
    subject_for_log_idx,
    
    use_additive_sigma, 
    use_proportional_sigma, 
    
    optimizer_inner_tol = None, 
    inner_optimizer_maxiter = None,
    **kwargs,
    ):
        
        print("Compiling `FOCE_approx_neg2ll_loss_jax`")
        
        estimate_b_i_vmapped_ift_FOCE = partial(estimate_b_i_vmapped_foce_ift,
                                                interaction_term_objective = interaction_term_objective_passthrough,
                                                )
        loss = approx_neg2ll_loss_jax(
            pop_coeff = pop_coeff, 
            sigma2_add = sigma2_add,
            sigma_prop = sigma_prop, 
            omega2 = omega2, 
            theta = theta, 
            theta_data = theta_data,
            padded_y = padded_y,
            unpadded_y_len = unpadded_y_len,
            time_mask_y = time_mask_y,
            time_mask_J = time_mask_J,
            compiled_augdyn_ivp_solver_arr = compiled_augdyn_ivp_solver_arr,
            compiled_augdyn_ivp_solver_novmap_arr = compiled_augdyn_ivp_solver_novmap_arr,
            compiled_2ndorder_augdyn_ivp_solver_arr = compiled_2ndorder_augdyn_ivp_solver_arr,
            compiled_2ndorder_augdyn_ivp_solver_novmap_arr = compiled_2ndorder_augdyn_ivp_solver_novmap_arr,
            compiled_ivp_solver_arr = compiled_ivp_solver_arr,
            compiled_ivp_solver_novmap_arr = compiled_ivp_solver_novmap_arr,
            ode_t0_vals = ode_t0_vals,
            pop_coeff_for_J_idx = pop_coeff_for_J_idx,
            compiled_estimate_b_i_foce = estimate_b_i_vmapped_ift_FOCE,
            compiled_estimate_b_i_fo = estimate_b_i_fo_passthrough, 
            jittable_estimate_curvature_penalty=estimate_foce_curvature_penalty_chol, 
            jittable_estimate_outer_loss = estimate_outer_laplace_neg2ll,
            use_surrogate_neg2ll = use_surrogate_neg2ll,
            estimate_H_conc_wrt_eta = estimate_GN_H_FOCE_outer,
            estimate_safe_log_coeffs_inner=ensure_log_coeffs_are_safe, 
            estimate_safe_log_coeffs_outer=ensure_log_coeffs_are_safe,
            optimizer_inner_tol = optimizer_inner_tol, 
            inner_optimizer_maxiter = inner_optimizer_maxiter,
            raw_incoming_optimizer_vals = raw_incoming_optimizer_vals,
            use_full_omega=use_full_omega,
            
            log_ode_coeff_extreme_upper_clip_outer = log_ode_coeff_extreme_upper_clip_outer,
            log_ode_coeff_extreme_lower_clip_outer = log_ode_coeff_extreme_lower_clip_outer,
            log_ode_coeff_extreme_upper_clip_inner = log_ode_coeff_extreme_upper_clip_inner,
            log_ode_coeff_extreme_lower_clip_inner = log_ode_coeff_extreme_lower_clip_inner,
            eta_for_log_scale_coeff_upper_clip = eta_for_log_scale_coeff_upper_clip,
            eta_for_log_scale_coeff_lower_clip = eta_for_log_scale_coeff_lower_clip,
            
            subject_idx = subject_idx,
            use_jax_debug_print = use_jax_debug_print,
            subject_for_log_idx = subject_for_log_idx,
            
            use_additive_sigma = use_additive_sigma, 
            use_proportional_sigma = use_proportional_sigma,
            
            use_unsafe_curvature_grad=False
        )   
        
        return loss
    @staticmethod
    def grad_method():
        return jax.grad, jax.value_and_grad

   
class FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER():
    """FOCE loss for debugging ONLY. You should not use this loss. 
    
    """
    def __init__(self, bypass_notimplemented = False):
        #if bypass_notimplemented:
        self.loss_val_idx = 0
        self.grad_val_idx = 0
        self.grad_is_fdx = False
        #else:
        #    raise NotImplementedError(f"{self.__name__} is for debugging only. Use `FOCE_approx_neg2ll_loss_jax_fdxOUTER` or `FOCE_approx_neg2ll_loss_jax`")
    @staticmethod
    def loss_fn(
    pop_coeff, 
    sigma2_add,
    sigma_prop, 
    omega2, 
    theta, 
    theta_data,
    padded_y,
    unpadded_y_len,
    time_mask_y,
    time_mask_J,
    compiled_augdyn_ivp_solver_arr,
    compiled_augdyn_ivp_solver_novmap_arr,
    compiled_2ndorder_augdyn_ivp_solver_arr,
    compiled_2ndorder_augdyn_ivp_solver_novmap_arr,
    compiled_ivp_solver_arr,
    compiled_ivp_solver_novmap_arr,
    ode_t0_vals,
    pop_coeff_for_J_idx,
    use_surrogate_neg2ll,
    use_full_omega,
    raw_incoming_optimizer_vals,
    
    log_ode_coeff_extreme_upper_clip_outer,
    log_ode_coeff_extreme_lower_clip_outer,
    log_ode_coeff_extreme_upper_clip_inner,
    log_ode_coeff_extreme_lower_clip_inner,
    eta_for_log_scale_coeff_upper_clip,
    eta_for_log_scale_coeff_lower_clip,
    
    subject_idx,
    use_jax_debug_print,
    subject_for_log_idx,
    
    use_additive_sigma, 
    use_proportional_sigma,
    
    internal_chain, 
    dose_mass,
    
    n_ode,
    subject_ode_active_status,
    
    objective_regularization_func,
    ode_coeffs_idx_map,
    
    estimate_b_i_bool, 
    incoming_b_i,
    
    optimizer_inner_tol = None, 
    inner_optimizer_maxiter = None,
    **kwargs,
    ):
        
        print("Compiling `FOCE_approx_neg2ll_loss_jax`")
        
        estimate_b_i_vmapped_ift_FOCEi = partial(estimate_b_i_vmapped_focei_ift,
                                                interaction_term_objective = interaction_term_objective_passthrough,
                                                )
        loss = approx_neg2ll_loss_jax(
            pop_coeff = pop_coeff, 
            sigma2_add = sigma2_add, 
            sigma_prop = sigma_prop,
            omega2 = omega2, 
            theta = theta, 
            theta_data = theta_data,
            padded_y = padded_y,
            unpadded_y_len = unpadded_y_len,
            time_mask_y = time_mask_y,
            time_mask_J = time_mask_J,
            compiled_augdyn_ivp_solver_arr = compiled_augdyn_ivp_solver_arr,
            compiled_augdyn_ivp_solver_novmap_arr = compiled_augdyn_ivp_solver_novmap_arr,
            compiled_2ndorder_augdyn_ivp_solver_arr = compiled_2ndorder_augdyn_ivp_solver_arr,
            compiled_2ndorder_augdyn_ivp_solver_novmap_arr = compiled_2ndorder_augdyn_ivp_solver_novmap_arr,
            compiled_ivp_solver_arr = compiled_ivp_solver_arr,
            compiled_ivp_solver_novmap_arr = compiled_ivp_solver_novmap_arr,
            ode_t0_vals = ode_t0_vals,
            pop_coeff_for_J_idx = pop_coeff_for_J_idx,
            compiled_estimate_b_i_foce = estimate_b_i_vmapped_ift_FOCEi,
            compiled_estimate_b_i_fo = estimate_b_i_fo_passthrough, 
            jittable_estimate_curvature_penalty=estimate_foce_curvature_penalty_chol, 
            jittable_estimate_outer_loss = estimate_outer_laplace_neg2ll,
            use_surrogate_neg2ll = use_surrogate_neg2ll,
            estimate_H_conc_wrt_eta = estimate_GN_H_FOCEi_outer,
            estimate_safe_log_coeffs_inner=ensure_log_coeffs_are_safe, 
            estimate_safe_log_coeffs_outer=ensure_log_coeffs_are_safe,
            optimizer_inner_tol = optimizer_inner_tol, 
            inner_optimizer_maxiter = inner_optimizer_maxiter,
            raw_incoming_optimizer_vals = raw_incoming_optimizer_vals,
            use_full_omega=use_full_omega,
            
            
            log_ode_coeff_extreme_upper_clip_outer = log_ode_coeff_extreme_upper_clip_outer,
            log_ode_coeff_extreme_lower_clip_outer = log_ode_coeff_extreme_lower_clip_outer,
            log_ode_coeff_extreme_upper_clip_inner = log_ode_coeff_extreme_upper_clip_inner,
            log_ode_coeff_extreme_lower_clip_inner = log_ode_coeff_extreme_lower_clip_inner,
            eta_for_log_scale_coeff_upper_clip = eta_for_log_scale_coeff_upper_clip,
            eta_for_log_scale_coeff_lower_clip = eta_for_log_scale_coeff_lower_clip,
            
            subject_idx = subject_idx,
            use_jax_debug_print = use_jax_debug_print,
            subject_for_log_idx = subject_for_log_idx,
            
            use_additive_sigma = use_additive_sigma, 
            use_proportional_sigma = use_proportional_sigma,
            
            internal_chain=internal_chain, 
            dose_mass = dose_mass,
            
            n_ode = n_ode,
            subject_ode_active_status = subject_ode_active_status,
            
            objective_regularization_func = objective_regularization_func,
            ode_coeffs_idx_map = ode_coeffs_idx_map,
            
            estimate_b_i_bool=estimate_b_i_bool,
            incoming_b_i=incoming_b_i, 
            
            use_unsafe_curvature_grad=False
        )
        
        return loss
    @staticmethod
    def grad_method():
        return jax.grad, jax.value_and_grad

class FOCEi_Laplace_approx_neg2ll_loss_jax_iftINNER_UNSAFE():
    """FOCE loss for debugging ONLY. You should not use this loss. 
    
    """
    def __init__(self, bypass_notimplemented = False):
        #if bypass_notimplemented:
        self.loss_val_idx = 0
        self.grad_val_idx = 0
        self.grad_is_fdx = False
        #else:
        #    raise NotImplementedError(f"{self.__name__} is for debugging only. Use `FOCE_approx_neg2ll_loss_jax_fdxOUTER` or `FOCE_approx_neg2ll_loss_jax`")
    @staticmethod
    def loss_fn(
    pop_coeff, 
    sigma2_add,
    sigma_prop, 
    omega2, 
    theta, 
    theta_data,
    padded_y,
    unpadded_y_len,
    time_mask_y,
    time_mask_J,
    compiled_augdyn_ivp_solver_arr,
    compiled_augdyn_ivp_solver_novmap_arr,
    compiled_2ndorder_augdyn_ivp_solver_arr,
    compiled_2ndorder_augdyn_ivp_solver_novmap_arr,
    compiled_ivp_solver_arr,
    compiled_ivp_solver_novmap_arr,
    ode_t0_vals,
    pop_coeff_for_J_idx,
    use_surrogate_neg2ll,
    use_full_omega,
    raw_incoming_optimizer_vals,
    
    log_ode_coeff_extreme_upper_clip_outer,
    log_ode_coeff_extreme_lower_clip_outer,
    log_ode_coeff_extreme_upper_clip_inner,
    log_ode_coeff_extreme_lower_clip_inner,
    eta_for_log_scale_coeff_upper_clip,
    eta_for_log_scale_coeff_lower_clip,
    
    subject_idx,
    use_jax_debug_print,
    subject_for_log_idx,
    
    use_additive_sigma, 
    use_proportional_sigma,
    
    internal_chain, 
    dose_mass,
    
    n_ode,
    subject_ode_active_status,
    
    objective_regularization_func,
    ode_coeffs_idx_map,
    
    estimate_b_i_bool, 
    incoming_b_i,
    
    optimizer_inner_tol = None, 
    inner_optimizer_maxiter = None,
    **kwargs,
    ):
        
        print("Compiling `FOCE_approx_neg2ll_loss_jax`")
        
        estimate_b_i_vmapped_ift_FOCEi = partial(estimate_b_i_vmapped_focei_ift,
                                                interaction_term_objective = interaction_term_objective_passthrough,
                                                )
        loss = approx_neg2ll_loss_jax(
            pop_coeff = pop_coeff, 
            sigma2_add = sigma2_add, 
            sigma_prop = sigma_prop,
            omega2 = omega2, 
            theta = theta, 
            theta_data = theta_data,
            padded_y = padded_y,
            unpadded_y_len = unpadded_y_len,
            time_mask_y = time_mask_y,
            time_mask_J = time_mask_J,
            compiled_augdyn_ivp_solver_arr = compiled_augdyn_ivp_solver_arr,
            compiled_augdyn_ivp_solver_novmap_arr = compiled_augdyn_ivp_solver_novmap_arr,
            compiled_2ndorder_augdyn_ivp_solver_arr = compiled_2ndorder_augdyn_ivp_solver_arr,
            compiled_2ndorder_augdyn_ivp_solver_novmap_arr = compiled_2ndorder_augdyn_ivp_solver_novmap_arr,
            compiled_ivp_solver_arr = compiled_ivp_solver_arr,
            compiled_ivp_solver_novmap_arr = compiled_ivp_solver_novmap_arr,
            ode_t0_vals = ode_t0_vals,
            pop_coeff_for_J_idx = pop_coeff_for_J_idx,
            compiled_estimate_b_i_foce = estimate_b_i_vmapped_ift_FOCEi,
            compiled_estimate_b_i_fo = estimate_b_i_fo_passthrough, 
            jittable_estimate_curvature_penalty=estimate_foce_curvature_penalty_chol, 
            jittable_estimate_outer_loss = estimate_outer_laplace_neg2ll,
            use_surrogate_neg2ll = use_surrogate_neg2ll,
            estimate_H_conc_wrt_eta = estimate_GN_H_FOCEi_outer,
            estimate_safe_log_coeffs_inner=ensure_log_coeffs_are_safe, 
            estimate_safe_log_coeffs_outer=ensure_log_coeffs_are_safe,
            optimizer_inner_tol = optimizer_inner_tol, 
            inner_optimizer_maxiter = inner_optimizer_maxiter,
            raw_incoming_optimizer_vals = raw_incoming_optimizer_vals,
            use_full_omega=use_full_omega,
            
            
            log_ode_coeff_extreme_upper_clip_outer = log_ode_coeff_extreme_upper_clip_outer,
            log_ode_coeff_extreme_lower_clip_outer = log_ode_coeff_extreme_lower_clip_outer,
            log_ode_coeff_extreme_upper_clip_inner = log_ode_coeff_extreme_upper_clip_inner,
            log_ode_coeff_extreme_lower_clip_inner = log_ode_coeff_extreme_lower_clip_inner,
            eta_for_log_scale_coeff_upper_clip = eta_for_log_scale_coeff_upper_clip,
            eta_for_log_scale_coeff_lower_clip = eta_for_log_scale_coeff_lower_clip,
            
            subject_idx = subject_idx,
            use_jax_debug_print = use_jax_debug_print,
            subject_for_log_idx = subject_for_log_idx,
            
            use_additive_sigma = use_additive_sigma, 
            use_proportional_sigma = use_proportional_sigma,
            
            internal_chain=internal_chain, 
            dose_mass = dose_mass,
            
            n_ode = n_ode,
            subject_ode_active_status = subject_ode_active_status,
            
            objective_regularization_func = objective_regularization_func,
            ode_coeffs_idx_map = ode_coeffs_idx_map,
            
            estimate_b_i_bool=estimate_b_i_bool,
            incoming_b_i=incoming_b_i, 
            
            use_unsafe_curvature_grad=True
        )
        
        return loss
    @staticmethod
    def grad_method():
        return jax.grad, jax.value_and_grad

class FOCE_approx_neg2ll_loss_jax_fdxINNER():
    """FOCE loss where finite differences is used to estimate the gradient of the inner optimizer.
    This allows `jax.grad` to be used to estimate the gradient of the outer loss, but this version is 
    still much slower than `FOCE_approx_neg2ll_loss_jax_fdxOUTER` and `FOCE_approx_neg2ll_loss_jax`.
    
    """
    def __init__(self, bypass_notimplemented = False):
        
        #if bypass_notimplemented:
        self.loss_val_idx = 0
        self.grad_val_idx = 0
        self.grad_is_fdx = False
        #else:
        #    raise NotImplementedError(f"`{self.__name__}` is for debugging or research. Use `FOCE_approx_neg2ll_loss_jax_fdxOUTER` or `FOCE_approx_neg2ll_loss_jax`" )
    
    @staticmethod
    def loss_fn(
    pop_coeff, 
    sigma2, 
    omega2, 
    theta, 
    theta_data,
    padded_y,
    unpadded_y_len,
    time_mask_y,
    time_mask_J,
    compiled_augdyn_ivp_solver_arr,
    compiled_augdyn_ivp_solver_novmap_arr,
    compiled_2ndorder_augdyn_ivp_solver_arr,
    compiled_2ndorder_augdyn_ivp_solver_novmap_arr,
    compiled_ivp_solver_arr,
    compiled_ivp_solver_novmap_arr,
    ode_t0_vals,
    pop_coeff_for_J_idx,
    use_surrogate_neg2ll,
    optimizer_inner_tol = None, 
    inner_optimizer_maxiter = None,
    **kwargs,
    ):
        print("Compiling `FOCE_approx_neg2ll_loss_jax`")
        loss = approx_neg2ll_loss_jax(
            pop_coeff = pop_coeff, 
            sigma2 = sigma2, 
            omega2 = omega2, 
            theta = theta, 
            theta_data = theta_data,
            padded_y = padded_y,
            unpadded_y_len = unpadded_y_len,
            time_mask_y = time_mask_y,
            time_mask_J = time_mask_J,
            compiled_augdyn_ivp_solver_arr = compiled_augdyn_ivp_solver_arr,
            compiled_augdyn_ivp_solver_novmap_arr = compiled_augdyn_ivp_solver_novmap_arr,
            compiled_2ndorder_augdyn_ivp_solver_arr = compiled_2ndorder_augdyn_ivp_solver_arr,
            compiled_2ndorder_augdyn_ivp_solver_novmap_arr = compiled_2ndorder_augdyn_ivp_solver_novmap_arr,
            compiled_ivp_solver_arr = compiled_ivp_solver_arr,
            compiled_ivp_solver_novmap_arr = compiled_ivp_solver_novmap_arr,
            ode_t0_vals = ode_t0_vals,
            pop_coeff_for_J_idx = pop_coeff_for_J_idx,
            compiled_estimate_b_i_foce = estimate_b_i_vmapped_fdx,
            compiled_estimate_b_i_fo = estimate_b_i_fo_passthrough, 
            jittable_estimate_curvature_penalty=estimate_log_det_h_passthrough, 
            jittable_sum_neg2ll_terms=sum_neg2ll_terms_passthrough,
            estimate_H_conc_wrt_eta = estimate_GN_H_passthrough,
            use_surrogate_neg2ll = use_surrogate_neg2ll,
            optimizer_inner_tol = optimizer_inner_tol, 
            inner_optimizer_maxiter = inner_optimizer_maxiter,
            
        )
        
        return loss
    @staticmethod
    def grad_method():
        return jax.grad, jax.value_and_grad
    
class FOCEi_approx_neg2ll_loss_jax_fdxOUTER():
    """FOCEi loss where finite differences (`finitediffx`) is used to estimate the gradient of the outer optimizer.
    FOCE loss is used to determine if an optmize step provides an improvement. FOCEi loss is used to estimate the gradient
    of the outer optimizer. Using FOCEi loss for both tends to result in the a loss vs iteration trajectory which 
    decreases rapidly for the first several iterations but later the loss bounces up and down each iteration leading to the 
    optmizer never finishing.  
    
    """
    def __init__(self):
        self.loss_val_idx = 1
        self.grad_val_idx = 0
        self.grad_is_fdx = True
    
    @staticmethod
    def loss_fn(
    pop_coeff, 
    sigma2, 
    omega2, 
    theta, 
    theta_data,
    padded_y,
    unpadded_y_len,
    time_mask_y,
    time_mask_J,
    compiled_augdyn_ivp_solver_arr,
    compiled_augdyn_ivp_solver_novmap_arr,
    compiled_2ndorder_augdyn_ivp_solver_arr,
    compiled_2ndorder_augdyn_ivp_solver_novmap_arr,
    compiled_ivp_solver_arr,
    compiled_ivp_solver_novmap_arr,
    ode_t0_vals,
    pop_coeff_for_J_idx,
    use_surrogate_neg2ll,
    raw_incoming_optimizer_vals,
    optimizer_inner_tol = None, 
    inner_optimizer_maxiter = None,
    **kwargs,
    ):
        print("Compiling `FOCEi_approx_neg2ll_loss_jax`")
        loss = approx_neg2ll_loss_jax(
            pop_coeff = pop_coeff, 
            sigma2 = sigma2, 
            omega2 = omega2, 
            theta = theta, 
            theta_data = theta_data,
            padded_y = padded_y,
            unpadded_y_len = unpadded_y_len,
            time_mask_y = time_mask_y,
            time_mask_J = time_mask_J,
            compiled_augdyn_ivp_solver_arr = compiled_augdyn_ivp_solver_arr,
            compiled_augdyn_ivp_solver_novmap_arr = compiled_augdyn_ivp_solver_novmap_arr,
            compiled_2ndorder_augdyn_ivp_solver_arr = compiled_2ndorder_augdyn_ivp_solver_arr,
            compiled_2ndorder_augdyn_ivp_solver_novmap_arr = compiled_2ndorder_augdyn_ivp_solver_novmap_arr,
            compiled_ivp_solver_arr = compiled_ivp_solver_arr,
            compiled_ivp_solver_novmap_arr = compiled_ivp_solver_novmap_arr,
            ode_t0_vals = ode_t0_vals,
            pop_coeff_for_J_idx = pop_coeff_for_J_idx,
            compiled_estimate_b_i_foce = estimate_b_i_vmapped,
            compiled_estimate_b_i_fo = estimate_b_i_fo_passthrough, 
            jittable_estimate_curvature_penalty=estimate_foce_curvature_penalty_chol, 
            jittable_sum_neg2ll_terms=focei_sum_neg2ll_terms,
            use_surrogate_neg2ll = use_surrogate_neg2ll,
            optimizer_inner_tol = optimizer_inner_tol, 
            inner_optimizer_maxiter = inner_optimizer_maxiter,
            raw_incoming_optimizer_vals = raw_incoming_optimizer_vals,
            
        )
        
        return loss
    @staticmethod
    def grad_method():
        return partial(fdx.fgrad, offsets = fdx.Offset(accuracy=3)), partial(fdx.value_and_fgrad, offsets = fdx.Offset(accuracy=3))


class FOCE_approx_neg2ll_loss_jax_fdxOUTER():
    """FOCE loss where finite differences (`finitediffx`) is used to estimate the gradient of the outer optimizer.
    
    
    """
    def __init__(self):
        self.loss_val_idx = 0
        self.grad_val_idx = 0
        self.grad_is_fdx = True
    
    @staticmethod
    def loss_fn(
    pop_coeff, 
    sigma2, 
    omega2, 
    theta, 
    theta_data,
    padded_y,
    unpadded_y_len,
    time_mask_y,
    time_mask_J,
    compiled_augdyn_ivp_solver_arr,
    compiled_augdyn_ivp_solver_novmap_arr,
    compiled_2ndorder_augdyn_ivp_solver_arr,
    compiled_2ndorder_augdyn_ivp_solver_novmap_arr,
    compiled_ivp_solver_arr,
    compiled_ivp_solver_novmap_arr,
    ode_t0_vals,
    pop_coeff_for_J_idx,
    use_surrogate_neg2ll,
    raw_incoming_optimizer_vals,
    optimizer_inner_tol = None, 
    inner_optimizer_maxiter = None,
    **kwargs,
    ):
        print("Compiling `FOCE_approx_neg2ll_loss_jax`")
        loss = approx_neg2ll_loss_jax(
            pop_coeff = pop_coeff, 
            sigma2 = sigma2, 
            omega2 = omega2, 
            theta = theta, 
            theta_data = theta_data,
            padded_y = padded_y,
            unpadded_y_len = unpadded_y_len,
            time_mask_y = time_mask_y,
            time_mask_J = time_mask_J,
            compiled_augdyn_ivp_solver_arr = compiled_augdyn_ivp_solver_arr,
            compiled_augdyn_ivp_solver_novmap_arr = compiled_augdyn_ivp_solver_novmap_arr,
            compiled_2ndorder_augdyn_ivp_solver_arr = compiled_2ndorder_augdyn_ivp_solver_arr,
            compiled_2ndorder_augdyn_ivp_solver_novmap_arr = compiled_2ndorder_augdyn_ivp_solver_novmap_arr,
            compiled_ivp_solver_arr = compiled_ivp_solver_arr,
            compiled_ivp_solver_novmap_arr = compiled_ivp_solver_novmap_arr,
            ode_t0_vals = ode_t0_vals,
            pop_coeff_for_J_idx = pop_coeff_for_J_idx,
            compiled_estimate_b_i_foce = estimate_b_i_vmapped,
            compiled_estimate_b_i_fo = estimate_b_i_fo_passthrough, 
            jittable_estimate_curvature_penalty=estimate_log_det_h_passthrough, 
            jittable_sum_neg2ll_terms=sum_neg2ll_terms_passthrough,
            use_surrogate_neg2ll = use_surrogate_neg2ll,
            optimizer_inner_tol = optimizer_inner_tol, 
            inner_optimizer_maxiter = inner_optimizer_maxiter,
            raw_incoming_optimizer_vals = raw_incoming_optimizer_vals,
            
        )
        
        return loss
    @staticmethod
    def grad_method():
        return partial(fdx.fgrad, offsets = fdx.Offset(accuracy=3)), partial(fdx.value_and_fgrad, offsets = fdx.Offset(accuracy=3))

class FOCE_approx_neg2ll_loss_jax():
    """FOCE loss where Scipy's finite difference algorithm is used to estimate the gradient of the outer optimizer.
    
    
    """
    def __init__(self):
        self.loss_val_idx = 0
        self.grad_val_idx = 0
        self.grad_is_fdx = True
    
    @staticmethod
    def loss_fn(
    pop_coeff, 
    sigma2, 
    omega2, 
    theta, 
    theta_data,
    padded_y,
    unpadded_y_len,
    time_mask_y,
    time_mask_J,
    compiled_augdyn_ivp_solver_arr,
    compiled_augdyn_ivp_solver_novmap_arr,
    compiled_2ndorder_augdyn_ivp_solver_arr,
    compiled_2ndorder_augdyn_ivp_solver_novmap_arr,
    compiled_ivp_solver_arr,
    compiled_ivp_solver_novmap_arr,
    ode_t0_vals,
    pop_coeff_for_J_idx,
    use_surrogate_neg2ll,
    optimizer_inner_tol = None, 
    inner_optimizer_maxiter = None,
    **kwargs,
    ):
        print("Compiling `FOCE_approx_neg2ll_loss_jax`")
        loss = approx_neg2ll_loss_jax(
            pop_coeff = pop_coeff, 
            sigma2 = sigma2, 
            omega2 = omega2, 
            theta = theta, 
            theta_data = theta_data,
            padded_y = padded_y,
            unpadded_y_len = unpadded_y_len,
            time_mask_y = time_mask_y,
            time_mask_J = time_mask_J,
            compiled_augdyn_ivp_solver_arr = compiled_augdyn_ivp_solver_arr,
            compiled_augdyn_ivp_solver_novmap_arr = compiled_augdyn_ivp_solver_novmap_arr,
            compiled_2ndorder_augdyn_ivp_solver_arr = compiled_2ndorder_augdyn_ivp_solver_arr,
            compiled_2ndorder_augdyn_ivp_solver_novmap_arr = compiled_2ndorder_augdyn_ivp_solver_novmap_arr,
            compiled_ivp_solver_arr = compiled_ivp_solver_arr,
            compiled_ivp_solver_novmap_arr = compiled_ivp_solver_novmap_arr,
            ode_t0_vals = ode_t0_vals,
            pop_coeff_for_J_idx = pop_coeff_for_J_idx,
            compiled_estimate_b_i_foce = estimate_b_i_vmapped,
            compiled_estimate_b_i_fo = estimate_b_i_fo_passthrough, 
            jittable_estimate_curvature_penalty=estimate_log_det_h_passthrough, 
            jittable_sum_neg2ll_terms=sum_neg2ll_terms_passthrough,
            use_surrogate_neg2ll = use_surrogate_neg2ll,
            optimizer_inner_tol = optimizer_inner_tol, 
            inner_optimizer_maxiter = inner_optimizer_maxiter,
            
        )
        
        return loss
    @staticmethod
    def grad_method():
        return None, None
    
class FO_approx_neg2ll_loss_jax():
    """FO loss where the gradient of the outer optmizer is estimated with `jax.grad`. 
    
    """
    def __init__(self):
        self.loss_val_idx = 0
        self.grad_val_idx = 0
        self.grad_is_fdx = False
    
    @staticmethod
    def loss_fn(
    pop_coeff, 
    sigma2_add,
    sigma_prop, 
    omega2, 
    theta, 
    theta_data,
    padded_y,
    unpadded_y_len,
    time_mask_y,
    time_mask_J,
    compiled_augdyn_ivp_solver_arr,
    compiled_augdyn_ivp_solver_novmap_arr,
    compiled_2ndorder_augdyn_ivp_solver_arr,
    compiled_2ndorder_augdyn_ivp_solver_novmap_arr,
    compiled_ivp_solver_arr,
    compiled_ivp_solver_novmap_arr,
    ode_t0_vals,
    pop_coeff_for_J_idx,
    use_surrogate_neg2ll,
    raw_incoming_optimizer_vals,
    use_full_omega,
    
    log_ode_coeff_extreme_upper_clip_outer,
    log_ode_coeff_extreme_lower_clip_outer,
    log_ode_coeff_extreme_upper_clip_inner,
    log_ode_coeff_extreme_lower_clip_inner,
    eta_for_log_scale_coeff_upper_clip,
    eta_for_log_scale_coeff_lower_clip,
    
    subject_idx,
    use_jax_debug_print,
    subject_for_log_idx,
    
    use_additive_sigma, 
    use_proportional_sigma,
    
    optimizer_inner_tol = None, 
    inner_optimizer_maxiter = None,
    

    
    **kwargs,
    ):
        print("Compiling `FO_approx_neg2ll_loss_jax`")
        loss = approx_neg2ll_loss_jax(
            pop_coeff = pop_coeff, 
            sigma2_add = sigma2_add,
            sigma_prop = sigma_prop, 
            omega2 = omega2, 
            theta = theta, 
            theta_data = theta_data,
            padded_y = padded_y,
            unpadded_y_len = unpadded_y_len,
            time_mask_y = time_mask_y,
            time_mask_J = time_mask_J,
            compiled_augdyn_ivp_solver_arr = compiled_augdyn_ivp_solver_arr,
            compiled_augdyn_ivp_solver_novmap_arr = compiled_augdyn_ivp_solver_novmap_arr,
            compiled_2ndorder_augdyn_ivp_solver_arr = compiled_2ndorder_augdyn_ivp_solver_arr,
            compiled_2ndorder_augdyn_ivp_solver_novmap_arr = compiled_2ndorder_augdyn_ivp_solver_novmap_arr,
            compiled_ivp_solver_arr = compiled_ivp_solver_arr,
            compiled_ivp_solver_novmap_arr = compiled_ivp_solver_novmap_arr,
            ode_t0_vals = ode_t0_vals,
            pop_coeff_for_J_idx = pop_coeff_for_J_idx,
            compiled_estimate_b_i_foce = estimate_b_i_foce_passthrough,
            compiled_estimate_b_i_fo = estimate_ebes_jax, 
            jittable_estimate_curvature_penalty=estimate_log_det_h_passthrough, 
            jittable_estimate_outer_loss=outer_neg2ll_chol_jit,
            estimate_H_conc_wrt_eta = estimate_GN_H_passthrough,
            estimate_safe_log_coeffs_inner=ensure_log_coeffs_are_safe_passthrough, 
            estimate_safe_log_coeffs_outer=ensure_log_coeffs_are_safe,
            use_surrogate_neg2ll = use_surrogate_neg2ll,
            use_full_omega = use_full_omega,
            optimizer_inner_tol = optimizer_inner_tol, 
            inner_optimizer_maxiter = inner_optimizer_maxiter,
            raw_incoming_optimizer_vals = raw_incoming_optimizer_vals,
            
            log_ode_coeff_extreme_upper_clip_outer = log_ode_coeff_extreme_upper_clip_outer,
            log_ode_coeff_extreme_lower_clip_outer = log_ode_coeff_extreme_lower_clip_outer,
            log_ode_coeff_extreme_upper_clip_inner = log_ode_coeff_extreme_upper_clip_inner,
            log_ode_coeff_extreme_lower_clip_inner = log_ode_coeff_extreme_lower_clip_inner,
            eta_for_log_scale_coeff_upper_clip = eta_for_log_scale_coeff_upper_clip,
            eta_for_log_scale_coeff_lower_clip = eta_for_log_scale_coeff_lower_clip,
            
            subject_idx = subject_idx,
            use_jax_debug_print = use_jax_debug_print,
            subject_for_log_idx = subject_for_log_idx,
            
            use_additive_sigma = use_additive_sigma, 
            use_proportional_sigma = use_proportional_sigma,
            
        )
    
        return loss
    
    @staticmethod
    def grad_method():
        return jax.grad, jax.value_and_grad

    
def prepare_log_coeffs_for_solver(log_coeffs, internal_chain):
    if internal_chain:
        solver_coeffs = log_coeffs
    else:
        solver_coeffs = jnp.exp(log_coeffs)
    
    return solver_coeffs


def estimate_data_likelihood_i(masked_residuals_i, pred_y_masked_i, time_mask_y_i, sigma2_add, sigma_prop, use_surrogate_neg2ll):
    """
    Calculates the likelihood of the data given the predictions.
    Used INSIDE the multi-ODE loop.
    """
    # 1. Variance Model
    _sigma2_combined = (sigma_prop * pred_y_masked_i) ** 2 + sigma2_add
    
    # 2. Log-Likelihood Constant (Log Sigma term)
    if use_surrogate_neg2ll:
        log_likelihood_constant = jnp.log(_sigma2_combined)
    else:
        # Include 2pi only if we need exact -2LL
        log_likelihood_constant = jnp.log(2 * jnp.pi) + jnp.log(_sigma2_combined)

    n_t_term = jnp.sum(jnp.where(time_mask_y_i, log_likelihood_constant, 0.0))
    
    # 3. Residuals Term (Weighted Sum of Squares)
    weighted_sq_resid = masked_residuals_i ** 2 / _sigma2_combined
    residuals_term = jnp.sum(jnp.where(time_mask_y_i, weighted_sq_resid, 0.0))
    
    loss_data = n_t_term + residuals_term
    
    # 4. Scaler (Optional, for reporting exact -2LL later)
    neg2ll_scaler = jnp.sum(jnp.where(time_mask_y_i, jnp.log(2 * jnp.pi), 0.0))
    
    return loss_data, neg2ll_scaler

def estimate_prior_loss_i(b_i, omega2_cho_L, n_random_effects):
    """
    Calculates the penalty for the random effects.
    Used ONCE outside the multi-ODE loop.
    """
    
    log_det_omega2 = 2 * jnp.sum(jnp.log(jnp.diag(omega2_cho_L)))
    
    # 2. Quadratic Form (b^T * Omega^-1 * b)
    prior_penalty = b_i @ jax.scipy.linalg.cho_solve((omega2_cho_L, True), b_i)
    
    return log_det_omega2, prior_penalty

def objective_l2_passthrough(loss_value, log_pop_coeff, omega2, **kwargs):
    zeros_out = jnp.concatenate([jnp.zeros_like(log_pop_coeff),
                                jnp.zeros(2),
                                jnp.zeros_like(jnp.diag(omega2))] )
    return loss_value, (0.0, zeros_out)

def approx_neg2ll_loss_jax(
    pop_coeff:jnp.ndarray, 
    sigma2_add:jnp.ndarray, 
    sigma_prop:jnp.ndarray,
    omega2:jnp.ndarray, 
    theta:jnp.ndarray, 
    theta_data:jnp.ndarray,
    padded_y:jnp.ndarray,
    unpadded_y_len,
    time_mask_y,
    time_mask_J,
    compiled_augdyn_ivp_solver_arr,
    compiled_augdyn_ivp_solver_novmap_arr,
    compiled_2ndorder_augdyn_ivp_solver_arr,
    compiled_2ndorder_augdyn_ivp_solver_novmap_arr,
    compiled_ivp_solver_arr,
    compiled_ivp_solver_novmap_arr,
    ode_t0_vals, 
    pop_coeff_for_J_idx,
    compiled_estimate_b_i_foce, 
    compiled_estimate_b_i_fo,
    #jittable_estimate_curvature_penalty=
    jittable_estimate_curvature_penalty,
    #jittable_sum_neg2ll_terms, 
    jittable_estimate_outer_loss,
    estimate_H_conc_wrt_eta,
    estimate_safe_log_coeffs_inner,
    estimate_safe_log_coeffs_outer,
    use_surrogate_neg2ll,
    optimizer_inner_tol, 
    inner_optimizer_maxiter,
    raw_incoming_optimizer_vals,
    use_full_omega,
    
    log_ode_coeff_extreme_upper_clip_outer,
    log_ode_coeff_extreme_lower_clip_outer,
    log_ode_coeff_extreme_upper_clip_inner,
    log_ode_coeff_extreme_lower_clip_inner,
    eta_for_log_scale_coeff_upper_clip,
    eta_for_log_scale_coeff_lower_clip,
    
    subject_idx,
    use_jax_debug_print,
    subject_for_log_idx,
    
    use_additive_sigma, 
    use_proportional_sigma,
    
    internal_chain,
    dose_mass,
    
    n_ode,
    subject_ode_active_status,
    
    objective_regularization_func,
    ode_coeffs_idx_map,
    
    estimate_b_i_bool, 
    incoming_b_i,
    
    use_unsafe_curvature_grad,
       ):
    """Constructor function for FO, FOCE and FOCEi. Implements FOCEi with various parameterizations 
    defined by the Jax loss classes turn the FOCEi into FO or FOCE by substituting functions utilized 
    in  `approx_neg2ll_loss_jax` with passthroughs. For example, for FO, `compiled_estimate_b_i_foce`
    is a passthrough which returns zeros in the shape of the `b_i`, that way the taylor expansion is done 
    about zero and thus FO is implemented. For FOCE and FOCEi the same function (`compiled_estimate_b_i_foce`)
    estimates the b_i using an inner optmizer and then the taylor exapansion is done about the current 
    best b_i rather than zero, thus implementing FOCE or FOCEi. 

    Args:
        pop_coeff (jnp.ndarray): A vector of population coeffcients corresponding to the arguements to the 
        in use ODE class. 
        sigma2 (jnp.ndarray): A vector with one entry representing the additive (constant) model error
        omega2 (jnp.ndarray): A variance covariance matrix representing the variance of the subject-level 
        effects (diag) and their covariance (off-diag)  
        theta (jnp.ndarray): A vector representing the 'fixed' effects of per ODE coeff independant variables.
        theta_data (jnp.ndarray): The data which the `theta` are multiplied by to produce per ODE coeff fixed linear effects  
        padded_y (:jnp.ndarray): An array of shape (n_subjects, n_global_timepoints). A processed version of the 
        dependant variable where each subject (row) as has same number of timepoints (cols). Per-subject 'missing'
        timepoints are padded with zero.
        unpadded_y_len (_type_): The total length of y without padding
        time_mask_y (_type_): A boolean mask with shape (n_subjects, n_global_timepoints) used to mask the predictions 
        from the ivp solver such that per subject 'missing' timepoints are zero and thus match the `padded_y`. 
        time_mask_J (_type_): A boolean mask with shape (n_subjects, n_global_timepoints, n_subjectlevel_effects) used to mask the jacobian 
        representing d(pred)/d(b_i)
        compiled_augdyn_ivp_solver_arr (_type_): A pre-baked `diffrax.diffeqsolve` for vmapping over a matrix of 
        ODE coeffs (n_subjects, n_ode_coeffs) and ODE t0 values (n_subjects, n_ode_outputs). Used in the OUTER loss
        function to make per iteration predictions given the current best parameters. Simulataneously estimates d(pred)/d(b_i)
        for use in the taylor expansion for approxmating neg2ll.  
        compiled_augdyn_ivp_solver_novmap_arr (_type_):  pre-baked `diffrax.diffeqsolve` for solving ONE ivp with for one subject's 
        ODE coeffs (n_ode_coeffs,) and ODE t0 values (n_ode_outputs). Used in the INNER loss
        function to make ONE prediction following sucessful inner optimiztion. Simulataneously estimates d(pred)/d(b_i)
        used to approxiate d2(loss)/d2(b_i) for use in the FOCEi interaction term.
        compiled_ivp_solver_arr (_type_): A pre-baked `diffrax.diffeqsolve` for vmapping over a matrix of 
        ODE coeffs (n_subjects, n_ode_coeffs) and ODE t0 values (n_subjects, n_ode_outputs). DOES NOT estimate d(pred)/d(b_i)
        for use in the taylor expansion for approxmating neg2ll. Currently NOT USED.   
        compiled_ivp_solver_novmap_arr (_type_): pre-baked `diffrax.diffeqsolve` for solving ONE ivp with for one subject's 
        ODE coeffs (n_ode_coeffs,) and ODE t0 values (n_ode_outputs). Used in the INNER loss
        function each inner loss iteration to make predictions given the current best estimate of a subject's b_i.
        DOES NOT estimate d(pred)/d(b_i) used to approxiate d2(loss)/d2(b_i) for use in the FOCEi interaction term.
        ode_t0_vals (_type_): A matrix (n_subjects, n_ode_outputs) containing the t0 estimates for each ODE output. 
        pop_coeff_for_J_idx (_type_): A vector (n_subject_level_effects) denoting which of the population coeff have been
        parameterized with subject-level effects. For example, say there are three ODE coeffs and the ones with index 0 and 2 have 
        subject level effects, this vector would be [0,2].  
        compiled_estimate_b_i_foce (_type_): A jax jittable function for estimating the subject level effects  (b_i, aka eta) for 
        FOCE and FOCEi. When FO is used, thus function always returns a matrix of zeros with shape (n_subjects, n_subjectlevel_effects). 
        compiled_estimate_b_i_fo (_type_): A jax jittable function for post-hoc estimation of b_i following an FO fit using the
        empirical bayes estimate. When FOCE or FOCEi are used, this function returns the b_i estimated by `compiled_estimate_b_i_foce`
        jittable_estimate_curvature_penalty=(_type_): A jax jittable function for estimating the FOCEi interaction term from the hessian of 
        `compiled_estimate_b_i_foce`. When FOCE or FO is used, this function is a passthrough.
        jittable_sum_neg2ll_terms (_type_): For FOCE and FO, returns a tuple (outer_loss, outer_loss). For FOCEi, returns a tuple
        ()
        use_surrogate_neg2ll (_type_): If surrogate neg2ll should be the optimizaiton objective. The surrogate aligns with the nlmixr2 OBJF
        optimizer_inner_tol (_type_): `tol` argument for the inner FOCE optimizer. Currently a PLACEHOLDER which does not impact inner 
        optimizer functioning.   
        inner_optimizer_maxiter (_type_): `maxiters` for the inner FOCE optimizer. Currently a PLACEHOLDER which does not impact inner 
        optimizer functioning.   
    """
    print("Compiling `approx_neg2ll_loss_jax`")
    #jax.debug.print("theta shape: {s}", s = theta.shape )
    #the time masks have been prepared such that they are padded on the subject axis, thus
    #any idx of time_mask_y will have the same shape[0]
    n_subjects = time_mask_y[0].shape[0]
    n_coeffs = pop_coeff.shape[0]
    n_subject_level_eff = pop_coeff_for_J_idx.shape[0]
    #if `unpadded_y_len_batch` is needed, it should be estimated within the per ode loop?
    #unpadded_y_len_batch = jnp.sum(time_mask_y, axis = 1)
    if theta.shape[0] == 0:
        
        data_contribution = jnp.zeros((n_subjects, n_ode, n_coeffs))
    else:
        data_contribution = theta @ theta_data
    #jax.debug.print("time_mask_y shape: {s}", s = time_mask_y.shape )
    #jax.debug.print("data_contribution shape: {j}", j=data_contribution.shape)
    #jax.debug.print("pop_coeff shape: {j}", j=pop_coeff.shape)
    
    #estimate b_i here
    
    #jax.debug.print("initial_b_i_batch shape: {s}", s = b_i.shape )
    #jax.debug.print("padded_y shape: {s}", s = padded_y.shape )
    #jax.debug.print("data_contribution shape: {s}", s = data_contribution.shape )
    #jax.debug.print("ode_t0_vals shape: {s}", s = ode_t0_vals.shape )
    #jax.debug.print("time_mask_y shape: {s}", s = time_mask_y.shape )
    #jax.debug.print("unpadded_y_len_batch shape: {s}", s = unpadded_y_len_batch.shape )
    #jax.debug.print("pop_coeff shape: {s}", s = pop_coeff.shape )
    #jax.debug.print("sigma2 shape: {s}", s = sigma2.shape )
    #jax.debug.print("omega2 shape: {s}", s = omega2.shape )
    #jax.debug.print("n_subject_level_eff shape: {s}", s = n_subject_level_eff.shape )
    #jax.debug.print("pop_coeff_for_J_idx shape: {s}", s = pop_coeff_for_J_idx.shape )
    
    #     #jax.debug.print(
    #     """
    #     --- Calling estimate_b_i_vmapped_fdx ---
    #     initial_b_i_batch type: {b_i_type}
    #     padded_y_batch type: {padded_y_type}
    #     data_contribution_batch type: {data_contrib_type}
    #     ode_t0_vals_batch type: {ode_t0_type}
    #     time_mask_y_batch type: {time_mask_type}
    #     pop_coeff type: {pop_coeff_type}
    #     sigma2 type: {sigma2_type}
    #     n_random_effects type: {n_rand_type}
    #     compiled_ivp_solver type: {ivp_solver_type}
    #     compiled_augdyn_ivp_solver type: {augdyn_solver_type}
    #     pop_coeff_w_bi_idx type: {pc_idx_type}
    #     use_surrogate_neg2ll type: {use_surrogate_type}
    #     """,
    #     b_i_type=type(b_i),
    #     padded_y_type=type(padded_y),
    #     data_contrib_type=type(data_contribution),
    #     ode_t0_type=type(ode_t0_vals),
    #     time_mask_type=type(time_mask_y),
    #     pop_coeff_type=type(pop_coeff),
    #     sigma2_type=type(sigma2),
    #     n_rand_type=type(n_subject_level_eff),
    #     ivp_solver_type=type(compiled_ivp_solver_novmap_arr),
    #     augdyn_solver_type=type(compiled_augdyn_ivp_solver_novmap_arr),
    #     pc_idx_type=type(pop_coeff_for_J_idx),
    #     use_surrogate_type=type(use_surrogate_neg2ll)
    # )
    
    
    subject_coeff_w_fe_unsafe = data_contribution + pop_coeff
    
    #jax.debug.print('PRE FOCE b_i bad state status: {s}', s = is_bad_state_0)
    outer_step_is_unsafe_before_eta = jnp.any(subject_coeff_w_fe_unsafe > log_ode_coeff_extreme_upper_clip_outer) | jnp.any(subject_coeff_w_fe_unsafe < log_ode_coeff_extreme_lower_clip_outer)
    subject_coeff_w_fe_safe = jnp.clip(subject_coeff_w_fe_unsafe, 
                                       log_ode_coeff_extreme_lower_clip_outer,
                                        log_ode_coeff_extreme_upper_clip_outer,
                                       )
    #b_i has shape (n_subjects, n_eta)
    
    if estimate_b_i_bool:
        b_i = jnp.zeros((n_subjects, n_subject_level_eff))
        b_i, H_conc_wrt_eta_masked, inner_loss_i, is_unconverged_i = compiled_estimate_b_i_foce(
            initial_b_i_batch=b_i,
            padded_y_batch=padded_y,
            ode_t0_vals_batch=ode_t0_vals,
            time_mask_y_batch=time_mask_y,
            # unpadded_y_len_batch = unpadded_y_len_batch,
            subject_coeff_w_fe=subject_coeff_w_fe_safe,
            sigma2_add=sigma2_add,
            sigma_prop=sigma_prop,
            omega2=omega2,
            n_random_effects=n_subject_level_eff,
            compiled_ivp_solver=compiled_ivp_solver_novmap_arr,
            compiled_augdyn_ivp_solver=compiled_augdyn_ivp_solver_novmap_arr,
            compiled_2ndorder_augdyn_ivp_solver=compiled_2ndorder_augdyn_ivp_solver_novmap_arr,
            pop_coeff_w_bi_idx=pop_coeff_for_J_idx,
            use_surrogate_neg2ll=use_surrogate_neg2ll,
            optimizer_inner_tol=optimizer_inner_tol,
            inner_optimizer_maxiter=inner_optimizer_maxiter,
            use_full_omega = use_full_omega, 
            estimate_safe_log_coeffs_inner = estimate_safe_log_coeffs_inner,
            
            log_ode_coeff_extreme_upper_clip_inner = log_ode_coeff_extreme_upper_clip_inner,
            log_ode_coeff_extreme_lower_clip_inner = log_ode_coeff_extreme_lower_clip_inner,
            eta_for_log_scale_coeff_upper_clip = eta_for_log_scale_coeff_upper_clip,
            eta_for_log_scale_coeff_lower_clip = eta_for_log_scale_coeff_lower_clip,
            
            subject_idx = subject_idx,
            use_jax_debug_print = use_jax_debug_print,
            subject_for_log_idx = subject_for_log_idx,
            use_additive_sigma = use_additive_sigma, 
            use_proportional_sigma = use_proportional_sigma, 
            
            dose_mass_batch = dose_mass, 
            internal_chain=internal_chain,
            
            subject_ode_active_status_batch = subject_ode_active_status
        )
    else:
        b_i = incoming_b_i
        H_conc_wrt_eta_masked = jnp.zeros((n_subjects, n_subject_level_eff, n_subject_level_eff))
        is_unconverged_i = jnp.zeros((n_subjects), dtype = jnp.bool)
    #jax.debug.print("b_i shape: {s}", s = b_i.shape )
    b_i_work = jnp.zeros((n_subjects, n_ode, n_coeffs))
    #jax.debug.print("b_i_work shape: {s}", s = b_i_work.shape )
    b_i_work = b_i_work.at[:,:,pop_coeff_for_J_idx].set(b_i[:, None, :])
    #jax.debug.print("Post set b_i_work shape: {s}", s = b_i_work.shape )
    #jax.debug.print("Post set b_i_work val: {s}", s = b_i_work )
    log_coeffs_unsafe = b_i_work + subject_coeff_w_fe_unsafe
    #jax.debug.print("subject_coeff shape: {s}", s = subject_coeff.shape )
    #jax.debug.print("subject_coeff val: {s}", s = subject_coeff )
    #model_coeffs_i = jnp.exp(data_contribution + subject_coeff)# + 1e-6
    is_bad_state = jnp.any(log_coeffs_unsafe > 700) | jnp.any(log_coeffs_unsafe < -700)
    #jax.debug.print("Outer Bad State Status: {s}", s = is_bad_state)
    
    
    outer_step_is_unsafe_after_eta = jnp.any(log_coeffs_unsafe > log_ode_coeff_extreme_upper_clip_inner) | jnp.any(log_coeffs_unsafe < log_ode_coeff_extreme_lower_clip_inner)
    log_coeffs = jnp.clip(log_coeffs_unsafe,
                          log_ode_coeff_extreme_lower_clip_inner,
                          log_ode_coeff_extreme_upper_clip_inner)
        
    #jax.debug.print("model_coeffs_i shape: {j}", j=model_coeffs_i.shape)
    # #jax.debug.print("""
    #                 solver_coeffs: {x}
                    
    #                 """, x = solver_coeffs)
    solver_coeffs = prepare_log_coeffs_for_solver(log_coeffs = log_coeffs,
                                                  internal_chain=False)
    #jax.debug.print("Solving outer 2nd order IVP")
    total_data_loss_i = 0.0
    ode_data_loss_i = jnp.zeros(subject_ode_active_status.shape[-1])
    total_neg2ll_scaler_i = 0.0
    padded_pred_y = []
    J_conc_wrt_eta_masked = []
    masked_residuals = []
    padded_full_preds = []
    
    H_eta_wrt_eta_masked_total = jnp.zeros((n_subjects, n_subject_level_eff, n_subject_level_eff))
    
    for i in range(len(compiled_augdyn_ivp_solver_novmap_arr)):
        
        solver_single = compiled_augdyn_ivp_solver_novmap_arr[i]
        
        t0_batch = ode_t0_vals[i]
        coeffs_batch = solver_coeffs[:, i, :]
        dose_batch = dose_mass[i]
        mask_y_batch = time_mask_y[i]
        mask_J_batch = time_mask_J[i]
        y_batch = padded_y[i]
        sigma2_add_batch = sigma2_add[i]
        sigma_prop_batch = sigma_prop[i]
        is_active_batch = subject_ode_active_status[:, i]
        
        t0_batch = jnp.where(is_active_batch[:, None], t0_batch, 0.0) 
        #_ode_i_solver_coeffs = jnp.where(ode_i_subject_is_active_tracer, _ode_i_solver_coeffs, 0.0) 
        dose_batch = jnp.where(is_active_batch, dose_batch, 0.0)
        mask_y_batch = jnp.where(is_active_batch[:, None], mask_y_batch, 0.0)
        mask_J_batch = jnp.where(is_active_batch[:, None, None], mask_J_batch, 0.0)
        #assume the last idx is the output shape
        #perhaps no longer true when we move to multiple OCC?
        ode_i_output_shape = t0_batch.shape[-1] 
        target_shape_y = y_batch.shape[1]      # (N_time,)
        n_theta_i = coeffs_batch.shape[1]      # (N_param,)
        n_eta_i = n_subject_level_eff
        
        def compute_active(operands):
            t0, c, d = operands
            # Call the un-vmapped solver
            
            (padded_full_preds, padded_pred_y, J_full, J_conc) = solver_single(t0, c, d) 
            return padded_pred_y, J_conc, padded_full_preds
            # Returns: (padded_full_preds, padded_pred_y, J_full, J_conc)
        
        def compute_inactive(operands):
            # Create zeros matching the solver output structure
            # 1. Padded Full Preds (Active only? depends on implementation. usually unused in loss)
            #    Let's assume it matches Pred Y length or similar. 
            #    Safest is to match the shapes returned by compute_active. 
            #    For now, returning zero array of target size:
            z_pred = jnp.zeros((target_shape_y,))
            
            z_full_pred = jnp.zeros((target_shape_y, ode_i_output_shape))
            # 2. Jacobian Dict
            z_J = {
                'J_conc_wrt_eta': jnp.zeros((target_shape_y, n_eta_i)),
                'J_conc_wrt_theta': jnp.zeros((target_shape_y, n_theta_i))
            }
            # Return tuple matching solver signature: 
            # (padded_full_preds, padded_pred_y, J_full, J_conc)
            # We assume full_preds isn't critical for loss, usually just pred_y.
            return (z_pred, z_J, z_full_pred)
        
        def conditional_solve_fn(t0, c, d, active):
            return jax.lax.cond(active, compute_active, compute_inactive, (t0, c, d))
        
        (padded_pred_y_batch, J_conc_res_batch, padded_full_preds_batch) = jax.vmap(
            conditional_solve_fn, in_axes=(0, 0, 0, 0)
        )(t0_batch, coeffs_batch, dose_batch, is_active_batch)
        padded_full_preds.append(padded_full_preds_batch)
        
        J_conc_wrt_eta_batch = J_conc_res_batch['J_conc_wrt_eta']
        masked_residuals_batch = jnp.where(mask_y_batch, y_batch - padded_pred_y_batch, 0.0)
        masked_residuals.append(masked_residuals_batch)
        
        pred_y_masked_batch = jnp.where(mask_y_batch,padded_pred_y_batch, 0.0)
        padded_pred_y.append(pred_y_masked_batch)
        
        J_conc_wrt_eta_batch_masked = jnp.where(mask_J_batch, J_conc_wrt_eta_batch, 0.0) # time_mask_J shape  (n_subject, max_obs_per_subject, n_s)
        J_conc_wrt_eta_masked.append(J_conc_wrt_eta_batch_masked)
        
        H_eta_wrt_eta_batch_masked = estimate_H_conc_wrt_eta(J = J_conc_wrt_eta_batch_masked,
                                                    sigma2_add = sigma2_add_batch,
                                                    sigma_prop = sigma_prop_batch,
                                                    pred_y_masked = pred_y_masked_batch, 
                                                    H = H_conc_wrt_eta_masked, 
                                                    use_unsafe_curvature_grad = use_unsafe_curvature_grad
                                                    )
        H_eta_wrt_eta_masked_total += jnp.where(is_active_batch[:, None, None],
                                                 H_eta_wrt_eta_batch_masked,
                                                 0.0)
        
        jittable_estimate_data_loss_batch = jax.vmap(
        estimate_data_likelihood_i, 
        in_axes=(0, 0, 0, None, None, None) # residuals, preds, mask, scalar_params...
        )
        
        loss_data_batch, neg2ll_scaler_batch = jittable_estimate_data_loss_batch(
            masked_residuals_batch, 
            pred_y_masked_batch, 
            mask_y_batch, 
            sigma2_add_batch, 
            sigma_prop_batch, 
            use_surrogate_neg2ll
        )
        
        total_data_loss_i += jnp.where(is_active_batch, loss_data_batch, 0.0)
        total_neg2ll_scaler_i += jnp.where(is_active_batch, neg2ll_scaler_batch, 0.0)
    
    curvature_penalty, curvature_penalty_i = jittable_estimate_curvature_penalty(
                                                                    all_hessians = H_eta_wrt_eta_masked_total,
                                                                    omega2 = omega2,
                                                                    n_subjects = n_subjects)    
    
    #estimate prior loss 1x per subjects    
    L, _ = jax.scipy.linalg.cho_factor(omega2, lower=True)
    
    jittable_estimate_prior_loss_batch = jax.vmap(
    estimate_prior_loss_i,
    in_axes=(0, None, None)
    )
    
    log_det_omega_i, prior_penalty_i = jittable_estimate_prior_loss_batch(
        b_i, L, n_subject_level_eff
    )
    

    total_loss_i = (
        total_data_loss_i +
        log_det_omega_i + 
        prior_penalty_i +
        curvature_penalty_i
                    )
    outer_step_is_unsafe = (outer_step_is_unsafe_before_eta | outer_step_is_unsafe_after_eta)
    is_invalid_state_i = ~jnp.isfinite(total_loss_i) | is_unconverged_i | outer_step_is_unsafe
    total_loss_i = jnp.where(is_invalid_state_i, 1e12, total_loss_i)
    total_loss = jnp.sum(total_loss_i)
    
    
    total_neg2ll_i = total_loss_i + total_neg2ll_scaler_i
    is_invalid_neg2ll_i = ~jnp.isfinite(total_neg2ll_i) | is_unconverged_i | outer_step_is_unsafe
    total_neg2ll_i = jnp.where(is_invalid_neg2ll_i, 1e12, total_neg2ll_i)
    
    
    #the func below is either a pass through or l2 reg
    regularized_loss, reg_penalty = objective_regularization_func(total_loss,
                                                log_pop_coeff = pop_coeff,
                                                pop_coeff_unpack_map = ode_coeffs_idx_map, 
                                                omega2 = omega2,
                                                sigma2_add = sigma2_add, 
                                                sigma_prop = sigma_prop
                                                )
    
    total_neg2ll = jnp.sum(total_neg2ll_i)
    
    per_subject_loss = {'loss_i':total_loss_i,
                        "neg2ll_i":total_neg2ll_i,
                        'curvature_penalty_i':curvature_penalty_i,
                        #'y_len_i':unpadded_y_len_batch
                        }
    #jax.debug.print("Outer Loss Out val: {s}", s = neg2_ll_out)
    value_out = {
        'outer_objective_loss':regularized_loss,
        'regularized_loss':regularized_loss,
        'unregularized_loss':total_loss,
        "regularization_penalty":reg_penalty[0],
        "regularization_bundle":reg_penalty,
        'outer_neg2ll':total_neg2ll,
        'b_i':b_i, 
        'omega2':omega2,
        'sigma2_add':sigma2_add,
        'sigma_prop':sigma_prop,
        'pop_coeff':pop_coeff,
        'theta':theta,
        'data_contribution_i':data_contribution,
        'padded_pred_y':padded_pred_y,
        'masked_residuals':masked_residuals,
        'padded_full_preds':padded_full_preds,
        'model_coeffs_i':log_coeffs, 
        'per_subject_loss':per_subject_loss, 
        'J_conc_wrt_eta_masked':J_conc_wrt_eta_masked,
        'H_conc_wrt_eta_masked':H_conc_wrt_eta_masked,
        #'J_mask':J, 
        
        
    }
    if use_jax_debug_print:
        jax.debug.print("""
iter_summary = {{
Raw Optimizer Proposals: {prop}  

pop_coeffs: {pop_coeffs}

omega2: {omega2}

sigma_prop: {sigma_prop}

sigma2_add: {sigma2_add}
                      
total_loss: {regularized_loss}

unregularized_loss: {unregularized_loss}

reg_penalty: {reg_penalty}

reg_penalties: {reg_penalties}

y: 
{y}

pred_y:
{pred_y}
}}
""", regularized_loss = regularized_loss,
unregularized_loss = total_loss,
reg_penalty = reg_penalty[0],
reg_penalties = reg_penalty[1],
prop = raw_incoming_optimizer_vals,
pop_coeffs = pop_coeff, 
omega2 = omega2,
sigma_prop = sigma_prop, 
sigma2_add = sigma2_add, 
pred_y = padded_pred_y_batch, 
y = padded_y


)
    return regularized_loss, value_out


def approx_neg2ll_loss_jax_lax(
    pop_coeff:jnp.ndarray, 
    sigma2:jnp.ndarray, 
    omega2:jnp.ndarray, 
    theta:jnp.ndarray, 
    theta_data:jnp.ndarray,
    padded_y:jnp.ndarray,
    unpadded_y_len,
    time_mask_y,
    time_mask_J,
    compiled_augdyn_ivp_solver_arr,
    compiled_augdyn_ivp_solver_novmap_arr,
    compiled_2ndorder_augdyn_ivp_solver_arr,
    compiled_2ndorder_augdyn_ivp_solver_novmap_arr,
    compiled_ivp_solver_arr,
    compiled_ivp_solver_novmap_arr,
    ode_t0_vals, 
    pop_coeff_for_J_idx,
    compiled_estimate_b_i_foce, 
    compiled_estimate_b_i_fo,
    #jittable_estimate_curvature_penalty=
    jittable_estimate_curvature_penalty,
    #jittable_sum_neg2ll_terms, 
    jittable_estimate_outer_loss,
    estimate_H_conc_wrt_eta,
    use_surrogate_neg2ll,
    optimizer_inner_tol, 
    inner_optimizer_maxiter,
    raw_incoming_optimizer_vals,
    use_full_omega,
       ):
    """Constructor function for FO, FOCE and FOCEi. Implements FOCEi with various parameterizations 
    defined by the Jax loss classes turn the FOCEi into FO or FOCE by substituting functions utilized 
    in  `approx_neg2ll_loss_jax` with passthroughs. For example, for FO, `compiled_estimate_b_i_foce`
    is a passthrough which returns zeros in the shape of the `b_i`, that way the taylor expansion is done 
    about zero and thus FO is implemented. For FOCE and FOCEi the same function (`compiled_estimate_b_i_foce`)
    estimates the b_i using an inner optmizer and then the taylor exapansion is done about the current 
    best b_i rather than zero, thus implementing FOCE or FOCEi. 

    Args:
        pop_coeff (jnp.ndarray): A vector of population coeffcients corresponding to the arguements to the 
        in use ODE class. 
        sigma2 (jnp.ndarray): A vector with one entry representing the additive (constant) model error
        omega2 (jnp.ndarray): A variance covariance matrix representing the variance of the subject-level 
        effects (diag) and their covariance (off-diag)  
        theta (jnp.ndarray): A vector representing the 'fixed' effects of per ODE coeff independant variables.
        theta_data (jnp.ndarray): The data which the `theta` are multiplied by to produce per ODE coeff fixed linear effects  
        padded_y (:jnp.ndarray): An array of shape (n_subjects, n_global_timepoints). A processed version of the 
        dependant variable where each subject (row) as has same number of timepoints (cols). Per-subject 'missing'
        timepoints are padded with zero.
        unpadded_y_len (_type_): The total length of y without padding
        time_mask_y (_type_): A boolean mask with shape (n_subjects, n_global_timepoints) used to mask the predictions 
        from the ivp solver such that per subject 'missing' timepoints are zero and thus match the `padded_y`. 
        time_mask_J (_type_): A boolean mask with shape (n_subjects, n_global_timepoints, n_subjectlevel_effects) used to mask the jacobian 
        representing d(pred)/d(b_i)
        compiled_augdyn_ivp_solver_arr (_type_): A pre-baked `diffrax.diffeqsolve` for vmapping over a matrix of 
        ODE coeffs (n_subjects, n_ode_coeffs) and ODE t0 values (n_subjects, n_ode_outputs). Used in the OUTER loss
        function to make per iteration predictions given the current best parameters. Simulataneously estimates d(pred)/d(b_i)
        for use in the taylor expansion for approxmating neg2ll.  
        compiled_augdyn_ivp_solver_novmap_arr (_type_):  pre-baked `diffrax.diffeqsolve` for solving ONE ivp with for one subject's 
        ODE coeffs (n_ode_coeffs,) and ODE t0 values (n_ode_outputs). Used in the INNER loss
        function to make ONE prediction following sucessful inner optimiztion. Simulataneously estimates d(pred)/d(b_i)
        used to approxiate d2(loss)/d2(b_i) for use in the FOCEi interaction term.
        compiled_ivp_solver_arr (_type_): A pre-baked `diffrax.diffeqsolve` for vmapping over a matrix of 
        ODE coeffs (n_subjects, n_ode_coeffs) and ODE t0 values (n_subjects, n_ode_outputs). DOES NOT estimate d(pred)/d(b_i)
        for use in the taylor expansion for approxmating neg2ll. Currently NOT USED.   
        compiled_ivp_solver_novmap_arr (_type_): pre-baked `diffrax.diffeqsolve` for solving ONE ivp with for one subject's 
        ODE coeffs (n_ode_coeffs,) and ODE t0 values (n_ode_outputs). Used in the INNER loss
        function each inner loss iteration to make predictions given the current best estimate of a subject's b_i.
        DOES NOT estimate d(pred)/d(b_i) used to approxiate d2(loss)/d2(b_i) for use in the FOCEi interaction term.
        ode_t0_vals (_type_): A matrix (n_subjects, n_ode_outputs) containing the t0 estimates for each ODE output. 
        pop_coeff_for_J_idx (_type_): A vector (n_subject_level_effects) denoting which of the population coeff have been
        parameterized with subject-level effects. For example, say there are three ODE coeffs and the ones with index 0 and 2 have 
        subject level effects, this vector would be [0,2].  
        compiled_estimate_b_i_foce (_type_): A jax jittable function for estimating the subject level effects  (b_i, aka eta) for 
        FOCE and FOCEi. When FO is used, thus function always returns a matrix of zeros with shape (n_subjects, n_subjectlevel_effects). 
        compiled_estimate_b_i_fo (_type_): A jax jittable function for post-hoc estimation of b_i following an FO fit using the
        empirical bayes estimate. When FOCE or FOCEi are used, this function returns the b_i estimated by `compiled_estimate_b_i_foce`
        jittable_estimate_curvature_penalty=(_type_): A jax jittable function for estimating the FOCEi interaction term from the hessian of 
        `compiled_estimate_b_i_foce`. When FOCE or FO is used, this function is a passthrough.
        jittable_sum_neg2ll_terms (_type_): For FOCE and FO, returns a tuple (outer_loss, outer_loss). For FOCEi, returns a tuple
        ()
        use_surrogate_neg2ll (_type_): If surrogate neg2ll should be the optimizaiton objective. The surrogate aligns with the nlmixr2 OBJF
        optimizer_inner_tol (_type_): `tol` argument for the inner FOCE optimizer. Currently a PLACEHOLDER which does not impact inner 
        optimizer functioning.   
        inner_optimizer_maxiter (_type_): `maxiters` for the inner FOCE optimizer. Currently a PLACEHOLDER which does not impact inner 
        optimizer functioning.   
    """
    print("Compiling `approx_neg2ll_loss_jax`")
    #jax.debug.print("Raw Optmizer Values: {v}", v = raw_incoming_optimizer_vals)
    #jax.debug.print("theta shape: {s}", s = theta.shape )
    n_subjects = time_mask_y.shape[0]
    n_coeffs = pop_coeff.shape[0]
    n_subject_level_eff = pop_coeff_for_J_idx.shape[0]
    unpadded_y_len_batch = jnp.sum(time_mask_y, axis = 1)
    if theta.shape[0] == 0:
        
        data_contribution = jnp.zeros((n_subjects, n_coeffs))
    else:
        data_contribution = theta @ theta_data
    #jax.debug.print("time_mask_y shape: {s}", s = time_mask_y.shape )
    #jax.debug.print("data_contribution shape: {j}", j=data_contribution.shape)
    #jax.debug.print("pop_coeff shape: {j}", j=pop_coeff.shape)
    
    #estimate b_i here
    b_i = jnp.zeros((n_subjects, n_subject_level_eff))
    #jax.debug.print("initial_b_i_batch shape: {s}", s = b_i.shape )
    #jax.debug.print("padded_y shape: {s}", s = padded_y.shape )
    #jax.debug.print("data_contribution shape: {s}", s = data_contribution.shape )
    #jax.debug.print("ode_t0_vals shape: {s}", s = ode_t0_vals.shape )
    #jax.debug.print("time_mask_y shape: {s}", s = time_mask_y.shape )
    #jax.debug.print("unpadded_y_len_batch shape: {s}", s = unpadded_y_len_batch.shape )
    #jax.debug.print("pop_coeff shape: {s}", s = pop_coeff.shape )
    #jax.debug.print("sigma2 shape: {s}", s = sigma2.shape )
    #jax.debug.print("omega2 shape: {s}", s = omega2.shape )
    #jax.debug.print("n_subject_level_eff shape: {s}", s = n_subject_level_eff.shape )
    #jax.debug.print("pop_coeff_for_J_idx shape: {s}", s = pop_coeff_for_J_idx.shape )
    
    #     #jax.debug.print(
    #     """
    #     --- Calling estimate_b_i_vmapped_fdx ---
    #     initial_b_i_batch type: {b_i_type}
    #     padded_y_batch type: {padded_y_type}
    #     data_contribution_batch type: {data_contrib_type}
    #     ode_t0_vals_batch type: {ode_t0_type}
    #     time_mask_y_batch type: {time_mask_type}
    #     pop_coeff type: {pop_coeff_type}
    #     sigma2 type: {sigma2_type}
    #     n_random_effects type: {n_rand_type}
    #     compiled_ivp_solver type: {ivp_solver_type}
    #     compiled_augdyn_ivp_solver type: {augdyn_solver_type}
    #     pop_coeff_w_bi_idx type: {pc_idx_type}
    #     use_surrogate_neg2ll type: {use_surrogate_type}
    #     """,
    #     b_i_type=type(b_i),
    #     padded_y_type=type(padded_y),
    #     data_contrib_type=type(data_contribution),
    #     ode_t0_type=type(ode_t0_vals),
    #     time_mask_type=type(time_mask_y),
    #     pop_coeff_type=type(pop_coeff),
    #     sigma2_type=type(sigma2),
    #     n_rand_type=type(n_subject_level_eff),
    #     ivp_solver_type=type(compiled_ivp_solver_novmap_arr),
    #     augdyn_solver_type=type(compiled_augdyn_ivp_solver_novmap_arr),
    #     pc_idx_type=type(pop_coeff_for_J_idx),
    #     use_surrogate_type=type(use_surrogate_neg2ll)
    # )
    
    
    subject_coeff_w_fe = data_contribution + pop_coeff
    is_bad_state_0 = jnp.any(subject_coeff_w_fe > 700) | jnp.any(subject_coeff_w_fe < -20)
    #jax.debug.print('PRE FOCE b_i bad state status: {s}', s = is_bad_state_0)
    
    b_i, H_conc_wrt_eta_masked, inner_loss_i = compiled_estimate_b_i_foce(
        initial_b_i_batch=b_i,
        padded_y_batch=padded_y,
        ode_t0_vals_batch=ode_t0_vals,
        time_mask_y_batch=time_mask_y,
        # unpadded_y_len_batch = unpadded_y_len_batch,
        subject_coeff_w_fe=subject_coeff_w_fe,
        sigma2=sigma2,
        omega2=omega2,
        n_random_effects=n_subject_level_eff,
        compiled_ivp_solver=compiled_ivp_solver_novmap_arr,
        compiled_augdyn_ivp_solver=compiled_augdyn_ivp_solver_novmap_arr,
        compiled_2ndorder_augdyn_ivp_solver=compiled_2ndorder_augdyn_ivp_solver_novmap_arr,
        pop_coeff_w_bi_idx=pop_coeff_for_J_idx,
        use_surrogate_neg2ll=use_surrogate_neg2ll,
        optimizer_inner_tol=optimizer_inner_tol,
        inner_optimizer_maxiter=inner_optimizer_maxiter,
        use_full_omega = use_full_omega
    )
    #jax.debug.print("b_i shape: {s}", s = b_i.shape )
    b_i_work = jnp.zeros((n_subjects, n_coeffs))
    #jax.debug.print("b_i_work shape: {s}", s = b_i_work.shape )
    b_i_work = b_i_work.at[:,pop_coeff_for_J_idx].set(b_i)
    #jax.debug.print("Post set b_i_work shape: {s}", s = b_i_work.shape )
    #jax.debug.print("Post set b_i_work val: {s}", s = b_i_work )
    log_coeffs = b_i_work + subject_coeff_w_fe
    #jax.debug.print("subject_coeff shape: {s}", s = subject_coeff.shape )
    #jax.debug.print("subject_coeff val: {s}", s = subject_coeff )
    #model_coeffs_i = jnp.exp(data_contribution + subject_coeff)# + 1e-6
    is_bad_state = jnp.any(log_coeffs > 700) | jnp.any(log_coeffs < -20)
    #jax.debug.print("Outer Bad State Status: {s}", s = is_bad_state)
    
    def good_path(operands):
        
        (
         log_coeffs,
         ode_t0_vals, 
         time_mask_y, 
         padded_y, 
         pop_coeff_for_J_idx,
         time_mask_J,
         H_conc_wrt_eta_masked,
         sigma2,
         omega2, 
         unpadded_y_len,
         #use_surrogate_neg2ll,
         b_i,
         raw_incoming_optimizer_vals,
         data_contribution,
         pop_coeff,
         theta,
         ) = operands
        
        
        #jax.debug.print("model_coeffs_i shape: {j}", j=model_coeffs_i.shape)
        # #jax.debug.print("""
        #                 solver_coeffs: {x}
                        
        #                 """, x = solver_coeffs)
        model_coeffs_i = jnp.exp(log_coeffs)
        solver_coeffs = model_coeffs_i
        #jax.debug.print("Solving outer 2nd order IVP")
        padded_full_preds, padded_pred_y, J_full, J_conc  = compiled_augdyn_ivp_solver_arr(
            ode_t0_vals,
            solver_coeffs
        )
        J_conc_wrt_eta = J_conc['J_conc_wrt_eta']
#         jax.debug.print("""
# log_coeffs: 
# {log_coeffs}

# True scale coeffs:
# {model_coeffs_i}

# Aug dynamics J_conc_wrt_eta
# {J_conc_wrt_eta}

# J Full:
# {J_full}
           
# Time Mask y:
# {time_mask_y}

# Padded Pred y:
# {padded_pred_y}
#                        """, log_coeffs = log_coeffs,
# model_coeffs_i = model_coeffs_i,
# J_conc_wrt_eta = J_conc_wrt_eta,
# time_mask_y = time_mask_y,
# padded_pred_y = padded_pred_y,
# J_full = J_full
# )
        #jax.debug.print("Old J conc: {j}", j = J_conc_full)
        
        #padded_full_preds, padded_pred_y, J_full, J_conc_full, H_full, H_conc_full  = compiled_2ndorder_augdyn_ivp_solver_arr(
        #    ode_t0_vals,
        #    solver_coeffs
        #)
        #jax.debug.print("New J conc: {j}", j = J_conc_full)
        
        #jax.debug.print("padded_pred_y shape: {padded_pred_y}", padded_pred_y=padded_pred_y.shape)
        #jax.debug.print("J_conc_full shape: {J_conc_full}", J_conc_full=J_conc_full.shape)
        #jax.debug.print("model_coeffs_i shape: {j}", j=model_coeffs_i.shape)
        
        masked_residuals = jnp.where(time_mask_y, padded_y - padded_pred_y, 0.0)

        
        J_conc_wrt_eta_masked = jnp.where(time_mask_J, J_conc_wrt_eta, 0.0) # time_mask_J shape  (n_subject, max_obs_per_subject, n_s)
        
        H_conc_wrt_eta_masked = estimate_H_conc_wrt_eta(J = J_conc_wrt_eta_masked,
                                                        sigma2 = sigma2,
                                                        omega2 = omega2, 
                                                        H = H_conc_wrt_eta_masked
                                                        )
        
        curvature_penalty, curvature_penalty_i = jittable_estimate_curvature_penalty(all_hessians = H_conc_wrt_eta_masked,
                                                                     omega2 = omega2,
                                                                     n_subjects = padded_y.shape[0])

        # Estimate the covariance matrix, then estimate neg log likelihood
        
        outer_loss_res, per_subject_outer_loss = jittable_estimate_outer_loss(  
            J = J_conc_wrt_eta_masked,# Shape: (n_subjects, max_obs, n_effects)   
            masked_residuals = masked_residuals,  # Shape: (n_subjects, max_obs)
            b_i = b_i,
            time_mask_y = time_mask_y,              # Shape: (n_subjects, max_obs)
            sigma2 = sigma2,            # Shape: scalar
            omega2 = omega2,           # Shape: (n_effects, n_effects)
            num_total_obs = unpadded_y_len,
            use_surrogate_neg2ll=use_surrogate_neg2ll,
            n_random_effects = n_subject_level_eff,
            log_det_h_i = curvature_penalty_i,
            )
        outer_loss = outer_loss_res['outer_loss']
        outer_neg2ll_loss = outer_loss_res['outer_neg2ll']
        #outer_loss, per_subject_outer_loss = outer_neg2ll_chol_jit(
        #    J,           # Shape: (n_subjects, max_obs, n_effects)
        #    masked_residuals,  # Shape: (n_subjects, max_obs)
        #    time_mask_y,              # Shape: (n_subjects, max_obs)
        #    sigma2,            # Shape: scalar
        #    omega2,           # Shape: (n_effects, n_effects)
        #    unpadded_y_len,
        #    use_surrogate_neg2ll=use_surrogate_neg2ll,
        #)
        #outer_objective_for_grad, outer_objective_for_loss = jittable_sum_neg2ll_terms(neg2ll = outer_loss, interaction_term = interaction_term)
        
        outer_objective_for_grad = outer_loss
        outer_objective_for_loss = outer_loss
        
        #jax.debug.print("neg2_ll: {neg2_ll}", neg2_ll=neg2_ll)
        #jax.debug.print("is_bad_state: {is_bad_state}", is_bad_state=is_bad_state)
        b_i_approx = compiled_estimate_b_i_fo(padded_J=J_conc_wrt_eta_masked, padded_residuals=masked_residuals, 
                                    time_mask=time_mask_y,
                                    omegas2=omega2, sigma2=sigma2, b_i = b_i
                                    )
        outer_objective_for_grad_out = outer_objective_for_grad
        outer_objective_for_loss_out = outer_objective_for_loss
        per_subject_loss = {'loss_i':per_subject_outer_loss,
                            'curvature_penalty_i':curvature_penalty_i,
                            'y_len_i':unpadded_y_len_batch}
        #jax.debug.print("Outer Loss Out val: {s}", s = neg2_ll_out)
        value_out = {
            'outer_objective_loss':outer_objective_for_loss_out,
            'outer_neg2ll':outer_neg2ll_loss,
            'b_i':b_i_approx, 
            'omega2':omega2,
            'sigma2':sigma2,
            'pop_coeff':pop_coeff,
            'theta':theta,
            'data_contribution_i':data_contribution,
            'padded_pred_y':padded_pred_y,
            'masked_residuals':masked_residuals,
            #'padded_pred_full':padded_full_preds,
            'model_coeffs_i':log_coeffs, 
            'per_subject_loss':per_subject_loss, 
            'J_conc_wrt_eta_masked':J_conc_wrt_eta_masked,
            'H_conc_wrt_eta_masked':H_conc_wrt_eta_masked,
            #'J_mask':J, 
            
            
        }
        return outer_objective_for_grad_out, value_out
    
    def bad_path(operands):
        (
         log_coeffs,
         ode_t0_vals, 
         time_mask_y, 
         padded_y, 
         pop_coeff_for_J_idx,
         time_mask_J,
         H_conc_wrt_eta_masked,
         sigma2,
         omega2, 
         unpadded_y_len,
         #use_surrogate_neg2ll,
         b_i,
         raw_incoming_optimizer_vals,
         data_contribution,
         pop_coeff,
         theta,
         ) = operands 
        penalty_obj = 1e12 + jnp.sum(raw_incoming_optimizer_vals**2) # This needs the raw opt_params
        
        # Create a dummy value_out with the correct structure and shapes
        bad_path_placeholder_vector = jnp.zeros(time_mask_y.shape[0],dtype = jnp.float64)
        per_subject_loss = {'loss_i':{
                                        'surrogate_loss_i':bad_path_placeholder_vector,
                                        'neg2ll_loss_i':bad_path_placeholder_vector,
                                        'LB_log_det_term_i':bad_path_placeholder_vector,
                                        'LB_quadratic_term_i':bad_path_placeholder_vector,
                                        'LP_log_det_omega2_i':bad_path_placeholder_vector,
                                        'LP_prior_penalty_i':bad_path_placeholder_vector,
                                        'LP_loss_data_i':bad_path_placeholder_vector,
                                        'LP_curvature_penalty_i':bad_path_placeholder_vector,
                                        'scaler_term_i':bad_path_placeholder_vector,
                                      },
                            'curvature_penalty_i':jnp.zeros(time_mask_y.shape[0], dtype = jnp.float64),
                            'y_len_i':jnp.zeros(time_mask_y.shape[0], dtype = jnp.int64)}
        dummy_value_out = {
            'outer_objective_loss': penalty_obj,
            'outer_neg2ll':penalty_obj,
            'b_i':b_i, 
            'omega2':omega2,
            'sigma2':sigma2,
            'pop_coeff':pop_coeff,
            'theta':theta,
            'data_contribution_i':data_contribution,
            'padded_pred_y':jnp.ones_like(padded_y),
            'masked_residuals':jnp.ones_like(padded_y),
            #'padded_pred_full':jnp.ones((padded_y.shape[0], padded_y.shape[1], ode_t0_vals.shape[1])),
            'model_coeffs_i':log_coeffs, 
            'per_subject_loss':per_subject_loss,
            'J_conc_wrt_eta_masked':jnp.ones_like(time_mask_J, dtype = jnp.float64),
            'H_conc_wrt_eta_masked':H_conc_wrt_eta_masked,
            } # Fill with zeros
        
        return penalty_obj, dummy_value_out
    
    operands = (
         log_coeffs,
         ode_t0_vals, 
         time_mask_y, 
         padded_y, 
         pop_coeff_for_J_idx,
         time_mask_J,
         H_conc_wrt_eta_masked,
         sigma2,
         omega2, 
         unpadded_y_len,
         #use_surrogate_neg2ll,
         b_i,
         raw_incoming_optimizer_vals,
         data_contribution,
         pop_coeff,
         theta,
         )
    
    return jax.lax.cond(
        is_bad_state,
        bad_path,
        good_path,
        operands
    )