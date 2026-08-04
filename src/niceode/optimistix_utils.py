import jax
import jax.numpy as jnp
import optimistix as optx
import lineax as lx
from functools import partial

# We must tell JIT that 'solver' and 'fn' are static
# and won't change, so it can compile a specialized version.
#@jax.jit(static_argnums=(2, 3))



def run_chunk(init_carry, num_steps, solver, fn, args, options, hessian_tags):
  """
  Runs a JIT-compiled chunk of 'num_steps' iterations.
  
  Args:
    init_carry: The (y, state) from the last chunk.
    num_steps: The number of iterations to run in this chunk.
    solver: The static optimistix solver instance (e.g., optx.LBFGS(...)).
    fn: The static loss function (e.g., my_loss_fun).
    args: The dynamic data (e.g., training data) for the loss fn.
    options: The dynamic runtime options (e.g., {'max_steps': 50}).
  """
  
  def optimization_step(carry, _):
    # Unpack the parameters (y) and the solver state
    y, state = carry
    
    # Run ONE step of the solver
    # This is the API from the docstring:
    # y_next, state_next, aux = solver.step(fn, y, args, options, state)
    # We add the MINIMISE_TAG so the solver knows its goal.
    y_next, state_next, aux = solver.step(
        fn, y, args, options, state, tags=hessian_tags
    )
    
    # The new carry is the new params and state
    new_carry = (y_next, state_next)
    
    # What to log for this single iteration
    history_slice = {
        'params': y_next,
        'loss': state_next.f,         # 'f' holds the loss (Out)
        'iter_num': state_next.step,  # 'step' is the iter number
        'aux_data': aux,              # The aux_data from our loss fn!
        'state': state_next
    }
    return new_carry, history_slice

  # Run the scan (JIT-compiled loop)
  (final_carry, history_chunk) = jax.lax.scan(
      optimization_step,
      init_carry,
      xs=None,
      length=num_steps
  )
  return final_carry, history_chunk

def run_training_loop(init_params, total_iterations, chunk_fun, chunk_size, 
                      solver, fn, args, options, hessian_tags):
  
  history_list = []
  
  # --- Correct Optimistix Initialization ---
  # We need the *shape* of the fn output to init the solver
  (loss_struct, aux_struct) = jax.eval_shape(fn, init_params, args)
  
  # Call the solver's .init() method
  init_state = solver.init(
      fn, 
      init_params, 
      args, 
      options, 
      loss_struct, 
      aux_struct, 
      tags=hessian_tags
  )
  # The "carry" is a tuple of the params (y) and the state
  current_carry = (init_params, init_state)
  
  num_chunks = total_iterations // chunk_size
  if total_iterations % chunk_size != 0:
    num_chunks += 1
  
  chunk_fun_partial = partial(chunk_fun, 
                              steps_in_this_chunk = chunk_size, 
                              options = options
                              )
  for i in range(num_chunks):
    #steps_in_this_chunk = chunk_size
    print(f"--- Running JIT'ted chunk {i+1}/{num_chunks} (for {chunk_size} steps) ---")
    
    # 1. Run the compiled chunk
    final_carry, history_chunk = chunk_fun_partial(
        current_carry, 
        #steps_in_this_chunk, 
        #solver, # static
        #fn,     # static
        args,   # dynamic
        #options # dynamic
    )
    
    # 2. "Dump the log" (append to in-memory list)
    # jax.device_get() copies data from device (GPU) to host (CPU)
    history_list.append(jax.device_get(history_chunk)) 
    
    # 3. "Pick up where we left off"
    current_carry = final_carry
    final_params, final_state = final_carry
    
    # 4. Stop condition check
    current_result = jax.device_get(final_state.result)
    if current_result != optx.solution.RUNNING:
      print(f"\n--- Solver signaled 'done' (Result: {current_result.name}) at iteration {final_state.step}. ---")
      break
    
    if final_state.step >= total_iterations:
        print(f"\n--- Reached global max iterations ({total_iterations}). ---")
        break

  print("\n--- Main loop finished ---")
  final_params, final_state = final_carry
  return final_params, final_state, history_list