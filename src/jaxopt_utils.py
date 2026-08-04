import jaxopt
import jax.numpy as jnp
import numpy as onp
from jaxopt import tree_util
from jaxopt._src import base
from jaxopt._src.scipy_wrappers import (
    pytree_topology_from_example,
    make_onp_to_jnp,
    jnp_to_onp,
    ScipyMinimizeInfo,
    LbfgsInvHessProductPyTree
)
import scipy as osp
from dataclasses import dataclass

# 1. Create your own class inheriting from the one you use
@dataclass(eq=False)
class LoggingScipyWrapper(jaxopt.ScipyBoundedMinimize):

    # 2. Override the _run method
    #    (Just copy-paste the whole method from jaxopt source)
    def _run(self, init_params, bounds, *args, **kwargs):
        """Wraps `scipy.optimize.minimize`."""
        
        # --- START OF COPIED _run METHOD ---
        
        pytree_topology = pytree_topology_from_example(init_params)
        onp_to_jnp = make_onp_to_jnp(pytree_topology)

        # ==========================================================
        # === YOUR MODIFICATIONS START HERE ===
        # ==========================================================

        # A. Create a mutable cache to hold the last function value
        last_eval_cache = {'fun_val': None}

        if self.callback is not None: 
          if self.method != 'trust-constr':
              def scipy_callback(x_onp: onp.ndarray):
                x_jnp = onp_to_jnp(x_onp)
                
                # C. Pass the cached value to the user's callback
                #    (Your callback now needs to accept 2 arguments)
                return self.callback(x_jnp, last_eval_cache['fun_val'])
          if self.method == 'trust-constr':
              # trust-constr explicitly passes (xk, state)
              def scipy_callback(x_onp: onp.ndarray, state: osp.optimize.OptimizeResult):
                  x_jnp = onp_to_jnp(x_onp)
                  # Extract the true, accepted OFV directly from the state object
                  fun_val = onp.asarray(state.fun) if hasattr(state, 'fun') else last_eval_cache['fun_val']
                  
                  # NOTE: trust-constr will terminate the optimization if this callback returns True.
                  # Assuming your base callback returns None, this is safe.
                  return self.callback(x_jnp, fun_val)
        else:
          scipy_callback = None

        def scipy_fun(x_onp: onp.ndarray) -> tuple[onp.ndarray, onp.ndarray]:
            x_jnp = onp_to_jnp(x_onp)
            value, grads = self._value_and_grad_fun(x_jnp, *args, **kwargs)
            
            # B. Write the computed value to the cache
            #    (We must convert to a standard Python float or onp array)
            last_eval_cache['fun_val'] = onp.asarray(value)
            
            return onp.asarray(value, self.dtype), jnp_to_onp(grads, self.dtype)

        # ==========================================================
        # === YOUR MODIFICATIONS END HERE ===
        # ==========================================================

        if bounds is not None:
            bounds = osp.optimize.Bounds(lb=jnp_to_onp(bounds[0], self.dtype),
                                         ub=jnp_to_onp(bounds[1], self.dtype))

        # Pass your modified scipy_fun and scipy_callback
        res = osp.optimize.minimize(scipy_fun, jnp_to_onp(init_params, self.dtype),
                                    jac=True,
                                    tol=self.tol,
                                    bounds=bounds,
                                    method=self.method,
                                    callback=scipy_callback,
                                    options=self.options)

        params = tree_util.tree_map(jnp.asarray, onp_to_jnp(res.x))

        # --- REST OF COPIED _run METHOD ---
        # (This part just formats the results and is unchanged)
        
        if hasattr(res, 'hess_inv'):
          if isinstance(res.hess_inv, osp.optimize.LbfgsInvHessProduct):
            hess_inv = LbfgsInvHessProductPyTree(res.hess_inv.sk,
                                                   res.hess_inv.yk)
          elif isinstance(res.hess_inv, onp.ndarray):
            hess_inv = jnp.asarray(res.hess_inv)
        else:
          hess_inv = None

        nev_dict = {}
        for attr in ['nfev', 'njev', 'nhev']:
          try:
            nev_dict[attr] = jnp.asarray(getattr(res, attr), base.NUM_EVAL_DTYPE)
          except AttributeError:
            nev_dict[attr] = jnp.array(0, base.NUM_EVAL_DTYPE)

        info = ScipyMinimizeInfo(fun_val=jnp.asarray(res.fun),
                                 success=res.success,
                                 status=res.status,
                                 iter_num=res.nit,
                                 hess_inv=hess_inv,
                                 num_fun_eval=nev_dict['nfev'],
                                 num_jac_eval=nev_dict['njev'],
                                 num_hess_eval=nev_dict['nhev'])
        return base.OptStep(params, info)