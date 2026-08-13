from matplotlib.collections import LineCollection
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import re
import numpy as np
import scipy.odr as odr
from scipy.stats import pearsonr
from scipy import stats
import textwrap
from matplotlib.lines import Line2D
import os

def pitman_morgan_test(x, y):
    """
    Performs the Pitman-Morgan test for the equality of variances in paired samples.
    
    Args:
        x (array-like): First set of paired observations.
        y (array-like): Second set of paired observations.
        
    Returns:
        tuple: (Pearson correlation coefficient r, p-value)
    """
    x = np.asarray(x)
    y = np.asarray(y)
    
    if len(x) != len(y):
        raise ValueError("Paired arrays must be of exactly the same length.")
        
    u = x + y
    v = x - y
    
    # Protect against flat lines crashing the Pearson correlation
    if np.var(u) == 0 or np.var(v) == 0:
        return np.nan, np.nan
        
    r, p_value = stats.pearsonr(u, v)
    return r, p_value

def compare_residual_statistics(py_df, r_df, res_type='IWRES'):
    """
    Calculates and compares standard residual statistics and statistical tests 
    between the JAX and legacy frameworks, formatted as a wide publication table.
    """
    py_df = py_df.copy()
    r_df = r_df.copy()
    py_df['ID'] = py_df['ID'].astype(str)
    r_df['ID'] = r_df['ID'].astype(str)
    
    res_re = re.compile(f'__{res_type}$')
    res_cols_py = [col for col in py_df.columns if bool(re.search(res_re, col))]
    
    if len(res_cols_py) != 1:
        raise ValueError(f"Could not uniquely identify column for {res_type}")
    else:
        res_col = res_cols_py[0]
        
    merged_df = pd.merge(
        py_df[['ID', 'TIME', res_col]], 
        r_df[['ID', 'TIME', res_col]], 
        on=['ID', 'TIME'], 
        suffixes=('_jax', '_r')
    )
    
    df_clean = merged_df.dropna(subset=[f'{res_col}_jax', f'{res_col}_r'])
    
    res_jax = df_clean[f'{res_col}_jax'].values
    res_r = df_clean[f'{res_col}_r'].values
    
    abs_res_jax = np.abs(res_jax)
    abs_res_r = np.abs(res_r)
    
    # Summary Metrics
    mae_jax = np.mean(abs_res_jax)
    mae_r = np.mean(abs_res_r)
    
    rms_jax = np.sqrt(np.mean(res_jax**2))
    rms_r = np.sqrt(np.mean(res_r**2))
    
    var_jax = np.var(res_jax, ddof=1)
    var_r = np.var(res_r, ddof=1)
    
    # Statistical Tests
    try:
        wilcoxon_stat, wilcoxon_p = stats.wilcoxon(abs_res_jax, abs_res_r)
    except ValueError:
        wilcoxon_p = np.nan
        
    # Pitman-Morgan test (Paired variances)
    pm_stat, pm_p = pitman_morgan_test(res_jax, res_r)
    
    # Format p-values
    def fmt_p(p):
        if pd.isna(p): return "N/A"
        return f"{p:.4e}" if p < 0.001 else f"{np.round(p, 4)}"

    is_weighted = 'W' in res_type
    
    # Wide Table Structure
    stats_dict = {
        "Residual Type":[
          res_type,
          res_type,
          res_type
        ],
        'Metric': [
            'Mean Absolute Error (MAE)', 
            'Root Mean Square (RMS)', 
            'Variance (Ideal = 1.0)' if is_weighted else 'Variance'
        ],
        
        'NiceODE-Jax': [
            np.round(mae_jax, 4), 
            np.round(rms_jax, 4), 
            np.round(var_jax, 4)
        ],
        'nlmixr2-R': [
            np.round(mae_r, 4), 
            np.round(rms_r, 4), 
            np.round(var_r, 4)
        ],
        'Effect Size (Jax vs R)': [
            f"Diff: {np.round(mae_jax - mae_r, 4)}",
            f"Diff: {np.round(rms_jax - rms_r, 4)}",
            f"Ratio: {np.round(var_jax / var_r, 4)}"
        ],
        'Statistical Test': [
            'Wilcoxon Signed-Rank (Paired)',
            '--', # RMS doesn't strictly need a paired test here, MAE covers the accuracy shift
            'Pitman-Morgan Paired Variance'
        ],
        'p-value': [
            fmt_p(wilcoxon_p),
            '--',
            fmt_p(pm_p)
        ]
    }
    
    return pd.DataFrame(stats_dict)


def compare_framework_preds_3panel(py_df, r_dfs:list, x='IPRED', y='IWRES', eval_name='eval', textwrap_kwargs = {'width':20}, write_path_prefix = None):
    with sns.axes_style('whitegrid'):
        nrows = len(r_dfs)
        #width_ratios = [[2, 2, 1.2] for i in range(nrows)]
        width_ratios = [2, 2, 1.2]
        fig, ax = plt.subplots(ncols=3,nrows = nrows,
                               figsize=(14, 5*nrows), sharey=True, gridspec_kw={'width_ratios': width_ratios})
        # 1. Prepare Data
        for plot_row_idx, r_df in enumerate(r_dfs):
            py_df['ID'] = py_df['ID'].astype(str)
            r_df['ID'] = r_df['ID'].astype(str)
            blue_label = py_df['origin'].to_numpy()[0]
            orange_label = r_df['origin'].to_numpy()[0]
            
            x_re = re.compile(f'__{x}$')
            y_re = re.compile(f'__{y}$')
            
            xs = [i for i in py_df.columns if bool(re.findall(x_re, i))]
            ys = [i for i in py_df.columns if bool(re.findall(y_re, i))]
            
            if len(xs) != 1 or len(ys) != 1:
                raise ValueError(f"Could not uniquely identify columns for x={x} or y={y}")
            
            x_col = xs[0]
            y_col = ys[0]
            
            merged_df = pd.merge(
                py_df[['ID', 'TIME', x_col, y_col]], 
                r_df[['ID', 'TIME', x_col, y_col]], 
                on=['ID', 'TIME'], 
                suffixes=('_jax', '_r')
            )
            
            # 2. Set up the 1x3 Grid
            #fig, ax = plt.subplots(ncols=3, figsize=(14, 5), sharey=True, gridspec_kw={'width_ratios': [2, 2, 1.2]})
            time_ax = ax[plot_row_idx, 0]
            pred_ax = ax[plot_row_idx,1]
            violin_ax = ax[plot_row_idx,2]
            
            # ---------------------------------------------------------
            # PANEL A: Residual vs TIME (The Temporal Check)
            # ---------------------------------------------------------
            time_ax.scatter(merged_df['TIME'], merged_df[f'{y_col}_jax'], color='blue', label=blue_label, alpha=0.7, zorder=2, edgecolors='white', linewidth=0.5)
            time_ax.scatter(merged_df['TIME'], merged_df[f'{y_col}_r'], color='darkorange', label=orange_label, alpha=0.7, zorder=2, edgecolors='white', linewidth=0.5)
            
            # Vertical vector lines (since TIME is identical for both frameworks)
            time_segments = [[(row['TIME'], row[f'{y_col}_jax']), (row['TIME'], row[f'{y_col}_r'])] for _, row in merged_df.iterrows()]
            lc_time = LineCollection(time_segments, colors='gray', alpha=0.4, linewidths=1.0, zorder=1)
            time_ax.add_collection(lc_time)
            
            time_ax.axhline(0, color='black', linestyle='--', linewidth=1)
            time_ax.set_xlabel('Time')
            time_ax.set_ylabel(f'Residual ({y})')
            time_ax.legend(loc='upper right')
            
            # ---------------------------------------------------------
            # PANEL B: Residual vs PRED/IPRED (The Error Model Check)
            # ---------------------------------------------------------
            pred_ax.scatter(merged_df[f'{x_col}_jax'], merged_df[f'{y_col}_jax'], color='blue', alpha=0.7, zorder=2, edgecolors='white', linewidth=0.5)
            pred_ax.scatter(merged_df[f'{x_col}_r'], merged_df[f'{y_col}_r'], color='darkorange', alpha=0.7, zorder=2, edgecolors='white', linewidth=0.5)
            
            # Angled vector lines mapping the shift in both Prediction and Residual
            pred_segments = [[(row[f'{x_col}_jax'], row[f'{y_col}_jax']), (row[f'{x_col}_r'], row[f'{y_col}_r'])] for _, row in merged_df.iterrows()]
            lc_pred = LineCollection(pred_segments, colors='gray', alpha=0.4, linewidths=1.0, zorder=1)
            pred_ax.add_collection(lc_pred)
            
            pred_ax.axhline(0, color='black', linestyle='--', linewidth=1)
            
            # Dynamically set the x-label based on whether it is a population or individual pred
            prefix = 'Population' if ('CPRED' in x or ('PRED' in x and 'IPRED' not in x)) else 'Individual'
            pred_ax.set_xlabel(f'{prefix} Prediction ({x})')
            
            # ---------------------------------------------------------
            # PANEL C: Violin & Boxplot (The Algorithmic Distribution)
            # ---------------------------------------------------------
            blue_label = textwrap.fill(blue_label, **textwrap_kwargs)
            orange_label = textwrap.fill(orange_label, **textwrap_kwargs)
            merged_melt_df = merged_df.copy()
            merged_melt_df[[blue_label, orange_label]] = merged_melt_df[[f'{y_col}_jax', f'{y_col}_r']]
            merged_melt_df = merged_melt_df.melt(value_vars=[blue_label, orange_label], var_name='Framework', value_name=y)
            
            sns.violinplot(data=merged_melt_df, x='Framework', y=y, inner=None, alpha=0.7, ax=violin_ax, palette={blue_label: 'blue', orange_label: 'darkorange'})
            sns.boxplot(data=merged_melt_df, x='Framework', y=y, width=0.15, boxprops={'zorder': 2}, fill=False, showfliers=True, ax=violin_ax, color='black')
            
            violin_ax.axhline(0, color='black', linestyle='--', linewidth=1)
            violin_ax.set_xlabel('Framework')
            
            # Annotate median and quartiles
            frameworks = [blue_label, orange_label]
            for i, fw in enumerate(frameworks):
                y_data = merged_melt_df[merged_melt_df['Framework'] == fw][y].dropna()
                med = y_data.median()
                q1 = y_data.quantile(0.25)
                q3 = y_data.quantile(0.75)
                
                x_offset = i + 0.1
                violin_ax.text(x_offset, med, f'{med:.2f}', ha='left', va='center', fontsize=9, color='black', fontweight='bold', zorder=3)
                violin_ax.text(x_offset, q3, f'{q3:.2f}', ha='left', va='center', fontsize=8, color='black', zorder=3)
                violin_ax.text(x_offset, q1, f'{q1:.2f}', ha='left', va='center', fontsize=8, color='black', zorder=3)
            
            pred_ax.set_ylabel('')
            violin_ax.set_ylabel('')
        # ---------------------------------------------------------
        # Final Formatting
        # ---------------------------------------------------------
        #plt.suptitle(f'{y} Diagnostics: Model Vector Shift (JAX vs nlmixr2)', y=1.02, fontsize=14)
        
        # Remove redundant y-axis labels from panels B and C
        
        plt.rcParams['svg.hashsalt'] = 'niceode_reproducibility'
        plt.tight_layout()
        write_name = f'jax_nlmixr2_3panel_diagnostics_{eval_name}_{x}v{y}.svg'
        if write_path_prefix is None:
            write_path = write_name
        else:
            write_path = os.path.join(write_path_prefix, write_name) 
        plt.savefig(write_path, format="svg", dpi=1200, bbox_inches='tight', metadata={'Date': None})
        plt.show()
        


def compare_dv_vs_preds_3panel(py_df, r_df:list, eval_name='eval', write_path_prefix = None):
    """
    Generates a 3-panel Goodness-of-Fit plot (DV vs PRED, CPRED, IPRED)
    comparing JAX and nlmixr2 frameworks using Orthogonal Distance Regression (ODR).
    """
    with sns.axes_style('whitegrid'):
        # 1. Prepare Data
        py_df['ID'] = py_df['ID'].astype(str)
        r_df['ID'] = r_df['ID'].astype(str)
        blue_label = py_df['origin'].to_numpy()[0]
        orange_label = r_df['origin'].to_numpy()[0]
        
        # Regex to find required columns
        def get_col(df, pattern):
            if pattern == 'DV':
                col_re = f'{pattern}$'
            else:
                col_re = f'__{pattern}$'
            cols = [col for col in df.columns if re.search(col_re, col)]
            if len(cols) != 1:
                raise ValueError(f"Could not uniquely identify column for {pattern}")
            return cols[0]
            
        dv_col = get_col(py_df, 'DV')
        pred_cols = {
            'PRED': get_col(py_df, 'PRED(?<![CI]PRED)'), # Regex negative lookbehind to ensure exact PRED match
            'CPRED': get_col(py_df, 'CPRED'),
            'IPRED': get_col(py_df, 'IPRED')
        }
        
        # Merge datasets
        cols_to_keep = ['ID', 'TIME', dv_col] + list(pred_cols.values())
        merged_df = pd.merge(
            py_df[cols_to_keep], 
            r_df[cols_to_keep], 
            on=['ID', 'TIME'], 
            suffixes=('_jax', '_r')
        )
        
        # ODR Helper Function
        def calc_odr_stats(x, y):
            # Filter NaNs
            mask = ~np.isnan(x) & ~np.isnan(y)
            x_clean, y_clean = x[mask], y[mask]
            
            # Linear model for ODR
            def linear_func(p, x):
                return p[0] * x + p[1]
            
            model = odr.Model(linear_func)
            data = odr.Data(x_clean, y_clean)
            myodr = odr.ODR(data, model, beta0=[1.0, 0.0])
            out = myodr.run()
            slope, intercept = out.beta
            
            # R^2 using squared Pearson correlation
            r_val, _ = pearsonr(x_clean, y_clean)
            r2 = r_val**2
            
            return slope, intercept, r2

        # 2. Set up the 1x3 Grid
        fig, axes = plt.subplots(ncols=3, figsize=(15, 5), sharey=True)
        dv_true = merged_df[f'{dv_col}_jax'] # DV is identical across frameworks
        
        # Calculate global min/max for square axis limits and unity line
        global_min = merged_df.filter(regex='DV|__PRED|__CPRED|__IPRED').min().min()
        global_max = merged_df.filter(regex='DV|__PRED|__CPRED|__IPRED').max().max()
        axis_padding = (global_max - global_min) * 0.05
        lims = [global_min - axis_padding, global_max + axis_padding]

        pred_types = ['PRED', 'CPRED', 'IPRED']
        
        for ax, p_type in zip(axes, pred_types):
            x_jax = merged_df[f'{pred_cols[p_type]}_jax']
            x_r = merged_df[f'{pred_cols[p_type]}_r']
            
            
            # Calculate stats
            m_j, c_j, r2_j = calc_odr_stats(x_jax, dv_true)
            m_r, c_r, r2_r = calc_odr_stats(x_r, dv_true)
            
            # Scatter points
            ax.scatter(x_jax, dv_true, color='blue', label=blue_label, alpha=0.5, zorder=2, edgecolors='white', linewidth=0.5)
            ax.scatter(x_r, dv_true, color='darkorange', label=orange_label, alpha=0.5, zorder=2, edgecolors='white', linewidth=0.5)
            
            # Plot ODR Lines
            x_vals = np.array(lims)
            ax.plot(x_vals, m_j * x_vals + c_j, color='blue', linestyle='-', zorder=3, alpha=0.8)
            ax.plot(x_vals, m_r * x_vals + c_r, color='darkorange', linestyle='-', zorder=3, alpha=0.8)
            
            # Plot Line of Unity (y=x)
            ax.plot(lims, lims, 'k--', alpha=0.7, zorder=1, label='Line of Unity')
            
            # Formatting
            ax.set_xlim(lims)
            ax.set_ylim(lims)
            ax.set_aspect('equal', adjustable='box') # Force square aspect ratio
            ax.set_xlabel(f'{p_type} Prediction')
            
            # Add Stat Box
            stat_text = (
                f" {blue_label} :\n y={m_j:.2f}x{c_j:+.2f}, $R^2$={r2_j:.3f}\n"
                f" {orange_label} :\n y={m_r:.2f}x{c_r:+.2f}, $R^2$={r2_r:.3f}"
            )
            ax.text(0.05, 0.95, stat_text, transform=ax.transAxes, fontsize=9,
                    verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        axes[0].set_ylabel('Observed (DV)')
        axes[2].legend(loc='lower right', fontsize=9)
        
        #plt.suptitle(f'Goodness of Fit Diagnostics: Observed OCC1 vs. Predicted OCC1\n({blue_label} Fit vs {orange_label} Fit)', y=1.02, fontsize=14)
        plt.tight_layout()
        blue_label = blue_label.replace(" ", "_").lower()
        orange_label = orange_label.replace(" ", "_").lower()
        write_name = f'jax_nlmixr2_3panel_gof_{eval_name}_{blue_label}_{orange_label}.svg'
        plt.rcParams['svg.hashsalt'] = 'niceode_reproducibility'
        if write_path_prefix is None:
            write_path = write_name
        else:
            write_path = os.path.join(write_path_prefix, write_name) 
        plt.savefig(write_path, format = 'svg', dpi=1200, bbox_inches='tight', metadata={'Date': None})
        plt.show()
        
#import re
#import numpy as np
#import pandas as pd
#import matplotlib.pyplot as plt
#import seaborn as sns
#from scipy.stats import pearsonr
#import scipy.odr as odr
#

def compare_dv_vs_preds_3panel_greyscale(py_df, r_df: list, eval_name='eval', write_path_prefix = None):
    """
    Generates a 3-panel Goodness-of-Fit plot (DV vs PRED, CPRED, IPRED)
    comparing JAX and nlmixr2 frameworks using Orthogonal Distance Regression (ODR).
    Optimized for grayscale publication formatting.
    """
    # Use 'ticks' for a cleaner publication-ready background
    with sns.axes_style('ticks'):
        # 1. Prepare Data
        py_df['ID'] = py_df['ID'].astype(str)
        r_df['ID'] = r_df['ID'].astype(str)
        
        label_jax = py_df['origin'].to_numpy()[0]
        label_r = r_df['origin'].to_numpy()[0]
        
        # Regex to find required columns
        def get_col(df, pattern):
            if pattern == 'DV':
                col_re = f'{pattern}$'
            else:
                col_re = f'__{pattern}$'
            cols = [col for col in df.columns if re.search(col_re, col)]
            if len(cols) != 1:
                raise ValueError(f"Could not uniquely identify column for {pattern}")
            return cols[0]
            
        dv_col = get_col(py_df, 'DV')
        pred_cols = {
            'PRED': get_col(py_df, 'PRED(?<![CI]PRED)'), 
            'CPRED': get_col(py_df, 'CPRED'),
            'IPRED': get_col(py_df, 'IPRED')
        }
        
        # Merge datasets
        cols_to_keep = ['ID', 'TIME', dv_col] + list(pred_cols.values())
        merged_df = pd.merge(
            py_df[cols_to_keep], 
            r_df[cols_to_keep], 
            on=['ID', 'TIME'], 
            suffixes=('_jax', '_r')
        )
        
        # ODR Helper Function
        def calc_odr_stats(x, y):
            mask = ~np.isnan(x) & ~np.isnan(y)
            x_clean, y_clean = x[mask], y[mask]
            
            def linear_func(p, x):
                return p[0] * x + p[1]
            
            model = odr.Model(linear_func)
            data = odr.Data(x_clean, y_clean)
            myodr = odr.ODR(data, model, beta0=[1.0, 0.0])
            out = myodr.run()
            slope, intercept = out.beta
            
            r_val, _ = pearsonr(x_clean, y_clean)
            r2 = r_val**2
            
            return slope, intercept, r2

        # 2. Set up the 1x3 Grid
        fig, axes = plt.subplots(ncols=3, figsize=(15, 5), sharey=True)
        dv_true = merged_df[f'{dv_col}_jax'] 
        
        # Calculate global min/max for square axis limits
        global_min = merged_df.filter(regex='DV|__PRED|__CPRED|__IPRED').min().min()
        global_max = merged_df.filter(regex='DV|__PRED|__CPRED|__IPRED').max().max()
        axis_padding = (global_max - global_min) * 0.05
        lims = [global_min - axis_padding, global_max + axis_padding]

        pred_types = ['PRED', 'CPRED', 'IPRED']
        
        for ax, p_type in zip(axes, pred_types):
            # Subtle grid for readability without muddying the grayscale points
            ax.grid(True, linestyle=':', alpha=0.6, color='gray', zorder=0)
            
            x_jax = merged_df[f'{pred_cols[p_type]}_jax']
            x_r = merged_df[f'{pred_cols[p_type]}_r']
            
            # Calculate stats
            m_j, c_j, r2_j = calc_odr_stats(x_jax, dv_true)
            m_r, c_r, r2_r = calc_odr_stats(x_r, dv_true)
            
            # Scatter points
            # JAX: Unfilled black circles
            ax.scatter(x_jax, dv_true, marker='o', facecolors='none', edgecolors='black', 
                       alpha=0.6, zorder=2, linewidth=0.8)
            # nlmixr2: Dark gray X's
            ax.scatter(x_r, dv_true, marker='x', color='dimgray', 
                       alpha=0.6, zorder=2, linewidth=0.8)
            
            # Plot ODR Lines
            x_vals = np.array(lims)
            # JAX: Solid black line
            ax.plot(x_vals, m_j * x_vals + c_j, color='black', linestyle='-', zorder=3, alpha=0.8)
            # nlmixr2: Dashed dark gray line
            ax.plot(x_vals, m_r * x_vals + c_r, color='dimgray', linestyle='--', zorder=3, alpha=0.9)
            
            # Plot Line of Unity (y=x) - Dotted line to differentiate from ODRs
            ax.plot(lims, lims, color='black', linestyle=':', alpha=0.6, zorder=1)
            
            # Formatting
            ax.set_xlim(lims)
            ax.set_ylim(lims)
            ax.set_aspect('equal', adjustable='box') 
            ax.set_xlabel(f'{p_type} Prediction')
            
            # Add Stat Box
            stat_text = (
                f" {label_jax} :\n y={m_j:.2f}x{c_j:+.2f}, $R^2$={r2_j:.3f}\n"
                f" {label_r} :\n y={m_r:.2f}x{c_r:+.2f}, $R^2$={r2_r:.3f}"
            )
            ax.text(0.05, 0.95, stat_text, transform=ax.transAxes, fontsize=9,
                    verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='lightgray'))

        axes[0].set_ylabel('Observed (DV)')
        
        # 3. Create unified custom legend linking markers to lines
        custom_lines = [
            Line2D([0], [0], color='black', marker='o', linestyle='-', 
                   markerfacecolor='none', markeredgecolor='black', markersize=6, label=label_jax),
            Line2D([0], [0], color='dimgray', marker='x', linestyle='--', 
                   markeredgecolor='dimgray', markersize=6, label=label_r),
            Line2D([0], [0], color='black', linestyle=':', label='Line of Unity')
        ]
        axes[2].legend(handles=custom_lines, loc='lower right', fontsize=9, framealpha=0.9)
        
        sns.despine() # Removes top and right borders for a cleaner look
        
        #plt.suptitle(f'Goodness of Fit Diagnostics: Observed OCC1 vs. Predicted OCC1\n({label_jax} Fit vs {label_r} Fit)', y=1.02, fontsize=14)
        plt.tight_layout()
        
        file_label_jax = label_jax.replace(" ", "_").lower()
        file_label_r = label_r.replace(" ", "_").lower()
        write_name = f'jax_nlmixr2_3panel_gof_{eval_name}_{file_label_jax}_{file_label_r}_greyscale.svg'
        if write_path_prefix is None:
            write_path = write_name
        else:
            write_path = os.path.join(write_path_prefix, write_name) 
        plt.rcParams['svg.hashsalt'] = 'niceode_reproducibility'
        plt.savefig(write_path, format="svg", dpi=1200, bbox_inches='tight', metadata={'Date': None})
        plt.show()
        
def write_csv_if_not_exists(df, write_path, force_overwrite = False):
    if not os.path.exists(write_path) or force_overwrite:
        df.to_csv(write_path)
        
def write_md_if_not_exists(df, write_path, force_overwrite = False):
    if not os.path.exists(write_path) or force_overwrite:
        df.to_markdown(write_path)
        
def write_tex_if_not_exists(df, write_path, force_overwrite = False):
    if not os.path.exists(write_path) or force_overwrite:
        df.to_latex(write_path)