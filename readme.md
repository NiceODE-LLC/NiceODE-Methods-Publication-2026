# Exact FOCE-I Optimization on Stiff Manifolds via Differentiable Programming in JAX - Reproduction Repository

This repository contains the complete codebase, data subsets, and exact computational environment required to reproduce the results, figures, and tables presented in the manuscript: **Exact FOCE-I Optimization on Stiff Manifolds via Differentiable Programming in JAX** ([https://doi.org/10.1007/s10928-026-10068-1](https://doi.org/10.1007/s10928-026-10068-1)).

⚠️ **Notice on Scope and Ongoing Development**
This repository serves as a static snapshot intended *strictly* for reproducing the manuscript's findings. While the methodologies and mathematical architectures (e.g., the Bi-Level IFT Bridge, FOCE-I stabilization) will remain reproducible here and the main repository, the core software is under active development. For the most up-to-date features, API improvements, and ongoing development, please visit the main project repository at: [https://github.com/NiceODE-LLC/NiceODE].

---

## 1. Computational Environment 

To eliminate dependency conflicts and OS-level discrepancies, this project utilizes a VS Code Dev Container. 

The underlying Docker image is pre-built and hosted on the GitHub Container Registry (GHCR). You do not need to build the container locally. The container image is cryptographically tagged with the exact Git commit hash of the environment builder repository from which it derives, ensuring absolute provenance of the underlying OS and dependency tree.

### Prerequisites
1. [Git](https://git-scm.com/downloads) installed.
2. [Docker](https://docs.docker.com/get-docker/) installed and running.
3. [Visual Studio Code](https://code.visualstudio.com/) installed.
4. The [Dev Containers Extension](https://marketplace.visualstudio.com/items?itemName=ms-vscode-remote.remote-containers) installed in VS Code.

## 2. Installation and Setup

**Step 1: Clone the repository**
```bash
git clone https://github.com/NiceODE-LLC/NiceODE-Methods-Publication-2026.git
cd NiceODE-Methods-Publication-2026
```

**Step 2: Configure Environment Variables**
Before launching the container, you must configure your local environment variables. 
```bash
cp .env.example .env
```
Open the `.env` file and update the required secrets/paths as indicated in the comments. 
*Note: If you plan to fork or commit changes to this repository, verify that `.env` is listed in the `.gitignore` file to prevent accidental credential leakage.*

**Step 3: Launch the Dev Container**
1. Open the cloned repository folder in VS Code.
2. Press `Ctrl+Shift+P` (Windows/Linux) or `Cmd+Shift+P` (Mac) to open the Command Palette.
3. Type and select: **`Dev Containers: Rebuild and Reopen in Container`**.

VS Code will automatically pull the public image from GHCR, mount this repository into the container, and attach your editor to the isolated environment.

---

## 3. Reproducing the Manuscript Results

The primary evaluation scripts for the Theophylline and Nimotuzumab datasets are standard Python files, but they are structured with `#%%` markers. They are designed to be run as interactive notebooks directly within the VS Code editor to allow for step-by-step inspection of the continuous sensitivity equations and intermediate data structures.

### Option A: Interactive Execution (Recommended)
1. Open either evaluation script (e.g., `method_comparison/theoph/focei_multiode_add_prop_diagomega_fixic_nopredt0.py`) in VS Code.
2. Click the **Run Below** inline button above the first cell.
3. **Select the Kernel:** The first time you execute a cell, VS Code will prompt you to select a Python environment. You must select the isolated virtual environment automatically provisioned by the container. It will be named following the pattern `niceode-[hash]-py3.13` (e.g., `niceode-a1b2c3d4-py3.13`).

### Option B: Command-Line Execution
You can bypass the interactive window and execute the scripts directly from the VS Code integrated terminal. 

*Important:* Because these scripts write image and table files locally, you must execute them from within their specific subdirectories. This ensures the relative paths resolve correctly and overwrite the existing archived files rather than generating duplicates at the repository root.

```bash
# Reproduce Theophylline results
cd method_comparison/theoph
python focei_multiode_add_prop_diagomega_fixic_nopredt0.py

# Reproduce Nimotuzumab results
cd ../nimo_physio
python r_Nimotuzumab_ksyn_reg.py
# Return to root
cd ../../
```

### Validation via Git (Reproducibility Check)
This repository utilizes Git as an implicit, zero-configuration testing framework. All graphical outputs (e.g., SVGs) have their internal timestamps and Matplotlib hash salts deterministically frozen at the code level. 

To verify that you have successfully reproduced the manuscript's exact results:

1. Run the evaluation scripts using either method above.
2. Open the **Source Control** view in VS Code (click the branch icon on the Activity Bar, or press `Ctrl+Shift+G` / `Cmd+Shift+G`). Alternatively, open the terminal and run:
   ```bash
   git status
   ```
If the Source Control panel shows no pending changes (or the terminal returns a clean working tree), you have perfectly reproduced the exact mathematical coordinates, statistical tables, and visual geometries presented in the manuscript.

### Manuscript Artifact Mapping
The exact local pathways for all dynamically generated manuscript tables and figures are mapped below:

| Manuscript Artifact | Produced File |
|---|---|
| **Table 1** | `method_comparison/theoph/pub_archive/theoph_cross_platform_eval_fix_ic_pred_t0_omegadiag_add_prop.csv` |
| **Table 2** | `method_comparison/theoph/pub_archive/theoph_fix_ic_pred_t0_omegadiag_add_prop_param_summary_log.csv` |
| **Table 3** | `method_comparison/theoph/pub_archive/theoph_residual_stats.csv` |
| **Table 4** | `method_comparison/nimo_physio/pub_archive/nimo_cross_platform_eval_biological_ic_yes_prior_ksyn_nlmixr2_FOCEi.csv` |
| **Table 5** | `method_comparison/nimo_physio/pub_archive/nimo_biological_ic_yes_prior_ksyn_nlmixr2_FOCEi_param_summary_log.csv` |
| **Table 6** | *Not produced by code.* |
| **Figure 1** | `method_comparison/theoph/pub_archive/jax_nlmixr2_3panel_gof_eval_niceode-jax_safe_foce-i_nlmixr2-r_foce-i_greyscale.svg` |
| **Figure 2** | `method_comparison/nimo_physio/pub_archive/jax_nlmixr2_3panel_gof_biological_ic_yes_prior_ksyn_nlmixr2_FOCEi_unregularized_occ1_niceode-jax_focei_occ1_nlmixr2-r_focei_greyscale.svg` |
| **Figure 3** | `method_comparison/nimo_physio/pub_archive/jax_nlmixr2_3panel_gof_biological_ic_yes_prior_ksyn_nlmixr2_FOCEi_regularized_occ1_niceode-jax_focei_occ1_nlmixr2-r_focei_greyscale.svg` |
| **Figure S1** | *Not produced by code.* |
| **Figure S2** | `method_comparison/theoph/pub_archive/jax_nlmixr2_3panel_diagnostics_fix_ic_pred_t0_omegadiag_add_prop_IPREDvIWRES.svg` |
| **Figure S3** | `method_comparison/theoph/pub_archive/jax_nlmixr2_3panel_diagnostics_fix_ic_pred_t0_omegadiag_add_prop_CPREDvCWRES.svg` |
| **Figure S4** | `method_comparison/nimo_physio/pub_archive/jax_nlmixr2_3panel_diagnostics_biological_ic_yes_prior_ksyn_nlmixr2_FOCEi_IPREDvIWRES.svg` |
| **Figure S5** | `method_comparison/nimo_physio/pub_archive/jax_nlmixr2_3panel_diagnostics_biological_ic_yes_prior_ksyn_nlmixr2_FOCEi_CPREDvCWRES.svg` |


### Hardware Requirements & Expected Runtime
* **Hardware:** This architecture relies on JAX and XLA compilation. 
* **Runtime:** Generating the full suite of manuscript results takes approximately `[5 minutes]` on a standard multi-core CPU.

## 4. Repository Structure

```text
├── .devcontainer/                  # VS Code container configurations
│   ├── devcontainer.json
│   ├── post-start.log
│   └── post-start.sh
├── .vscode/                        
├── method_comparison/              # Scripts to reproduce manuscript resultsc
│   ├── nimo_physio/                # Nimotuzumab dataset analysis
│   │   ├── pub_archive/            # Tables, Figures and Data used in the Nimotuzumab results
│   │   └── r_Nimotuzumab_ksyn_reg.py
│   ├── theoph/                     # Theophylline dataset analysis
│   │   ├── pub_archive/            # Tables, Figures and Data used in the Theophylline results
│   │   └── focei_multiode_add_prop_diagomega_fixic_nopredt0.py
│   └── eval_utils.py               # Shared utility functions
├── renv/                           # R environment dependencies
├── src/                            # Core JAX methodology (IFT bypass, Stop-Gradient)
├── .env.example                    # Template for required environment variables
├── .gitattributes
├── .gitignore
├── .renvignore
├── .Rprofile                       # R project configuration
├── docker-compose.runtime.yml
├── LICENSE                         # AGPLv3 License
├── poetry.lock                     # Python dependency lockfile
├── pyproject.toml                  # Python package configuration
├── readme.md                       
└── renv.lock                       # R dependency lockfile
```

## 5. Data Availability

The Theophylline and Nimotuzumab datasets utilized in this manuscript are open-source and were originally sourced from the `nlmixr2data` R package (licensed under the GNU GPLv3).

To guarantee long-term computational reproducibility and insulate the execution environment from upstream package deprecations or data structural changes, static versions of these datasets have been permanently archived within this repository. 

The execution scripts dynamically pull these localized, static `.jb` files directly from their respective `pub_archive/` directories rather than relying on active R-to-Python memory transfers via upstream dependencies.

## 6. Citation
If you utilize this methodology, architecture, or codebase in your own work, please review **License and Commercial Use** and cite the primary manuscript:
```bibtex
@article{Brady2026,
  author  = {Brady, Kelley Joseph},
  title   = {Exact {FOCE-I} optimization on stiff manifolds via differentiable programming in {JAX}},
  journal = {Journal of Pharmacokinetics and Pharmacodynamics},
  year    = {2026},
  volume  = {53},
  number  = {6},
  pages   = {63},
  issn    = {1573-8744},
  doi     = {10.1007/s10928-026-10068-1},
  url     = {https://doi.org/10.1007/s10928-026-10068-1}
}
```

## 7. License and Commercial Use

This repository and the underlying computational methodology are distributed under a dual-licensing model to support both open scientific research and proprietary commercial integration.

### Open-Source Academic License (AGPLv3)
For peer review, academic research, and open-source development, this software is licensed under the **GNU Affero General Public License v3.0 (AGPLv3)**. 

Under this license, you are completely free to use, modify, and distribute this software for your research. However, the AGPLv3 includes a strict "network use" clause: if you modify this code and make it available to others over a network (such as a cloud-based application or API), or if you distribute derivative works, your entire application must also be open-sourced under the AGPLv3. 

### Commercial Licensing
The AGPLv3 strictly prohibits embedding this framework into proprietary, closed-source software or commercial Software-as-a-Service (SaaS) platforms without releasing the surrounding source code. 

If you represent a pharmaceutical organization, software vendor, or commercial entity intending to integrate these methodologies into a closed-source ecosystem, you must obtain a separate commercial license. 

For commercial licensing inquiries, industry partnerships, or technical consulting regarding the deployment of differentiable pharmacometrics pipelines, please contact: 
**niceode@protonmail.com**