# Kuramoto-DCM for Differential Diagnosis in Schizophrenia

> **[A generative-embedding proof of concept demonstrating how directed Kuramoto Dynamic Causal Modeling resolves directional dysconnection subtypes (Top-Down vs Bottom-Up dysconnection) in schizophrenia.]**

---

## Motivation & Overview

<!-- Continuation of [previous project](https://github.com/R-eya/Kuramoto-Hebbian-Style-Pruning-of-Synthetic-Connectomes), inspired by "Computational approaches to psychiatry". [[1]](#1):
     - Demonstrating the inversion of the Kuramoto phase model and a DCM along with TNU's genbed can be used for network parameter recovery and differential diagnosis.
     - 3 cohorts (N = 90; 30 per group) in the 3-node circuit (VC, PC, DLPFC) replicating ROI's in "Dissecting psychiatric spectrum disorders by generative embedding" [[2]](#2):
       * HC: Intact bidirectional frontoparietal working-memory modulation.
       * SZ-TD (Top-Down): Impaired DLPFC -> PC modulation, intact PC -> DLPFC.
       * SZ-BU (Bottom-Up): Impaired PC -> DLPFC modulation, intact DLPFC -> PC.
     - Compares DCM to undirected FC (using Phase locking value, PVL, and Kuramoto order parameter, r(t)) which depends only on total symmetric coupling and therefore fails to separate SZ-TD from SZ-BU. -->

The Patients Working Memory Modulation Varies as:
| Cohort | $B_{\text{PC}\to\text{DLPFC}}$ (Bottom-Up) | $B_{\text{DLPFC}\to\text{PC}}$ (Top-Down) | Total Frontoparietal Coupling | Mechanistic Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| **HC** ($n=30$) | `2.0` | `2.0` | `4.0` | Intact WM gating |
| **SZ-TD** <br>($n=30$) | `2.0` | `0.2` | `2.2` | Impaired top-down dysconnection |
| **SZ-BU** <br>($n=30$) | `0.2` | `2.0` | `2.2` | Impaired bottom-up dysconnection |

With added noise for patient to patient variation.
---

## 🔀 Pipeline 

```mermaid
flowchart LR
    A("<div style='width: 200px;'><b> sim.py</b><br>Forward Kuramoto-DCM simulation & undirected FC extraction.</div>")
    B("<div style='width: 200px;'><b> invert_dcm.py</b><br>Closed-form Bayesian linear inversion, recovery checks & BMS.</div>")
    C("<div style='width: 200px;'><b> run_genbed.py</b><br>TNU genbed nested CV, permutation tests & SHAP explainability.</div>")
    A-->B-->C

    classDef task fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a;
    classDef dyn fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#7f1d1d;
    classDef viz fill:#ede9fe,stroke:#7c3aed,stroke-width:2px,color:#4c1d95;
    classDef rnn fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d;

    class A task;
    class B dyn;
    class C viz;

    linkStyle default stroke:#64748b,stroke-width:3px;
```
---

## 📊 Results

### Parameter Recovery

![Parameter Recovery](parameter_recovery.png)

**Figure 2:** Correlating inferred vs. expected WM Modulation <br>
*Left: Bottom-Up WM. Right: Top-Down WM* Patient to patient variation. .

### Bayesian Model Selection 

![BMS: Directed DCM vs. Undirected FC](bms_log_bf.png)

**Figure 1:** 2D Phase portraits of competing decision pools ($`r_1`$ vs. $`r_2`$). <br>
The log Baye's factor favouring the directed DCM. A value of $\delta F > 3$ is strong evidence for the DCM.


### Psychometric Curves

![Conufsion Matric Comparison](figures/rnn_psychometric_curves.png)

**Figure 3:** Confusion Matrices comparison between undirected FC and directed DCM <br>
*Directed DCM has near perfect diagonal whereas the FC struggles to differentaiate between the SZ subgroups.

---

## Generative Model

### Forward Model: Task-Modulated Kuramoto-DCM (`sim.py`)
The Kuramoto Equation:

$$d\theta_i(t) = \left[ \omega_i + \sum_{j \neq i} \big(A_{ij} + u(t) B_{ij}\big) \sin(\theta_j(t) - \theta_i(t)) \right] dt + \sigma \, dW_i(t)$$

* $\theta_i(t) \in (-\pi, \pi]$: instantaneous oscillation phase of region $i$.
* $\omega_i$: intrinsic angular frequency (alpha band, $9.5\text{–}10.5\text{ Hz}$).
* $A_{ij}$: baseline (resting-state) directed effective connectivity from region $j \to i$.
* $B_{ij}$: working-memory-gated modulatory connectivity from region $j \to i$.
* $u(t) \in \{0, 1\}$: binary working-memory block input (alternating between Rest and WM every $2.5\text{ s}$ over a $10\text{ s}$ trial).
* $\sigma \, dW_i(t)$: independentnoise with amplitude $\sigma = 0.15$.
* 
along with stochastic Euler-Maruyama discretization:

$$\theta_i(t + \Delta t) = \theta_i(t) + \left[ \omega_i + \sum_{j \neq i} \big(A_{ij} + u(t) B_{ij}\big) \sin\big(\theta_j(t) - \theta_i(t)\big) \right] \Delta t + \sigma \sqrt{\Delta t} \, \eta_i(t), \qquad \eta_i(t) \sim \mathcal{N}(0, 1)$$

To generate a phase time series for all 90 patients over 1000 time steps (10s). All phases were then wrapped to [$-\pi, \pi$].

* **Nodes:** Visual Cortex (`VC`), Parietal Cortex (`PC`), Dorsolateral Prefrontal Cortex (`DLPFC`).
* **Task Input $u(t)$:** `Binary input starting at 0 and alternating every 2.5s over 10s and time steps of 0.01s inspired by methods in Generative models of cortical oscillations: neurobiological implications of the kuramoto model [[3]](#3).`.
* **Undirected FC Baseline:** `Kuramoto order parameter r(t) is a measure of global phase coherence and pairwise PLV is the consistency of r(t).`.

### Closed-Form Bayesian Inversion & BMS (`invert_dcm.py`)
<!-- Explain how exploiting parameter-linearity in the phase-velocity equation yields an exact Gaussian posterior:
     - Design matrix X and target vector Y (2997 x 15).
     - Zero-mean shrinkage priors on connectivity: N(0, 2^2).
     - Exact posterior mean (mu_N) and covariance (Sigma_N).
     - Analytical Log Model Evidence (Free Energy) for Bayesian Model Selection: Symmetric (m_1) vs. Directed (m_2). -->

$$\Sigma_N = \left(\Sigma_0^{-1} + \frac{1}{\sigma_\epsilon^2} X^\top X\right)^{-1}, \qquad \mu_N = \Sigma_N \left(\Sigma_0^{-1}\mu_0 + \frac{1}{\sigma_\epsilon^2} X^\top Y\right)$$

### Generative Embedding & Explainability (`run_genbed.py`)
<!-- Summarize the TNU `genbed` classification pipeline:
     - Feature sets compared: Undirected FC (8 features) vs. Kuramoto-DCM MAP estimates (15 features).
     - Tasks: 3-Class (HC vs. SZ-TD vs. SZ-BU) and 2-Class Differential Diagnosis (SZ-TD vs. SZ-BU).
     - Validation: 10-fold nested stratified cross-validation + M = [100] permutation null tests.
     - Explainability: Game-theoretic SHAP values via `gclass.explain_classifier`. -->

---

## Results

### Parameter Recovery & Bayesian Model Selection
<!-- Drop in your parameter recovery scatter/correlation metrics and BMS log-Bayes factor (Delta F) results. -->

![Parameter Recovery and BMS](path/to/fig_recovery_bms.png)

* **Parameter Recovery:** `[Insert Pearson r / RMSE between true and inferred A, B, omega]`
* **BMS ($m_2$ Directed vs. $m_1$ Symmetric):** `[Insert mean Delta F / exceedance probability]`

### Differential Diagnosis: Undirected FC vs. Kuramoto-DCM
<!-- Summarize the headline balanced accuracies and permutation p-values in a compact table. -->

| Task | Feature Space | Balanced Accuracy | Permutation $p$-value ($M=100$) |
| :--- | :--- | :---: | :---: |
| **3-Class (HC / SZ-TD / SZ-BU)** | Undirected FC (`PLV + r(t)`) | `[XX.X%]` | `[p = ...]` |
| **3-Class (HC / SZ-TD / SZ-BU)** | **Kuramoto-DCM (`MAP params`)** | **`[100.0%]`** | **`[p = 0.0099]`** |
| **2-Class (SZ-TD vs. SZ-BU)** | Undirected FC (`PLV + r(t)`) | `[~50.0%]` | `[p = ... (n.s.)]` |
| **2-Class (SZ-TD vs. SZ-BU)** | **Kuramoto-DCM (`MAP params`)** | **`[100.0%]`** | **`[p = 0.0099]`** |

![Confusion Matrix Comparison](path/to/fig3_genbed_confusion_comparison.png)

<!-- Optional: add permutation null distribution figure(s) here -->
![Permutation Null Distributions](path/to/fig_null_distribution.png)

### Mechanistic Explainability (SHAP)
<!-- Highlight what SHAP proves:
     - HC decision plot shows a logical AND-gate requiring both B_DLPFC_to_PC and B_PC_to_DLPFC to be intact.
     - SZ-BU / SZ-TD beeswarm plots confirm the classifier relies exclusively on frontoparietal B-matrix weights while ignoring baseline A and omega. -->

![SHAP Decision Plot - HC](explain_figures/fig_explain_kuramoto-dcm_3-class_3.jpg)
![SHAP Beeswarm Plot - SZ-BU](explain_figures/fig_explain_kuramoto-dcm_3-class_4.png)

---

## Repository Structure

```text
Kuramoto_DCM_for_SZ_Differential_Diagnosis/
├── sim.py                 # Forward Kuramoto-DCM simulation & undirected FC extraction
├── invert_dcm.py          # Closed-form Bayesian linear inversion, recovery checks & BMS
├── run_genbed.py          # TNU genbed nested CV, permutation tests & SHAP explainability
├── data/                  # Generated synthetic cohort (.npz) & feature tables (.csv)
├── explain_figures/       # SHAP decision & beeswarm plots
└── README.md

## References 
   
   [1] Klaas Enno Stephan, Christoph Mathys, Computational approaches to psychiatry, Current Opinion in Neurobiology, Volume 25, 2014, Pages 85-92, ISSN 0959-4388, https://doi.org/10.1016/j.conb.2013.12.007.
(https://www.sciencedirect.com/science/article/pii/S0959438813002316) 

   [2] Brodersen, K. H., Deserno, L., Schlagenhauf, F., Lin, Z., Penny, W. D., Buhmann, J. M., & Stephan, K. E. (2013). Dissecting psychiatric spectrum disorders by generative embedding. NeuroImage. Clinical, 4, 98–111. https://doi.org/10.1016/j.nicl.2013.11.002

   [3] Breakspear, M., Heitmann, S., & Daffertshofer, A. (2010). Generative models of cortical oscillations: neurobiological implications of the kuramoto model. Frontiers in human neuroscience, 4, 190. https://doi.org/10.3389/fnhum.2010.00190

   [5] Cirunay, Michelle & Ódor, Géza & Papp, István & Deco, Gustavo. (2025). Scale-free behavior of weight distributions of connectomes. Physical Review Research. 7. 10.1103/PhysRevResearch.7.013134. 
   
   [6] https://www.sciencedirect.com/topics/medicine-and-dentistry/alpha-wave
