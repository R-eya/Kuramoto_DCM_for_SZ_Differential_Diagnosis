# Kuramoto-DCM for Differential Diagnosis in Schizophrenia

> **A generative-embedding proof of concept demonstrating how directed Kuramoto Dynamic Causal Modeling resolves directional dysconnection subtypes (Top-Down vs Bottom-Up dysconnection) in schizophrenia.**
The analysis was performed using the Python genbed toolbox (version 0.1.0, open-source code available as part of the TAPAS software collection: [[1](#references)] https://www.translationalneuromodeling.org/tapas).

---

## Motivation & Overview

### Continuation of [previous project](https://github.com/R-eya/Kuramoto-Hebbian-Style-Pruning-of-Synthetic-Connectomes), inspired by "Computational approaches to psychiatry" [[2](#references)] :

- Demonstrating the inversion of the Kuramoto-DCM along with TNU's `genbed` can be used for network parameter recovery and differential diagnosis.
- 3 cohorts (`N = 90`; 30 per group) in the 3-node circuit (`VC`, `PC`, `DLPFC`) replicating ROIs in "Dissecting psychiatric spectrum disorders by generative embedding" [[3](#references)] :
  - **HC:** Intact bidirectional frontoparietal working-memory modulation.
  - **SZ-TD (Top-Down):** Impaired `DLPFC -> PC` modulation, intact `PC -> DLPFC`.
  - **SZ-BU (Bottom-Up):** Impaired `PC -> DLPFC` modulation, intact `DLPFC -> PC`.
- Compares DCM to undirected FC (using Phase locking value, PLV, and Kuramoto order parameter, $r(t)$) which depends only on total symmetric coupling and therefore fails to separate **SZ-TD** from **SZ-BU**.

The patients' working-memory modulation varies as:

| Cohort | $B_{\text{PC}\to\text{DLPFC}}$ (Bottom-Up) | $B_{\text{DLPFC}\to\text{PC}}$ (Top-Down) | Total Frontoparietal Coupling | Mechanistic Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| **HC** <br>($n=30$)| `2.0` | `2.0` | `4.0` | Intact WM gating |
| **SZ-TD** <br>($n=30$) | `2.0` | `0.2` | `2.2` | Top-down dysconnection (impaired `DLPFC -> PC` WM gating |
| **SZ-BU** <br>($n=30$) | `0.2` | `2.0` | `2.2` | Bottom-up dysconnection (impared `PC -> DLPFC` WM gating |

*with added noise for patient-to-patient variation.*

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

    class A task;
    class B dyn;
    class C viz;

    linkStyle default stroke:#64748b,stroke-width:3px;
```
---

## 📊 Results

### Parameter Recovery

![Parameter Recovery](parameter_recovery.png)

**Figure 1:** Correlating inferred vs. ground-truth (true) WM modulation <br>
*Left: Bottom-Up WM. Right: Top-Down WM* Patient to patient variation. .

### Bayesian Model Selection 

![BMS: Directed DCM vs. Undirected Symmetric DCM](bms_log_bf.png)

**Figure 2:** BMS. <br>
The log Bayes factor favouring the directed DCM. A value of $\Delta F > 3$ is strong evidence for the DCM.


### Confusion Matrices

![Conufsion Matrix Comparison](confusion_comparison.png)

**Figure 3:** Confusion Matrix comparison between undirected FC and directed DCM <br>
Directed DCM has near-perfect diagonal whereas the FC struggles to differentiate between the SZ subgroups.

---

## ⚡ Quick Start

```bash
# Clone and setup environment
git clone https://github.com/R-eya/Kuramoto_DCM_for_SZ_Differential_Diagnosis.git
cd Kuramoto_DCM_for_SZ_Differential_Diagnosis
conda env create --file environment.yml
conda activate genbed

# Generate 90 patient cohort and save as npz. Extract and save FC features (r(t) and PLV):
python sim.py

# Invert model and plot parameter recovery, and BMS exact log model evidence comparison:
python invert_dcm.py

# Train TNU's genbed classifier and plot null tests and SHAP plots:
python run_genbed.py
```

---

## Generative Model

### Forward Model: Task-Modulated Kuramoto-DCM (`sim.py`)
The Kuramoto Equation:

$$d\theta_i(t) = \left[ \omega_i + \sum_{j \neq i} \big(A_{ij} + u(t) B_{ij}\big) \sin(\theta_j(t) - \theta_i(t)) \right] dt + \sigma \, dW_i(t)$$

* $\theta_i(t) \in (-\pi, \pi]$: instantaneous oscillation phase of region $i$.
* $\omega_i$: intrinsic angluar frequency (alpha band, $ (2\pi) * (9.5\text{–}10.5\text{ Hz}) rad/s$).
* $A_{ij}$: baseline (resting-state) directed effective connectivity from region $j \to i$.
* $B_{ij}$: working-memory-gated modulatory connectivity from region $j \to i$.
* $u(t) \in \{0, 1\}$: binary working-memory block input (alternating between Rest and WM every $2.5\text{ s}$ over a $10\text{ s}$ trial).
* $\sigma \, dW_i(t)$: independent noise with amplitude $\sigma = 0.15$.

along with stochastic Euler-Maruyama discretization:

$$\theta_i(t + \Delta t) = \theta_i(t) + \left[ \omega_i + \sum_{j \neq i} \big(A_{ij} + u(t) B_{ij}\big) \sin\big(\theta_j(t) - \theta_i(t)\big) \right] \Delta t + \sigma \sqrt{\Delta t} \, \eta_i(t), \qquad \eta_i(t) \sim \mathcal{N}(0, 1)$$

This was run for all 90 patients over 1,000 time steps ($10\text{ s}$).. All phases were then wrapped to ($-\pi, \pi$].

* **Nodes:** Visual Cortex (`VC`), Parietal Cortex (`PC`), Dorsolateral Prefrontal Cortex (`DLPFC`).
* **Task Input $u(t)$:** Binary input starting at 0 and alternating every 2.5s over 10s and time steps of 0.01s inspired by methods in Generative models of cortical oscillations: neurobiological implications of the Kuramoto model [[4](#references)] .
* **Undirected FC Baseline:** Kuramoto order parameter r(t) is a measure of instantaneous global phase synchrony and pairwise PLV is the temporal consistency of the phase difference between a pair of regions.

### Closed-Form Bayesian Inversion & BMS (`invert_dcm.py`)
Since the Kuramoto Equation is linear in the parameters ($\omega, A, B$) and we have the phase time series for each patient, we can construct an target vector, **Y**, by unwrapping and differentiating the time series. We then set up a linear equation:
$$ \mathbf{Y} = \mathbf{X} \beta + \epsilon $$
* $\mathbf{Y}$: Known phase rates obtained from differentiating time series.
* $\mathbf{X}$: Known components of Kuramoto Equation $[1, sin(\theta_j - \theta_i), u(t)sin(\theta_j - \theta_i)]$.
* $\beta$: Unknown parameter vector $[\omega_i, A_{ij}, B_{ij}]^\top$.
* $\epsilon$: State noise $\sim \mathcal{N}(0, 1.5^2)$ - note $\sigma_{\epsilon} = \sigma_{phase diffussion} / (\Delta t)

Using Bayes rule, $p(\beta | Y) \propto p(Y | \beta))p(\beta)$, we can get the covariance and mean after seeing N points: <br>

$$\Sigma_N = \left(\Sigma_0^{-1} + \frac{1}{\sigma_\epsilon^2} X^\top X\right)^{-1}, \qquad \mu_N = \Sigma_N \left(\Sigma_0^{-1}\mu_0 + \frac{1}{\sigma_\epsilon^2} X^\top Y\right)$$ <br>

where prior covariance, $\Sigma_0 = diag(\sigma_{prior}^2)$ and $\mu_0 = [\mu_{omega}, \mu_{omega}, \mu_{omega}, 0 x remaining_parameters (either 8 or 12)]$

Using the above parameters we can derive the exact log model evidence:
$$\log p(Y \mid m) = -\frac{N}{2} \log(2\pi \sigma_\epsilon^2) - \frac{1}{2\sigma_\epsilon^2} \|Y - X\mu_N\|^2 - \frac{1}{2}(\mu_N - \mu_0)^\top \Sigma_0^{-1}(\mu_N - \mu_0) + \frac{1}{2}\big(\log|\Sigma_N| - \log|\Sigma_0|\big)$$
Which is used to compare the evidence for the directed Kuramoto DCM against the undirected symmetric dcm.

--- 

### Generative Embedding (`run_genbed.py`)

#### Training data 
Each patient's raw phase data is compressed into two feature vectors for each of the two models: [$X_{DIR}, X_{FC}$]. $X_{DIR}$ is the 15 inferred posterior means from inverting the model and using the above extraction. $X_{FC}$ is a an 8-dimensional vector of undirected r_mean and PLV features

#### Classifier 
[`genbed.classification.get_default_classifier()`] is used to predict labels from the feature vectors (TNU's genbed predict includes nested CV and L2-regularisation to prevent overfitting).

#### Performance Comparison
[`genbed.classification.evaluate_performance()`] to generate data for `scikit-learn's ConfusionMatrixDisplay`.

---

### Differential Diagnosis: Undirected FC vs. Kuramoto-DCM
#### Null-check 
[`genbed.classification.compute_null_predictions()`] and [`genbed.visualisation.visualise_null_metrics()`] to plot null tests over 10 permutations for each model on both 3 group then SZ subgroup classification.
Labels shuffled and classifier classifies to test weather it's better than random chance over [n_perms] = 10 times.

| | |
|:---:|:---:|
| <img src="null_figures/fig_null_kuramoto-dcm_3-class.png" width="400"> | <img src="null_figures/fig_null_kuramoto-dcm_sz-subtypes.png" width="400"> |
| <img src="null_figures/fig_null_fc_3-class.png" width="400"> | <img src="null_figures/fig_null_fc_sz-subtypes.png" width="400"> |
* x-axis is the accuracy score achieved and y-axis is the probability density of the classifier getting the score for the specified grouping diagnosis.
* As we can see both models perform better than random chance when diagnosing between the 3 groups
* However in the 2 subgroup task, the accuracy of the undirected FC model lies in the middle of its null distribution. Whereas the directed Kuramoto DCM clearly beats random chance.

| Task | Feature Space | Balanced Accuracy | Permutation $p$-value ($M=10$) |
| :--- | :--- | :---: | :---: |
| **3-Class (HC / SZ-TD / SZ-BU)** | Kuramoto-DCM (`MAP params`) | `98.9%` | `p = 0.091` |
| **3-Class (HC / SZ-TD / SZ-BU)** | Undirected FC (`PLV + r(t)`)| `51.1%` | `p = 0.091` |
| **2-Class (SZ-TD vs. SZ-BU)** | Kuramoto-DCM (`MAP params`) | `98.3%` | `p = 0.091` |
| **2-Class (SZ-TD vs. SZ-BU)** | Undirected FC (`PLV + r(t)`) | `53.3%` | `p = 0.420` |


### Mechanistic Explainability (SHAP)

Using [`genbed.classification.explain_classifier()`] to get SHAP values (how much each parameter influences the classifier's prediction). Produces the figures in [`explain_figures`].
We can see that the weights of the WM Modulation parameter for DLPFC to PC matters most for the SZ-TD diagnosis and PPC to DLPFC for SZ-BU diagnosis.

![SHAP Decision Plot - HC](explain_figures/fig_explain_kuramoto-dcm_3-class_3.png)
![SHAP Beeswarm Plot - SZ-BU](explain_figures/fig_explain_kuramoto-dcm_3-class_4.png)

---

## References 

   [1] Frässle, S.; Aponte, E.A.; Bollmann, S.; Brodersen, K.H.; Do, C.T.; Harrison, O.K.; Harrison, S.J.; Heinzle, J.; Iglesias, S.; Kasper, L.; Lomakina, E.I.; Mathys, C.; Müller-Schrader, M.; Pereira, I.; Petzschner, F.H.; Raman, S.; Schöbi, D.; Toussaint, B.; Weber, L.A.; Yao, Y.; Stephan, K.E.; TAPAS: An Open-Source Software Package for Translational Neuromodeling and Computational Psychiatry, Frontiers in Psychiatry 12, 857, 2021. https://doi.org/10.3389/fpsyt.2021.680811
   
   [2] Klaas Enno Stephan, Christoph Mathys, Computational approaches to psychiatry, Current Opinion in Neurobiology, Volume 25, 2014, Pages 85-92, ISSN 0959-4388, https://doi.org/10.1016/j.conb.2013.12.007.
(https://www.sciencedirect.com/science/article/pii/S0959438813002316) 

   [3] Brodersen, K. H., Deserno, L., Schlagenhauf, F., Lin, Z., Penny, W. D., Buhmann, J. M., & Stephan, K. E. (2013). Dissecting psychiatric spectrum disorders by generative embedding. NeuroImage. Clinical, 4, 98–111. https://doi.org/10.1016/j.nicl.2013.11.002

   [4] Breakspear, M., Heitmann, S., & Daffertshofer, A. (2010). Generative models of cortical oscillations: neurobiological implications of the kuramoto model. Frontiers in human neuroscience, 4, 190. https://doi.org/10.3389/fnhum.2010.00190
   

