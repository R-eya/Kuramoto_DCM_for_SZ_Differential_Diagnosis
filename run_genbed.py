import sys
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, balanced_accuracy_score
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
"""
genbed_path = Path("./genbed").resolve()
if genbed_path.exists():
    sys.path.insert(0, str(genbed_path))
else:
    raise FileNotFoundError(f"Could not find {genbed_path}.")
"""
import genbed.classification as gclass
import genbed.visualisation as gvis

def load_feature_sets():
    """
    
    """
    df_fc = pd.read_csv("fc_features.csv", index_col="subject_id")
    df_dcm = pd.read_csv("dcm_features.csv", index_col="subject_id")

    labels = df_fc["group"].copy()
    X_fc = df_fc.drop(columns=["group"]) # the features
    X_dcm = df_dcm.drop(columns=["group"])

    return X_fc, X_dcm, labels # returns the groups (labels) for targets, note thet are the same for cdm and fc

def run_genbed_experiment(
    X: pd.DataFrame,
    y: pd.Series,
    name: str, # what the savefig as 
    n_perms: int = 10,
    explain: bool = False,
):
    print(f"\n{'=' * 65}\nRunning genbed: {name} (N={len(y)}, features={X.shape[1]})\n{'=' * 65}")

    classifier, parameters = gclass.get_default_classifier()
    # CV preds
    predictions, probabilities = gclass.predict(
        X, y, classifier, parameters, return_probabilities=True
    )
    gclass.evaluate_performance(y, predictions)

    # Extract subject_id from genbed's MultiIndex (fold, subject_id) and align to y
    preds_aligned = predictions.copy()
    if isinstance(preds_aligned.index, pd.MultiIndex):
        if "subject_id" in preds_aligned.index.names:
            preds_aligned.index = preds_aligned.index.get_level_values("subject_id")
        else:
            preds_aligned.index = preds_aligned.index.get_level_values(-1)
    preds_aligned = preds_aligned.loc[y.index].squeeze()

    bal_acc = balanced_accuracy_score(y, preds_aligned)

    # null testing
    null_predictions = gclass.compute_null_predictions(
        X, y, classifier, parameters, n_perms=n_perms
    )

    null_metrics = gclass.evaluate_significance(null_predictions)

    # save mull dist
    gvis.visualise_null_metrics(null_metrics)
    plt.suptitle(f"Permutation Null Test — {name}", y=1.02)
    plt.tight_layout()
    safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    if not os.path.exists("/null_figures"):
        os.makedirs("/null_figures")
    plt.savefig(f"/null_figures/fig_null_{safe_name}.png", dpi=200, bbox_inches="tight")
    plt.close("all")

    # 3. Post-hoc mechanistic explanation (for the DCM model)
    if explain:
        explanation = gclass.explain_classifier(X, y, classifier, parameters)

        # Compatibility shim: shap >= 0.45 returns a 3D array (N, D, C),
        # whereas genbed/visualisation.py expects a list of C arrays of shape (N, D).
        if isinstance(explanation, dict):
            sv = explanation.get("shap_values")
            if isinstance(sv, np.ndarray) and sv.ndim == 3:
                explanation["shap_values"] = [sv[:, :, c] for c in range(sv.shape[2])]
        elif hasattr(explanation, "shap_values"):
            sv = explanation.shap_values
            if isinstance(sv, np.ndarray) and sv.ndim == 3:
                explanation.shap_values = [sv[:, :, c] for c in range(sv.shape[2])]

        gvis.visualise_explanation(explanation)
        if not os.path.exists("/explain_figures"):
                os.makedirs("/explain_figures")
        for i, fig_num in enumerate(plt.get_fignums(), start=1):
            fig = plt.figure(fig_num)
            fig.savefig(f"/explain_figures/fig_explain_{safe_name}_{i}.png", dpi=200, bbox_inches="tight")
        plt.close("all")
    return preds_aligned, bal_acc

def main():
    X_fc, X_dcm, labels = load_feature_sets()

    # --- TASK A: 3-Class Classification (HC vs SZ-TD vs SZ-BU) ---
    preds_fc_3c, acc_fc_3c = run_genbed_experiment(
        X_fc, labels, name="FC 3-Class", explain=False
    )
    preds_dcm_3c, acc_dcm_3c = run_genbed_experiment(
        X_dcm, labels, name="Kuramoto-DCM 3-Class", explain=True
    )

    # --- TASK B: Differential Diagnosis (SZ-TD vs SZ-BU only) ---
    sz_mask = labels.isin(["SZ-TD", "SZ-BU"])
    y_sz = labels[sz_mask]

    preds_fc_sz, acc_fc_sz = run_genbed_experiment(
        X_fc.loc[sz_mask], y_sz, name="FC SZ-Subtypes",explain=False
    )
    preds_dcm_sz, acc_dcm_sz = run_genbed_experiment(
        X_dcm.loc[sz_mask], y_sz, name="Kuramoto-DCM SZ-Subtypes", explain=True
    )

    # --- Plot 3: Side-by-Side Confusion Matrices (The "Killer Figure" for README) ---
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    class_order = ["HC", "SZ-TD", "SZ-BU"]

    ConfusionMatrixDisplay.from_predictions(
        labels, preds_fc_3c, labels=class_order, ax=axes[0], colorbar=False, cmap="Blues"
    )
    axes[0].set_title(
        f"Baseline: Undirected FC (PLV + r(t))\n"
        f"3-Class Bal. Acc: {acc_fc_3c:.1%} | SZ Subtype Diff. Diag.: {acc_fc_sz:.1%}"
    )

    ConfusionMatrixDisplay.from_predictions(
        labels, preds_dcm_3c, labels=class_order, ax=axes[1], colorbar=False, cmap="Greens"
    )
    axes[1].set_title(
        f"Generative Embedding: Kuramoto-DCM + genbed\n"
        f"3-Class Bal. Acc: {acc_dcm_3c:.1%} | SZ Subtype Diff. Diag.: {acc_dcm_sz:.1%}"
    )

    plt.tight_layout()
    plt.savefig("confusion_comparison.png", dpi=200)
    plt.close()

    print("\nSaved fig3_genbed_confusion_comparison.png and genbed null/explanation plots.")


if __name__ == "__main__":
    main()