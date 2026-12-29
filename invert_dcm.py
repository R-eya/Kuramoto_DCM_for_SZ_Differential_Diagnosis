import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

NODES = ["VC", "PC", "DLPFC"]

## closed form bayesian lin inversion

def bayesian_linear_inversion(
    X: np.ndarray,
    y: np.ndarray,
    prior_mean: np.ndarray,
    prior_vars: np.ndarray,
    noise_var: float,
):
    # define precision as the inverse of variance
    # when you combine prior with new data
    # new precision = prior precision + data precision
    N, D = X.shape
    S0_inv = np.diag(1.0 / prior_vars) # prior precision
    beta_prec = 1.0 / noise_var # observation precision

    SN_inv = S0_inv + beta_prec * (X.T @ X) # new, add the data precision (X)
    SN = np.linalg.inv(SN_inv) # posterior covariance mat
    mN = SN @ (S0_inv @ prior_mean + beta_prec * (X.T @ y)) # new weighted estimate

    residual = y - X @ mN # diff between model and prediction
    diff_prior = mN - prior_mean # penalises moving params away from prior mean
    log_det_S0 = np.sum(np.log(prior_vars))
    _, log_det_SN = np.linalg.slogdet(SN)

    log_evidence = (
        -0.5 * N * np.log(2.0 * np.pi * noise_var)
        - 0.5 * beta_prec * float(residual @ residual)
        - 0.5 * float(diff_prior @ S0_inv @ diff_prior)
        + 0.5 * (log_det_SN - log_det_S0)
    ) # expanded bayes
    return mN, SN, log_evidence


def build_y(theta_wrapped: np.ndarray, u: np.ndarray, dt: float):

    theta = np.unwrap(theta_wrapped, axis=0)
    T_minus_1 = theta.shape[0] - 1

    dtheta_dt = np.diff(theta, axis=0) / dt
    y_stacked = dtheta_dt.T.reshape(-1)

    th = theta[:-1] 
    u_t = u[:-1]

    dir_edges = [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)]  # (target i, source j)
    dir_names = (
        [f"omega_{NODES[i]}" for i in range(3)]
        + [f"A_{NODES[j]}_to_{NODES[i]}" for i, j in dir_edges]
        + [f"B_{NODES[j]}_to_{NODES[i]}" for i, j in dir_edges]
    )

    X_dir = np.zeros((3 * T_minus_1, 15))
    for i in range(3):
        row_slice = slice(i * T_minus_1, (i + 1) * T_minus_1)
        X_dir[row_slice, i] = 1.0
        for e_idx, (tgt, src) in enumerate(dir_edges):
            if tgt == i:
                s = np.sin(th[:, src] - th[:, tgt])
                X_dir[row_slice, 3 + e_idx] = s        
                X_dir[row_slice, 9 + e_idx] = u_t * s

    sym_pairs = [(0, 1), (0, 2), (1, 2)]
    X_sym = np.zeros((3 * T_minus_1, 9))
    for i in range(3):
        row_slice = slice(i * T_minus_1, (i + 1) * T_minus_1)
        X_sym[row_slice, i] = 1.0
        for p_idx, (a, b) in enumerate(sym_pairs):
            if i == a:
                s = np.sin(th[:, b] - th[:, a])
                X_sym[row_slice, 3 + p_idx] = s
                X_sym[row_slice, 6 + p_idx] = u_t * s
            elif i == b:
                s = np.sin(th[:, a] - th[:, b])
                X_sym[row_slice, 3 + p_idx] = s
                X_sym[row_slice, 6 + p_idx] = u_t * s

    return y_stacked, X_sym, X_dir, dir_names


def priors(n_params: int):
    mu_omega = np.full(3, 2.0 * np.pi * 10.0)
    var_omega = np.full(3, (2.0 * np.pi * 2.0) ** 2)

    mu_conn = np.zeros(n_params)
    var_conn = np.full(n_params, 2.0 ** 2)

    return np.concatenate([mu_omega, mu_conn]), np.concatenate([var_omega, var_conn])

def run_bms():
    data = np.load("synthetic_cohort.npz", allow_pickle=True)
    thetas = data["thetas"]          # (90, 1000, 3)
    u = data["u"]                    # (1000,)
    dt = float(data["dt"])
    noise_sigma = float(data["noise_sigma"])
    true_B = data["true_B"]          # (90, 3, 3)
    labels = data["labels"]
    subject_ids = data["subject_ids"]


    noise_var = (noise_sigma ** 2) / dt

    mu_sym, var_sym = priors(n_params=6)
    mu_dir, var_dir = priors(n_params=12)

    dcm_rows = []
    bms_rows = []

    for idx in range(len(subject_ids)):
        y, X_sym, X_dir, dir_names = build_y(thetas[idx], u, dt)

        _, _, log_ev_sym = bayesian_linear_inversion(X_sym, y, mu_sym, var_sym, noise_var)
        mN_dir, _, log_ev_dir = bayesian_linear_inversion(X_dir, y, mu_dir, var_dir, noise_var)

        row = {name: float(val) for name, val in zip(dir_names, mN_dir)}
        row["subject_id"] = str(subject_ids[idx])
        row["group"] = str(labels[idx])
        dcm_rows.append(row)

        bms_rows.append({
            "subject_id": str(subject_ids[idx]),
            "group": str(labels[idx]),
            "log_ev_sym": float(log_ev_sym),
            "log_ev_dir": float(log_ev_dir),
            "log_bf_dir_vs_sym": float(log_ev_dir - log_ev_sym),
        })

    df_dcm = pd.DataFrame(dcm_rows).set_index("subject_id")
    df_bms = pd.DataFrame(bms_rows).set_index("subject_id")
    os.makedirs("data", exist_ok=True)
    df_dcm.to_csv("data/dcm_features.csv")
    df_bms.to_csv("data/bms_results.csv")


    print(df_dcm.groupby("group")[["B_PC_to_DLPFC", "B_DLPFC_to_PC"]].mean().round(3))

    print("\nMean Log Bayes Factor (Directed DCM vs Symmetric) by Group:")
    print(df_bms.groupby("group")[["log_bf_dir_vs_sym"]].mean().round(2))


    # plot
    colors = {"HC": "#2b6cb0", "SZ-TD": "#c53030", "SZ-BU": "#2f855a"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))

    checks = [
        ("B_PC_to_DLPFC", true_B[:, 2, 1], "Bottom-Up WM ($B_{\\mathrm{PC}\\to\\mathrm{DLPFC}}$)"),
        ("B_DLPFC_to_PC", true_B[:, 1, 2], "Top-Down WM ($B_{\\mathrm{DLPFC}\\to\\mathrm{PC}}$)"),
    ]
    for ax, (col, true_vals, title) in zip(axes, checks):
        est_vals = df_dcm[col].values
        r, _ = pearsonr(true_vals, est_vals)
        for grp in ["HC", "SZ-TD", "SZ-BU"]:
            mask = labels == grp
            ax.scatter(true_vals[mask], est_vals[mask], c=colors[grp], alpha=0.8, label=grp, edgecolor="w")
        lims = [min(true_vals.min(), est_vals.min()) - 0.3, max(true_vals.max(), est_vals.max()) + 0.3]
        ax.plot(lims, lims, "k--", alpha=0.5, lw=1)
        ax.set_title(f"{title}\nPearson $r = {r:.3f}$")
        ax.set_xlabel("True Parameter")
        ax.set_ylabel("Inferred Posterior Mean")
        ax.legend(frameon=False)

    plt.tight_layout()
    plt.savefig("parameter_recovery.png", dpi=200)
    plt.close()


    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    groups_order = ["HC", "SZ-TD", "SZ-BU"]
    means = [df_bms.loc[df_bms["group"] == g, "log_bf_dir_vs_sym"].mean() for g in groups_order]
    sems = [df_bms.loc[df_bms["group"] == g, "log_bf_dir_vs_sym"].sem() for g in groups_order]

    ax.bar(groups_order, means, yerr=sems, capsize=5, color=[colors[g] for g in groups_order], alpha=0.85)
    ax.axhline(3.0, color="orange", linestyle="--", lw=1, label="Strong evidence threshold ($\\Delta F = 3$)")
    ax.axhline(0.0, color="gray", linestyle="-", lw=0.8)
    ax.set_ylabel("Log Bayes Factor ($F_{\\mathrm{Directed}} - F_{\\mathrm{Symmetric}}$)")
    ax.set_title("Bayesian Model Selection: Directed DCM vs. Symmetric Coupling")
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig("bms_log_bf.png", dpi=200)
    plt.close()
    


if __name__ == "__main__":
    run_bms()