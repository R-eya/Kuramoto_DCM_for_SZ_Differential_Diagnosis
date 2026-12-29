import numpy as np
import pandas as pd
import os

NODES = ["VC", "PC", "DLPFC"]  # i.e. the cortexes
GROUPS = ["HC", "SZ-TD", "SZ-BU"] # healthy, top down, bottom up

def wm_input(n_steps: int, dt: float) -> np.ndarray:
    """
    Create working memory binary input.
    Alterntes between rest 0 then wm 1 every 2.5s.
    """
    t = np.arange(n_steps) * dt
    u = (((t >= 2.5) & (t < 5)) | ((t >= 7.5) & (t < 10))).astype(float) # bitwise check makes it 1 if it is either of two conditions i.e. changes every 2.5s stating on 0
    return u

def sample_subject_params(group: str, rng: np.random.Generator) -> dict:
    """
    Returns dict of intrinsic angular velocities, resting connection weights, wm + baseline weights.
    """
    rest_freq_hz = np.array([9.5, 10.0, 10.5]) # alpha band
    omega = 2.0 * np.pi * (rest_freq_hz + rng.normal(0.0, 0.15, size=3))

    # A is resting
    A_mean = np.array([
        [0.0, 0.5, 0.3],  # inputs to VC  
        [0.8, 0.0, 0.6],  # inputs to PC   
        [0.4, 0.6, 0.0],  # inputs to DLPFC 
    ])
    A = A_mean + rng.normal(0.0, 0.15, size=(3, 3))

    # B is working memory gated
    B_mean = np.array([
        [0.0, 0.0, 0.0],  
        [0.8, 0.0, 0.0], 
        [0.6, 0.0, 0.0],
    ])  

    # modify B connectivity to repn connection types
    if group == "HC":
        B_mean[2, 1] = 2.0 
        B_mean[1, 2] = 2.0  
    elif group == "SZ-TD":
        B_mean[2, 1] = 2.0  
        B_mean[1, 2] = 0.2  
    elif group == "SZ-BU":
        B_mean[2, 1] = 0.2  
        B_mean[1, 2] = 2.0  
    else:
        raise ValueError(f"Unknown group: {group}")

    B = B_mean + rng.normal(0.0, 0.25, size=(3, 3)) # noise
    return {"omega": omega, "A": A, "B": B}

## Forward kuramoto

def kuramoto_dcm(
    omega: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    u: np.ndarray,
    dt: float = 0.01,
    noise_sigma: float = 0.15,
    rng: np.random.Generator = None,
) -> np.ndarray:
    """
    Performs forward kuramoto synchronisation, returns the phases of the cortexes
    """
    if rng is None:
        rng = np.random.default_rng()

    n_steps = len(u)
    theta = np.zeros((n_steps, 3))
    theta[0] = rng.uniform(-np.pi, np.pi, size=3) # random starting phases

    sqrt_dt = np.sqrt(dt)

    for t in range(n_steps - 1):

        W = A + u[t] * B # since u is bin this is just getting weather wm is giving input

        diff = theta[t][None, :] - theta[t][:, None]
        dtheta_dt = omega + np.sum(W * np.sin(diff), axis=1)
        diffusion = noise_sigma * sqrt_dt * rng.standard_normal(3) # stochastic diffusion

        theta[t + 1] = theta[t] + dtheta_dt * dt + diffusion

    theta_wrapped = np.angle(np.exp(1j * theta))
    return theta_wrapped

## undirected func connectivity metrics

def fc_metrics(theta: np.ndarray, u: np.ndarray) -> dict:

    r_t = np.abs(np.mean(np.exp(1j * theta), axis=1)) # kuramoto order param ~ global synchrony at each time

    metrics = {}
    pairs = [(0, 1, "VC_PC"), (1, 2, "PC_DLPFC"), (0, 2, "VC_DLPFC")]

    for label, mask in [("rest", u == 0), ("wm", u == 1)]:
        metrics[f"r_mean_{label}"] = float(np.mean(r_t[mask]))
        for i, j, name in pairs:
            phase_diff = theta[mask, i] - theta[mask, j]
            plv = np.abs(np.mean(np.exp(1j * phase_diff)))
            metrics[f"PLV_{name}_{label}"] = float(plv) # pair wise phase locking value


    return metrics

## Generate all 90 patients (30 of each)
def generate_cohort(
    n_per_group: int = 30,
    duration_s: float = 10.0,
    dt: float = 0.01,
    noise_sigma: float = 0.15,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)
    n_steps = int(duration_s / dt)
    u = wm_input(n_steps, dt)

    all_thetas = []
    all_omegas, all_As, all_Bs = [], [], []
    fc_rows = []
    labels = []
    subject_ids = []

    subj_idx = 0
    for group in GROUPS:
        for _ in range(n_per_group):
            sid = f"sub-{subj_idx:03d}"
            params = sample_subject_params(group, rng)
            theta = kuramoto_dcm(
                params["omega"], params["A"], params["B"], u,
                dt=dt, noise_sigma=noise_sigma, rng=rng,
            )

            fc = fc_metrics(theta, u) # gives dict, we then fill in id and group
            fc["subject_id"] = sid
            fc["group"] = group

            all_thetas.append(theta)
            all_omegas.append(params["omega"])
            all_As.append(params["A"])
            all_Bs.append(params["B"])
            fc_rows.append(fc)
            labels.append(group)
            subject_ids.append(sid)
            subj_idx += 1
    os.makedirs("data", exist_ok=True)
    np.savez(
        "data/synthetic_cohort.npz",
        thetas=np.array(all_thetas),     # shape: (90, 1000, 3)
        u=u,                             # shape: (1000,)
        dt=dt,
        noise_sigma=noise_sigma,
        true_omega=np.array(all_omegas), # shape: (90, 3)
        true_A=np.array(all_As),         # shape: (90, 3, 3)
        true_B=np.array(all_Bs),         # shape: (90, 3, 3)
        labels=np.array(labels),
        subject_ids=np.array(subject_ids),
    )

    # save as csv
    df_fc = pd.DataFrame(fc_rows).set_index("subject_id")
    os.makedirs("data", exist_ok=True)
    df_fc.to_csv("data/fc_features.csv")
    return df_fc

if __name__ == "__main__":
    df_fc = generate_cohort()
    print("Saved synthetic_cohort.npz and fc_features.csv (N=90).\n")
    print("Mean Undirected FC Metrics by Group (notice SZ-TD vs SZ-BU!):")
    cols = ["r_mean_wm", "PLV_PC_DLPFC_rest", "PLV_PC_DLPFC_wm"]
    print(df_fc.groupby("group")[cols].mean().round(3))