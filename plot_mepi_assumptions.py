"""Empirical validation of two structural assumptions used in the MEPI analysis, evaluated on FrozenLake-v1."""

import os
import sys
from pathlib import Path
from collections import deque

import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

from environment_config import (  # noqa: E402
    make_frozenlake_env, make_taxi_env, Params, compute_optimal_q_table,
)
from algorithms import (Qlearning, EpsilonGreedy, derive_seed,  # noqa: E402
                        STREAM_TRAIN, STREAM_COUSIN, STREAM_EXPLORE)
from models import (  # noqa: E402
    estimate_initial_model,
    update_model_from_buffer,
    make_dynamic_mepi_model,
    M_based_single,
    ensemble,
)

def build_true_P(env):
    """True (S, S', A) kernel from env.unwrapped.P and a mask of terminal states."""
    S = env.observation_space.n
    A = env.action_space.n
    P = np.zeros((S, S, A))
    terminal = np.ones(S, dtype=bool)
    for s in range(S):
        for a in range(A):
            self_loop_terminal_only = True
            for prob, ns, r, term in env.unwrapped.P[s][a]:
                P[s, ns, a] += prob
                if not (term and ns == s):
                    self_loop_terminal_only = False
            if not self_loop_terminal_only:
                terminal[s] = False
        row_sum = P[s, :, :].sum(axis=0)
        row_sum = np.where(row_sum > 0, row_sum, 1.0)
        P[s, :, :] /= row_sum[None, :]
    return P, terminal

def ergodic_wrap(P, terminal, restart_state=0):
    """Replace absorbing terminals with a deterministic reset to `restart_state`."""
    P_e = P.copy()
    S, _, A = P_e.shape
    for s in np.where(terminal)[0]:
        P_e[s, :, :] = 0.0
        P_e[s, restart_state, :] = 1.0
    return P_e

def induced_kernel(P, pi):
    """P_{pi}(s, s') = sum_a pi(a|s) P(s' | s, a).  Row-stochastic (S, S)."""
    return np.einsum("ija,ia->ij", P, pi)

def softmax_policy(Q, tau=1.0, eps_uniform=0.0):
    """Softmax(Q/tau) with optional uniform mix -- MEPI's cousin-model construction uses this form of pi (see make_dynamic_mepi_model)."""
    Q_adj = Q - Q.max(axis=1, keepdims=True)
    ex = np.exp(Q_adj / tau)
    pi = ex / ex.sum(axis=1, keepdims=True)
    if eps_uniform > 0.0:
        A = Q.shape[1]
        pi = (1.0 - eps_uniform) * pi + eps_uniform * (1.0 / A)
    return pi

def greedy_policy(Q, eps_uniform=0.0):
    """(1 - eps) * argmax + eps * Uniform."""
    S, A = Q.shape
    pi = np.zeros((S, A))
    argmax = np.argmax(Q, axis=1)
    pi[np.arange(S), argmax] = 1.0
    if eps_uniform > 0.0:
        pi = (1.0 - eps_uniform) * pi + eps_uniform * (1.0 / A)
    return pi

def policy_from_Q(Q, mode, tau, eps_uniform):
    if mode == "softmax":
        return softmax_policy(Q, tau=tau, eps_uniform=eps_uniform)
    if mode == "greedy":
        return greedy_policy(Q, eps_uniform=eps_uniform)
    raise ValueError(f"unknown policy mode: {mode!r}")

def dobrushin_tau1(M):
    """tau_1(M) = (1/2) * max_{i, j} sum_k |M[i, k] - M[j, k]|."""
    n = M.shape[0]
    if n <= 1:
        return 0.0
    diffs = np.abs(M[:, None, :] - M[None, :, :]).sum(axis=2)
    return 0.5 * diffs.max()

def stationary_distribution(M):
    """Left eigenvector of M at eigenvalue 1 (row-stochastic M), normalised to a probability vector."""
    S = M.shape[0]
    try:
        w, V = np.linalg.eig(M.T)
        idx = int(np.argmin(np.abs(w - 1.0)))
        v = np.real(V[:, idx])
        v = np.where(v < 0, 0.0, v)
        total = v.sum()
        if total > 0:
            return v / total
    except np.linalg.LinAlgError:
        pass
    mu = np.ones(S) / S
    for _ in range(10_000):
        mu_next = mu @ M
        if np.linalg.norm(mu_next - mu, ord=1) < 1e-12:
            break
        mu = mu_next
    return mu

def sa_to_stationary_l1(P, mu):
    """Return (S, A) matrix of || P(. | s, a) - mu ||_1."""
    return np.abs(P - mu[None, :, None]).sum(axis=1)

def run_mepi_with_snapshots(env, params, episodes, j_vals, beta,
                            u=0.7, steps=200, buffer_update_rate=25,
                            tau=1.0, init_model_steps=None,
                            weighting_mode="agreement"):
    """Faithful reimplementation of algorithms.MEPI's inner loop, minus the reward-regret / Q_star bookkeeping, that also records Q_ens (used to define pi_t^e for the theory quantities) after every episode."""
    learner = Qlearning(
        learning_rate=params.learning_rate,
        gamma=params.gamma,
        state_size=params.state_size,
        action_size=params.action_size,
    )
    explorer = EpsilonGreedy(epsilon=params.epsilon,
                             seed=derive_seed(params.seed, STREAM_EXPLORE))
    env.action_space.seed(int(params.seed))

    experience_buffer = deque(maxlen=100 * episodes)
    cousin_keys = [("induced", j) for j in j_vals]
    cousin_Qtables = {k: np.zeros((params.state_size, params.action_size))
                      for k in cousin_keys}

    if init_model_steps is None:
        init_model_steps = int(round(156.25 * params.state_size * params.action_size))
    P_hat, R_hat, T_map = estimate_initial_model(env, total_steps=init_model_steps,
                                                 seed=int(params.seed))

    ens_prev = None
    snapshots = []

    for episode in range(episodes):
        state = env.reset(seed=derive_seed(params.seed, STREAM_TRAIN, episode))[0]
        done = False

        params.update(episode)
        explorer.epsilon = params.epsilon
        learner.learning_rate = params.learning_rate

        active_qtable = learner.qtable

        while not done:
            action = explorer.choose_action(
                action_space=env.action_space, state=state, qtable=active_qtable,
            )
            new_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            learner.qtable[state, action] = learner.update(
                state, action, reward, new_state,
            )
            experience_buffer.append((state, action, new_state, reward, terminated))
            state = new_state

        if episode % buffer_update_rate == 0:
            P_hat, R_hat, T_map = update_model_from_buffer(
                experience_buffer, P_hat, R_hat, T_map,
            )
            experience_buffer.clear()

        current_ens = ens_prev if ens_prev is not None else learner.qtable
        for j in j_vals:
            P_j = make_dynamic_mepi_model(P_hat, current_ens, j, tau=tau)
            key = ("induced", j)
            cousin_seed = derive_seed(params.seed, STREAM_COUSIN, episode, j)
            cousin_Qtables[key] = M_based_single(
                P_j, R_hat, T_map, cousin_Qtables[key],
                alpha=0.2, gamma=params.gamma, steps=steps,
                epsilon=0.1, seed=cousin_seed,
            )

        Q_ens, _ = ensemble(
            ens_prev, learner.qtable, cousin_Qtables, cousin_keys,
            beta, u=u, q_ref_mode="learner", weighting_mode=weighting_mode,
        )
        ens_prev = Q_ens
        snapshots.append(Q_ens.copy())

    return snapshots

_M_COLORS = {1: "#c9182b", 2: "#f2a900", 5: "#e08a1e", 20: "#1f6feb",
             50: "#2ca02c", 100: "#7d3aa9"}

def plot_tau1(episodes, tau1_by_m, rho_by_m, out_path, anchors_by_m=None):
    """One line per m: tau_1( P_{pi_t^e}^m ) vs t."""
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for m, vals in tau1_by_m.items():
        c = _M_COLORS.get(m, None)
        ax.plot(episodes, vals, lw=1.6, color=c,
                label=rf"$\tau_1(P_{{\pi_t^{{e}}}}^{{{m}}})$"
                      rf"  ($\rho_{{{m}}}={rho_by_m[m]:.3f}$)")
        if anchors_by_m and m in anchors_by_m:
            for pi_name, v in anchors_by_m[m].items():
                ls = ":" if pi_name == "uniform" else "-."
                ax.axhline(v, color=c, ls=ls, lw=0.9, alpha=0.7)
    ax.axhline(1.0, color="0.6", ls=":", lw=1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("episode $t$")
    ax.set_ylabel(r"$\tau_1$ of $m$-step induced kernel")
    ax.set_title(getattr(plot_tau1, "_title",
                 r"Assumption A: $\tau_1(P_{\pi_t^{e}}^m) \leq \rho_m < 1$"))
    ax.grid(True, alpha=0.25)
    if anchors_by_m:

        from matplotlib.lines import Line2D
        anchor_handles = [
            Line2D([], [], color="0.35", ls=":", lw=1.2, label=r"$\pi=\mathrm{Uniform}$ anchor"),
            Line2D([], [], color="0.35", ls="-.", lw=1.2, label=r"$\pi=\mathrm{optimal\ greedy}$ anchor"),
        ]
        first = ax.legend(loc="upper right", framealpha=0.95, fontsize=8.5)
        ax.add_artist(first)
        ax.legend(handles=anchor_handles, loc="lower left",
                  framealpha=0.95, fontsize=8.5)
    else:
        ax.legend(loc="center right", framealpha=0.95, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)

def plot_zratio(episodes, ratio_by_m, ratio_max_by_m, out_path):
    """The z-specific ergodicity ratio that actually appears in the residual-bound derivation: rho_tilde_m(t) = max_{s,a} ||(P(.|s,a) - mu_t)^T M_t^{m-1}||_1 / ||P(.|s,a) - mu_t||_1."""
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    for m, vals in ratio_by_m.items():
        c = _M_COLORS.get(m, None)
        label = (rf"$m={m}$  (trivial: $=1$)" if m == 1
                 else rf"$m={m}$  ($\tilde\rho_{{{m}}}={ratio_max_by_m[m]:.3f}$)")
        ax.plot(episodes, vals, lw=1.6, color=c, label=label)
        if m > 1:
            ax.axhline(ratio_max_by_m[m], color=c, ls="--", lw=0.9, alpha=0.6)
    ax.axhline(1.0, color="0.6", ls=":", lw=1.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("episode $t$")
    ax.set_ylabel(r"$\max_{s,a}\,\|(P(\cdot|s,a)-\mu_t)^{\top} P_{\pi_t^{e}}^{m-1}\|_1"
                  r"\,/\,\|P(\cdot|s,a)-\mu_t\|_1$")
    ax.set_title(getattr(plot_zratio, "_title",
                 r"Direction-specific ergodicity ratio $\tilde\rho_m$"))
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", framealpha=0.95, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)

def plot_sa_mu_gap(episodes, max_gap_by_m, f_by_m, out_path):
    """max_{s,a} || (P . P_{pi_t^e}^{m-1})(s,a; .) - mu_t ||_1 vs t, one line per m."""
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for m, vals in max_gap_by_m.items():
        c = _M_COLORS.get(m, None)
        ax.plot(episodes, vals, lw=1.6, color=c,
                label=rf"$m={m}$  ($f_{{{m}}}={f_by_m[m]:.3f}$)")
        ax.axhline(f_by_m[m], color=c, ls="--", lw=0.9, alpha=0.6)
    ax.axhline(2.0, color="0.6", ls=":", lw=1.0,
               label=r"trivial bound $\|\cdot\|_1\leq 2$")
    ax.set_ylim(0.0, 2.05)
    ax.set_xlabel("episode $t$")
    ax.set_ylabel(r"$\max_{s,a}\,\|P^{m}(\cdot|s,a)-\mu_t\|_1$")
    ax.set_title(getattr(plot_sa_mu_gap, "_title",
                 r"Assumption B: $\|P^{m}(\cdot|s,a)-\mu_t\|_1 \leq f_m$"))
    ax.grid(True, alpha=0.25)
    ax.legend(loc="center right", framealpha=0.95, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)

def make_env(env_name, map_name):
    if env_name == "frozenlake":
        return make_frozenlake_env(map_name=map_name, is_slippery=True)
    if env_name == "taxi":
        return make_taxi_env(is_rainy=True, fickle_passenger=True)
    raise ValueError(f"unknown env: {env_name!r}")

def _env_tag(env_name, map_name):
    if env_name == "frozenlake":
        return map_name
    return env_name

def run_one(env_name, map_name, episodes, tau, eps_uniform, seed, j_vals,
            m_values, init_model_steps, beta, weighting_mode):
    env = make_env(env_name, map_name)
    params = Params(env=env)
    params.seed = seed
    np.random.seed(seed)

    P_true, terminal = build_true_P(env)
    P_ergodic = ergodic_wrap(P_true, terminal, restart_state=0)

    default_init = int(round(156.25 * params.state_size * params.action_size))
    if init_model_steps is None:
        init_model_steps = default_init

    label = _env_tag(env_name, map_name)
    print(f"[theory] {label}: S={params.state_size} A={params.action_size} "
          f"|terminal|={int(terminal.sum())}  eps_uniform={eps_uniform}")
    print(f"[theory] init_model_steps = {init_model_steps}  "
          f"(MEPI default: {default_init})")
    print(f"[theory] ensemble: weighting_mode={weighting_mode!r}  beta={beta}")
    if weighting_mode == "agreement":
        print(f"[theory]   NOTE: 'agreement' mode ignores beta and forces "
              f"AGREEMENT_BETA=1.0 (see models.py:522). Pass "
              f"--weighting-mode consensus to actually use beta.")
    print(f"[theory] running MEPI for {episodes} episodes...")
    snapshots = run_mepi_with_snapshots(
        env, params, episodes=episodes,
        j_vals=j_vals, beta=beta, u=0.7, steps=200,
        buffer_update_rate=25, tau=tau,
        init_model_steps=init_model_steps,
        weighting_mode=weighting_mode,
    )

    Qs = np.stack(snapshots, axis=0)
    q_norm = np.linalg.norm(Qs.reshape(len(snapshots), -1), axis=1)
    q_delta = np.linalg.norm(np.diff(Qs, axis=0).reshape(len(snapshots) - 1, -1), axis=1)
    print(f"[theory] Q_ens Frobenius norm: t=0 -> {q_norm[0]:.4f}, "
          f"t=T/2 -> {q_norm[len(snapshots) // 2]:.4f}, "
          f"t=T-1 -> {q_norm[-1]:.4f}")
    print(f"[theory] per-episode ||dQ_ens||_F : median={np.median(q_delta):.4g}, "
          f"max={q_delta.max():.4g}")

    return snapshots, P_ergodic

def _tag(env_name, map_name, eps_uniform):
    base = _env_tag(env_name, map_name)
    if eps_uniform > 0.0:
        return f"{base}_eps{eps_uniform:.2f}".replace(".", "p")
    return base

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="frozenlake",
                        choices=["frozenlake", "taxi"])
    parser.add_argument("--map", default="4x4",
                        help="FrozenLake map_name (4x4, 8x8, 12x12, ...). "
                             "Ignored for --env taxi.")
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--eps-uniform", type=float, default=0.0,
                        help="Mix the policy with eps * Uniform(A).")
    parser.add_argument("--policy", default="softmax",
                        choices=["softmax", "greedy"],
                        help="How to derive pi_t^e from Q_ens_t. "
                             "softmax(Q/tau) matches make_dynamic_mepi_model; "
                             "greedy(Q) matches MEPI's evaluation policy "
                             "(algorithms.py:601).")
    parser.add_argument("--init-steps", type=int, default=None,
                        help="Override MEPI's initial exploration steps for "
                             "model estimation. Default is 156.25*S*A (~40k on "
                             "8x8, ~470k on Taxi). A large default hands the "
                             "cousin models a near-exact kernel from t=0, "
                             "flattening the evolution of pi_t^e.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--beta", type=float, default=1.0,
                        help="Ensemble weighting sharpness. Only takes effect "
                             "in --weighting-mode consensus (agreement mode "
                             "ignores it, see models.py:AGREEMENT_BETA).")
    parser.add_argument("--weighting-mode", default="agreement",
                        choices=["agreement", "consensus", "equal"],
                        help="How cousin Q-tables are weighted in Q_ens.")
    args = parser.parse_args()

    j_vals = np.array([2, 3, 6])

    m_values = ([1, 2, 5, 20, 50] if args.env == "frozenlake"
                else [1, 2, 5, 20, 50, 100])

    snapshots, P_ergodic = run_one(
        env_name=args.env, map_name=args.map, episodes=args.episodes, tau=args.tau,
        eps_uniform=args.eps_uniform, seed=args.seed, j_vals=j_vals,
        m_values=m_values, init_model_steps=args.init_steps,
        beta=args.beta, weighting_mode=args.weighting_mode,
    )
    episodes = len(snapshots)
    tau = args.tau

    ratio_by_m = {m: np.empty(episodes) for m in m_values}

    S, _, A = P_ergodic.shape
    pi_unif = np.ones((S, A)) / A
    env_for_qstar = make_env(args.env, args.map)
    try:
        Q_star = compute_optimal_q_table(env_for_qstar, gamma=0.90)
        pi_opt = greedy_policy(Q_star)
        anchors = {"uniform": pi_unif, "optimal-greedy": pi_opt}
    except Exception as e:  # noqa: BLE001
        print(f"[theory] skipping optimal-policy anchor: {e}")
        anchors = {"uniform": pi_unif}

    anchors_by_m = {m: {} for m in m_values}
    print("[theory] anchor tau_1(P_pi^m) for reference policies:")
    for name, pi_a in anchors.items():
        M_a = induced_kernel(P_ergodic, pi_a)
        M_prev = np.eye(S)
        cur = 0
        row = []
        for m in sorted(m_values):
            while cur < m - 1:
                M_prev = M_prev @ M_a
                cur += 1
            M_pow = M_prev @ M_a
            v = dobrushin_tau1(M_pow)
            anchors_by_m[m][name] = v
            row.append((m, v))
        row_str = "  ".join(f"m={m}: {v:.4f}" for m, v in row)
        print(f"[theory]   pi = {name:>15s}   {row_str}")
    tau1_by_m = {m: np.empty(episodes) for m in m_values}
    max_gap_by_m = {m: np.empty(episodes) for m in m_values}

    for t, Q_ens in enumerate(snapshots):
        pi_t = policy_from_Q(Q_ens, mode=args.policy, tau=tau,
                             eps_uniform=args.eps_uniform)
        M_t = induced_kernel(P_ergodic, pi_t)
        mu_t = stationary_distribution(M_t)

        M_prev = np.eye(M_t.shape[0])
        cur = 0
        for m in sorted(m_values):
            while cur < m - 1:
                M_prev = M_prev @ M_t
                cur += 1
            M_pow = M_prev @ M_t
            tau1_by_m[m][t] = dobrushin_tau1(M_pow)
            if m == 1:
                Pm = P_ergodic
            else:
                Pm = np.einsum("ija,jk->ika", P_ergodic, M_prev)

            numer = np.abs(Pm - mu_t[None, :, None]).sum(axis=1)
            max_gap_by_m[m][t] = numer.max()

            denom = np.abs(P_ergodic - mu_t[None, :, None]).sum(axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                ratios = np.where(denom > 1e-12, numer / denom, 0.0)
            ratio_by_m[m][t] = ratios.max()

    rho_by_m = {m: float(np.max(tau1_by_m[m])) for m in m_values}
    f_by_m = {m: float(np.max(max_gap_by_m[m])) for m in m_values}
    for m in m_values:
        print(f"[theory] m={m:>2}:  rho_m = {rho_by_m[m]:.4f}   f_m = {f_by_m[m]:.4f}")

    base_tag = _tag(args.env, args.map, args.eps_uniform)
    tag_parts = [base_tag, args.policy]
    if args.init_steps is not None:
        tag_parts.append(f"init{args.init_steps}")
    if args.weighting_mode != "agreement":
        tag_parts.append(f"{args.weighting_mode}b{args.beta:g}".replace(".", "p"))
    tag = "_".join(tag_parts)
    ep = np.arange(episodes)
    eps_note = (rf"  ($\varepsilon_{{unif}}={args.eps_uniform:.2f}$)"
                if args.eps_uniform > 0 else "")
    env_pretty = (f"FrozenLake-{args.map} (slippery)"
                  if args.env == "frozenlake"
                  else "Taxi-v4 (rainy, fickle passenger)")
    plot_tau1._title = (
        rf"Assumption A: $\tau_1(P_{{\pi_t^{{e}}}}^m)\leq\rho_m<1$"
        rf" on {env_pretty}{eps_note}"
    )
    plot_sa_mu_gap._title = (
        rf"Assumption B: $\|P^{{m}}(\cdot|s,a)-\mu_t\|_1\leq f_m$"
        rf" on {env_pretty}{eps_note}"
    )
    plot_zratio._title = (
        rf"Direction-specific $\tilde\rho_m$ for $z=P(\cdot|s,a)-\mu_t$"
        rf" on {env_pretty}{eps_note}"
    )

    a_path = HERE / f"assumption_A_tau1_{tag}.png"
    b_path = HERE / f"assumption_B_sa_mu_gap_{tag}.png"
    c_path = HERE / f"assumption_C_zratio_{tag}.png"
    npz_path = HERE / f"assumptions_frozenlake_{tag}.npz"
    plot_tau1(ep, tau1_by_m, rho_by_m, a_path, anchors_by_m=anchors_by_m)
    plot_sa_mu_gap(ep, max_gap_by_m, f_by_m, b_path)

    ratio_max_by_m = {m: float(np.max(ratio_by_m[m])) for m in m_values}
    for m in m_values:
        print(f"[theory] m={m:>3}:  ratio_m (z-specific) max_t = {ratio_max_by_m[m]:.4f}")
    plot_zratio(ep, ratio_by_m, ratio_max_by_m, c_path)

    np.savez(npz_path,
             episode=ep,
             m_values=np.array(m_values),
             tau1=np.stack([tau1_by_m[m] for m in m_values]),
             max_gap=np.stack([max_gap_by_m[m] for m in m_values]),
             ratio=np.stack([ratio_by_m[m] for m in m_values]),
             rho=np.array([rho_by_m[m] for m in m_values]),
             f=np.array([f_by_m[m] for m in m_values]),
             ratio_max=np.array([ratio_max_by_m[m] for m in m_values]))
    print(f"[theory] wrote {a_path}")
    print(f"[theory] wrote {b_path}")
    print(f"[theory] wrote {c_path}")
    print(f"[theory] wrote {npz_path}")

if __name__ == "__main__":
    main()
