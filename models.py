import numpy as np
from functools import cmp_to_key

def estimate_initial_model(env, total_steps=20000, seed=0, min_visits=40,
                            max_steps=None, check_every=2000, return_stats=False):
    """Estimate mdp by random exploration."""
    rng = np.random.default_rng(seed)
    nS = env.observation_space.n
    nA = env.action_space.n

    M_counts = np.zeros((nS, nS, nA), dtype=np.float64)
    R_sums   = np.zeros((nS, nA), dtype=np.float64)
    Cnts     = np.zeros((nS, nA), dtype=np.float64)
    Term_counts = np.zeros((nS, nS, nA), dtype=np.float64)

    if max_steps is None:

        max_steps = 3 * total_steps

    s, _ = env.reset(seed=seed)

    def _step(s):
        a = int(rng.integers(0, nA))
        sp, r, terminated, truncated, _ = env.step(a)

        M_counts[s, sp, a] += 1.0
        R_sums[s, a] += float(r)
        Cnts[s, a] += 1.0

        if terminated:
            Term_counts[s, sp, a] += 1.0

        if terminated or truncated:
            s, _ = env.reset()
        else:
            s = sp
        return s

    steps = 0
    while steps < total_steps:
        s = _step(s)
        steps += 1

    if min_visits is not None:

        while steps < max_steps:
            for _ in range(check_every):
                if steps >= max_steps:
                    break
                s = _step(s)
                steps += 1
            if int((Cnts < min_visits).sum()) == 0:
                break
        n_short = int((Cnts < min_visits).sum())
        if n_short > 0:
            print(f"[estimate_initial_model] {n_short}/{nS * nA} (s,a) pairs still "
                  f"below min_visits={min_visits} after {steps} steps (likely "
                  f"structurally unreachable, e.g. actions from a terminal state) "
                  f"-- proceeding with fallback values for those.")

    M_base = np.zeros_like(M_counts)
    R_base = np.zeros_like(R_sums)
    T_map  = np.zeros_like(M_counts)

    for s in range(nS):
        for a in range(nA):
            n_trans = Cnts[s, a]
            if n_trans > 0:
                M_base[s, :, a] = M_counts[s, :, a] / n_trans
                R_base[s, a] = R_sums[s, a] / n_trans

                for sp in range(nS):
                    if M_counts[s, sp, a] > 0:
                        T_map[s, sp, a] = Term_counts[s, sp, a] / M_counts[s, sp, a]
            else:
                M_base[s, s, a] = 1.0
                R_base[s, a] = 0.0

    for s in range(nS):
        for a in range(nA):
            for sp in range(nS):
                if M_base[s, sp, a] > 0 and T_map[s, sp, a] > 0.7:
                    M_base[sp, :, :] = 0.0
                    for a_idx in range(nA):
                        M_base[sp, sp, a_idx] = 1.0
    print(f"initial estimate is done ({steps} steps, "
          f"{int((Cnts > 0).sum())}/{nS * nA} (s,a) pairs visited)")

    if return_stats:
        stats = {
            "steps_used": steps, "n_pairs": int(nS * nA),
            "n_zero_visited": int((Cnts == 0).sum()),
            "n_below_min_visits": int((Cnts < min_visits).sum()) if min_visits is not None else None,
            "min_visits": min_visits,
        }
        return M_base, R_base, T_map, stats

    return M_base, R_base, T_map

def M_based_single(M_k, R, T_map, Q_table, alpha=0.1, gamma=0.90, steps=1000, epsilon=0.1, seed=None,
                   sampling="trajectory"):
    """Dyna-style planning: `steps` sampled Q-learning backups on the model (M_k, R)."""
    nS, _, nA = M_k.shape
    rng = np.random.default_rng(seed)

    is_absorbing = T_map.max(axis=(0, 2)) > 0.5

    if sampling == "uniform":
        live = np.nonzero(~is_absorbing)[0]
        if live.size == 0 or steps <= 0:
            return Q_table

        block = max(1, min(int(steps), live.size * nA // 4))
        done = 0
        while done < steps:
            n = min(block, int(steps) - done)
            s = live[rng.integers(live.size, size=n)]
            a = rng.integers(nA, size=n)
            cdf = np.cumsum(M_k[s, :, a], axis=1)
            total = cdf[:, -1]
            u = rng.random(n) * total
            s_next = np.minimum((cdf < u[:, None]).sum(axis=1), nS - 1)
            s_next = np.where(total > 0, s_next, s)
            v_next = np.where(is_absorbing[s_next], 0.0, Q_table[s_next].max(axis=1))
            target = R[s, a] + gamma * v_next

            Q_table[s, a] += alpha * (target - Q_table[s, a])
            done += n
        return Q_table

    if sampling != "trajectory":
        raise ValueError(f"sampling must be 'uniform' or 'trajectory', got {sampling!r}")

    s = rng.integers(nS)

    for _ in range(steps):
        if rng.random() < epsilon:
            a = rng.integers(nA)
        else:
            a = int(np.argmax(Q_table[s, :]))

        p_next = M_k[s, :, a]
        p_sum = p_next.sum()
        if p_sum <= 0:
            s_next = s
        else:
            s_next = int(rng.choice(nS, p=p_next / p_sum))

        r = R[s, a]

        is_terminal = bool(is_absorbing[s_next])

        if is_terminal:
            target = r
            Q_table[s, a] += alpha * (target - Q_table[s, a])
            s = int(rng.integers(nS))
        else:
            target = r + gamma * np.max(Q_table[s_next, :])
            Q_table[s, a] += alpha * (target - Q_table[s, a])
            s = s_next

    return Q_table

def make_static_memq_model(M, R, k, gamma=0.90):

    nS, _, nA = M.shape
    M_cousin = np.zeros_like(M)

    for a in range(nA):
        temp_P = M[:, :, a].copy()
        row_sums = temp_P.sum(axis=1, keepdims=True) + 1e-12
        temp_P = temp_P / row_sums

        temp_k = np.linalg.matrix_power(temp_P, int(k))
        temp_k = np.clip(temp_k, 1e-12, None)
        M_cousin[:, :, a] = temp_k / temp_k.sum(axis=1, keepdims=True)

    return M_cousin, R

def order_cousins_by_coverage(candidate_ns, R, gamma, zeta=0.5):

    nonzero = np.abs(R[R != 0])
    if nonzero.size == 0:
        raise ValueError("R is all zero -- coverage ordering needs a nonzero reward range.")
    cmin = float(nonzero.min())
    cmax = float(np.abs(R).max())
    if not (0 < cmin <= cmax):
        raise ValueError(f"need 0 < cmin <= cmax, got cmin={cmin}, cmax={cmax}")
    upper = cmax / cmin
    lower = cmin / cmax
    blended_threshold = zeta * upper + (1.0 - zeta) * lower

    def g(n):
        return (1.0 - gamma**n) / (1.0 - gamma**(n - 1))

    n_decisive = 0

    def cmp(n, m):
        nonlocal n_decisive
        if n == m:
            return 0
        f_nm = g(n) / g(m)
        if f_nm > upper:
            n_decisive += 1
            return -1
        if f_nm < lower:
            n_decisive += 1
            return 1
        return -1 if n < m else 1

    ordered_ns = sorted(candidate_ns, key=cmp_to_key(cmp))
    n_pairs = len(candidate_ns) * (len(candidate_ns) - 1)
    info = {
        "cmin": cmin, "cmax": cmax,
        "decisive_upper_threshold": upper, "decisive_lower_threshold": lower,
        "blended_threshold_informational_only": blended_threshold,
        "decisive_comparisons": n_decisive, "total_comparisons_upper_bound": n_pairs,
    }
    return ordered_ns, info

def select_best_cousins(P, R, T_map, candidate_ks, K, gamma,
                         steps=500, n_trials=4, seed=0):

    rng = np.random.default_rng(seed)
    nS, nA = R.shape
    var_scores = {}

    for k in candidate_ks:
        P_k, R_k = make_static_memq_model(P, R, k, gamma=gamma)
        Q_trials = []
        for _ in range(n_trials):
            Q = np.zeros((nS, nA))
            Q = M_based_single(P_k, R_k, T_map, Q, alpha=0.2, gamma=gamma,
                                steps=steps, epsilon=0.1,
                                seed=int(rng.integers(1_000_000)))
            Q_trials.append(Q)
        Q_stack = np.stack(Q_trials, axis=0)
        var_scores[k] = float(np.var(Q_stack, axis=0).mean())

    best_ks = sorted(candidate_ks, key=lambda k: var_scores[k])[:K]
    return sorted(best_ks), var_scores

def select_best_mepi_cousins(P, R, T_map, Q_ref, candidate_js, K, gamma,
                              tau=1.0, steps=500, n_trials=4, seed=0):
    """Returns (best_js, var_scores): the K candidate j's (from candidate_js) with the lowest cross-trial Q-function variance under MEPI's policy-induced kernel (built from Q_ref at the given tau), and a..."""
    rng = np.random.default_rng(seed)
    nS, nA = R.shape
    var_scores = {}

    for j in candidate_js:

        P_j = make_dynamic_mepi_model(P, Q_ref, j, tau=tau)
        Q_trials = []
        for _ in range(n_trials):
            Q = np.zeros((nS, nA))
            Q = M_based_single(P_j, R, T_map, Q, alpha=0.2, gamma=gamma,
                                steps=steps, epsilon=0.1,
                                seed=int(rng.integers(1_000_000)))
            Q_trials.append(Q)
        Q_stack = np.stack(Q_trials, axis=0)
        var_scores[j] = float(np.var(Q_stack, axis=0).mean())

    best_js = sorted(candidate_js, key=lambda j: var_scores[j])[:K]
    return sorted(best_js), var_scores

def mix_Q(Q_list, weights):
    """blend via weight"""
    Q_stack = np.stack(Q_list, axis=0)
    return np.tensordot(weights, Q_stack, axes=(0, 0))

def make_blended_walk_model(M, Q, j, blend=0.3, tau=1.0, eps_model_exploration=0.15):

    S, A = Q.shape
    nS = M.shape[0]

    M_uniform = M.mean(axis=2)
    M_uniform = M_uniform / (M_uniform.sum(axis=1, keepdims=True) + 1e-12)

    Q_adj = Q - np.max(Q, axis=1, keepdims=True)
    exp_Q = np.exp(Q_adj / tau)
    pi = exp_Q / np.sum(exp_Q, axis=1, keepdims=True)
    pi_uniform = np.ones_like(pi) / A
    pi_blended = (1.0 - eps_model_exploration) * pi + eps_model_exploration * pi_uniform
    P_pi = np.einsum('ija,ia->ij', M, pi_blended)
    P_pi = P_pi / (P_pi.sum(axis=1, keepdims=True) + 1e-12)

    M_step = (1.0 - blend) * M_uniform + blend * P_pi
    M_step = M_step / (M_step.sum(axis=1, keepdims=True) + 1e-12)

    M_step_jm1 = np.linalg.matrix_power(M_step, int(j) - 1)

    P_j = np.einsum('ska,kt->sta', M, M_step_jm1)
    P_j = np.clip(P_j, 1e-12, None)
    P_j /= P_j.sum(axis=1, keepdims=True)

    return P_j

def make_dynamic_mepi_model(M, Q, j, tau=1.0):
    """
    """
    Q_adj = Q - np.max(Q, axis=1, keepdims=True)
    exp_Q = np.exp(Q_adj / tau)
    pi = exp_Q / np.sum(exp_Q, axis=1, keepdims=True)

    P_pi = np.einsum('ija,ia->ij', M, pi)
    P_pi = P_pi / (P_pi.sum(axis=1, keepdims=True) + 1e-12)

    P_pi_jm1 = np.linalg.matrix_power(P_pi, int(j) - 1)

    P_j = M * P_pi_jm1[:, :, None]
    P_j = np.clip(P_j, 1e-12, None)
    P_j /= P_j.sum(axis=1, keepdims=True)

    return P_j

def scale_free_policy(Q, tau=0.1):
    """Softmax policy whose sharpness does not depend on the reward scale."""
    adv = Q - Q.max(axis=1, keepdims=True)
    scale = float(np.mean(Q.max(axis=1) - Q.min(axis=1)))
    if scale < 1e-12:
        return np.full_like(Q, 1.0 / Q.shape[1], dtype=np.float64)
    pi = np.exp(adv / (tau * scale))
    return pi / pi.sum(axis=1, keepdims=True)

def make_jstep_policy_model(M, R, T_map, Q, j, gamma, tau=0.1, kstep_reward=True):
    """Consistent j-step policy-induced cousin."""
    nS, _, nA = M.shape
    j = int(j)
    absorbing = T_map.max(axis=(0, 2)) > 0.5

    M1 = M / (M.sum(axis=1, keepdims=True) + 1e-12)
    R1 = np.array(R, dtype=np.float64, copy=True)
    idx = np.nonzero(absorbing)[0]
    if idx.size:
        M1[idx, :, :] = 0.0
        M1[idx, idx, :] = 1.0
        R1[idx, :] = 0.0

    if j <= 1:
        return M1, R1, float(gamma)

    pi = scale_free_policy(Q, tau=tau)
    P_pi = np.einsum('ija,ia->ij', M1, pi)
    r_pi = (R1 * pi).sum(axis=1)

    P_tail = np.eye(nS)
    r_tail = np.zeros(nS)
    for i in range(j - 1):
        r_tail = r_tail + (gamma ** i) * (P_tail @ r_pi)
        P_tail = P_tail @ P_pi

    P_j = np.empty_like(M1)
    R_j = np.empty_like(R1)
    for a in range(nA):
        P_j[:, :, a] = M1[:, :, a] @ P_tail
        R_j[:, a] = R1[:, a] + gamma * (M1[:, :, a] @ r_tail)
    P_j = np.clip(P_j, 0.0, None)
    P_j /= (P_j.sum(axis=1, keepdims=True) + 1e-12)
    if not kstep_reward:
        return P_j, R1, float(gamma)
    return P_j, R_j, float(gamma) ** j

def update_model_from_buffer(buffer, P , R, T_map, alpha_sa = 0.2):

    P_up = np.zeros_like(P)
    R_up = np.zeros_like(R)
    T_up = np.zeros_like(T_map)
    reward_sums = np.zeros_like(R)
    term_counts = np.zeros_like(P)
    count_sa = np.zeros_like(R)

    for (s_, a_, s_next, r, terminated) in buffer:
        s = s_
        a = a_
        s_next = s_next

        P_up[s, s_next, a] += 1
        reward_sums[s, a] += r
        count_sa[s, a] += 1

        if terminated:
            term_counts[s, s_next, a] += 1.0

    S_no , A_no  = np.shape(R)

    for s in range(S_no):
        for a in range(A_no):
            if count_sa[s, a] > 0:
                new_r = reward_sums[s, a] / count_sa[s, a]
                R_up[s, a] = (1 - alpha_sa) * R[s, a] + alpha_sa * new_r

                raw_counts_sp = P_up[s, :, a].copy()

                P_row_sum = np.sum(P_up[s, :, a]) + 1e-8
                new_p = P_up[s, :, a] / P_row_sum

                P_up[s, :, a] = (1 - alpha_sa) * P[s,:,a] + alpha_sa * new_p

                for sp in range(S_no):
                    if raw_counts_sp[sp] > 0:
                        new_t = term_counts[s, sp, a] / raw_counts_sp[sp]
                        T_up[s, sp, a] = (1 - alpha_sa) * T_map[s, sp, a] + alpha_sa * new_t
                    else:

                        T_up[s, sp, a] = T_map[s, sp, a]
            else:
                P_up[s, :, a] = P[s, :, a]
                R_up[s, a] = R[s, a]
                T_up[s, :, a] = T_map[s, :, a]

    return P_up, R_up, T_up

def greedy_actions(Q):
    return np.argmax(Q, axis=1)

def get_weights(Q_list, Q_ref, beta=5.0):
    acts_ref = greedy_actions(Q_ref)
    costs = np.zeros(len(Q_list))
    for i, Qi in enumerate(Q_list):
        acts_i = greedy_actions(Qi)
        costs[i] = np.mean(acts_i != acts_ref)

    w = np.exp(-beta * costs)
    w /= (w.sum() + 1e-12)
    return w

def get_weights_consensus(Q_list, beta=5.0):
    """alternative weights"""
    acts = np.stack([greedy_actions(Q) for Q in Q_list], axis=0)
    n_members, S = acts.shape
    A = int(acts.max()) + 1 if acts.size else 1

    one_hot = (acts[:, :, None] == np.arange(A)[None, None, :])
    counts = one_hot.sum(axis=0)
    consensus = np.argmax(counts, axis=1)

    costs = np.mean(acts != consensus[None, :], axis=1)
    w = np.exp(-beta * costs)
    w /= (w.sum() + 1e-12)
    return w

def bellman_residuals(Q_list, P_hat, R_hat, T_hat, gamma):
    is_absorbing = (T_hat.max(axis=(0, 2)) > 0.5).astype(np.float64)
    cont_mask = 1.0 - is_absorbing
    residuals = np.zeros(len(Q_list))
    for j, Q_j in enumerate(Q_list):
        V_j = Q_j.max(axis=1) * cont_mask
        EV = np.einsum('ija,j->ia', P_hat, V_j)
        TQ = R_hat + gamma * EV
        residuals[j] = float(np.max(np.abs(Q_j - TQ)))
    return residuals

def get_weights_bellman(Q_list, P_hat, R_hat, T_hat, gamma, beta=2.0):

    r = bellman_residuals(Q_list, P_hat, R_hat, T_hat, gamma)
    sigma = float(np.std(r))
    if sigma < 1e-6:
        w = np.full(len(Q_list), 1.0 / len(Q_list))
        return w, r
    beta_eff = beta / sigma
    scores = -beta_eff * r
    scores -= scores.max()
    w = np.exp(scores)
    w /= (w.sum() + 1e-12)
    return w, r

AGREEMENT_BETA = 1.0

def ensemble(ens_prev, Q_table, cousin_Qtables, k_vals, beta, u=0.8, q_ref_mode="ens_prev", weighting_mode="agreement",
             P_hat=None, R_hat=None, T_hat=None, gamma=None):

       S_no , A_no = np.shape(Q_table)
       Q_list = [Q_table] + [cousin_Qtables[j] for j in k_vals]

       if weighting_mode == "agreement":

           if q_ref_mode == "ens_prev":
               Q_ref = ens_prev if ens_prev is not None else Q_table
           elif q_ref_mode == "learner":
               Q_ref = Q_table
           else:
               raise ValueError(f"q_ref_mode must be 'learner' or 'ens_prev', got {q_ref_mode!r}")

           w_ens = get_weights(Q_list, Q_ref, beta)
       elif weighting_mode == "consensus":

           w_ens = get_weights_consensus(Q_list, beta)
       elif weighting_mode == "equal":
           w_ens = np.full(len(Q_list), 1.0 / len(Q_list))
       elif weighting_mode == "bellman":
           if P_hat is None or R_hat is None or T_hat is None or gamma is None:
               raise ValueError(
                   "weighting_mode='bellman' requires P_hat, R_hat, T_hat, gamma; "
                   "pass the ensemble's current model estimates and gamma."
               )
           w_ens, _ = get_weights_bellman(Q_list, P_hat, R_hat, T_hat, gamma, beta)
       else:
           raise ValueError(f"weighting_mode must be 'agreement', 'consensus', 'equal', or 'bellman', got {weighting_mode!r}")

       if weighting_mode != "equal":
           floor = 1.0 / len(Q_list)
           if w_ens[0] < floor:
               cousin_mass = w_ens[1:].sum()
               if cousin_mass > 1e-12:
                   w_ens[1:] = w_ens[1:] * (1.0 - floor) / cousin_mass
               else:
                   w_ens[1:] = (1.0 - floor) / (len(w_ens) - 1)
               w_ens[0] = floor

       Q_mix = mix_Q(Q_list, w_ens)
       Q_base = ens_prev if ens_prev is not None else Q_table
       ens_target = u * Q_base + (1.0 - u) * Q_mix

       return ens_target, w_ens

def reachable_state_mask(env):
    """Boolean mask over states: True for states the agent can actually occupy and act from, i.e. reachable from the initial-state distribution and not terminal."""
    u = env.unwrapped
    nS = env.observation_space.n
    P = getattr(u, "P", None)
    init = getattr(u, "initial_state_distrib", None)
    if P is None or init is None:
        return np.ones(nS, dtype=bool)

    fickle = bool(getattr(u, "fickle_passenger", False)) and hasattr(u, "decode")
    live = np.zeros(nS, dtype=bool)
    frontier = [int(s) for s in np.nonzero(np.asarray(init))[0]]
    for s in frontier:
        live[s] = True
    while frontier:
        s = frontier.pop()
        for a in range(len(P[s])):
            for prob, sp, _r, terminated in P[s][a]:
                if prob <= 0 or terminated:
                    continue
                succ = [int(sp)]
                if fickle:

                    row0, col0, pass_loc, dest = u.decode(s)
                    row, col, p_loc, _ = u.decode(sp)
                    if pass_loc == 4 and p_loc == 4 and (row, col) != (row0, col0):
                        succ += [int(u.encode(row, col, p_loc, d))
                                 for d in range(len(u.locs)) if d != dest]
                for t in succ:
                    if not live[t]:
                        live[t] = True
                        frontier.append(t)
    return live

def _masked_diff(Q, q_star, mask):
    diff = np.asarray(Q - q_star, dtype=np.float64)
    if mask is not None:
        diff = diff[np.asarray(mask, dtype=bool)]
    return diff.ravel()

def q_error(Q, q_star, ord=2, mask=None):
    """ord=2 -> RMSE ord=1 -> MAE ord=np.inf -> max|Q - Q*| mask: optional boolean state mask (see reachable_state_mask); the error is computed over those states' rows only."""
    diff = _masked_diff(Q, q_star, mask)
    if np.isinf(ord):
        return float(np.linalg.norm(diff, ord=ord))
    n = diff.size
    norm = float(np.linalg.norm(diff, ord=ord))
    return norm / np.sqrt(n) if ord == 2 else norm / n

def q_error_topk(Q, q_star, k=5, mask=None):
    """Mean of the top-k entries of |Q - Q*| (a trimmed L_inf), over the states selected by `mask` (all states if None)."""
    diff = np.abs(_masked_diff(Q, q_star, mask))
    if k >= diff.size:
        return float(diff.mean())
    idx = np.argpartition(-diff, k - 1)[:k]
    return float(diff[idx].mean())

def policy_evaluation(pi_actions, P, gamma=0.90, theta=1e-10):

    nS = len(P)
    V = np.zeros(nS)
    while True:
        delta = 0.0
        for s in range(nS):
            a = int(pi_actions[s])
            v_new = 0.0
            for prob, next_state, reward, terminated in P[s][a]:
                v_new += prob * (reward + gamma * V[next_state] * (1 - int(terminated)))
            delta = max(delta, abs(v_new - V[s]))
            V[s] = v_new
        if delta < theta:
            break
    return V

def episode_regret(q_star, start_state, pi_actions, env_P, gamma):
    v_star_s0 = float(np.max(q_star[start_state, :]))
    V_pi = policy_evaluation(pi_actions, env_P, gamma=gamma)
    return v_star_s0 - float(V_pi[start_state])

def evaluate_greedy_policy(q_star, start_state, pi_actions, env_P, gamma):
    """exact value of the current greedy policy from start_state, plus its regret"""
    v_star_s0 = float(np.max(q_star[start_state, :]))
    V_pi = policy_evaluation(pi_actions, env_P, gamma=gamma)
    v_pi_s0 = float(V_pi[start_state])
    return v_pi_s0, v_star_s0 - v_pi_s0

def average_policy_error(q_star, pi_actions, tol=1e-9, mask=None):
    """APE = fraction of states where pi_hat(s) is not an optimal action, over the states selected by `mask` (all states if None)."""
    pi_actions = np.asarray(pi_actions)
    is_optimal = q_star >= (q_star.max(axis=1, keepdims=True) - tol)
    correct = is_optimal[np.arange(len(pi_actions)), pi_actions]
    if mask is not None:
        correct = correct[np.asarray(mask, dtype=bool)]
    return float(np.mean(~correct))

def value_iteration_from_model(P, R, T_map, gamma=0.90, theta=1e-10, max_iter=10000):

    nS = P.shape[0]
    V = np.zeros(nS)
    non_terminal_P = P * (1.0 - T_map)
    for _ in range(max_iter):
        Q = R + gamma * np.einsum('ija,j->ia', non_terminal_P, V)
        V_new = Q.max(axis=1)
        delta = np.max(np.abs(V_new - V))
        V = V_new
        if delta < theta:
            break
    Q = R + gamma * np.einsum('ija,j->ia', non_terminal_P, V)
    return Q
