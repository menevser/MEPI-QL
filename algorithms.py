import numpy as np
from tqdm import tqdm
from collections import deque
from models import *

STREAM_TRAIN, STREAM_EVAL, STREAM_START, STREAM_COUSIN, STREAM_EXPLORE, STREAM_HEAD, STREAM_AGENT = range(7)

def derive_seed(run_seed, stream, *idx):
    entropy = [int(run_seed), int(stream)] + [int(i) for i in idx]
    return int(np.random.SeedSequence(entropy).generate_state(1)[0])

def planning_alpha(params, plan_alpha, plan_alpha_decay, episode):
    """Step size for the cousins' planning backups at this episode."""
    if plan_alpha is None:
        return params.learning_rate
    return float(plan_alpha) / (1.0 + float(plan_alpha_decay) * episode)

N_EVAL_ROLLOUTS = 10

def greedy_eval_reward(env, qtable, params, episode, n_rollouts=N_EVAL_ROLLOUTS,
                        max_eval_steps=200, track_info_keys=None):
    total = 0.0
    info_totals = {k: 0.0 for k in (track_info_keys or [])}
    total_steps = 0
    for k in range(n_rollouts):
        eval_state = env.reset(seed=derive_seed(params.seed, STREAM_EVAL, episode, k))[0]
        eval_done = False
        eval_step = 0
        rollout_reward = 0.0
        while not eval_done and eval_step < max_eval_steps:
            greedy_action = np.argmax(qtable[eval_state, :])
            eval_state, eval_r, eval_term, eval_trunc, info = env.step(greedy_action)
            rollout_reward += eval_r
            for key in info_totals:
                info_totals[key] += float(info.get(key, 0))
            eval_done = eval_term or eval_trunc
            eval_step += 1
            total_steps += 1
        total += rollout_reward
    info_rates = {k: (v / total_steps if total_steps > 0 else 0.0) for k, v in info_totals.items()}
    return total / n_rollouts, info_rates

class Qlearning:
    def __init__(self, learning_rate, gamma, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.reset_qtable()

    def update(self, state, action, reward, new_state):
        delta = (
            reward
            + self.gamma * np.max(self.qtable[new_state, :])
            - self.qtable[state, action]
        )
        q_update = self.qtable[state, action] + self.learning_rate * delta
        return q_update

    def reset_qtable(self):
        self.qtable = np.zeros((self.state_size, self.action_size))

class EpsilonGreedy:
    def __init__(self, epsilon, seed=None):
        self.epsilon = epsilon

        self.rng = np.random.default_rng(seed)

    def choose_action(self, action_space, state, qtable):
        if self.rng.random() < self.epsilon:
            action = int(self.rng.integers(action_space.n))
        else:
            max_ids = np.where(qtable[state, :] == max(qtable[state, :]))[0]
            action = int(self.rng.choice(max_ids))
        return action

def Q_learning(env, params, episodes, q_star=None, eval_every=1, track_info_keys=None,
               n_eval_rollouts=N_EVAL_ROLLOUTS):

    learner = Qlearning(
        learning_rate=params.learning_rate,
        gamma=params.gamma,
        state_size=params.state_size,
        action_size=params.action_size,
    )
    explorer = EpsilonGreedy(
        epsilon=params.epsilon,
        seed=derive_seed(params.seed, STREAM_EXPLORE),
    )

    env.action_space.seed(int(params.seed))
    visit_counts = np.zeros((params.state_size, params.action_size))

    state_mask = reachable_state_mask(env) if q_star is not None else None

    rolling_total_reward = 0.0
    rolling_reward_regret = 0.0
    last_exact_value = 0.0
    last_episode_reward_regret = 0.0

    history = {
        "steps_to_reward": [],
        "episode_reward": [],
        "cumulative_reward": [],
        "q_distance": [],
        "q_distance_inf": [],

        "q_distance_top5": [],

        "q_distance_top10": [],
        "policy_regret": [],
        "ape": [],
        "exact_value": []
    }
    for key in (track_info_keys or []):
        history[f"eval_{key}"] = []

    for episode in tqdm(
            range(episodes), desc=f" Episodes", leave=False
        ):
            state = env.reset(seed=derive_seed(params.seed, STREAM_TRAIN, episode))[0]
            step = 0
            done = False
            total_rewards = 0

            params.update(episode)
            explorer.epsilon = params.epsilon
            learner.learning_rate = params.learning_rate

            while not done:
                action = explorer.choose_action(
                    action_space=env.action_space, state=state, qtable=learner.qtable
                )

                new_state, reward, terminated, truncated, info = env.step(action)

                done = terminated or truncated

                visit_counts[state, action] += 1

                learner.qtable[state, action] = learner.update(
                    state, action, reward, new_state
                )

                step += 1

                state = new_state

            total_rewards, info_rates = greedy_eval_reward(env, learner.qtable, params, episode,
                                                            n_rollouts=n_eval_rollouts,
                                                            track_info_keys=track_info_keys)

            rolling_total_reward += total_rewards

            history["steps_to_reward"].append(step)
            history["episode_reward"].append(total_rewards)
            history["cumulative_reward"].append(rolling_total_reward)
            for key, rate in info_rates.items():
                history[f"eval_{key}"].append(rate)

            if q_star is not None:
                f_norm = q_error(learner.qtable, q_star, ord=2, mask=state_mask)
                f_norm_inf = q_error(learner.qtable, q_star, ord=np.inf, mask=state_mask)
                f_norm_top5 = q_error_topk(learner.qtable, q_star, k=5, mask=state_mask)
                f_norm_top10 = q_error_topk(learner.qtable, q_star, k=10, mask=state_mask)
                pi_actions = np.argmax(learner.qtable, axis=1)
                if episode % eval_every == 0 or episode == episodes - 1:
                    exact_value, episode_reward_regret = evaluate_greedy_policy(q_star, env.reset(seed=derive_seed(params.seed, STREAM_START, episode))[0], pi_actions, env.unwrapped.P, params.gamma)
                    last_exact_value, last_episode_reward_regret = exact_value, episode_reward_regret
                else:
                    exact_value, episode_reward_regret = last_exact_value, last_episode_reward_regret
                rolling_reward_regret += episode_reward_regret

                history["q_distance"].append(f_norm)
                history["q_distance_inf"].append(f_norm_inf)
                history["q_distance_top5"].append(f_norm_top5)
                history["q_distance_top10"].append(f_norm_top10)
                history["policy_regret"].append(rolling_reward_regret)
                history["ape"].append(average_policy_error(q_star, pi_actions, mask=state_mask))
                history["exact_value"].append(exact_value)

    history["final_diag"] = dict(ens=learner.qtable.copy(), members={"learner": learner.qtable.copy()}, visits=visit_counts)
    return history

def MEMQ(env, params, episodes,
         buffer_update_rate,k_vals, beta, u = 0.7, steps =1000,
         q_star=None, initial_model_steps=None, eval_every=1, track_info_keys=None,
         q_ref_mode="ens_prev", exploration_mode="epsilon_greedy", weighting_mode="agreement",
         n_eval_rollouts=N_EVAL_ROLLOUTS,
         plan_sampling="uniform", plan_alpha=0.05, plan_alpha_decay=0.0):
    """plan_sampling / plan_alpha: how the cousins' planning backups are sampled and their step size (models.M_based_single)."""

    learner = Qlearning(
        learning_rate=params.learning_rate,
        gamma=params.gamma,
        state_size=params.state_size,
        action_size=params.action_size,
    )
    explorer = EpsilonGreedy(
        epsilon=params.epsilon,
        seed=derive_seed(params.seed, STREAM_EXPLORE),
    )

    env.action_space.seed(int(params.seed))
    visit_counts = np.zeros((params.state_size, params.action_size))

    state_mask = reachable_state_mask(env) if q_star is not None else None

    rolling_total_reward = 0.0
    rolling_reward_regret = 0.0
    last_exact_value = 0.0
    last_episode_reward_regret = 0.0

    experience_buffer = deque(maxlen=100*episodes)
    cousin_Qtables = {k: np.zeros((params.state_size, params.action_size)) for k in k_vals}

    history = {
        "steps_to_reward": [],
        "episode_reward": [],
        "cumulative_reward": [],
        "q_distance": [],
        "q_distance_inf": [],

        "q_distance_top5": [],

        "q_distance_top10": [],
        "policy_regret": [],
        "ape": [],
        "exact_value": [],
        "weights" : []
    }
    for key in (track_info_keys or []):
        history[f"eval_{key}"] = []

    if initial_model_steps is None:
        initial_model_steps = int(round(156.25 * params.state_size * params.action_size))
    P, R, T_map = estimate_initial_model(env, total_steps=initial_model_steps, seed=int(params.seed))

    ens_prev = None
    head_rng = np.random.default_rng(derive_seed(params.seed, STREAM_HEAD))

    for episode in tqdm(
            range(episodes), desc=f" Episodes", leave=False
        ):
            state =  env.reset(seed=derive_seed(params.seed, STREAM_TRAIN, episode))[0]
            step = 0
            done = False
            total_rewards = 0

            params.update(episode)
            explorer.epsilon = params.epsilon
            learner.learning_rate = params.learning_rate

            if exploration_mode == "posterior_sampling":
                head_pool = [learner.qtable] + [cousin_Qtables[j] for j in k_vals]
                active_qtable = head_pool[head_rng.integers(len(head_pool))]
            elif exploration_mode == "epsilon_greedy":
                active_qtable = learner.qtable
            else:
                raise ValueError(f"exploration_mode must be 'epsilon_greedy' or 'posterior_sampling', got {exploration_mode!r}")

            while not done:
                action = explorer.choose_action(
                    action_space=env.action_space, state=state, qtable=active_qtable
                )

                new_state, reward, terminated, truncated, info = env.step(action)

                done = terminated or truncated

                visit_counts[state, action] += 1

                learner.qtable[state, action] = learner.update(
                    state, action, reward, new_state
                )

                step += 1

                experience_buffer.append((state, action, new_state, reward, terminated))

                state = new_state

            if episode % buffer_update_rate == 0:
                 P, R, T_map = update_model_from_buffer(experience_buffer, P , R, T_map)

                 experience_buffer.clear()

            for j in k_vals:
                P_k, R_k = make_static_memq_model(P, R, j)
                cousin_seed = derive_seed(params.seed, STREAM_COUSIN, episode, j)
                cousin_Qtables[j] = M_based_single(P_k, R_k, T_map, cousin_Qtables[j], alpha=planning_alpha(params, plan_alpha, plan_alpha_decay, episode), gamma=params.gamma, steps=steps, epsilon=0.1, seed=cousin_seed, sampling=plan_sampling)

            Q_ens, w_ens = ensemble(ens_prev, learner.qtable, cousin_Qtables, k_vals, beta, u=u, q_ref_mode=q_ref_mode, weighting_mode=weighting_mode,
                                     P_hat=P, R_hat=R, T_hat=T_map, gamma=params.gamma)

            ens_prev = Q_ens

            total_rewards, info_rates = greedy_eval_reward(env, Q_ens, params, episode,
                                                            n_rollouts=n_eval_rollouts,
                                                            track_info_keys=track_info_keys)

            rolling_total_reward += total_rewards

            history["steps_to_reward"].append(step)
            history["episode_reward"].append(total_rewards)
            history["cumulative_reward"].append(rolling_total_reward)
            history["weights"].append(w_ens)
            for key, rate in info_rates.items():
                history[f"eval_{key}"].append(rate)

            if q_star is not None:
                f_norm = q_error(Q_ens, q_star, ord=2, mask=state_mask)
                f_norm_inf = q_error(Q_ens, q_star, ord=np.inf, mask=state_mask)
                f_norm_top5 = q_error_topk(Q_ens, q_star, k=5, mask=state_mask)
                f_norm_top10 = q_error_topk(Q_ens, q_star, k=10, mask=state_mask)
                pi_actions = np.argmax(Q_ens, axis=1)
                if episode % eval_every == 0 or episode == episodes - 1:
                    exact_value, episode_reward_regret = evaluate_greedy_policy(q_star, env.reset(seed=derive_seed(params.seed, STREAM_START, episode))[0], pi_actions, env.unwrapped.P, params.gamma)
                    last_exact_value, last_episode_reward_regret = exact_value, episode_reward_regret
                else:
                    exact_value, episode_reward_regret = last_exact_value, last_episode_reward_regret
                rolling_reward_regret += episode_reward_regret

                history["q_distance"].append(f_norm)
                history["q_distance_inf"].append(f_norm_inf)
                history["q_distance_top5"].append(f_norm_top5)
                history["q_distance_top10"].append(f_norm_top10)
                history["policy_regret"].append(rolling_reward_regret)
                history["ape"].append(average_policy_error(q_star, pi_actions, mask=state_mask))
                history["exact_value"].append(exact_value)

    history["final_diag"] = dict(ens=Q_ens.copy(), members={"learner": learner.qtable.copy(), **{f"cousin_k{int(j)}": cousin_Qtables[j].copy() for j in k_vals}}, visits=visit_counts)
    return history

def FedSynQ(env, params, episodes,
            buffer_update_rate, k_vals, tau,
            steps=1000,
            q_star=None, initial_model_steps=None, eval_every=1, track_info_keys=None,
            n_eval_rollouts=N_EVAL_ROLLOUTS,
            plan_sampling="uniform", plan_alpha=0.05, plan_alpha_decay=0.0):
    """Federated Synchronous Q-learning (FedSynQ), Algorithm 1 of Woo, Joshi & Chi, JMLR 26 (2025), "The Blessing of Heterogeneity in Federated Q-Learning: Linear Speedup and Beyond"."""

    K = max(1, int(len(k_vals)))

    learner = Qlearning(
        learning_rate=params.learning_rate,
        gamma=params.gamma,
        state_size=params.state_size,
        action_size=params.action_size,
    )
    explorer = EpsilonGreedy(
        epsilon=params.epsilon,
        seed=derive_seed(params.seed, STREAM_EXPLORE),
    )

    env.action_space.seed(int(params.seed))
    visit_counts = np.zeros((params.state_size, params.action_size))

    state_mask = reachable_state_mask(env) if q_star is not None else None

    rolling_total_reward = 0.0
    rolling_reward_regret = 0.0
    last_exact_value = 0.0
    last_episode_reward_regret = 0.0

    tau = max(1, int(tau))

    experience_buffer = deque(maxlen=100*episodes)

    local_Qtables = [np.zeros((params.state_size, params.action_size)) for _ in range(K)]

    history = {
        "steps_to_reward": [],
        "episode_reward": [],
        "cumulative_reward": [],
        "q_distance": [],
        "q_distance_inf": [],

        "q_distance_top5": [],

        "q_distance_top10": [],
        "policy_regret": [],
        "ape": [],
        "exact_value": []
    }
    for key in (track_info_keys or []):
        history[f"eval_{key}"] = []

    if initial_model_steps is None:
        initial_model_steps = int(round(156.25 * params.state_size * params.action_size))
    P, R, T_map = estimate_initial_model(env, total_steps=initial_model_steps, seed=int(params.seed))

    for episode in tqdm(
            range(episodes), desc=f" Episodes", leave=False
        ):
            state = env.reset(seed=derive_seed(params.seed, STREAM_TRAIN, episode))[0]
            step = 0
            done = False

            params.update(episode)
            explorer.epsilon = params.epsilon
            learner.learning_rate = params.learning_rate

            while not done:
                action = explorer.choose_action(
                    action_space=env.action_space, state=state, qtable=learner.qtable
                )

                new_state, reward, terminated, truncated, info = env.step(action)

                done = terminated or truncated

                visit_counts[state, action] += 1

                learner.qtable[state, action] = learner.update(
                    state, action, reward, new_state
                )

                step += 1

                experience_buffer.append((state, action, new_state, reward, terminated))

                state = new_state

            if episode % buffer_update_rate == 0:
                 P, R, T_map = update_model_from_buffer(experience_buffer, P, R, T_map)
                 experience_buffer.clear()

            for i in range(K):
                agent_seed = derive_seed(params.seed, STREAM_AGENT, episode, i)
                local_Qtables[i] = M_based_single(
                    P, R, T_map, local_Qtables[i],
                    alpha=planning_alpha(params, plan_alpha, plan_alpha_decay, episode),
                    gamma=params.gamma, steps=steps, epsilon=0.1,
                    seed=agent_seed, sampling=plan_sampling,
                )

            if (episode + 1) % tau == 0:
                avg_Q = np.mean(local_Qtables, axis=0)
                for i in range(K):
                    local_Qtables[i] = avg_Q.copy()

            Q_ens = np.mean(local_Qtables, axis=0)

            total_rewards, info_rates = greedy_eval_reward(env, Q_ens, params, episode,
                                                            n_rollouts=n_eval_rollouts,
                                                            track_info_keys=track_info_keys)

            rolling_total_reward += total_rewards

            history["steps_to_reward"].append(step)
            history["episode_reward"].append(total_rewards)
            history["cumulative_reward"].append(rolling_total_reward)
            for key, rate in info_rates.items():
                history[f"eval_{key}"].append(rate)

            if q_star is not None:
                f_norm = q_error(Q_ens, q_star, ord=2, mask=state_mask)
                f_norm_inf = q_error(Q_ens, q_star, ord=np.inf, mask=state_mask)
                f_norm_top5 = q_error_topk(Q_ens, q_star, k=5, mask=state_mask)
                f_norm_top10 = q_error_topk(Q_ens, q_star, k=10, mask=state_mask)
                pi_actions = np.argmax(Q_ens, axis=1)
                if episode % eval_every == 0 or episode == episodes - 1:
                    exact_value, episode_reward_regret = evaluate_greedy_policy(q_star, env.reset(seed=derive_seed(params.seed, STREAM_START, episode))[0], pi_actions, env.unwrapped.P, params.gamma)
                    last_exact_value, last_episode_reward_regret = exact_value, episode_reward_regret
                else:
                    exact_value, episode_reward_regret = last_exact_value, last_episode_reward_regret
                rolling_reward_regret += episode_reward_regret

                history["q_distance"].append(f_norm)
                history["q_distance_inf"].append(f_norm_inf)
                history["q_distance_top5"].append(f_norm_top5)
                history["q_distance_top10"].append(f_norm_top10)
                history["policy_regret"].append(rolling_reward_regret)
                history["ape"].append(average_policy_error(q_star, pi_actions, mask=state_mask))
                history["exact_value"].append(exact_value)

    history["final_diag"] = dict(ens=Q_ens.copy(), members={f"agent_{i}": local_Qtables[i].copy() for i in range(K)}, visits=visit_counts)
    return history

def MEPI(env, params, episodes,
         buffer_update_rate, j_vals, beta, u=0.8, steps=1000,
         tau=1.0,
         q_star=None, initial_model_steps=None, eval_every=1, track_info_keys=None,
         q_ref_mode="ens_prev", exploration_mode="epsilon_greedy", weighting_mode="agreement",
         n_eval_rollouts=N_EVAL_ROLLOUTS,
         cousin_model="jstep", policy_tau=0.02,
         plan_sampling="uniform", plan_alpha=0.05, plan_alpha_decay=0.0,
         policy_source="ensemble"):
    """cousin_model selects how the policy-induced cousin of degree j is built: "jstep" (default) -- models.make_jstep_policy_model: the paper's composed kernel P^k_t = P(.|s,a) P_pi^(k-1) (take a, then follow the ensemble policy for k-1 steps), with the reward accumulated over those k steps and discount gamma^k; uses `policy_tau`."""
    if cousin_model not in ("elementwise", "jstep", "eq3"):
        raise ValueError(f"cousin_model must be 'elementwise', 'jstep' or 'eq3', got {cousin_model!r}")

    learner = Qlearning(
        learning_rate=params.learning_rate,
        gamma=params.gamma,
        state_size=params.state_size,
        action_size=params.action_size,
    )
    explorer = EpsilonGreedy(
        epsilon=params.epsilon,
        seed=derive_seed(params.seed, STREAM_EXPLORE),
    )

    env.action_space.seed(int(params.seed))
    visit_counts = np.zeros((params.state_size, params.action_size))

    state_mask = reachable_state_mask(env) if q_star is not None else None

    rolling_total_reward = 0.0
    rolling_reward_regret = 0.0
    last_exact_value = 0.0
    last_episode_reward_regret = 0.0

    experience_buffer = deque(maxlen=100*episodes)
    cousin_keys = [("induced", j) for j in j_vals]
    cousin_Qtables = {key: np.zeros((params.state_size, params.action_size)) for key in cousin_keys}

    history = {
        "steps_to_reward": [],
        "episode_reward": [],
        "cumulative_reward": [],
        "q_distance": [],
        "q_distance_inf": [],

        "q_distance_top5": [],

        "q_distance_top10": [],
        "policy_regret": [],
        "ape": [],
        "exact_value": [],
        "weights" : []
    }
    for key in (track_info_keys or []):
        history[f"eval_{key}"] = []

    if initial_model_steps is None:
        initial_model_steps = int(round(156.25 * params.state_size * params.action_size))

    P, R, T_map = estimate_initial_model(env, total_steps=initial_model_steps, seed=int(params.seed))

    ens_prev = None
    head_rng = np.random.default_rng(derive_seed(params.seed, STREAM_HEAD))

    for episode in tqdm(
            range(episodes), desc=f" Episodes", leave=False
        ):
            state =  env.reset(seed=derive_seed(params.seed, STREAM_TRAIN, episode))[0]
            step = 0
            done = False
            total_rewards = 0

            params.update(episode)
            explorer.epsilon = params.epsilon
            learner.learning_rate = params.learning_rate

            if exploration_mode == "posterior_sampling":
                head_pool = [learner.qtable] + [cousin_Qtables[key] for key in cousin_keys]
                active_qtable = head_pool[head_rng.integers(len(head_pool))]
            elif exploration_mode == "epsilon_greedy":
                active_qtable = learner.qtable
            else:
                raise ValueError(f"exploration_mode must be 'epsilon_greedy' or 'posterior_sampling', got {exploration_mode!r}")

            while not done:
                action = explorer.choose_action(
                    action_space=env.action_space, state=state, qtable=active_qtable
                )

                new_state, reward, terminated, truncated, info = env.step(action)

                done = terminated or truncated

                visit_counts[state, action] += 1

                learner.qtable[state, action] = learner.update(
                    state, action, reward, new_state
                )

                step += 1

                experience_buffer.append((state, action, new_state, reward, terminated))

                state = new_state

            if episode % buffer_update_rate == 0:
                 P, R, T_map = update_model_from_buffer(experience_buffer, P , R, T_map)

                 experience_buffer.clear()

            if policy_source == "learner" or ens_prev is None:
                current_ens = learner.qtable
            elif policy_source == "ensemble":
                current_ens = ens_prev
            else:
                raise ValueError(f"policy_source must be 'ensemble' or 'learner', got {policy_source!r}")

            for j in j_vals:
                if cousin_model in ("jstep", "eq3"):
                    P_j, R_j, gamma_j = make_jstep_policy_model(P, R, T_map, current_ens, j, params.gamma, tau=policy_tau,
                                                                kstep_reward=(cousin_model == "jstep"))
                else:
                    P_j, R_j, gamma_j = make_dynamic_mepi_model(P, current_ens, j, tau=tau), R, params.gamma
                cousin_seed = derive_seed(params.seed, STREAM_COUSIN, episode, j)
                key = ("induced", j)
                cousin_Qtables[key] = M_based_single(P_j, R_j, T_map, cousin_Qtables[key], alpha=planning_alpha(params, plan_alpha, plan_alpha_decay, episode), gamma=gamma_j, steps=steps, epsilon=0.1, seed=cousin_seed, sampling=plan_sampling)

            Q_ens, w_ens = ensemble(ens_prev, learner.qtable, cousin_Qtables, cousin_keys, beta, u=u, q_ref_mode=q_ref_mode, weighting_mode=weighting_mode,
                                     P_hat=P, R_hat=R, T_hat=T_map, gamma=params.gamma)

            ens_prev = Q_ens

            total_rewards, info_rates = greedy_eval_reward(env, Q_ens, params, episode,
                                                            n_rollouts=n_eval_rollouts,
                                                            track_info_keys=track_info_keys)

            rolling_total_reward += total_rewards

            history["steps_to_reward"].append(step)
            history["episode_reward"].append(total_rewards)
            history["cumulative_reward"].append(rolling_total_reward)
            history["weights"].append(w_ens)
            for key, rate in info_rates.items():
                history[f"eval_{key}"].append(rate)

            if q_star is not None:
                f_norm = q_error(Q_ens, q_star, ord=2, mask=state_mask)
                f_norm_inf = q_error(Q_ens, q_star, ord=np.inf, mask=state_mask)
                f_norm_top5 = q_error_topk(Q_ens, q_star, k=5, mask=state_mask)
                f_norm_top10 = q_error_topk(Q_ens, q_star, k=10, mask=state_mask)
                pi_actions = np.argmax(Q_ens, axis=1)
                if episode % eval_every == 0 or episode == episodes - 1:
                    exact_value, episode_reward_regret = evaluate_greedy_policy(q_star, env.reset(seed=derive_seed(params.seed, STREAM_START, episode))[0], pi_actions, env.unwrapped.P, params.gamma)
                    last_exact_value, last_episode_reward_regret = exact_value, episode_reward_regret
                else:
                    exact_value, episode_reward_regret = last_exact_value, last_episode_reward_regret
                rolling_reward_regret += episode_reward_regret

                history["q_distance"].append(f_norm)
                history["q_distance_inf"].append(f_norm_inf)
                history["q_distance_top5"].append(f_norm_top5)
                history["q_distance_top10"].append(f_norm_top10)
                history["policy_regret"].append(rolling_reward_regret)
                history["ape"].append(average_policy_error(q_star, pi_actions, mask=state_mask))
                history["exact_value"].append(exact_value)

    history["final_diag"] = dict(ens=Q_ens.copy(), members={"learner": learner.qtable.copy(), **{f"cousin_j{int(key[1])}": cousin_Qtables[key].copy() for key in cousin_keys}}, visits=visit_counts)
    return history

def FedSynQ_distributed(env, params, episodes,
                         k_vals, tau,
                         q_star=None, eval_every=1, track_info_keys=None,
                         n_eval_rollouts=N_EVAL_ROLLOUTS):
    """K parallel independent Q-learning agents, each on its own trajectory from the real Gym environment, with Q-tables averaged every tau episodes."""
    K = max(1, int(len(k_vals)))

    agents = [
        Qlearning(
            learning_rate=params.learning_rate,
            gamma=params.gamma,
            state_size=params.state_size,
            action_size=params.action_size,
        ) for _ in range(K)
    ]

    explorer = EpsilonGreedy(epsilon=params.epsilon,
                             seed=derive_seed(params.seed, STREAM_EXPLORE))
    env.action_space.seed(int(params.seed))
    visit_counts = np.zeros((params.state_size, params.action_size))

    state_mask = reachable_state_mask(env) if q_star is not None else None

    tau = max(1, int(tau))

    rolling_total_reward = 0.0
    rolling_reward_regret = 0.0
    last_exact_value = 0.0
    last_episode_reward_regret = 0.0

    history = {
        "steps_to_reward": [],
        "episode_reward": [],
        "cumulative_reward": [],
        "q_distance": [],
        "q_distance_inf": [],
        "q_distance_top5": [],
        "q_distance_top10": [],
        "policy_regret": [],
        "ape": [],
        "exact_value": [],
    }
    for key in (track_info_keys or []):
        history[f"eval_{key}"] = []

    for episode in tqdm(
            range(episodes), desc=f" Episodes", leave=False
        ):
            params.update(episode)
            explorer.epsilon = params.epsilon
            for agent in agents:
                agent.learning_rate = params.learning_rate

            steps_this_ep = 0

            for i, agent in enumerate(agents):
                state = env.reset(seed=derive_seed(params.seed, STREAM_AGENT, i, episode))[0]
                done = False
                while not done:
                    action = explorer.choose_action(
                        action_space=env.action_space, state=state, qtable=agent.qtable
                    )
                    new_state, reward, terminated, truncated, _ = env.step(action)
                    done = terminated or truncated
                    visit_counts[state, action] += 1
                    agent.qtable[state, action] = agent.update(
                        state, action, reward, new_state
                    )
                    steps_this_ep += 1
                    state = new_state

            if (episode + 1) % tau == 0:
                avg_Q = np.mean([a.qtable for a in agents], axis=0)
                for agent in agents:
                    agent.qtable = avg_Q.copy()

            Q_ens = np.mean([a.qtable for a in agents], axis=0)

            total_rewards, info_rates = greedy_eval_reward(
                env, Q_ens, params, episode,
                n_rollouts=n_eval_rollouts,
                track_info_keys=track_info_keys
            )

            rolling_total_reward += total_rewards

            history["steps_to_reward"].append(steps_this_ep // K)
            history["episode_reward"].append(total_rewards)
            history["cumulative_reward"].append(rolling_total_reward)
            for key, rate in info_rates.items():
                history[f"eval_{key}"].append(rate)

            if q_star is not None:
                f_norm = q_error(Q_ens, q_star, ord=2, mask=state_mask)
                f_norm_inf = q_error(Q_ens, q_star, ord=np.inf, mask=state_mask)
                f_norm_top5 = q_error_topk(Q_ens, q_star, k=5, mask=state_mask)
                f_norm_top10 = q_error_topk(Q_ens, q_star, k=10, mask=state_mask)
                pi_actions = np.argmax(Q_ens, axis=1)
                if episode % eval_every == 0 or episode == episodes - 1:
                    exact_value, episode_reward_regret = evaluate_greedy_policy(
                        q_star, env.reset(seed=derive_seed(params.seed, STREAM_START, episode))[0],
                        pi_actions, env.unwrapped.P, params.gamma
                    )
                    last_exact_value, last_episode_reward_regret = exact_value, episode_reward_regret
                else:
                    exact_value, episode_reward_regret = last_exact_value, last_episode_reward_regret
                rolling_reward_regret += episode_reward_regret

                history["q_distance"].append(f_norm)
                history["q_distance_inf"].append(f_norm_inf)
                history["q_distance_top5"].append(f_norm_top5)
                history["q_distance_top10"].append(f_norm_top10)
                history["policy_regret"].append(rolling_reward_regret)
                history["ape"].append(average_policy_error(q_star, pi_actions, mask=state_mask))
                history["exact_value"].append(exact_value)

    history["final_diag"] = dict(ens=Q_ens.copy(), members={f"agent_{i}": a.qtable.copy() for i, a in enumerate(agents)}, visits=visit_counts)
    return history

def FedSynQ_shared(env, params, episodes,
                    k_vals, tau,
                    q_star=None, eval_every=1, track_info_keys=None,
                    n_eval_rollouts=N_EVAL_ROLLOUTS,
                    buffer_update_rate=25, steps=500,
                    initial_model_steps=None,
                    plan_sampling="uniform", plan_alpha=0.05, plan_alpha_decay=0.0):
    """FedSynQ for single-environment experiments -- now a thin alias for `FedSynQ`, the paper-faithful Algorithm 1 port (Woo, Joshi & Chi, JMLR 26, 2025)."""
    return FedSynQ(
        env=env, params=params, episodes=episodes,
        buffer_update_rate=buffer_update_rate,
        k_vals=k_vals, tau=tau, steps=steps,
        q_star=q_star, initial_model_steps=initial_model_steps,
        eval_every=eval_every, track_info_keys=track_info_keys,
        n_eval_rollouts=n_eval_rollouts,
        plan_sampling=plan_sampling, plan_alpha=plan_alpha,
        plan_alpha_decay=plan_alpha_decay,
    )

def FedSynQ_shared_roundrobin(env, params, episodes,
                               k_vals, tau,
                               q_star=None, eval_every=1, track_info_keys=None,
                               n_eval_rollouts=N_EVAL_ROLLOUTS):
    """Round-robin K-agent Q-learning on a single real env with periodic averaging -- the former body of FedSynQ_shared, kept here for ablation."""
    K = max(1, int(len(k_vals)))

    agents = [
        Qlearning(
            learning_rate=params.learning_rate,
            gamma=params.gamma,
            state_size=params.state_size,
            action_size=params.action_size,
        ) for _ in range(K)
    ]

    explorers = [
        EpsilonGreedy(epsilon=params.epsilon,
                       seed=derive_seed(params.seed, STREAM_AGENT, k))
        for k in range(K)
    ]
    env.action_space.seed(int(params.seed))
    state_mask = reachable_state_mask(env) if q_star is not None else None

    tau = max(1, int(tau))

    rolling_total_reward = 0.0
    rolling_reward_regret = 0.0
    last_exact_value = 0.0
    last_episode_reward_regret = 0.0

    history = {
        "steps_to_reward": [],
        "episode_reward": [],
        "cumulative_reward": [],
        "q_distance": [],
        "q_distance_inf": [],
        "q_distance_top5": [],
        "q_distance_top10": [],
        "policy_regret": [],
        "ape": [],
        "exact_value": [],
    }
    for key in (track_info_keys or []):
        history[f"eval_{key}"] = []

    for episode in tqdm(
            range(episodes), desc=f" Episodes", leave=False
        ):
        params.update(episode)
        for agent, explorer in zip(agents, explorers):
            agent.learning_rate = params.learning_rate
            explorer.epsilon = params.epsilon

        k_active = episode % K
        agent = agents[k_active]
        explorer = explorers[k_active]

        state = env.reset(seed=derive_seed(params.seed, STREAM_TRAIN, episode))[0]
        step = 0
        done = False
        while not done:
            action = explorer.choose_action(
                action_space=env.action_space, state=state, qtable=agent.qtable
            )
            new_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            agent.qtable[state, action] = agent.update(
                state, action, reward, new_state
            )
            step += 1
            state = new_state

        if (episode + 1) % tau == 0:
            avg_Q = np.mean([a.qtable for a in agents], axis=0)
            for a in agents:
                a.qtable = avg_Q.copy()

        Q_ens = np.mean([a.qtable for a in agents], axis=0)

        total_rewards, info_rates = greedy_eval_reward(
            env, Q_ens, params, episode,
            n_rollouts=n_eval_rollouts,
            track_info_keys=track_info_keys
        )

        rolling_total_reward += total_rewards

        history["steps_to_reward"].append(step)
        history["episode_reward"].append(total_rewards)
        history["cumulative_reward"].append(rolling_total_reward)
        for key, rate in info_rates.items():
            history[f"eval_{key}"].append(rate)

        if q_star is not None:
            f_norm = q_error(Q_ens, q_star, ord=2, mask=state_mask)
            f_norm_inf = q_error(Q_ens, q_star, ord=np.inf, mask=state_mask)
            f_norm_top5 = q_error_topk(Q_ens, q_star, k=5, mask=state_mask)
            f_norm_top10 = q_error_topk(Q_ens, q_star, k=10, mask=state_mask)
            pi_actions = np.argmax(Q_ens, axis=1)
            if episode % eval_every == 0 or episode == episodes - 1:
                exact_value, episode_reward_regret = evaluate_greedy_policy(
                    q_star, env.reset(seed=derive_seed(params.seed, STREAM_START, episode))[0],
                    pi_actions, env.unwrapped.P, params.gamma
                )
                last_exact_value, last_episode_reward_regret = exact_value, episode_reward_regret
            else:
                exact_value, episode_reward_regret = last_exact_value, last_episode_reward_regret
            rolling_reward_regret += episode_reward_regret

            history["q_distance"].append(f_norm)
            history["q_distance_inf"].append(f_norm_inf)
            history["q_distance_top5"].append(f_norm_top5)
            history["q_distance_top10"].append(f_norm_top10)
            history["policy_regret"].append(rolling_reward_regret)
            history["ape"].append(average_policy_error(q_star, pi_actions, mask=state_mask))
            history["exact_value"].append(exact_value)

    return history

def MEMQ_iid(env, params, episodes,
              buffer_update_rate, k_vals, beta, u=0.7, steps=1000,
              q_star=None, initial_model_steps=None, eval_every=1, track_info_keys=None,
              q_ref_mode="ens_prev", exploration_mode="epsilon_greedy", weighting_mode="equal",
              n_eval_rollouts=N_EVAL_ROLLOUTS,
              plan_sampling="uniform", plan_alpha=0.05, plan_alpha_decay=0.0):
    """MEMQ with IID replicated cousins."""
    learner = Qlearning(
        learning_rate=params.learning_rate,
        gamma=params.gamma,
        state_size=params.state_size,
        action_size=params.action_size,
    )
    explorer = EpsilonGreedy(epsilon=params.epsilon,
                             seed=derive_seed(params.seed, STREAM_EXPLORE))

    env.action_space.seed(int(params.seed))
    visit_counts = np.zeros((params.state_size, params.action_size))

    state_mask = reachable_state_mask(env) if q_star is not None else None

    rolling_total_reward = 0.0
    rolling_reward_regret = 0.0
    last_exact_value = 0.0
    last_episode_reward_regret = 0.0

    experience_buffer = deque(maxlen=100 * episodes)

    cousin_keys = [(i, int(k)) for i, k in enumerate(k_vals)]
    cousin_Qtables = {key: np.zeros((params.state_size, params.action_size)) for key in cousin_keys}

    history = {
        "steps_to_reward": [],
        "episode_reward": [],
        "cumulative_reward": [],
        "q_distance": [],
        "q_distance_inf": [],
        "q_distance_top5": [],
        "q_distance_top10": [],
        "policy_regret": [],
        "ape": [],
        "exact_value": [],
        "weights": [],
    }
    for key in (track_info_keys or []):
        history[f"eval_{key}"] = []

    if initial_model_steps is None:
        initial_model_steps = int(round(156.25 * params.state_size * params.action_size))
    P, R, T_map = estimate_initial_model(env, total_steps=initial_model_steps, seed=int(params.seed))

    ens_prev = None
    head_rng = np.random.default_rng(derive_seed(params.seed, STREAM_HEAD))

    for episode in tqdm(
            range(episodes), desc=f" Episodes", leave=False
        ):
            state = env.reset(seed=derive_seed(params.seed, STREAM_TRAIN, episode))[0]
            step = 0
            done = False

            params.update(episode)
            explorer.epsilon = params.epsilon
            learner.learning_rate = params.learning_rate

            if exploration_mode == "posterior_sampling":
                head_pool = [learner.qtable] + [cousin_Qtables[key] for key in cousin_keys]
                active_qtable = head_pool[head_rng.integers(len(head_pool))]
            elif exploration_mode == "epsilon_greedy":
                active_qtable = learner.qtable
            else:
                raise ValueError(f"exploration_mode must be 'epsilon_greedy' or 'posterior_sampling', got {exploration_mode!r}")

            while not done:
                action = explorer.choose_action(
                    action_space=env.action_space, state=state, qtable=active_qtable
                )
                new_state, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                visit_counts[state, action] += 1
                learner.qtable[state, action] = learner.update(
                    state, action, reward, new_state
                )
                step += 1
                experience_buffer.append((state, action, new_state, reward, terminated))
                state = new_state

            if episode % buffer_update_rate == 0:
                 P, R, T_map = update_model_from_buffer(experience_buffer, P, R, T_map)
                 experience_buffer.clear()

            for i, k in cousin_keys:
                P_k, R_k = make_static_memq_model(P, R, k)
                cousin_seed = derive_seed(params.seed, STREAM_COUSIN, episode, k, i + 1)
                key = (i, k)
                cousin_Qtables[key] = M_based_single(
                    P_k, R_k, T_map, cousin_Qtables[key],
                    alpha=planning_alpha(params, plan_alpha, plan_alpha_decay, episode),
                    gamma=params.gamma, steps=steps,
                    epsilon=0.1, seed=cousin_seed, sampling=plan_sampling,
                )

            Q_ens, w_ens = ensemble(ens_prev, learner.qtable, cousin_Qtables, cousin_keys,
                                     beta, u=u, q_ref_mode=q_ref_mode,
                                     weighting_mode=weighting_mode,
                                     P_hat=P, R_hat=R, T_hat=T_map, gamma=params.gamma)
            ens_prev = Q_ens

            total_rewards, info_rates = greedy_eval_reward(
                env, Q_ens, params, episode,
                n_rollouts=n_eval_rollouts,
                track_info_keys=track_info_keys,
            )

            rolling_total_reward += total_rewards

            history["steps_to_reward"].append(step)
            history["episode_reward"].append(total_rewards)
            history["cumulative_reward"].append(rolling_total_reward)
            history["weights"].append(w_ens)
            for key, rate in info_rates.items():
                history[f"eval_{key}"].append(rate)

            if q_star is not None:
                f_norm = q_error(Q_ens, q_star, ord=2, mask=state_mask)
                f_norm_inf = q_error(Q_ens, q_star, ord=np.inf, mask=state_mask)
                f_norm_top5 = q_error_topk(Q_ens, q_star, k=5, mask=state_mask)
                f_norm_top10 = q_error_topk(Q_ens, q_star, k=10, mask=state_mask)
                pi_actions = np.argmax(Q_ens, axis=1)
                if episode % eval_every == 0 or episode == episodes - 1:
                    exact_value, episode_reward_regret = evaluate_greedy_policy(
                        q_star, env.reset(seed=derive_seed(params.seed, STREAM_START, episode))[0],
                        pi_actions, env.unwrapped.P, params.gamma
                    )
                    last_exact_value, last_episode_reward_regret = exact_value, episode_reward_regret
                else:
                    exact_value, episode_reward_regret = last_exact_value, last_episode_reward_regret
                rolling_reward_regret += episode_reward_regret

                history["q_distance"].append(f_norm)
                history["q_distance_inf"].append(f_norm_inf)
                history["q_distance_top5"].append(f_norm_top5)
                history["q_distance_top10"].append(f_norm_top10)
                history["policy_regret"].append(rolling_reward_regret)
                history["ape"].append(average_policy_error(q_star, pi_actions, mask=state_mask))
                history["exact_value"].append(exact_value)

    history["final_diag"] = dict(ens=Q_ens.copy(), members={"learner": learner.qtable.copy(), **{f"cousin_{i}_k{k}": cousin_Qtables[(i, k)].copy() for i, k in cousin_keys}}, visits=visit_counts)
    return history
