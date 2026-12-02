#!/usr/bin/env python3
# ============================================================
# FILE: scripts/ucb_clusters.py   (UCB stateless, possible discount factor, CLUSTERED ROUTES ONLY)
#
# ============================================================

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(_HERE)
repo_root = os.path.abspath(os.path.join(_HERE, '..'))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import argparse
import ast
import json
import logging
import random

import numpy as np
import pandas as pd
import torch

from routerl import TrafficEnvironment
from tqdm import tqdm

from baseline_models import BaseLearningModel
from utils import add_model_snapshot_argument
from utils import clear_SUMO_files
from utils import model_snapshot_path
from utils import print_agent_counts
from utils import run_metrics_analysis
from utils import script_path_for_config
from utils import should_save_model_snapshot

from clustered_routes import (
    AVMaskWrapper,
    ClusteredRoutesLoader,
    resolve_route_set,
    validate_clustered_route_set,
)


# ---------------------------------------------------------------------------
# Stateless (possibly Discounted) UCB
# ---------------------------------------------------------------------------

class UCB(BaseLearningModel):
    def __init__(self, num_actions, t_min, t_max, alpha=1.0, beta=2.0, gamma=1.0):
        super().__init__()
        self.num_actions = int(num_actions)
        self.t_min = float(t_min)
        self.t_max = float(t_max)
        if self.t_max <= self.t_min:
            self.t_max = self.t_min + 1.0
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        if not (0.0 < self.gamma <= 1.0):
            raise ValueError(f"gamma must be in (0, 1], got {self.gamma}")


        self.counts = np.zeros(self.num_actions, dtype=np.float64)
        self.rewards = np.zeros(self.num_actions, dtype=np.float64)
        self.visited = np.zeros(self.num_actions, dtype=bool) 
        self.total_counts = 0.0

        self.pending = []
        self.last_action = None

    def _normalize(self, travel_time):
        value = (self.t_max - travel_time) / (self.t_max - self.t_min)
        return float(np.clip(value, 0.0, 1.0))

    def act(self, observation, action_mask=None):
        valid_actions = [
            a for a in range(self.num_actions)
            if action_mask is None or bool(action_mask[a])
        ]
        if len(valid_actions) == 0:
            self.last_action = 0
            return 0

        if self.alpha > 0:
            unvisited = [a for a in valid_actions if not self.visited[a]]
            if len(unvisited) > 0:
                action = int(np.random.choice(unvisited))
                self.last_action = action
                return action

        scores = np.full(self.num_actions, -np.inf)
        log_n = np.log(max(float(self.total_counts), 2.0))    
        for a in valid_actions:
            if not self.visited[a]:
                continue
            n_a = max(float(self.counts[a]), 1e-12)
            mean = self.rewards[a] / n_a
            bonus = self.alpha * np.sqrt(self.beta * log_n / n_a)
            scores[a] = mean + bonus

        if np.all(scores[valid_actions] == -np.inf):
            action = int(np.random.choice(valid_actions))
        else:
            best_score = np.max(scores[valid_actions])
            candidates = [a for a in valid_actions if scores[a] == best_score]
            action = int(np.random.choice(candidates))

        self.last_action = action
        return action

    def push(self, reward, action=None):
        a = action if action is not None else self.last_action
        if a is None:
            return
        travel_time = -float(reward)
        norm_reward = self._normalize(travel_time)
        self.pending.append((int(a), norm_reward))
        self.last_action = None

    def learn(self):
        # D-UCB: all arms forget at each observation
        for a, r in self.pending:
            if self.gamma < 1.0:
                self.counts *= self.gamma
                self.rewards *= self.gamma
            self.counts[a] += 1.0
            self.rewards[a] += r
            self.visited[a] = True
        self.total_counts = float(self.counts.sum())
        self.pending.clear()

    def state_dict(self):
        return {
            "counts": self.counts.copy(),
            "rewards": self.rewards.copy(),
            "visited": self.visited.copy(),
            "total_counts": float(self.total_counts),
            "alpha": float(self.alpha),
            "beta": float(self.beta),
            "gamma": float(self.gamma),
            "t_min": float(self.t_min),
            "t_max": float(self.t_max),
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def split_observation(observation):
    if isinstance(observation, dict):
        return (np.asarray(observation["observation"], dtype=np.float64),
                observation.get("action_mask"))
    return np.asarray(observation, dtype=np.float64), None


def warmup_collect_travel_times(env, n_episodes, num_actions, pbar=None):
    """Play n_episodes with random actions and return the observed travel times."""
    travel_times = []
    for _ in range(n_episodes):
        env.reset()
        for agent_id in env.agent_iter():
            observation, reward, termination, truncation, _ = env.last()
            if termination or truncation:
                travel_times.append(-float(reward))
                env.step(None)
            else:
                _, mask = split_observation(observation)
                if mask is None:
                    valid = np.arange(num_actions)
                else:
                    valid = np.flatnonzero(np.asarray(mask, dtype=bool))
                if len(valid) == 0:
                    valid = np.arange(num_actions)
                env.step(int(np.random.choice(valid)))
        if pbar is not None:
            pbar.update()
    return travel_times


def _safe_plot(env):
    env.plot_results()
    plt.close("all")


def _parse_bool(val):
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.lower() == "true"
    return bool(val)


# ---------------------------------------------------------------------------
# Main script 
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--id', type=str, required=True)
    parser.add_argument('--project', type=str, default=None)
    parser.add_argument('--env-conf', type=str, default="clusters")
    parser.add_argument('--task-conf', type=str, required=True)
    parser.add_argument('--alg-conf', type=str, required=True)
    parser.add_argument('--net', type=str, required=True)
    parser.add_argument('--env-seed', type=int, default=42)
    parser.add_argument('--torch-seed', type=int, default=42)
    parser.add_argument(
        '--route-set',
        type=str,
        default=None,
        help="Named route-set subdirectory. Uses the network default when omitted.",
    )
    parser.add_argument("--shuffle", action="store_true", default=False)
    parser.add_argument('--skip-metrics', action='store_true', default=False)
    add_model_snapshot_argument(parser)
    args = parser.parse_args()
    ALGORITHM = "ucb"
    exp_id = args.id
    alg_config = args.alg_conf
    env_config = args.env_conf
    task_config = args.task_conf
    network = args.net
    env_seed = args.env_seed
    torch_seed = args.torch_seed
    requested_route_set = args.route_set
    shuffle = args.shuffle
    save_model_every = args.save_model_every

    print("### STARTING EXPERIMENT ###")
    print(f"Algorithm: {ALGORITHM.upper()} clusters (stateless, discounted if gamma<1)")
    print(f"Experiment ID: {exp_id}")
    print(f"Network: {network}")
    print(f"Environment seed: {env_seed}")
    print(f"Algorithm config: {alg_config}")
    print(f"Environment config: {env_config}")
    print(f"Task config: {task_config}")
    print(f"Requested route set: {requested_route_set or 'network default'}")
    print(f"Shuffle: {shuffle}")
    print(f"Metrics will {'NOT ' if args.skip_metrics else ''}be computed after the experiment.\n")

    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    logging.getLogger("matplotlib").setLevel(logging.ERROR)
    torch.manual_seed(torch_seed)
    torch.cuda.manual_seed(torch_seed)
    torch.cuda.manual_seed_all(torch_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    random.seed(env_seed)
    np.random.seed(env_seed)

    device = (
        torch.device(0)
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    print("Device is: ", device)

    # Parameter setting
    params = dict()
    with open(f"../config/algo_config/{ALGORITHM}/{alg_config}.json") as f:
        alg_params = json.load(f)
    with open(f"../config/env_config/{env_config}.json") as f:
        env_params = json.load(f)
    with open(f"../config/task_config/{task_config}.json") as f:
        task_params = json.load(f)

    params.update(alg_params)
    params.update(env_params)
    params.update(task_params)
    params.pop("desc", None)
    del alg_params, env_params, task_params

    # parameter_sharing is not supported by the stateless UCB (like in ucb_arh.py)
    if _parse_bool(params.get("parameter_sharing", False)):
        print("[UCB] WARNING: parameter_sharing=True is not supported in stateless UCB. "
              "Forcing to False.")
    params["parameter_sharing"] = False
    parameter_sharing = False

    # Clustered routes mandatory for this script (ucb_clusters.py)
    if not _parse_bool(params.get("use_clustered_routes", False)):
        raise ValueError(
            "ucb_clusters.py only works with clustered routes: set "
            "use_clustered_routes=true in the env config (e.g. --env-conf clusters).")
    use_clustered_routes = True
    route_set = resolve_route_set(network, requested_route_set)
    print(f"Route set: {route_set}")

    # set params as variables in this script
    for key, value in params.items():
        globals()[key] = value


    observation_type = params.get(
        "observation_type",
        params.get("observations", "previous_agents_plus_start_time"),
    )

    # UCB hyperparameters
    ucb_alpha = float(params.get("ucb_alpha", 1.0))
    ucb_beta = float(params.get("ucb_beta", 2.0))
    gamma = float(params.get("gamma", 1.0))            
    update_every = int(params.get("update_every", 1))
    warmup_episodes = int(params.get("warmup_episodes", 5))
    manual_t_min = params.get("reward_t_min", None)
    manual_t_max = params.get("reward_t_max", None)
    use_manual_bounds = manual_t_min is not None and manual_t_max is not None

    if gamma >= 1.0:
        print("[UCB] Classic UCB gamma=1.0.")
    else:
        print(f"[UCB] Discounted UCB: gamma={gamma} "
              f"(effective memory ~ {1.0 / (1.0 - gamma):.0f} decisions).")

    custom_network_folder = f"../networks/{network}"
    phases = [1, human_learning_episodes + 1, int(training_eps) + human_learning_episodes + 1]
    phase_names = ["Human stabilization", "Mutation and AV learning", "Testing phase"]

    base_results_dir = os.environ.get("RESULTS_BASE_DIR", "../results")
    records_folder = os.path.join(base_results_dir, exp_id)
    plots_folder = os.path.join(records_folder, "plots")

    # Read origin-destinations
    od_file_path = os.path.join(custom_network_folder, f"od_{network}.txt")
    with open(od_file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    data = ast.literal_eval(content)
    origins = data['origins']
    destinations = data['destinations']

    # Copy agents.csv from custom_network_folder to records_folder
    agents_csv_path = os.path.join(custom_network_folder, "agents.csv")
    agents_df = pd.read_csv(agents_csv_path)
    num_agents = len(agents_df)
    simulation_timesteps = max(180, int(agents_df["start_time"].max()) + 1)
    if os.path.exists(agents_csv_path):
        os.makedirs(records_folder, exist_ok=True)
        new_agents_csv_path = os.path.join(records_folder, "agents.csv")
        with open(agents_csv_path, 'r', encoding='utf-8') as f:
            content = f.read()
        with open(new_agents_csv_path, 'w', encoding='utf-8') as f:
            f.write(content)

    num_machines = int(num_agents * ratio_machines)
    total_episodes = human_learning_episodes + training_eps + test_eps

    exp_config_path = os.path.join(records_folder, "exp_config.json")
    dump_config = params.copy()
    if args.project is not None:
        dump_config["project"] = args.project

    # Clustered routes : masks + paths
    route_set_dir = os.path.join(custom_network_folder, "clustered_routes", route_set)
    validate_clustered_route_set(network, route_set_dir)   # erreur explicite si absent/incomplet
    clustered_loader = ClusteredRoutesLoader(
        network,
        custom_network_folder,
        shuffle,
        env_seed,
        route_set_dir=route_set_dir,
    )
    number_of_paths = clustered_loader.get_number_of_paths()
    clustered_loader.export_paths_routes(records_folder, origins, destinations)
    action_masks = clustered_loader.create_masks(origins, destinations)
    if action_masks is None:
        raise RuntimeError("Clustered route set produced no action masks.")


    demand_ods = set(agents_df[["origin", "destination"]].itertuples(index=False, name=None))
    missing_masks = sorted(demand_ods.difference(action_masks))
    empty_masks = sorted(od_ for od_ in demand_ods if od_ in action_masks and not action_masks[od_].any())
    if missing_masks or empty_masks:
        raise ValueError(
            "Clustered route set does not cover the demand "
            f"(missing ODs: {missing_masks[:10]}, empty masks: {empty_masks[:10]})")
    dump_config["number_of_paths"] = number_of_paths

    # Dump exp config to records
    dump_config["network"] = network
    dump_config["env_seed"] = env_seed
    dump_config["torch_seed"] = torch_seed
    dump_config["route_set"] = route_set
    dump_config["env_config"] = env_config
    dump_config["task_config"] = task_config
    dump_config["alg_config"] = alg_config
    dump_config["script"] = script_path_for_config(__file__)
    dump_config["algorithm"] = ALGORITHM
    dump_config["num_agents"] = num_agents
    dump_config["num_machines"] = num_machines
    dump_config["use_clustered_routes"] = use_clustered_routes
    dump_config["use_action_masks"] = True
    dump_config["shuffle"] = shuffle
    dump_config["parameter_sharing"] = parameter_sharing
    dump_config["observation_type"] = observation_type
    dump_config["ucb_alpha"] = ucb_alpha
    dump_config["ucb_beta"] = ucb_beta
    dump_config["gamma"] = gamma
    dump_config["update_every"] = update_every
    dump_config["warmup_episodes"] = warmup_episodes
    if save_model_every is not None:
        dump_config["save_model_every"] = save_model_every

    with open(exp_config_path, 'w', encoding='utf-8') as f:
        json.dump(dump_config, f, indent=4)

    # Initialize the environment
    env = TrafficEnvironment(
        seed = env_seed,
        create_agents = False,
        create_paths = False,
        action_masks = action_masks,
        save_detectors_info = False,
        agent_parameters = {
            "new_machines_after_mutation": num_machines,
            "human_parameters" : {
                "model" : human_model,
                "alpha" : params.get("human_alpha", 0.2),
                "beta" : params.get("human_beta", 1.5),
                "beta_randomness" : params.get("human_beta_randomness", 0.1),
                "deterministic" : params.get("human_deterministic", False),
            },
            "machine_parameters" : {
                "behavior" : av_behavior,
                "observation_type" : observation_type
            }
        },
        environment_parameters = {
            "save_every" : save_every,
        },
        simulator_parameters = {
            "network_name" : network,
            "custom_network_folder" : custom_network_folder,
            "sumo_type" : "sumo",
            "simulation_timesteps" : simulation_timesteps
        },
        plotter_parameters = {
            "phases" : phases,
            "phase_names" : phase_names,
            "smooth_by" : smooth_by,
            "plot_choices" : plot_choices,
            "records_folder" : records_folder,
            "plots_folder" : plots_folder
        },
        path_generation_parameters = {
            "origins" : origins,
            "destinations" : destinations,
            "number_of_paths" : number_of_paths,
            "beta" : params.get("path_gen_beta", -1),
            "num_samples" : params.get("num_samples", 1),
            "visualize_paths" : False
        }
    )

    env.start()
    env.reset()
    print_agent_counts(env)


    ### Human learning phase ###
    pbar = tqdm(total=total_episodes, desc="Human learning")
    for episode in range(human_learning_episodes):
        env.step()
        pbar.update()


    # Mutation
    env.mutation(disable_human_learning = not should_humans_adapt, mutation_start_percentile = -1)
    print_agent_counts(env)

    # Wrap env to support clustered routes
    env = AVMaskWrapper(env, action_masks)

    machines = list(env.machine_agents)
    num_actions = machines[0].action_space_size

    # ---- Reward bounds (to normalize the reward in [0, 1]) ----
    if use_manual_bounds:
        reward_t_min = float(manual_t_min)
        reward_t_max = float(manual_t_max)
        print(f"[UCB] Manual reward bounds: t_min={reward_t_min:.2f}, t_max={reward_t_max:.2f}")
    elif warmup_episodes > 0:
        print(f"[UCB] Warm-up: {warmup_episodes} episode(s) with random actions "
              f"to calibrate reward bounds...")
        warmup_pbar = tqdm(total=warmup_episodes, desc="Warm-up (random)")
        warmup_times = warmup_collect_travel_times(
            env, warmup_episodes, num_actions, pbar=warmup_pbar)
        warmup_pbar.close()
        if not warmup_times:
            raise RuntimeError("[UCB] Warm-up produced no travel times.")
        times = np.asarray(warmup_times, dtype=np.float64)
        reward_t_min = float(np.percentile(times, 5))
        reward_t_max = float(np.percentile(times, 95))
        if reward_t_max - reward_t_min < 10.0:
            reward_t_max = reward_t_min + 10.0
        print(f"[UCB] Warm-up bounds (p5/p95 of {len(times)} obs): "
              f"t_min={reward_t_min:.2f}, t_max={reward_t_max:.2f}")
    else:
        raise ValueError(
            "No reward bounds: set reward_t_min/reward_t_max in the algo config "
            "or warmup_episodes > 0.")

    dump_config["reward_t_min"] = reward_t_min
    dump_config["reward_t_max"] = reward_t_max
    with open(exp_config_path, 'w', encoding='utf-8') as f:
        json.dump(dump_config, f, indent=4)

    # Assign policies to machine agents
    agent_lookup = {}
    for agent in machines:
        model = UCB(
            num_actions=agent.action_space_size,
            t_min=reward_t_min,
            t_max=reward_t_max,
            alpha=ucb_alpha,
            beta=ucb_beta,
            gamma=gamma,
        )
        agent.model = model
        agent_lookup[str(agent.id)] = agent
    print(f"[UCB] Initialized {len(agent_lookup)} UCB models (K={num_actions}, gamma={gamma}).")

    ### Learning phase ###
    pbar.set_description("AV learning")
    os.makedirs(plots_folder, exist_ok=True)
    for episode in range(training_eps):
        env.reset()
        for agent_id in env.agent_iter():
            observation, reward, termination, truncation, info = env.last()

            if termination or truncation:
                agent_lookup[agent_id].model.push(reward)
                if episode % update_every == 0:
                    agent_lookup[agent_id].model.learn()
                action = None
            else:
                o, mask = split_observation(observation)
                action = agent_lookup[agent_id].model.act(o, mask)

            env.step(action)

        completed_episode = episode + 1
        if should_save_model_snapshot(completed_episode, training_eps, save_model_every):
            torch.save(
                {
                    "training_episode": completed_episode,
                    "models": {
                        str(agent.id): agent.model.state_dict()
                        for agent in env.machine_agents
                    },
                },
                model_snapshot_path(records_folder, completed_episode, "pt"),
            )

        if episode % plot_every == 0:
            _safe_plot(env)
        pbar.update()


    ### Testing phase ###
    for agent in env.machine_agents:
        agent.model.alpha = 0.0

    pbar.set_description("Testing")
    for episode in range(test_eps):
        env.reset()
        for agent_id in env.agent_iter():
            observation, reward, termination, truncation, info = env.last()
            if termination or truncation:
                action = None
            else:
                o, mask = split_observation(observation)
                action = agent_lookup[agent_id].model.act(o, mask)
            env.step(action)
        pbar.update()

    # Finalize the experiment
    pbar.close()
    _safe_plot(env)
    env.stop_simulation()

    clear_SUMO_files(os.path.join(records_folder, "SUMO_output"), os.path.join(records_folder, "episodes"), remove_additional_files=True)
    if not args.skip_metrics:
        run_metrics_analysis(exp_id, results_folder=base_results_dir)
