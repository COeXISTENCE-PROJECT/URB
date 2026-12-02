# ============================================================
# FILE: scripts/ucb_arh.py   (possible Discounted UCB)

# ============================================================

import matplotlib
matplotlib.use("Agg")

import xml.etree.ElementTree as ET
from types import MethodType

import argparse
import ast
import json
import logging
import os
import pickle
import random
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from routerl import TrafficEnvironment
from routerl.keychain import Keychain as kc
from tqdm import tqdm

from baseline_models import BaseLearningModel
from utils import (
    add_model_snapshot_argument,
    clear_SUMO_files,
    model_snapshot_path,
    print_agent_counts,
    run_metrics_analysis,
    save_loss_records,
    script_path_for_config,
    should_save_model_snapshot,
)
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
        #  D-UCB : all pending rewards are discounted before updating counts and rewards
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
# Episode loop
# ---------------------------------------------------------------------------

def split_observation(observation):
    if isinstance(observation, dict):
        return (np.asarray(observation["observation"], dtype=np.float64),
                observation.get("action_mask"))
    return np.asarray(observation, dtype=np.float64), None


def run_episode(env, agent_models, learn, update_every=1, episode=0):
    for agent_id in env.agent_iter():
        observation, reward, termination, truncation, _ = env.last()
        model = agent_models[agent_id]
        if termination or truncation:
            if learn:
                model.push(reward)
                if episode % update_every == 0:
                    model.learn()
            env.step(None)
        else:
            o, mask = split_observation(observation)
            action = model.act(o, mask)
            env.step(int(action))


def warmup_collect_travel_times(env, n_episodes, num_actions,
                                 catalogs, action_masks, env_seed,
                                 routing_episode, pbar=None):
    """Play n_episodes with random actions, return observed travel times and next routing_episode."""
    travel_times = []
    for _ in range(n_episodes):
        env.reset()
        sample_human_routes(env, catalogs, action_masks, env_seed, routing_episode)
        routing_episode += 1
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
                action = int(np.random.choice(valid))
                env.step(action)
        if pbar is not None:
            pbar.update()
    return travel_times, routing_episode


# ---------------------------------------------------------------------------
# Auto-routed humans
# ---------------------------------------------------------------------------

def load_human_route_catalogs(path, agent_ids):
    routes_df = pd.read_csv(path)
    required = {"agent_id", "route_id", "probability", "edges"}
    missing_columns = required.difference(routes_df.columns)
    if missing_columns:
        raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing_columns))}")

    has_fft = "free_flow_time" in routes_df.columns

    catalogs = {}
    for agent_id, rows in routes_df.groupby("agent_id", sort=False):
        agent_id = int(agent_id)
        rows = rows.sort_values("route_id").reset_index(drop=True)
        route_ids = [int(r) for r in rows["route_id"]]
        if route_ids != list(range(len(route_ids))):
            raise ValueError(f"Route IDs are not contiguous for agent {agent_id}")

        probabilities = rows["probability"].to_numpy(dtype=float, copy=True)
        if not np.isfinite(probabilities).all() or (probabilities <= 0).any():
            raise ValueError(f"Invalid route probabilities for agent {agent_id}")
        probabilities /= probabilities.sum()

        ffts = rows["free_flow_time"].to_numpy(dtype=float) if has_fft else np.zeros(len(rows))

        catalogs[agent_id] = []
        for route_id, probability, edges, fft in zip(route_ids, probabilities, rows["edges"], ffts):
            edge_list = tuple(str(edges).split())
            if not edge_list:
                raise ValueError(f"Empty route for agent {agent_id}")
            catalogs[agent_id].append(
                {"route_id": route_id, "probability": probability,
                 "edges": edge_list, "free_flow_time": float(fft)}
            )

    expected_ids = {int(a) for a in agent_ids}
    actual_ids = set(catalogs)
    if expected_ids != actual_ids:
        missing = sorted(expected_ids - actual_ids)
        extra = sorted(actual_ids - expected_ids)
        raise ValueError(
            "demand_routes.csv does not match agents.csv "
            f"(missing IDs: {missing[:10]}, extra IDs: {extra[:10]})")
    return catalogs


def install_auto_routed_humans(env, catalogs, background_ids):
    regular_add_vehicle = env.simulator.add_vehicle
    regular_step = env.simulator.step
    regular_record = env._record
    env.simulator.auto_routed_human_routes = {}
    probabilities = {
        agent_id: [float(route["probability"]) for route in routes]
        for agent_id, routes in catalogs.items()
    }

    def add_vehicle(simulator, action):
        if action[kc.AGENT_KIND] != kc.TYPE_HUMAN:
            return regular_add_vehicle(action)

        agent_id = int(action[kc.AGENT_ID])
        selected = simulator.auto_routed_human_routes.get(agent_id)
        if selected is None:
            raise RuntimeError(f"No imported route was selected for human {agent_id}")

        sumo_route_id = f"arh_{agent_id}_{selected['route_id']}"
        simulator.sumo_connection.route.add(sumo_route_id, list(selected["edges"]))
        simulator.sumo_connection.vehicle.add(
            vehID=str(agent_id),
            routeID=sumo_route_id,
            depart=str(action[kc.AGENT_START_TIME]),
            typeID=kc.TYPE_HUMAN,
        )
        simulator.waiting_vehicles[str(agent_id)] = 0
        action["_arh_route_id"] = selected["route_id"]

    def record(environment, episode, episode_data, agents, detectors):
        for entry in episode_data:
            if entry.get(kc.AGENT_KIND) == kc.TYPE_HUMAN:
                entry[kc.ACTION] = entry.pop("_arh_route_id")
        for agent in agents:
            if agent.kind == kc.TYPE_HUMAN:
                agent.model.cost = probabilities[int(agent.id)]
        return regular_record(episode, episode_data, agents, detectors)

    def step(simulator):
        timestep, stopped, arrivals, teleported = regular_step()
        arrivals = [v for v in arrivals if v not in background_ids]
        teleported = [v for v in teleported if v not in background_ids]
        return timestep, stopped, arrivals, teleported

    env.simulator.add_vehicle = MethodType(add_vehicle, env.simulator)
    env.simulator.step = MethodType(step, env.simulator)
    env._record = MethodType(record, env)


def sample_human_routes(env, catalogs, action_masks, env_seed, episode):
    selected_routes = {}
    for human in env.human_agents:
        options = catalogs[int(human.id)]
        probabilities = [option["probability"] for option in options]
        rng = np.random.default_rng(
            np.random.SeedSequence([int(env_seed), int(episode), int(human.id)]))
        selected_routes[int(human.id)] = options[
            int(rng.choice(len(options), p=probabilities))]
        mask = action_masks[(int(human.origin), int(human.destination))]
        human.default_action = int(np.flatnonzero(mask)[0])

    env.simulator.auto_routed_human_routes = selected_routes


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def _safe_plot(env):
    env.plot_results()
    plt.close("all")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _parse_bool(val):
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.lower() == "true"
    return bool(val)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    os.chdir(here)
    sys.path.insert(0, os.path.abspath(os.path.join(here, "..")))

    parser = argparse.ArgumentParser()
    parser.add_argument("--id", type=str, required=True)
    parser.add_argument("--project", type=str, default=None)
    parser.add_argument("--env-conf", type=str, default="config1")
    parser.add_argument("--task-conf", type=str, required=True)
    parser.add_argument("--alg-conf", type=str, required=True)
    parser.add_argument("--net", type=str, required=True)
    parser.add_argument("--env-seed", type=int, default=42)
    parser.add_argument("--torch-seed", type=int, default=42,
                        help="Algorithm seed (legacy name; seeds np.random and torch).")
    parser.add_argument("--route-set", type=str, default=None)
    parser.add_argument("--skip-metrics", action="store_true", default=False)
    add_model_snapshot_argument(parser)
    args = parser.parse_args()

    algorithm = "ucb"  
    network = args.net
    route_set = resolve_route_set(network, args.route_set)
    save_model_every = args.save_model_every

    print("### STARTING EXPERIMENT ###")
    print(f"Algorithm: {algorithm.upper()} (discounted UCB if gamma<1, auto-routed humans)")
    print(f"Experiment ID: {args.id}")
    print(f"Network: {network}")
    print(f"Environment seed: {args.env_seed}")
    print(f"Algorithm seed: {args.torch_seed}")
    print(f"Algorithm config: {args.alg_conf}")
    print(f"Environment config: {args.env_conf}")
    print(f"Task config: {args.task_conf}")
    print(f"Route set: {route_set}")
    print(f"Metrics will {'NOT ' if args.skip_metrics else ''}be computed after the experiment.\n")

    logging.getLogger("matplotlib").setLevel(logging.ERROR)
    random.seed(args.env_seed)
    np.random.seed(args.env_seed)
    torch.manual_seed(args.torch_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.torch_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    p = {}
    for path in (f"../config/algo_config/{algorithm}/{args.alg_conf}.json",
                 f"../config/env_config/{args.env_conf}.json",
                 f"../config/task_config/{args.task_conf}.json"):
        with open(path) as f:
            p.update(json.load(f))
    p.pop("desc", None)

    if _parse_bool(p.get("parameter_sharing", False)):
        print("[UCB] WARNING: parameter_sharing=True is not supported in stateless UCB (V1/V2). "
              "Forcing to False.")
        p["parameter_sharing"] = False

    ucb_alpha = float(p.get("ucb_alpha", 1.0))
    ucb_beta = float(p.get("ucb_beta", 2.0))
    gamma = float(p.get("gamma", 1.0))                              #default is 1.0:no discount , if <1.0 then discounted UCB
    reward_t_max_factor = float(p.get("reward_t_max_factor", 3.0))
    update_every = int(p.get("update_every", 1))
    warmup_episodes = int(p.get("warmup_episodes", 5))
    manual_t_min = p.get("reward_t_min", None)
    manual_t_max = p.get("reward_t_max", None)
    use_manual_bounds = manual_t_min is not None and manual_t_max is not None

    if gamma >= 1.0:                                            
        print("Classic UCB gamma=1.0.")
    else:
        print(f"Discounted UCB: gamma={gamma} "
              f"(effective memory ~ {1.0 / (1.0 - gamma):.0f} decisions).")

    custom_network_folder = f"../networks/{network}"
    phases = [1,
          p["human_learning_episodes"] + 1,
          p["human_learning_episodes"] + int(p["training_eps"]) + 1]
    phase_names = ["Auto-routed human baseline", "Mutation and AV learning", "Testing phase"]
    base_results_dir = os.environ.get("RESULTS_BASE_DIR", "../results")
    records_folder = os.path.join(base_results_dir, args.id)
    plots_folder = os.path.join(records_folder, "plots")

    with open(os.path.join(custom_network_folder, f"od_{network}.txt"), "r", encoding="utf-8") as f:
        od = ast.literal_eval(f.read())
    origins, destinations = od["origins"], od["destinations"]

    agents_csv_path = os.path.join(custom_network_folder, "agents.csv")
    demand_routes_path = os.path.join(custom_network_folder, "demand_routes.csv")
    for required_path in (agents_csv_path, demand_routes_path):
        if not os.path.exists(required_path):
            raise FileNotFoundError(required_path)

    agents_df = pd.read_csv(agents_csv_path)
    num_agents = len(agents_df)
    route_catalogs = load_human_route_catalogs(demand_routes_path, agents_df["id"])
    simulation_timesteps = max(180, int(agents_df["start_time"].max()) + 1)

    os.makedirs(records_folder, exist_ok=True)
    with open(agents_csv_path, "r", encoding="utf-8") as f:
        agents_content = f.read()
    with open(os.path.join(records_folder, "agents.csv"), "w", encoding="utf-8") as f:
        f.write(agents_content)

    route_set_dir = os.path.join(custom_network_folder, "clustered_routes", route_set)
    validate_clustered_route_set(network, route_set_dir)
    clustered_loader = ClusteredRoutesLoader(network, custom_network_folder,
                                              route_set_dir=route_set_dir)
    number_of_paths = clustered_loader.get_number_of_paths()
    clustered_loader.export_to_paths_csv(
        os.path.join(records_folder, "routes.csv"), origins, destinations)
    clustered_loader.export_to_sumo_rou_xml(
        os.path.join(records_folder, "route.rou.xml"), origins, destinations)

    background_path = os.path.join(custom_network_folder, "background_buses.rou.xml")
    if not os.path.exists(background_path):
        raise FileNotFoundError(background_path)
    background_root = ET.parse(background_path).getroot()
    background_vehicles = background_root.findall("vehicle")
    background_ids = {v.get("id") for v in background_vehicles}
    if len(background_ids) != len(background_vehicles) or None in background_ids:
        raise ValueError("Background bus IDs are missing or duplicated")
    if background_ids.intersection(str(a) for a in agents_df["id"]):
        raise ValueError("Background bus IDs overlap with RouteRL agent IDs")
    route_path = os.path.join(records_folder, "route.rou.xml")
    route_tree = ET.parse(route_path)
    route_tree.getroot().extend(list(background_root))
    ET.indent(route_tree, space="  ")
    route_tree.write(route_path, encoding="utf-8", xml_declaration=True)
    if background_vehicles:
        simulation_timesteps = max(
            simulation_timesteps,
            int(max(float(v.get("depart")) for v in background_vehicles)) + 1)

    action_masks = clustered_loader.create_masks(origins, destinations)
    demand_ods = set(agents_df[["origin", "destination"]].itertuples(index=False, name=None))
    missing_masks = sorted(demand_ods.difference(action_masks))
    empty_masks = sorted(od_ for od_ in demand_ods if not action_masks[od_].any())
    if missing_masks or empty_masks:
        raise ValueError(
            "Clustered route set does not cover the demand "
            f"(missing ODs: {missing_masks[:10]}, empty masks: {empty_masks[:10]})")

    num_machines = int(num_agents * p["ratio_machines"])
    total_episodes = p["human_learning_episodes"] + p["training_eps"] + p["test_eps"]

    dump_config = dict(p)
    if args.project is not None:
        dump_config["project"] = args.project
    dump_config.update(
        network=network, env_seed=args.env_seed, torch_seed=args.torch_seed,
        env_config=args.env_conf, task_config=args.task_conf, alg_config=args.alg_conf,
        script=script_path_for_config(__file__), algorithm=algorithm,
        num_agents=num_agents, num_machines=num_machines,
        human_learning=False, should_humans_adapt=False,
        human_routing="per_agent_imported_distribution",
        demand_routes_file=f"networks/{network}/demand_routes.csv",
        background_traffic_file=f"networks/{network}/background_buses.rou.xml",
        background_bus_count=len(background_ids), route_set=route_set,
        number_of_paths=number_of_paths, use_clustered_routes=True,
        use_action_masks=True, framework="numpy",
        ucb_alpha=ucb_alpha, ucb_beta=ucb_beta, gamma=gamma,        # [V2]
        reward_t_max_factor=reward_t_max_factor,
        parameter_sharing=False, update_every=update_every,
        warmup_episodes=warmup_episodes,
    )
    if save_model_every is not None:
        dump_config["save_model_every"] = save_model_every

    env = TrafficEnvironment(
        seed=args.env_seed,
        create_agents=False,
        create_paths=False,
        action_masks=action_masks,
        save_detectors_info=False,
        agent_parameters={
            "new_machines_after_mutation": num_machines,
            "human_parameters": {
                "model": p["human_model"],
                "alpha": p.get("human_alpha", 0.2),
                "beta": p.get("human_beta", 1.5),
                "beta_randomness": p.get("human_beta_randomness", 0.1),
                "deterministic": p.get("human_deterministic", False),
            },
            "machine_parameters": {
                "behavior": p["av_behavior"],
                "observation_type": p["observations"],
            },
        },
        environment_parameters={"save_every": p["save_every"]},
        simulator_parameters={
            "network_name": network,
            "custom_network_folder": custom_network_folder,
            "sumo_type": "sumo",
            "simulation_timesteps": simulation_timesteps,
        },
        plotter_parameters={
            "phases": phases,
            "phase_names": phase_names,
            "smooth_by": p["smooth_by"],
            "plot_choices": p["plot_choices"],
            "records_folder": records_folder,
            "plots_folder": plots_folder,
        },
        path_generation_parameters={
            "origins": origins,
            "destinations": destinations,
            "number_of_paths": number_of_paths,
            "beta": p.get("path_gen_beta", -1),
            "num_samples": p.get("num_samples", 1),
            "path_gen_workers": p.get("path_gen_workers", 1),
            "visualize_paths": False,
        },
    )

    install_auto_routed_humans(env, route_catalogs, background_ids)
    env.human_learning = False
    env.start()
    env.reset()
    print_agent_counts(env)

    if p.get("should_humans_adapt"):
        print("Warning: should_humans_adapt is ignored by ucb_arh; humans never learn.")

    # ---- Auto-routed human baseline ----
    routing_episode = 0
    pbar = tqdm(total=total_episodes, desc="Auto-routed human baseline")
    for _ in range(p["human_learning_episodes"]):
        sample_human_routes(env, route_catalogs, action_masks, args.env_seed, routing_episode)
        routing_episode += 1
        env.step()
        pbar.update()

    env.mutation(disable_human_learning=True, mutation_start_percentile=-1)
    print_agent_counts(env)
    env = AVMaskWrapper(env, action_masks)

    machines = list(env.machine_agents)
    num_actions = machines[0].action_space_size

    # ---- Reward bounds ----
    if use_manual_bounds:
        reward_t_min = float(manual_t_min)
        reward_t_max = float(manual_t_max)
        print(f"[UCB] Manual reward bounds: t_min={reward_t_min:.2f}, t_max={reward_t_max:.2f}")
    elif warmup_episodes > 0:
        print(f"[UCB] Warm-up: {warmup_episodes} episode(s) with random actions "
              f"to calibrate reward bounds...")
        warmup_pbar = tqdm(total=warmup_episodes, desc="Warm-up (random)")
        warmup_times, routing_episode = warmup_collect_travel_times(
            env, warmup_episodes, num_actions,
            route_catalogs, action_masks, args.env_seed,
            routing_episode, pbar=warmup_pbar,
        )
        warmup_pbar.close()
        if warmup_times:
            times = np.asarray(warmup_times, dtype=np.float64)
            reward_t_min = float(np.percentile(times, 5))
            reward_t_max = float(np.percentile(times, 95))
            if reward_t_max - reward_t_min < 10.0:
                reward_t_max = reward_t_min + 10.0
            print(f"[UCB] Warm-up bounds (p5/p95 of {len(times)} obs): "
                  f"t_min={reward_t_min:.2f}s, t_max={reward_t_max:.2f}s")
            print(f"[UCB]   observed min={times.min():.2f}s, "
                  f"median={np.median(times):.2f}s, max={times.max():.2f}s")
        else:
            raise RuntimeError("[UCB] Warm-up produced no travel times.")
    else:
        all_ffts = [
            route["free_flow_time"]
            for catalog in route_catalogs.values()
            for route in catalog
            if route.get("free_flow_time", 0.0) > 0
        ]
        if not all_ffts:
            raise ValueError(
                "No free_flow_time values found and no warm-up/manual bounds. "
                "Set warmup_episodes>0 or reward_t_min/reward_t_max in the config."
            )
        ff_min = float(min(all_ffts))
        reward_t_min = 0.5 * ff_min
        reward_t_max = reward_t_max_factor * ff_min
        print(f"[UCB] Free-flow-based bounds (fallback): "
              f"t_min={reward_t_min:.2f}, t_max={reward_t_max:.2f}")

    dump_config["reward_t_min"] = reward_t_min
    dump_config["reward_t_max"] = reward_t_max
    with open(os.path.join(records_folder, "exp_config.json"), "w", encoding="utf-8") as f:
        json.dump(dump_config, f, indent=4)

    if num_machines > 0 and number_of_paths > 0:
        pulls_per_arm = (num_machines * int(p["training_eps"])) / number_of_paths
        print(f"[UCB] pulls_per_arm = {pulls_per_arm:.1f} "
              f"(N_AVs={num_machines}, K={number_of_paths}, training_eps={p['training_eps']})")

    # ---- Assign (discounted) UCB to each machine ----
    agent_models = {}
    for agent in machines:
        agent_models[str(agent.id)] = UCB(
            num_actions=agent.action_space_size,
            t_min=reward_t_min,
            t_max=reward_t_max,
            alpha=ucb_alpha,
            beta=ucb_beta,
            gamma=gamma,                                           
        )
    print(f"[UCB] Initialized {len(agent_models)} UCB models (K={num_actions}, gamma={gamma}).")

    # ---- AV learning ----
    pbar.set_description("AV learning (UCB)")
    os.makedirs(plots_folder, exist_ok=True)

    for episode in range(p["training_eps"]):
        env.reset()
        sample_human_routes(env, route_catalogs, action_masks, args.env_seed, routing_episode)
        routing_episode += 1

        for agent_id in env.agent_iter():
            observation, reward, termination, truncation, _ = env.last()
            model = agent_models[agent_id]

            if termination or truncation:
                model.push(reward)
                if episode % update_every == 0:
                    model.learn()
                env.step(None)
            else:
                o, mask = split_observation(observation)
                action = model.act(o, mask)
                env.step(int(action))

        completed = episode + 1
        if should_save_model_snapshot(completed, p["training_eps"], save_model_every):
            with open(model_snapshot_path(records_folder, completed, "pkl"), "wb") as f:
                pickle.dump(
                    {
                        "training_episode": completed,
                        "models": {aid: m.state_dict() for aid, m in agent_models.items()},
                    },
                    f,
                )
        if episode % p["plot_every"] == 0:
            _safe_plot(env)

        pbar.update()

    # ---- Testing ----
    for model in agent_models.values():
        model.alpha = 0.0

    pbar.set_description("Testing (UCB greedy)")
    for _ in range(p["test_eps"]):
        env.reset()
        sample_human_routes(env, route_catalogs, action_masks, args.env_seed, routing_episode)
        routing_episode += 1
        run_episode(env, agent_models, learn=False)
        pbar.update()

    pbar.close()
    _safe_plot(env)

    save_loss_records(
        records_folder,
        ({"iteration": 1, "loss": 0.0},),
        columns=["iteration", "loss"],
    )

    env.stop_simulation()
    clear_SUMO_files(
        os.path.join(records_folder, "SUMO_output"),
        os.path.join(records_folder, "episodes"),
        remove_additional_files=True,
    )
    if not args.skip_metrics:
        run_metrics_analysis(args.id, results_folder=base_results_dir)


if __name__ == "__main__":
    main()
