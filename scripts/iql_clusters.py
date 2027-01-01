import os
import sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

import argparse
import ast
import json
import logging
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from collections     import deque
from copy            import deepcopy
from routerl         import TrafficEnvironment
from tqdm            import tqdm

from baseline_models import BaseLearningModel
from utils           import add_model_snapshot_argument
from utils           import clear_SUMO_files
from utils           import model_snapshot_path
from utils           import print_agent_counts
from utils           import run_metrics_analysis
from utils           import script_path_for_config
from utils           import should_save_model_snapshot

from clustered_routes import AVMaskWrapper, ClusteredRoutesLoader, resolve_route_set

### Simplified single-DQN implementation for single-step decision-making
class DQN(BaseLearningModel):
    def __init__(self, state_size, action_space_size,
                 device="cpu", eps_init=0.99, eps_decay=0.998,
                 eps_min=0.0, buffer_size=256, batch_size=16, lr=0.003, 
                 num_epochs=1, num_hidden=2, widths=[32, 64, 32]):
        super().__init__()
        self.device = device
        self.action_space_size = action_space_size
        self.epsilon = eps_init
        self.eps_min = eps_min
        self.eps_decay = eps_decay
        self.memory = deque(maxlen=buffer_size)
        self.batch_size = batch_size
        self.num_epochs = num_epochs

        self.q_network = Network(state_size, action_space_size, num_hidden, widths).to(self.device)
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        
        self.loss_fn = nn.MSELoss()

        self.loss = list()

    def act(self, state):
        if isinstance(state, dict):
            observation = state.get("observation", state)
            action_mask = state.get("action_mask", None)
        else:
            observation = state
            action_mask = None

        observation = np.asarray(observation)

        if np.random.rand() < self.epsilon:
            if action_mask is not None:
                valid_actions = np.flatnonzero(np.asarray(action_mask))
                if len(valid_actions) == 0:
                    action = int(np.random.choice(self.action_space_size))
                else:
                    action = int(np.random.choice(valid_actions))
            else:
                action = int(np.random.choice(self.action_space_size))
        else:
            state_tensor = torch.FloatTensor(observation).unsqueeze(0).to(self.device)
            with torch.no_grad():
                q_values = self.q_network(state_tensor)

            if action_mask is not None:
                mask_tensor = torch.as_tensor(action_mask, device=self.device).bool().unsqueeze(0)
                q_values = q_values.masked_fill(~mask_tensor, float("-inf"))

            action = int(torch.argmax(q_values).item())

        self.last_state = observation
        self.last_action = action
        return action
    
    def push(self, reward):
        # All interactions are single-step, so we only store the last state, action, and reward
        self.memory.append((self.last_state, self.last_action, reward))
        del self.last_state, self.last_action

    def learn(self):
        if len(self.memory) < self.batch_size: return
        step_loss = list()
        for _ in range(self.num_epochs):
            batch = random.sample(self.memory, self.batch_size)
            states, actions, rewards = zip(*batch)
            states_tensor = torch.FloatTensor(states).to(self.device)
            actions_tensor = torch.LongTensor(actions).unsqueeze(1).to(self.device)
            rewards_tensor = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)

            current_q_values = self.q_network(states_tensor).gather(1, actions_tensor)
            target_q_values = rewards_tensor

            loss = self.loss_fn(current_q_values, target_q_values)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            step_loss.append(loss.item())
        self.loss.append(sum(step_loss)/len(step_loss))
        self.decay_epsilon()

    def decay_epsilon(self):
        self.epsilon = max(self.eps_min, self.epsilon * self.eps_decay)


class Network(nn.Module):
    def __init__(self, in_size, out_size, num_hidden, widths):
        super(Network, self).__init__()
        assert len(widths) == (num_hidden + 1), "DQN widths and number of layers mismatch!"
        
        self.input_layer = nn.Linear(in_size, widths[0])
        self.hidden_layers = nn.ModuleList([nn.Linear(widths[x], widths[x+1]) for x in range(num_hidden)])
        self.out_layer = nn.Linear(widths[-1], out_size)

    def forward(self, x):
        x = torch.relu(self.input_layer(x))
        for hidden_layer in self.hidden_layers:
            x = torch.relu(hidden_layer(x))
        x = self.out_layer(x)
        return x
    
    
class QProbe:
    """Evaluates fixed reference observations on snapshots of the shared Q-network."""
    def __init__(self):
        self.references = {}
        self.snapshots = {}

    def load_references(self, path):
        with np.load(path) as data:
            for agent_id, observation, mask in zip(data["ids"], data["observations"], data["masks"]):
                self.references[int(agent_id)] = (observation, mask)

    def capture(self, agent_id, observation):
        self.references[int(agent_id)] = (
            np.array(observation["observation"], dtype=np.float32),
            np.array(observation["action_mask"], dtype=bool)
        )

    def checkpoint(self, episode, model):
        if model.optimizer.state: # Shared optimizer, empty until the first weight update
            self.snapshots[episode] = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.q_network.state_dict().items()
            }

    @torch.no_grad()
    def evaluate(self, q_network):
        network = deepcopy(q_network) # Keep the trained network untouched
        ids = sorted(self.references)
        observations = np.stack([self.references[i][0] for i in ids])
        masks = np.stack([self.references[i][1] for i in ids])
        obs_tensor = torch.as_tensor(observations, device=next(network.parameters()).device)

        q_values = []
        for weights in self.snapshots.values():
            network.load_state_dict(weights)
            q_values.append(network(obs_tensor).cpu().numpy())
        q_values = np.where(masks, q_values, np.nan)

        results = {
            "ids": ids,
            "observations": observations,
            "masks": masks,
            "episodes": list(self.snapshots),
            "preferences": np.nanargmax(q_values, axis=2),
            "q_values": q_values
        }
        self.snapshots.clear()
        return results


def classify_agents(probe_results):
    if len(probe_results["episodes"]) < 2:
        raise ValueError("Agent classification requires at least two trained checkpoints")

    ids = np.array(probe_results["ids"])
    available = probe_results["masks"].sum(axis=1)
    changes = np.count_nonzero(np.diff(probe_results["preferences"], axis=0), axis=0)
    forced = available == 1
    stable = ~forced & (changes == 0)

    return {
        "group_1": ids[stable].tolist(),
        "group_2": ids[~stable].tolist(),
        "forced": ids[forced].tolist(),
        "changing": ids[~stable & ~forced].tolist(),
        "details": [
            {"id": int(i), "available_routes": int(a), "q_preference_changes": int(c)}
            for i, a, c in zip(ids, available, changes)
        ]
    }


# Main script to run the IQL experiment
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
    parser.add_argument('--classify-agents', action='store_true')
    parser.add_argument('--probe-every', type=int, default=50)
    add_model_snapshot_argument(parser)
    args = parser.parse_args()
    ALGORITHM = "iql"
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
    print(f"Algorithm: {ALGORITHM.upper()}")
    print(f"Experiment ID: {exp_id}")
    print(f"Network: {network}")
    print(f"Environment seed: {env_seed}")
    print(f"Algorithm config: {alg_config}")
    print(f"Environment config: {env_config}")
    print(f"Task config: {task_config}")
    print(f"Requested route set: {requested_route_set or 'network default'}")
    print(f"Shuffle: {shuffle}")
    print(f"Metrics will {'NOT ' if args.skip_metrics else ''}be computed after the experiment.\n")

    os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"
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
    alg_params = json.load(open(f"../config/algo_config/{ALGORITHM}/{alg_config}.json"))
    env_params = json.load(open(f"../config/env_config/{env_config}.json"))
    task_params = json.load(open(f"../config/task_config/{task_config}.json"))

    params.update(alg_params)
    params.update(env_params)
    params.update(task_params)
    del params["desc"], env_params, task_params

    # All AVs share one network and optimizer
    parameter_sharing = params.get("parameter_sharing", False)

    # JanuX fallback for non-clustered configs
    use_clustered_routes = params.get("use_clustered_routes", False)
    route_set = (
        resolve_route_set(network, requested_route_set)
        if use_clustered_routes
        else None
    )
    print(f"Route set: {route_set or 'none (unclustered)'}")

    # set params as variables in this script
    for key, value in params.items():
        globals()[key] = value

    custom_network_folder = f"../networks/{network}"
    phases = [1, human_learning_episodes, int(training_eps) + human_learning_episodes]
    phase_names = ["Human stabilization", "Mutation and AV learning", "Testing phase"]

    base_results_dir = os.environ.get("RESULTS_BASE_DIR", "../results")
    records_folder = os.path.join(base_results_dir, exp_id)
    plots_folder = os.path.join(records_folder, "plots")
    # records_folder = f"../results/{exp_id}"
    # plots_folder = f"../results/{exp_id}/plots"

    # Read origin-destinations
    od_file_path = os.path.join(custom_network_folder, f"od_{network}.txt")
    with open(od_file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    data = ast.literal_eval(content)
    origins = data['origins']
    destinations = data['destinations']

    
    # Copy agents.csv from custom_network_folder to records_folder
    agents_csv_path = os.path.join(custom_network_folder, "agents.csv")
    num_agents = len(pd.read_csv(agents_csv_path))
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

    # Clustered routes: load action masks and generating paths.csv and route.rou.xml from the pregenerated routes
    create_paths_flag = True
    action_masks = None

    if use_clustered_routes:
        try:
            route_set_dir = os.path.join(custom_network_folder, "clustered_routes", route_set)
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
            if action_masks is not None:
                create_paths_flag = False
                dump_config["number_of_paths"] = number_of_paths
        except FileNotFoundError as e:
            use_clustered_routes = False
            print(f"[CLUSTERED ROUTES] Warning: {e}")
            print("[CLUSTERED ROUTES] Falling back to JanuX generation\n")

    if args.classify_agents and (not parameter_sharing or action_masks is None):
        raise ValueError("Agent classification requires parameter sharing and action masks")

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
    dump_config["use_action_masks"] = action_masks is not None
    dump_config["shuffle"] = shuffle
    dump_config["parameter_sharing"] = parameter_sharing
    if save_model_every is not None:
        dump_config["save_model_every"] = save_model_every

    with open(exp_config_path, 'w', encoding='utf-8') as f:
        json.dump(dump_config, f, indent=4)

    # Initialize the environment
    env = TrafficEnvironment(
        seed = env_seed,
        create_agents = False,
        create_paths = create_paths_flag, # Clustered routes: don't create paths if using own, clustered paths
        action_masks = action_masks, # Clustered routes: use action masks if available
        save_detectors_info = False,
        agent_parameters = {
            "new_machines_after_mutation": num_machines, 
            "human_parameters" : {
                "model" : human_model
            },
            "machine_parameters" : {
                "behavior" : av_behavior,
                "observation_type" : observations
            }
        },
        environment_parameters = {
            "save_every" : save_every,
        },
        simulator_parameters = {
            "network_name" : network,
            "custom_network_folder" : custom_network_folder,
            "sumo_type" : "sumo"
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
            "beta" : path_gen_beta,
            "num_samples" : num_samples,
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
    
    obs_size = env.observation_space(env.possible_agents[0]).shape[0]

    # Wrap env to support clustered routes
    if action_masks is not None:
        env = AVMaskWrapper(env, action_masks)

    # Assign policies to machine agents
    shared_model = None
    agent_lookup = {}
    for idx in range(len(env.machine_agents)):
        agent = env.machine_agents[idx]
        model = DQN(obs_size, agent.action_space_size,
                                            device=device, eps_init=eps_init, eps_decay=eps_decay,
                                            eps_min=eps_min, buffer_size=buffer_size, batch_size=batch_size, lr=lr,
                                            num_epochs=num_epochs, num_hidden=num_hidden, widths=widths)
        if parameter_sharing:
            if shared_model is None:
                shared_model = model
            else:
                model.q_network = shared_model.q_network
                model.optimizer = shared_model.optimizer
        agent.model = model
        agent_lookup[str(agent.id)] = agent

    probe = QProbe() if args.classify_agents else None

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
                if probe is not None and episode == training_eps - 1:
                    probe.capture(agent_id, observation)
                action = agent_lookup[agent_id].model.act(observation)
                
            env.step(action)

        completed_episode = episode + 1
        if probe is not None and should_save_model_snapshot(completed_episode, training_eps, args.probe_every):
            probe.checkpoint(completed_episode, shared_model)
        if should_save_model_snapshot(completed_episode, training_eps, save_model_every):
            torch.save(
                {
                    "training_episode": completed_episode,
                    "models": {
                        str(agent.id): {
                            "q_network": agent.model.q_network.state_dict(),
                            "epsilon": agent.model.epsilon,
                        }
                        for agent in env.machine_agents
                    },
                },
                model_snapshot_path(records_folder, completed_episode, "pt"),
            )
            
        if episode % plot_every == 0:
            env.plot_results()
        pbar.update()
    
    
    if probe is not None:
        probe_results = probe.evaluate(shared_model.q_network)
        np.savez_compressed(os.path.join(records_folder, "q_probe.npz"), **probe_results)
        groups = classify_agents(probe_results)
        groups["reference_episode"] = training_eps
        groups["probe_every"] = args.probe_every
        with open(os.path.join(records_folder, "agent_groups.json"), 'w', encoding='utf-8') as f:
            json.dump(groups, f, indent=4)
        print(f"Stable: {len(groups['group_1'])}, changing: {len(groups['changing'])}, forced: {len(groups['forced'])}")

    ### Testing phase ###
    for agent in env.machine_agents:
        agent.model.epsilon = 0.0
        agent.model.q_network.eval()
        
    pbar.set_description("Testing")
    for episode in range(test_eps):
        env.reset()
        for agent_id in env.agent_iter():
            observation, reward, termination, truncation, info = env.last()
            if termination or truncation:
                action = None
            else:
                action = agent_lookup[agent_id].model.act(observation)
            env.step(action)
        pbar.update()
    
    # Finalize the experiment
    pbar.close()
    env.plot_results()
    losses_pd = pd.DataFrame([{"id": agent.id, "losses": agent.model.loss} for agent in env.machine_agents])
    losses_pd.to_csv(os.path.join(records_folder, "losses.csv"), index=False)
    env.stop_simulation()
    
    clear_SUMO_files(os.path.join(records_folder, "SUMO_output"), os.path.join(records_folder, "episodes"), remove_additional_files=True)
    if not args.skip_metrics:
        run_metrics_analysis(exp_id, results_folder=base_results_dir)
