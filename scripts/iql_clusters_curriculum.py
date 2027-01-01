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
import shutil

import numpy as np
import pandas as pd
import torch

from routerl         import TrafficEnvironment
from tqdm            import tqdm

from utils           import add_model_snapshot_argument
from utils           import clear_SUMO_files
from utils           import model_snapshot_path
from utils           import print_agent_counts
from utils           import run_metrics_analysis
from utils           import script_path_for_config
from utils           import should_save_model_snapshot

from clustered_routes import AVMaskWrapper, ClusteredRoutesLoader, resolve_route_set
from iql_clusters     import DQN, QProbe


def activate_agents(traffic_env, humans, machines, active_ids):
    traffic_env.machine_agents = [agent for agent in machines if int(agent.id) in active_ids]
    traffic_env.human_agents = [agent for agent in humans if int(agent.id) not in active_ids]
    traffic_env.all_agents = traffic_env.machine_agents + traffic_env.human_agents
    traffic_env._initialize_machine_agents()


def has_stabilized(travel_times, window, threshold):
    means = np.mean(np.asarray(travel_times[-4 * window:]).reshape(4, window), axis=1)
    return np.all(np.abs(np.diff(means)) / means[:-1] < threshold)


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
    parser.add_argument('--groups-from', type=str, required=True)
    parser.add_argument('--stability-window', type=int, default=100)
    parser.add_argument('--stability-threshold', type=float, default=0.005)
    parser.add_argument('--max-group1-eps', type=int, default=4000)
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

    if not (params.get("parameter_sharing") and params.get("use_clustered_routes")):
        raise ValueError("Curriculum requires parameter sharing and clustered routes")

    route_set = resolve_route_set(network, requested_route_set)
    print(f"Route set: {route_set}")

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

    
    agents_csv_path = os.path.join(custom_network_folder, "agents.csv")
    
    # Groups from the baseline Q-value classification
    with open(args.groups_from, 'r', encoding='utf-8') as f:
        group_data = json.load(f)
    group1_ids = set(group_data["group_1"])
    av_ids = group1_ids | set(group_data["group_2"])
    max_group1_eps = min(args.max_group1_eps, training_eps - 1)

    num_agents = len(pd.read_csv(agents_csv_path))
    
    # Copy agents.csv
    if os.path.exists(agents_csv_path):
        os.makedirs(records_folder, exist_ok=True)
        new_agents_csv_path = os.path.join(records_folder, "agents.csv")
        with open(agents_csv_path, 'r', encoding='utf-8') as f:
            content = f.read()
        with open(new_agents_csv_path, 'w', encoding='utf-8') as f:
            f.write(content)

    total_episodes = human_learning_episodes + training_eps + test_eps

    # Mutate the same AVs as the baseline run, curriculum activates them in stages
    num_machines = len(av_ids)

    exp_config_path = os.path.join(records_folder, "exp_config.json")
    dump_config = params.copy()
    if args.project is not None:
        dump_config["project"] = args.project

    # Clustered routes: load action masks and generating paths.csv and route.rou.xml from the pregenerated routes
    clustered_loader = ClusteredRoutesLoader(
        network,
        custom_network_folder,
        shuffle,
        env_seed,
        route_set_dir=os.path.join(custom_network_folder, "clustered_routes", route_set),
    )
    number_of_paths = clustered_loader.get_number_of_paths()
    clustered_loader.export_paths_routes(records_folder, origins, destinations)
    action_masks = clustered_loader.create_masks(origins, destinations)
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
    dump_config["ratio_machines"] = num_machines / num_agents
    dump_config["initial_num_machines"] = len(group1_ids)
    dump_config["use_action_masks"] = True
    dump_config["shuffle"] = shuffle
    if save_model_every is not None:
        dump_config["save_model_every"] = save_model_every
    dump_config["curriculum"] = {
        "groups_from": args.groups_from,
        "stability_window": args.stability_window,
        "stability_threshold": args.stability_threshold,
        "max_group1_eps": max_group1_eps,
    }

    with open(exp_config_path, 'w', encoding='utf-8') as f:
        json.dump(dump_config, f, indent=4)
    shutil.copy(args.groups_from, os.path.join(records_folder, "agent_groups.json"))

    # Initialize the environment
    env = TrafficEnvironment(
        seed = env_seed,
        create_agents = False,
        create_paths = False, # Clustered routes: use own, clustered paths
        action_masks = action_masks,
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


    # Mutation, Group 2 agents keep acting as humans until they join
    traffic_env = env
    humans = list(env.human_agents)
    env.mutation(disable_human_learning = not should_humans_adapt, mutation_start_percentile = -1)
    machines = list(env.machine_agents)
    if {int(agent.id) for agent in machines} != av_ids:
        raise ValueError("Agent groups do not match the mutated AVs, use the env seed of the baseline run")
    activate_agents(env, humans, machines, group1_ids)
    print_agent_counts(env)

    obs_size = env.observation_space(env.possible_agents[0]).shape[0]

    # Wrap env to support clustered routes
    env = AVMaskWrapper(env, action_masks)

    # Assign policies to machine agents
    agent_lookup = {}
    def assign_policies():
        for agent in env.machine_agents:
            if str(agent.id) in agent_lookup:
                continue
            model = DQN(obs_size, agent.action_space_size,
                        device=device, eps_init=eps_init, eps_decay=eps_decay,
                        eps_min=eps_min, buffer_size=buffer_size, batch_size=batch_size, lr=lr,
                        num_epochs=num_epochs, num_hidden=num_hidden, widths=widths)
            if agent_lookup:
                shared_model = next(iter(agent_lookup.values())).model
                model.q_network = shared_model.q_network
                model.optimizer = shared_model.optimizer
            agent.model = model
            agent_lookup[str(agent.id)] = agent
    assign_policies()
    shared_model = env.machine_agents[0].model

    # Track Q-values on the baseline reference observations
    probe = QProbe()
    probe.load_references(os.path.join(os.path.dirname(args.groups_from), "q_probe.npz"))

    ### Learning phase ###
    pbar.set_description("AV learning")
    os.makedirs(plots_folder, exist_ok=True)
    group1_travel_times = []
    group2_joined = False
    for episode in range(training_eps):
        env.reset()
        episode_travel_times = []
        for agent_id in env.agent_iter():
            observation, reward, termination, truncation, info = env.last()
            
            if termination or truncation:
                if int(agent_id) in group1_ids:
                    episode_travel_times.append(-reward)
                agent_lookup[agent_id].model.push(reward)
                if episode % update_every == 0:
                    agent_lookup[agent_id].model.learn()
                action = None
            else:
                action = agent_lookup[agent_id].model.act(observation)
                
            env.step(action)

        completed_episode = episode + 1
        group1_travel_times.append(float(np.mean(episode_travel_times)))

        if should_save_model_snapshot(completed_episode, training_eps, group_data["probe_every"]):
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

        if not group2_joined:
            stabilized = (completed_episode >= 4 * args.stability_window
                          and completed_episode % args.stability_window == 0
                          and has_stabilized(group1_travel_times, args.stability_window, args.stability_threshold))
            if stabilized or completed_episode >= max_group1_eps:
                activate_agents(traffic_env, humans, machines, av_ids)
                env = AVMaskWrapper(traffic_env, action_masks)
                assign_policies()
                group2_joined = True

                # First training episode (counted from 1) with Group 2
                dump_config["curriculum"]["group_2_start_episode"] = completed_episode + 1
                dump_config["curriculum"]["join_reason"] = "stabilized" if stabilized else "max_episodes"
                with open(exp_config_path, 'w', encoding='utf-8') as f:
                    json.dump(dump_config, f, indent=4)
                print(f"Group 2 joins at episode {completed_episode + 1} ({dump_config['curriculum']['join_reason']})")
                print_agent_counts(env)

    np.savez_compressed(os.path.join(records_folder, "q_probe.npz"), **probe.evaluate(shared_model.q_network))
    pd.DataFrame({"episode": range(1, training_eps + 1), "travel_time": group1_travel_times}).to_csv(
        os.path.join(records_folder, "group1_travel_times.csv"), index=False)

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