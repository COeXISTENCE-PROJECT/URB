"""
QMIX with auto-routed humans (torch).

Feed-forward per-agent Q network and monotonic mixer with nonnegative
hypernetwork-generated weights. Epsilon-greedy exploration. Optional per-agent
observation normalization.

Each episode is a single-step routing decision, so training uses one-step
regression against team rewards without a target network or TD bootstrap.
The mixer still enforces monotonicity via nonnegative hypernetwork weights,
preserving per-agent action preferences.
"""

import xml.etree.ElementTree as ET
from types import MethodType

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class RunningNorm:
    """Online mean/std normalizer with clipping to [-10, 10]."""
    def __init__(self, dim):
        self.n = 0
        self.mean = np.zeros(dim)
        self.m2 = np.zeros(dim)

    def update(self, x):
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().numpy()
        k = x.shape[0]
        delta = x.mean(axis=0) - self.mean
        total = self.n + k
        self.mean = self.mean + delta * k / total
        self.m2 = self.m2 + x.var(axis=0) * k + delta ** 2 * self.n * k / total
        self.n = total

    def __call__(self, x):
        if self.n < 2:
            return x
        std = np.sqrt(self.m2 / self.n)
        std = np.where(std < 1e-6, 1.0, std)
        if isinstance(x, torch.Tensor):
            mean_t = torch.from_numpy(self.mean).to(x.device, x.dtype)
            std_t = torch.from_numpy(std).to(x.device, x.dtype)
            return torch.clamp((x - mean_t) / std_t, -10.0, 10.0)
        return np.clip((x - self.mean) / std, -10.0, 10.0)


def _xavier_zero_bias_(module):
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)


class AgentEmbedding(nn.Module):
    """Learned per-agent embedding from OD pair + continuous features."""
    def __init__(self, num_od_pairs, od_embed_dim, cont_feat_dim, hidden, out_dim):
        super().__init__()
        self.od_embedding = nn.Embedding(num_od_pairs, od_embed_dim)
        in_dim = od_embed_dim + cont_feat_dim
        self.w1 = nn.Linear(in_dim, hidden)
        self.w2 = nn.Linear(hidden, out_dim)

        _xavier_zero_bias_(self.w1)
        _xavier_zero_bias_(self.w2)
        nn.init.xavier_uniform_(self.od_embedding.weight)

    def forward(self, od_ids, cont_feats):
        e_od = self.od_embedding(od_ids)
        if cont_feats is not None and cont_feats.shape[1] > 0:
            x = torch.cat([e_od, cont_feats], dim=-1)
        else:
            x = e_od
        return self.w2(F.relu(self.w1(x)))


class AgentNet(nn.Module):
    """Per-agent Q network. `hidden_sizes` = list of hidden layer widths
    (does not include input or output)."""
    def __init__(self, input_dim, hidden_sizes, action_space_size):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        layers.append(nn.Linear(prev, action_space_size))
        self.net = nn.Sequential(*layers)
        _xavier_zero_bias_(self)

    def forward(self, x):
        return self.net(x)


class MixerNet(nn.Module):
    """QMIX mixer with nonnegative hypernetwork-generated weights.

    pre_h_norm scales the agent sum: "sqrt_n", "n" or "none".
    activation is "leaky_relu" or "elu"; both keep monotonicity.
    """
    def __init__(self, state_dim, num_agents, mixing_embed_dim, hypernet_embed=64,
                 scale_by_n=True, pre_h_norm="sqrt_n",
                 activation="leaky_relu", leaky_slope=0.01):
        super().__init__()
        if pre_h_norm not in ("sqrt_n", "n", "none"):
            raise ValueError("pre_h_norm must be 'sqrt_n', 'n', or 'none'")
        if activation not in ("leaky_relu", "elu"):
            raise ValueError("activation must be 'leaky_relu' or 'elu'")
        if not (0.0 < leaky_slope <= 1.0):
            raise ValueError("leaky_slope must be in (0, 1]")
        self.state_dim = state_dim
        self.num_agents = num_agents
        self.mixing_embed_dim = mixing_embed_dim
        self.pre_h_norm = pre_h_norm
        self.activation = activation
        self.leaky_slope = float(leaky_slope)
        self.pre_h_scale = (float(np.sqrt(num_agents)) if pre_h_norm == "sqrt_n"
                            else float(num_agents) if pre_h_norm == "n" else 1.0)

        self.h_w1a = nn.Linear(state_dim, hypernet_embed)
        self.h_w1b = nn.Linear(hypernet_embed, num_agents * mixing_embed_dim)
        self.h_b1a = nn.Linear(state_dim, hypernet_embed)
        self.h_b1b = nn.Linear(hypernet_embed, mixing_embed_dim)
        self.h_w2a = nn.Linear(state_dim, hypernet_embed)
        self.h_w2b = nn.Linear(hypernet_embed, mixing_embed_dim)
        self.h_b2a = nn.Linear(state_dim, hypernet_embed)
        self.h_b2b = nn.Linear(hypernet_embed, 1)

        _xavier_zero_bias_(self)
        bound = 1.0 / np.sqrt(state_dim)
        nn.init.uniform_(self.h_w1b.bias, -bound, bound)
        nn.init.uniform_(self.h_w2b.bias, -bound, bound)

        if scale_by_n:
            scale = float(np.sqrt(num_agents))
            with torch.no_grad():
                for lin in (self.h_w1b, self.h_w2b):
                    lin.weight.div_(scale)
                    lin.bias.div_(scale)

        # Detached snapshots kept for optional external inspection.
        self._last_w1 = None
        self._last_w2 = None
        self._last_pre_h = None

    def forward(self, q, s):
        B = q.shape[0]
        w1 = torch.abs(self.h_w1b(F.relu(self.h_w1a(s)))).view(
            B, self.num_agents, self.mixing_embed_dim)
        b1 = self.h_b1b(F.relu(self.h_b1a(s))).view(B, 1, self.mixing_embed_dim)

        # Runtime normalisation is needed since hypernet weights keep evolving.
        agent_contribution = (q.unsqueeze(1) @ w1) / self.pre_h_scale
        pre_h = agent_contribution + b1
        if self.activation == "leaky_relu":
            h = F.leaky_relu(pre_h, negative_slope=self.leaky_slope)
        else:
            h = F.elu(pre_h)

        w2 = torch.abs(self.h_w2b(F.relu(self.h_w2a(s)))).view(
            B, self.mixing_embed_dim, 1)
        b2 = self.h_b2b(F.relu(self.h_b2a(s))).view(B, 1, 1)
        q_tot = h @ w2 + b2

        self._last_w1 = w1.detach()
        self._last_w2 = w2.detach()
        self._last_pre_h = pre_h.detach()
        return q_tot.view(B)


class QMIX:
    def __init__(self, state_size, action_space_size, num_agents,
                 hidden=(64, 64), mixing_embed_dim=32, hypernet_embed=64,
                 state_mode="concat", team_reward="mean",
                 use_huber_loss=True,
                 use_agent_id=True, use_agent_embedding=False,
                 num_od_pairs=0, od_ids=None, cont_feats=None,
                 od_embed_dim=8, agent_embed_dim=8, agent_embed_hidden=32,
                 mixer_init_scale_by_n=True,
                 normalize_obs=True, lr=3e-4, batch_size=32,
                 buffer_size=2048, max_grad_norm=10.0,
                 eps_init=1.0, eps_decay=0.995, eps_min=0.05,
                 num_epochs=1,
                 seed=0, device="cpu",
                 mixer_pre_h_norm="sqrt_n",
                 mixer_activation="leaky_relu", mixer_leaky_slope=0.01):
        if state_mode not in ("concat", "mean"):
            raise ValueError("state_mode must be 'concat' or 'mean'")
        if team_reward not in ("mean", "sum"):
            raise ValueError("team_reward must be 'mean' or 'sum'")
        if use_agent_id and use_agent_embedding:
            raise ValueError("use_agent_id and use_agent_embedding are mutually exclusive")

        self.device = torch.device(device)
        self.state_size = state_size
        self.action_space_size = action_space_size
        self.num_agents = num_agents
        self.hidden = tuple(hidden)
        self.mixing_embed_dim = mixing_embed_dim
        self.hypernet_embed = hypernet_embed
        self.state_mode = state_mode
        self.team_reward = team_reward
        self.use_huber_loss = bool(use_huber_loss)
        self.use_agent_id = bool(use_agent_id)
        self.use_agent_embedding = bool(use_agent_embedding)
        self.agent_embed_dim = int(agent_embed_dim)
        self.agent_embed_hidden = int(agent_embed_hidden)
        self.od_embed_dim = int(od_embed_dim)
        self.num_od_pairs = int(num_od_pairs)

        self.batch_size = batch_size
        self.buffer_size = buffer_size
        self.max_grad_norm = max_grad_norm
        self.num_epochs = num_epochs
        self.eps = eps_init
        self.eps_decay = eps_decay
        self.eps_min = eps_min

        self.rng = np.random.default_rng(seed)
        # Network init uses torch's global RNG; seed it from the caller.

        if self.use_agent_embedding:
            if od_ids is None:
                raise ValueError("od_ids required when use_agent_embedding=True")
            if cont_feats is None:
                cont_feats = np.zeros((num_agents, 0), dtype=np.float32)
            od_ids = np.asarray(od_ids, dtype=np.int64)
            cont_feats = np.asarray(cont_feats, dtype=np.float32)
            self.od_ids = torch.from_numpy(od_ids).long().to(self.device)
            self.cont_feats = torch.from_numpy(cont_feats).float().to(self.device)
            self.cont_feat_dim = cont_feats.shape[1]
        else:
            self.od_ids = None
            self.cont_feats = None
            self.cont_feat_dim = 0

        self.global_state_size = (num_agents * state_size if state_mode == "concat"
                                  else state_size)

        if self.use_agent_embedding:
            agent_in = state_size + self.agent_embed_dim
        elif self.use_agent_id:
            agent_in = state_size + num_agents
        else:
            agent_in = state_size

        self.agent_net = AgentNet(agent_in, hidden, action_space_size).to(self.device)
        self.mixer_net = MixerNet(
            self.global_state_size, num_agents, mixing_embed_dim, hypernet_embed,
            scale_by_n=mixer_init_scale_by_n,
            pre_h_norm=mixer_pre_h_norm,
            activation=mixer_activation,
            leaky_slope=mixer_leaky_slope,
        ).to(self.device)

        if self.use_agent_embedding:
            self.agent_embedding = AgentEmbedding(
                num_od_pairs=self.num_od_pairs,
                od_embed_dim=self.od_embed_dim,
                cont_feat_dim=self.cont_feat_dim,
                hidden=self.agent_embed_hidden,
                out_dim=self.agent_embed_dim,
            ).to(self.device)
        else:
            self.agent_embedding = None

        self.optimizer = torch.optim.Adam(self._parameters(), lr=lr)
        self.norm = RunningNorm(state_size) if normalize_obs else None

        if self.use_agent_embedding:
            with torch.no_grad():
                self._cached_embeddings = self.agent_embedding(self.od_ids, self.cont_feats)
        else:
            self._cached_embeddings = None

        self.buf_obs, self.buf_act, self.buf_rew = [], [], []
        self.loss = []

    def _parameters(self):
        params = list(self.agent_net.parameters()) + list(self.mixer_net.parameters())
        if self.agent_embedding is not None:
            params += list(self.agent_embedding.parameters())
        return params

    def _normalize(self, obs):
        return self.norm(obs) if self.norm is not None else obs

    def _state(self, obs):
        if self.state_mode == "concat":
            return obs.reshape(obs.shape[0], -1)
        return obs.mean(dim=1)

    def _agent_q_all(self, obs):
        B, N, _ = obs.shape
        x = obs
        if self.use_agent_embedding:
            E = self.agent_embedding(self.od_ids, self.cont_feats)
            x = torch.cat([x, E.unsqueeze(0).expand(B, -1, -1)], dim=-1)
        elif self.use_agent_id:
            oh = torch.eye(N, device=obs.device).unsqueeze(0).expand(B, -1, -1)
            x = torch.cat([x, oh], dim=-1)
        return self.agent_net(x.reshape(B * N, -1)).reshape(B, N, -1)

    def _refresh_cache(self):
        if self.use_agent_embedding:
            with torch.no_grad():
                self._cached_embeddings = self.agent_embedding(self.od_ids, self.cont_feats)

    def act(self, obs, action_mask=None, agent_index=None, greedy=False):
        if agent_index is None:
            agent_index = 0
        o = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        o = self._normalize(o)
        if self.use_agent_embedding:
            e = self._cached_embeddings[agent_index:agent_index + 1]
            o = torch.cat([o, e], dim=1)
        elif self.use_agent_id:
            oh = torch.zeros(1, self.num_agents, device=self.device)
            oh[0, agent_index] = 1.0
            o = torch.cat([o, oh], dim=1)

        with torch.no_grad():
            q = self.agent_net(o)[0]

        valid = (np.arange(self.action_space_size) if action_mask is None
                 else np.flatnonzero(np.asarray(action_mask, dtype=bool)))
        if valid.size == 0:
            raise ValueError("empty action mask")
        if not greedy and self.rng.random() < self.eps:
            return int(self.rng.choice(valid))
        return int(valid[q[valid].argmax().item()])

    def store_episode(self, observations, actions, rewards):
        obs = np.asarray(observations, dtype=np.float32)
        rewards = np.asarray(rewards, dtype=np.float32)
        self.buf_obs.append(obs)
        self.buf_act.append(np.asarray(actions, dtype=np.int64))
        self.buf_rew.append(float(rewards.mean() if self.team_reward == "mean"
                                   else rewards.sum()))
        if self.norm is not None:
            self.norm.update(obs)
        if len(self.buf_obs) > self.buffer_size:
            del self.buf_obs[0], self.buf_act[0], self.buf_rew[0]

    def learn(self):
        n = len(self.buf_rew)
        if n < 2:
            return None
        self.agent_net.train()
        self.mixer_net.train()
        if self.agent_embedding is not None:
            self.agent_embedding.train()

        last = None
        for _ in range(self.num_epochs):
            idx = self.rng.integers(0, n, size=min(self.batch_size, n))
            O = torch.tensor(np.stack([self.buf_obs[i] for i in idx]),
                             dtype=torch.float32, device=self.device)
            A = torch.tensor(np.stack([self.buf_act[i] for i in idx]),
                             dtype=torch.long, device=self.device)
            y = torch.tensor([self.buf_rew[i] for i in idx],
                             dtype=torch.float32, device=self.device)

            O_norm = self._normalize(O)
            state = self._state(O_norm)
            q_all = self._agent_q_all(O_norm)
            q_chosen = q_all.gather(2, A.unsqueeze(-1)).squeeze(-1)
            q_tot = self.mixer_net(q_chosen, state)

            if self.use_huber_loss:
                loss = F.smooth_l1_loss(q_tot, y)
            else:
                loss = F.mse_loss(q_tot, y)

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self._parameters(), self.max_grad_norm)
            self.optimizer.step()

            self.loss.append(float(loss.item()))
            last = float(loss.item())

        self._refresh_cache()
        return last

    def decay_epsilon(self):
        self.eps = max(self.eps_min, self.eps * self.eps_decay)

    def state_dict(self):
        def _cpu(sd):
            return {k: v.detach().cpu() for k, v in sd.items()}
        out = {
            "agent_net": _cpu(self.agent_net.state_dict()),
            "mixer_net": _cpu(self.mixer_net.state_dict()),
            "eps": float(self.eps),
        }
        if self.agent_embedding is not None:
            out["agent_embedding"] = _cpu(self.agent_embedding.state_dict())
        if self.norm is not None:
            out["norm"] = {
                "n": self.norm.n,
                "mean": self.norm.mean.copy(),
                "m2": self.norm.m2.copy(),
            }
        return out

# ------------------------------------------
# Episode loop
#-------------------------------------------
def split_observation(observation):
    if isinstance(observation, dict):
        return (np.asarray(observation["observation"], dtype=np.float64),
                observation.get("action_mask"))
    return np.asarray(observation, dtype=np.float64), None


def run_episode(env, model, agent_index, learn):
    n = len(agent_index)
    obs = np.zeros((n, model.state_size))
    actions = np.zeros(n, dtype=np.int64)
    rewards = np.zeros(n)
    acted = np.zeros(n, dtype=bool)
    rewarded = np.zeros(n, dtype=bool)

    for agent_id in env.agent_iter():
        observation, reward, termination, truncation, _ = env.last()
        i = agent_index[agent_id]
        if termination or truncation:
            if not acted[i]:
                raise RuntimeError(f"agent {agent_id} terminated without acting")
            rewards[i] = reward
            rewarded[i] = True
            env.step(None)
        else:
            if acted[i]:
                raise RuntimeError(f"agent {agent_id} acted more than once in an episode")
            o, mask = split_observation(observation)
            actions[i] = model.act(o, action_mask=mask, agent_index=i, greedy=not learn)
            obs[i] = o
            acted[i] = True
            env.step(int(actions[i]))

    if not (acted.all() and rewarded.all()):
        raise RuntimeError(
            f"{int((~acted).sum())} agents did not act, "
            f"{int((~rewarded).sum())} received no reward")
    if learn:
        model.store_episode(obs, actions, rewards)
        model.learn()
        model.decay_epsilon()
    return rewards


def build_agent_features(machines, agents_df, catalogs, features,
                         num_od_pairs, n_destinations, normalize=True):
    N = len(machines)
    agents_lookup = agents_df.set_index("id")[["origin", "destination", "start_time"]]

    od_ids = np.zeros(N, dtype=np.int64)
    cont_blocks = []

    if "od" in features:
        for i, machine in enumerate(machines):
            row = agents_lookup.loc[int(machine.id)]
            od_ids[i] = int(row["origin"]) * n_destinations + int(row["destination"])

    if "start_time" in features:
        st = np.zeros((N, 1), dtype=np.float32)
        for i, machine in enumerate(machines):
            st[i, 0] = float(agents_lookup.loc[int(machine.id)]["start_time"])
        cont_blocks.append(st)

    if "free_flow_time" in features:
        fft = np.zeros((N, 1), dtype=np.float32)
        for i, machine in enumerate(machines):
            cat = catalogs.get(int(machine.id), [])
            if cat:
                fft[i, 0] = float(cat[0].get("free_flow_time", 0.0))
        cont_blocks.append(fft)

    if cont_blocks:
        cont_feats = np.concatenate(cont_blocks, axis=1).astype(np.float32)
        if normalize:
            mean = cont_feats.mean(axis=0)
            std = cont_feats.std(axis=0)
            std = np.where(std < 1e-6, 1.0, std)
            cont_feats = (cont_feats - mean) / std
    else:
        cont_feats = np.zeros((N, 0), dtype=np.float32)

    return od_ids, cont_feats, cont_feats.shape[1]


def load_human_route_catalogs(path, agent_ids):
    import pandas as pd

    routes_df = pd.read_csv(path)
    required = {"agent_id", "route_id", "probability", "edges"}
    missing = required.difference(routes_df.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {', '.join(sorted(missing))}")

    has_fft = "free_flow_time" in routes_df.columns

    catalogs = {}
    for agent_id, rows in routes_df.groupby("agent_id", sort=False):
        agent_id = int(agent_id)
        rows = rows.sort_values("route_id").reset_index(drop=True)
        route_ids = [int(r) for r in rows["route_id"]]
        if route_ids != list(range(len(route_ids))):
            raise ValueError(f"route ids not contiguous for agent {agent_id}")

        probabilities = rows["probability"].to_numpy(dtype=float, copy=True)
        if not np.isfinite(probabilities).all() or (probabilities <= 0).any():
            raise ValueError(f"invalid route probabilities for agent {agent_id}")
        probabilities /= probabilities.sum()

        ffts = rows["free_flow_time"].to_numpy(dtype=float) if has_fft else np.zeros(len(rows))

        catalogs[agent_id] = []
        for route_id, probability, edges, fft in zip(route_ids, probabilities,
                                                     rows["edges"], ffts):
            edge_list = tuple(str(edges).split())
            if not edge_list:
                raise ValueError(f"empty route for agent {agent_id}")
            catalogs[agent_id].append(
                {"route_id": route_id, "probability": probability,
                 "edges": edge_list, "free_flow_time": float(fft)}
            )

    expected = {int(a) for a in agent_ids}
    if expected != set(catalogs):
        raise ValueError("demand_routes.csv does not match agents.csv")
    return catalogs


def install_auto_routed_humans(env, catalogs, background_ids):
    from routerl.keychain import Keychain as kc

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
            raise RuntimeError(f"no imported route selected for human {agent_id}")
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


def _behavior_to_coeffs(behavior) -> tuple:
    """Return the 4 coefs (tuple) (self, group, human, all) for av_behavior

    Accepts  4 floats (custom behaviors) or a predefined
    behavior name (like selfish)
    """
    if behavior is None:
        raise SystemExit(
            "[qmix_arh] av_behavior is missing from the config."
        )

    if isinstance(behavior, (list, tuple)):
        if len(behavior) != 4:
            raise SystemExit(
                f"[qmix_arh] av_behavior={behavior!r} has {len(behavior)} "
                f"components; expected exactly 4 "
                f"(self_comp, group_comp, human_comp, all_comp)."
            )
        try:
            return tuple(float(x) for x in behavior)
        except (TypeError, ValueError):
            raise SystemExit(
                f"[qmix_arh] av_behavior={behavior!r} has non-numeric coefficients"
            )

    name_to_coeffs = {
        "selfish":       (-1.0,  0.0, 0.0,  0.0),
        "competitive":   (-2.0,  0.0, 1.0,  0.0),
        "collaborative": (-0.5, -0.5, 0.0,  0.0),
        "cooperative":   ( 0.0, -1.0, 0.0,  0.0),
        "social":        (-0.5,  0.0, 0.0, -0.5),
        "altruistic":    ( 0.0,  0.0, 0.0, -1.0),
        "malicious":     ( 0.0,  0.0, 1.0,  0.0),
        "collectivist":  (-0.1, -0.9, 0.0,  0.0),
        "militant":      ( 0.0, -2.0, 1.0,  0.0),
    }
    b = str(behavior).strip().lower()
    if b in name_to_coeffs:
        return name_to_coeffs[b]

    raise SystemExit(
        f"[qmix_arh] unknown av_behavior={behavior!r}. "
        f"Known names: {sorted(name_to_coeffs.keys())}."
    )




def _require_no_selfish_behavior(behavior) -> tuple:
    """print warning and convert av_behavior so it has no selfish component.

        [a, b, c, d]  ->  [0, a+b, c, d]

    """
    coeffs = _behavior_to_coeffs(behavior)
    a, b, c, d = coeffs

    if a == 0.0:
        return coeffs

    converted = (0.0, a + b, c, d)

    lines = [
        "QMIX needs a team reward: no selfish component allowed.",
        "",
        "Averaging the selfish component into the group component:",
        f"    {list(coeffs)}  -->  {list(converted)}",
        "",
        "The selfish coefficient (a) is set to 0 and added to the",
        "group coefficient (b). Coefficients c (human) and d (all)",
        "are kept unchanged.",
        "",
        "Stored as `team_reward_coeff` in exp_config.json.",
    ]
    width = max(len(line) for line in lines)
    bar = "═" * (width + 4)
    print()
    print(f"╔{bar}╗")
    for line in lines:
        print(f"║  {line.ljust(width)}  ║")
    print(f"╚{bar}╝")
    print()

    return converted

def _parse_bool(val):
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.lower() == "true"
    return bool(val)


def main():
    import argparse
    import ast
    import json
    import logging
    import os
    import pickle
    import random
    import sys

    here = os.path.dirname(os.path.abspath(__file__))
    os.chdir(here)
    sys.path.insert(0, os.path.abspath(os.path.join(here, "..")))

    import pandas as pd
    from routerl import TrafficEnvironment
    from tqdm import tqdm
    from utils import (add_model_snapshot_argument, clear_SUMO_files, model_snapshot_path,
                       print_agent_counts, run_metrics_analysis, save_loss_records,
                       script_path_for_config, should_save_model_snapshot)
    from clustered_routes import (AVMaskWrapper, ClusteredRoutesLoader, resolve_route_set,
                                  validate_clustered_route_set)

    parser = argparse.ArgumentParser()
    parser.add_argument("--id", type=str, required=True)
    parser.add_argument("--project", type=str, default=None)
    parser.add_argument("--env-conf", type=str, default="config1")
    parser.add_argument("--task-conf", type=str, required=True)
    parser.add_argument("--alg-conf", type=str, required=True)
    parser.add_argument("--net", type=str, required=True)
    parser.add_argument("--env-seed", type=int, default=42)
    parser.add_argument("--torch-seed", type=int, default=42)
    parser.add_argument("--route-set", type=str, default=None)
    parser.add_argument("--skip-metrics", action="store_true", default=False)
    add_model_snapshot_argument(parser)
    args = parser.parse_args()

    ALGORITHM = "qmix"
    exp_id = args.id
    alg_config = args.alg_conf
    env_config = args.env_conf
    task_config = args.task_conf
    network = args.net
    env_seed = args.env_seed
    torch_seed = args.torch_seed
    route_set = resolve_route_set(network, args.route_set)
    save_model_every = args.save_model_every

    print("### starting experiment ###")
    print(f"algorithm: {ALGORITHM.upper()} (auto-routed humans, torch)")
    print(f"exp id: {args.id}")
    print(f"network: {network}")
    print(f"env seed: {args.env_seed}")
    print(f"alg seed: {args.torch_seed}")
    print(f"alg config: {args.alg_conf}")
    print(f"env config: {args.env_conf}")
    print(f"task config: {args.task_conf}")
    print(f"route set: {route_set}")
    print(f"metrics will {'NOT ' if args.skip_metrics else ''}be computed after the experiment\n")

    logging.getLogger("matplotlib").setLevel(logging.ERROR)
    random.seed(args.env_seed)
    np.random.seed(args.env_seed)
    torch.manual_seed(args.torch_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.torch_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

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

    # set params as variables in this script
    for key, value in params.items():
        globals()[key] = value
    p = params  

    
    av_behavior_coeffs = _require_no_selfish_behavior(p.get("av_behavior"))
    p["team_reward_coeff"] = list(av_behavior_coeffs)

        
    custom_network_folder = f"../networks/{network}"
    phases = [1,
              p["human_learning_episodes"] + 1,
              p["human_learning_episodes"] + int(p["training_eps"]) + 1]
    phase_names = ["auto-routed human baseline", "mutation and AV learning", "testing phase"]
    base_results_dir = os.environ.get("RESULTS_BASE_DIR", "../results")
    records_folder = os.path.join(base_results_dir, args.id)
    plots_folder = os.path.join(records_folder, "plots")

    with open(os.path.join(custom_network_folder, f"od_{network}.txt"),
              "r", encoding="utf-8") as f:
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
        raise ValueError("background bus ids missing or duplicated")
    if background_ids.intersection(str(a) for a in agents_df["id"]):
        raise ValueError("background bus ids overlap with RouteRL agent ids")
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
        raise ValueError("clustered route set does not cover the demand")

    num_machines = int(num_agents * p["ratio_machines"])
    total_episodes = p["human_learning_episodes"] + p["training_eps"] + p["test_eps"]
    num_od_pairs = len(origins) * len(destinations)

    dump_config = dict(p)
    if args.project is not None:
        dump_config["project"] = args.project
    dump_config.update(
        network=network, env_seed=args.env_seed, torch_seed=args.torch_seed,
        env_config=args.env_conf, task_config=args.task_conf, alg_config=args.alg_conf,
        script=script_path_for_config(__file__), algorithm=ALGORITHM,
        num_agents=num_agents, num_machines=num_machines,
        human_learning=False, should_humans_adapt=False,
        human_routing="per_agent_imported_distribution",
        demand_routes_file=f"networks/{network}/demand_routes.csv",
        background_traffic_file=f"networks/{network}/background_buses.rou.xml",
        background_bus_count=len(background_ids), route_set=route_set,
        number_of_paths=number_of_paths, use_clustered_routes=True,
        use_action_masks=True)
    if save_model_every is not None:
        dump_config["save_model_every"] = save_model_every
    with open(os.path.join(records_folder, "exp_config.json"), "w", encoding="utf-8") as f:
        json.dump(dump_config, f, indent=4)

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
                "alpha": p["human_alpha"],
                "beta": p["human_beta"],
                "beta_randomness": p["human_beta_randomness"],
                "deterministic": p["human_deterministic"],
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

    routing_episode = 0
    pbar = tqdm(total=total_episodes, desc="auto-routed human baseline")
    for _ in range(p["human_learning_episodes"]):
        sample_human_routes(env, route_catalogs, action_masks, args.env_seed, routing_episode)
        routing_episode += 1
        env.step()
        pbar.update()

    env.mutation(disable_human_learning=True, mutation_start_percentile=-1)
    print_agent_counts(env)
    obs_dim = env.observation_space(env.possible_agents[0]).shape[0]
    env = AVMaskWrapper(env, action_masks)

    machines = list(env.machine_agents)
    agent_index = {str(a.id): i for i, a in enumerate(machines)}

    use_agent_id = _parse_bool(p.get("use_agent_id", True))
    use_agent_embedding = _parse_bool(p.get("use_agent_embedding", False))
    mixer_init_scale_by_n = _parse_bool(p.get("mixer_init_scale_by_n", True))

    od_ids = None
    cont_feats = None
    if use_agent_embedding:
        feature_names = p.get("agent_features", ["od", "start_time", "free_flow_time"])
        print(f"[qmix_arh] building agent features: {feature_names}")
        od_ids, cont_feats, _ = build_agent_features(
            machines=machines, agents_df=agents_df, catalogs=route_catalogs,
            features=feature_names, num_od_pairs=num_od_pairs,
            n_destinations=len(destinations), normalize=True)
        print(f"[qmix_arh] num_od_pairs={num_od_pairs} "
              f"od_embed_dim={p.get('od_embed_dim', 8)} "
              f"agent_embed_dim={p.get('agent_embed_dim', 8)}")

    # Fallbacks so qmix.py-format configs can run without KeyError.
    eps_init  = p.get("eps_init",  p.get("temp_init",  1.0))
    eps_decay = p.get("eps_decay", p.get("temp_decay", 0.995))
    eps_min   = p.get("eps_min",   p.get("temp_min",   0.05))

    # qmix.py has no `hidden`; fall back to a default.
    hidden = p.get("hidden", [64, 64])
    
    # Fallbacks for configs that don't have these keys.
    state_mode    = p.get("state_mode", "concat")
    team_reward   = p.get("team_reward", "mean")
    normalize_obs = p.get("normalize_obs", True)

    model = QMIX(
        state_size=obs_dim,
        action_space_size=machines[0].action_space_size,
        num_agents=len(machines),
        hidden=hidden,
        mixing_embed_dim=p["mixing_embed_dim"],
        hypernet_embed=p["hypernet_embed"],
        state_mode    = state_mode,
        team_reward= team_reward,
        use_huber_loss=p["use_huber_loss"],
        use_agent_id=use_agent_id,
        use_agent_embedding=use_agent_embedding,
        num_od_pairs=num_od_pairs,
        od_ids=od_ids,
        cont_feats=cont_feats,
        od_embed_dim=p.get("od_embed_dim", 8),
        agent_embed_dim=p.get("agent_embed_dim", 8),
        agent_embed_hidden=p.get("agent_embed_hidden", 32),
        mixer_init_scale_by_n=mixer_init_scale_by_n,
        normalize_obs= normalize_obs,
        lr=p["lr"],
        batch_size=p["batch_size"],
        buffer_size=p["buffer_size"],
        max_grad_norm=p["max_grad_norm"],
        eps_init=eps_init,
        eps_decay=eps_decay,
        eps_min=eps_min,
        num_epochs=p["num_epochs"],
        seed=args.torch_seed,
        device=device,
        mixer_pre_h_norm=p.get("mixer_pre_h_norm", "sqrt_n"),
        mixer_activation=p.get("mixer_activation", "leaky_relu"),
        mixer_leaky_slope=float(p.get("mixer_leaky_slope", 0.01)),
    )

    print(f"[qmix_arh] use_agent_id={model.use_agent_id} "
          f"use_agent_embedding={model.use_agent_embedding} "
          f"mixer_init_scale_by_n={mixer_init_scale_by_n}")

    pbar.set_description("AV learning")
    os.makedirs(plots_folder, exist_ok=True)
    for episode in range(p["training_eps"]):
        env.reset()
        sample_human_routes(env, route_catalogs, action_masks, args.env_seed, routing_episode)
        routing_episode += 1
        run_episode(env, model, agent_index, learn=True)

        completed = episode + 1
        if should_save_model_snapshot(completed, p["training_eps"], save_model_every):
            with open(model_snapshot_path(records_folder, completed, "pkl"), "wb") as f:
                pickle.dump({"training_episode": completed, **model.state_dict()}, f)
        if episode % p["plot_every"] == 0:
            env.plot_results()
        pbar.update()

    pbar.set_description("testing")
    for _ in range(p["test_eps"]):
        env.reset()
        sample_human_routes(env, route_catalogs, action_masks, args.env_seed, routing_episode)
        routing_episode += 1
        run_episode(env, model, agent_index, learn=False)
        pbar.update()

    pbar.close()
    env.plot_results()
    save_loss_records(
        records_folder,
        ({"iteration": i, "loss": v} for i, v in enumerate(model.loss, start=1)),
        columns=["iteration", "loss"],
    )

    env.stop_simulation()
    clear_SUMO_files(os.path.join(records_folder, "SUMO_output"),
                     os.path.join(records_folder, "episodes"),
                     remove_additional_files=True)
    if not args.skip_metrics:
        run_metrics_analysis(args.id, results_folder=base_results_dir)


if __name__ == "__main__":
    main()