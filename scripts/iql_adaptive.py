"""Adaptive CAV route generation with independent tabular Q-learning.

Run from the URB root, changing ID and seeds for each replication.
python scripts/iql_adaptive.py --id ar_ing40_ing_600_40 --net ingolstadt_custom2 \
  --env-conf ingolstadt_adaptive4 --task-conf selfish_40 --alg-conf ing_600 \
  --env-seed 40 --torch-seed 40 --project bonk

Four concurrent slots per OD. Each CAV learns mean return by constant-step
updates of its chosen slot with its own negative travel time. The model seed
controls one NumPy stream per CAV. The policy uses one state per CAV.
It ignores ETA observations. Initial route generation retains RouteRL's
weight="time". With JanuX 1.1.0, graph edges carry "travel_time", so the
initial sampling potentials use unit costs. Adaptive proposals use seconds.
After training days 16 and 44 (ing_600), propose a shortest path using nominal
edge and turn times, then costs adjusted by observed intermediate CAV exit
times. Preserve any slot tied for best for any CAV of the OD. A new path
replaces the lowest mean-Q eligible slot. Reset only its Q values.
This shared generator uses additional observations. Over training a CAV may
encounter six physical paths. HDVs keep their initial set. Both Q values and
the final physical catalogue are frozen for greedy evaluation.

The four alternate configs vary update times, smoothing or learning rate.
test.json is reserved for URB's integration test, using TraCI. The main
experiment needs a compatible libsumo installation, SUMO_HOME and RouteRL.
--check-config validates inputs without simulation. --skip-metrics defers
analysis/metrics.py. Extra files such as cav_route_history.csv stay local.
For a CAV use the last row for its OD and slot with from_episode <= episode.
For a human always use the initial catalogue. Use the complete metrics CSV
for submission and retain a separate result directory for each seed.
"""

import argparse
import ast
import csv
import hashlib
import heapq
import itertools
import json
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NAME = "iql_adaptive"


def software():
    manifest = {"python": sys.version.split()[0]}
    for package in (
        "routerl-nightly",
        "routerl",
        "janux",
        "pandas",
        "numpy",
        "networkx",
        "libsumo",
        "traci",
        "sumolib",
    ):
        try:
            manifest[package] = version(package)
        except PackageNotFoundError:
            pass
    if "routerl-nightly" in manifest and "routerl" in manifest:
        print(
            "Check which RouteRL distribution is imported. Both are installed.",
            flush=True,
        )
    return manifest


def tag(s):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", s):
        raise argparse.ArgumentTypeError(
            "Use an alphanumeric first character and safe filename characters"
        )
    return s


def dump(p, d):
    p.write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def allowed(l):
    return (
        "allow" not in l.attrib
        or "passenger" in l.get("allow").split()
        or "all" in l.get("allow").split()
    ) and not {"all", "passenger"}.intersection(l.get("disallow", "").split())


def travel(l):
    return float(l.get("length")) / float(l.get("speed"))


class Scene:
    def __init__(self, path, strict):
        self.strict = strict
        self.ends = ast.literal_eval((path / f"od_{path.name}.txt").read_text())
        with (path / "agents.csv").open() as f:
            agents = sorted(csv.DictReader(f), key=lambda r: int(r["id"]))
        self.n = len(agents)
        self.od = [(int(a["origin"]), int(a["destination"])) for a in agents]
        times = [int(a["start_time"]) for a in agents]
        if [int(a["id"]) for a in agents] != list(range(self.n)):
            raise ValueError("Expected agent IDs starting at zero")
        if strict and (self.n != 1035 or min(np.diff(times)) < 0):
            raise ValueError("Expected the original Ingolstadt population")
        self.last = max(times)
        net = ET.parse(path / f"{path.name}.net.xml")
        lanes = {l.get("id"): l for l in net.iter("lane") if allowed(l)}
        free = {
            e.get("id"): min(travel(l) for l in e.findall("lane") if allowed(l))
            for e in net.findall("edge")
            if not e.get("id").startswith(":")
            and any(allowed(l) for l in e.findall("lane"))
        }
        turn = {}
        arcs = defaultdict(set)
        for c in net.iter("connection"):
            u, v = c.get("from"), c.get("to")
            if u not in free or v not in free or c.get("dir") in ("t", "T"):
                continue
            if (
                u + "_" + c.get("fromLane") not in lanes
                or v + "_" + c.get("toLane") not in lanes
                or c.get("via") not in lanes
            ):
                continue
            secs = travel(lanes[c.get("via")])
            arcs[u].add(v)
            turn[u, v] = min(turn.get((u, v), float("inf")), secs)

        self.free, self.turn, self.arcs = free, turn, arcs

    def endpoints(self, od):
        return self.ends["origins"][od[0]], self.ends["destinations"][od[1]]

    def shortest(self, od, weight):
        free, turn, arcs = self.free, self.turn, self.arcs
        a, b = od
        q = [(0.0, a, (a,))]
        seen = set()
        while q:
            s, u, r = heapq.heappop(q)
            if u in seen:
                continue
            if u == b:
                return r
            seen.add(u)
            for v in sorted(arcs[u]):
                if v in seen:
                    continue
                step = (
                    free[u] + turn[u, v]
                    if weight is None
                    else weight.get((u, v), free[u] + turn[u, v])
                )
                heapq.heappush(q, (s + step, v, r + (v,)))
        return None

    def cost(self, p):
        free, turn = self.free, self.turn
        return sum(free[u] + turn[u, v] for u, v in itertools.pairwise(p)) + free[p[-1]]


def catalogue(directory, scene):
    data = pd.read_csv(directory / "routes.csv")
    xml = ET.parse(directory / "route.rou.xml")
    physical = {
        r.attrib["id"]: tuple(r.attrib["edges"].split()) for r in xml.findall("route")
    }
    paths, ff = {}, {}
    for (o, d), rows in data.groupby(["origins", "destinations"]):
        group = (int(o), int(d))
        routes = [tuple(x.split()) for x in rows.path]
        if len(routes) != 4 or (scene.strict and len(set(routes)) != 4):
            raise ValueError(f"Expected four distinct routes for {group}")
        for k, r in enumerate(routes):
            if (r[0], r[-1]) != scene.endpoints(group) or r != physical[f"{o}_{d}_{k}"]:
                raise ValueError(f"Endpoint or XML mismatch for {group}, slot {k}")
        paths[group] = routes
        ff[group] = rows.free_flow_time.to_list()
    if not set(scene.od).issubset(paths) or (
        scene.strict and (len(paths) != 306 or len(physical) != 1224)
    ):
        raise ValueError("Incomplete network catalogue")
    initial = np.array([ff[g] for g in scene.od])
    if scene.strict and not ((initial >= 0) & (initial < 100)).all():
        raise ValueError("ETA outside single-state discretization")
    return paths, initial


class Pool:
    def __init__(self, scene, base, C, params):
        self.scene = scene
        self.paths = {od: list(rows) for od, rows in base.items()}
        self.first, self.second = params["after_days"]
        self.smoothing = params["smoothing"]
        self.ids = set(C)
        self.groups = defaultdict(list)
        for j, i in enumerate(C):
            self.groups[scene.od[i]].append(j)
        self.flows = defaultdict(lambda: [0.0, 0])
        self.changes = {}
        self.log = []

    def track(self, day):
        return self.first <= day < self.second

    def observe(self, path):
        # Track intermediate edges only. Store sum and count (sufficient statistics).
        for v in ET.parse(path).findall("vehicle"):
            if int(v.get("id")) not in self.ids:
                continue
            route = v.find("route")
            edges = route.get("edges").split()
            ts = [float(v.get("depart"))] + list(
                map(float, route.get("exitTimes").split())
            )
            if len(ts) != len(edges) + 1 or min(ts) < 0:
                continue
            for j in range(1, len(edges) - 1):
                row = self.flows[edges[j], edges[j + 1]]
                row[0] += ts[j + 1] - ts[j]
                row[1] += 1

    def weights(self):
        free, turn = self.scene.free, self.scene.turn
        if not self.flows:
            raise RuntimeError("No exit time observations for traffic-aware exchange")
        return {
            (u, v): free[u]
            + turn[u, v]
            + max(0.0, (total - n * free[u]) / (n + self.smoothing))
            for (u, v), (total, n) in self.flows.items()
            if (u, v) in turn
        }

    def before(self, day, q):
        if day == self.first:
            self.exchange(1, {}, q)
        if day == self.second:
            self.exchange(2, self.weights(), q)

    def exchange(self, stage, weights, q):
        for od, rows in self.groups.items():
            routes = self.paths[od]
            ends = self.scene.endpoints(od)
            p = self.scene.shortest(ends, weights)
            if not p or p in routes:
                continue
            values = q[rows]
            protected = (values == values.max(axis=1, keepdims=True)).any(axis=0)
            available = np.flatnonzero(~protected)
            if not len(available):
                continue
            k = int(min(available, key=lambda a: values[:, a].mean()))
            if (
                len(set(p)) != len(p)
                or (p[0], p[-1]) != ends
                or self.scene.cost(p) >= 6000
            ):
                raise ValueError(f"Invalid proposal: {od}")
            self.log.append(
                {
                    "stage": stage,
                    "origin": od[0],
                    "destination": od[1],
                    "slot": k,
                    "count": len(rows),
                    "old": list(routes[k]),
                    "new": list(p),
                }
            )
            self.changes[(*od, k)] = routes[k] = p
            q[rows, k] = 0.0

    def totals(self):
        return [[u, v, total, n] for (u, v), (total, n) in self.flows.items()]


class RecorderConnection:
    """Optionally enable exit-time recording for exactly the next SUMO load."""

    def __init__(self, base):
        self.base = base
        self.next_output = None

    def __getattr__(self, name):
        return getattr(self.base, name)

    def load(self, args):
        args = list(args)
        if self.next_output is not None:
            args.extend(
                [
                    "--vehroute-output",
                    str(self.next_output),
                    "--vehroute-output.exit-times",
                    "true",
                ]
            )
            self.next_output = None
        return self.base.load(args)


class RouteInterface:
    def __init__(self, env, initial, pool, output):
        self.env = env
        self.sim = env.simulator
        self.original_add = self.sim.add_vehicle
        self.connection = RecorderConnection(self.sim.sumo_connection)
        self.sim.sumo_connection = self.connection
        self.sim.add_vehicle = self.add
        self.initial, self.pool, self.output = initial, pool, Path(output)
        self.scheduled = None
        self.checked = set()

    def begin(self, j):
        self.checked.clear()
        if self.pool.track(j):
            self.scheduled = self.output / f"training_exits_{j + 1}.xml"
            if self.scheduled.exists():
                raise FileExistsError(self.scheduled)
        else:
            self.scheduled = None
        self.connection.next_output = self.scheduled
        self.env.reset()
        if self.connection.next_output:
            raise RuntimeError("The installed RouteRL did not load the next SUMO day")
        for (o, d, k), p in self.pool.changes.items():
            self.connection.route.add(f"C{o}_{d}_{k}", list(p))

    def add(self, row):
        from routerl import Keychain as kc

        i = int(row[kc.AGENT_ID])
        od = (int(row[kc.AGENT_ORIGIN]), int(row[kc.AGENT_DESTINATION]))
        k = int(row[kc.ACTION])
        key = (*od, k)
        cav = row[kc.AGENT_KIND] == kc.TYPE_MACHINE
        if (
            od != self.pool.scene.od[i]
            or (i in self.pool.ids) != cav
            or i in self.checked
            or not 0 <= k < 4
        ):
            raise ValueError(f"Unexpected vehicle or action {i} {key}")
        if cav and key in self.pool.changes:
            # Use RouteRL's original insertion and waiting-list logic.
            cache = self.sim.route_id_cache
            prev = cache.get(key)
            cache[key] = f"C{od[0]}_{od[1]}_{k}"
            try:
                self.original_add(row)
            finally:
                if prev is None:
                    cache.pop(key, None)
                else:
                    cache[key] = prev
        else:
            self.original_add(row)
        actual = tuple(self.connection.vehicle.getRoute(str(i)))
        expected = (self.pool.paths if cav else self.initial)[od][k]
        if actual != tuple(expected):
            raise RuntimeError(f"SUMO route mismatch for {i}, {key}")
        self.checked.add(i)

    def finish(self):
        if len(self.checked) != self.pool.scene.n:
            raise RuntimeError("Missing vehicle insertions")
        if self.scheduled:
            # With TraCI, load() may return before SUMO closes the preceding XML.
            # A read on the new simulation waits for the reload to finish.
            self.connection.simulation.getTime()
            self.pool.observe(self.scheduled)
            self.scheduled.unlink()


class Tabular:
    def __init__(self, ids, seed, cfg):
        self.ids = np.array(ids, dtype=int)
        self.rng = [np.random.default_rng(seed + j) for j in range(len(ids))]
        self.q = np.zeros((len(ids), 4), dtype=float)
        self.cfg = cfg
        self.eps = cfg["eps_init"]

    def choose(self, training):
        eps = self.eps if training else 0
        greedy = self.q == self.q.max(axis=1, keepdims=True)
        a = {}
        for j, r in enumerate(self.rng):
            if r.random() < eps:
                act = r.integers(4)
            else:
                winners = np.flatnonzero(greedy[j])
                act = winners[0] if len(winners) == 1 else r.choice(winners)
            a[str(self.ids[j])] = int(act)
        return a

    def update(self, actions, rewards):
        where = np.arange(len(self.ids)), np.array([actions[str(i)] for i in self.ids])
        y = np.array([rewards[str(i)] for i in self.ids])
        delta = y - self.q[where]
        self.q[where] += self.cfg["lr"] * delta
        self.eps = max(self.cfg["eps_min"], self.eps * self.cfg["eps_decay"])
        return float(np.mean(delta**2))


def extract(env, N):
    from routerl import Keychain as kc

    rows = env.last_episode_travel_times
    if len(rows) != N or {int(r[kc.AGENT_ID]) for r in rows} != set(range(N)):
        raise ValueError("Invalid daily records")
    actions = np.empty(N, dtype=np.int8)
    times = np.empty(N, dtype=np.int32)
    for r in rows:
        i = int(r[kc.AGENT_ID])
        actions[i] = int(r[kc.ACTION])
        secs = float(r[kc.TRAVEL_TIME]) * 60
        if not (0 < secs < 6000) or abs(round(secs) - secs) > 1e-8:
            raise ValueError("Outside checked time range")
        times[i] = round(secs)
        if (
            r[kc.AGENT_KIND] == kc.TYPE_MACHINE
            and abs(-r[kc.TRAVEL_TIME] - env.rewards[str(i)]) > 1e-8
        ):
            raise ValueError("Expected selfish reward")
    return actions, times


def config(args):
    p = {}
    for d, key in [
        (f"algo_config/{NAME}", args.alg_conf),
        ("env_config", args.env_conf),
        ("task_config", args.task_conf),
    ]:
        conf = json.loads((ROOT / "config" / d / (key + ".json")).read_text())
        conf.pop("desc", None)
        if p.keys() & conf.keys():
            raise ValueError(f"Conflicting keys in {key}")
        p.update(conf)
    if args.alg_conf == "test":
        if (args.env_conf, args.task_conf) != ("test", "test") or p[
            "number_of_paths"
        ] != 4:
            raise ValueError("Use the three URB test configurations together")
        # As in iql_tabular.py, use RouteRL's generator without action masks.
        p["use_clustered_routes"] = False
        return p
    if (args.net, args.env_conf, args.task_conf) != (
        "ingolstadt_custom2",
        "ingolstadt_adaptive4",
        "selfish_40",
    ):
        raise ValueError(
            "Full runs use Ingolstadt, ingolstadt_adaptive4 and selfish_40"
        )
    method = p["route_update"]
    a, b = p["after_days"]
    # Some URB task files omit this optional coefficient. Only selfish rewards are supported.
    valid = (
        0 < a < b < p["training_eps"]
        and p["smoothing"] >= 0
        and 0 < p["lr"] <= 1
        and 0 <= p["eps_min"] <= p["eps_init"] <= 1
        and 0 < p["eps_decay"] <= 1
        and p["number_of_paths"] == 4
        and not p["use_clustered_routes"]
        and p["hdv_menu"] == "fixed"
        and not p["should_humans_adapt"]
        and p["ratio_machines"] == 0.4
        and p["av_behavior"] == "selfish"
        and p["bin_width"] == 100
        and p["observations"] == "trip_info_eta"
        and p["human_model"] == "gawron"
        and p["save_every"] == 5
        and p["test_eps"] == 100
        and p["human_alpha"] == 0.2
        and p["human_beta"] == 1.5
        and p["human_beta_randomness"] == 0.1
        and not p["human_deterministic"]
        and p.get("marginal_cost_coefficient_beta", 0) == 0
        and p["human_learning_episodes"] == 300
        and p["path_gen_workers"] > 0
        and p["path_gen_weight"] == "time"
        and p["use_libsumo"]
        and method == "adapt"
        and p["allowed_cav_rounds"] == 2
        and p["allow_cav_link_exits"]
        and 0 <= args.env_seed < 2**31
        and p["eval_seed_offset"] == 0
    )
    if not valid:
        raise ValueError(
            "This runner supports only the documented adaptive-four scenario."
        )
    return p



def _libsumo_version():
    """Support both pip and system installations of libsumo."""
    try:
        return version("libsumo")
    except PackageNotFoundError:
        import libsumo
        try:
            return str(libsumo.getVersion()[1]).split()[-1]
        except (AttributeError, RuntimeError):
            return "system-libsumo-unknown"


def run(args):
    p = config(args)
    technical = args.alg_conf == "test"
    model_seed = args.env_seed if args.torch_seed is None else args.torch_seed
    if not 0 <= model_seed < 2**31 or args.save_model_every < 0:
        raise ValueError("Invalid model seed or snapshot interval")
    net = ROOT / "networks" / args.net
    from routerl import TrafficEnvironment
    from utils import clear_SUMO_files, script_path_for_config

    scene = Scene(net, strict=not technical)
    N = scene.n
    if not args.skip_metrics and not (ROOT / "analysis/metrics.py").exists():
        raise FileNotFoundError(
            "Run from an URB checkout containing analysis/metrics.py"
        )
    if technical:
        from tempfile import TemporaryDirectory

        tempdir = TemporaryDirectory(prefix="urb_iql_adaptive_")
        records = Path(tempdir.name)
    else:
        records = ROOT / "results"
    out = records / args.id
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(net / "agents.csv", out / "agents.csv")
    nw, nt, ne = (p[k] for k in ("human_learning_episodes", "training_eps", "test_eps"))
    total = nw + nt + ne
    Cn = int(N * p["ratio_machines"])
    script_key = script_path_for_config(__file__)
    config_out = dict(
        p,
        network=args.net,
        env_seed=args.env_seed,
        torch_seed=model_seed,
        save_model_every=args.save_model_every,
        env_config=args.env_conf,
        task_config=args.task_conf,
        source_task_config=args.task_conf,
        source_task_sha256=digest(
            ROOT / "config" / "task_config" / (args.task_conf + ".json")
        ),
        technical_check=technical,
        alg_config=args.alg_conf,
        num_agents=N,
        num_machines=Cn,
        algorithm=NAME,
        script=script_key,
        initial_menus="routerl",
        scenario="adaptive_four_slot_cav",
        sumo_version=_libsumo_version() if p["use_libsumo"] else "TraCI",
    )
    dump(
        out / "adaptive_software.json",
        dict(
            software(),
            policy_seed=model_seed,
            script_sha256=digest(Path(__file__)),
            algorithm_file=digest(
                ROOT / "config" / "algo_config" / NAME / (args.alg_conf + ".json")
            ),
            environment_file=digest(
                ROOT / "config" / "env_config" / (args.env_conf + ".json")
            ),
            demand_sha256=digest(net / "agents.csv"),
        ),
    )
    if args.project:
        config_out["project"] = args.project
    dump(out / "exp_config.json", config_out)
    env = TrafficEnvironment(
        seed=args.env_seed,
        create_agents=False,
        create_paths=True,
        save_detectors_info=False,
        agent_parameters={
            "new_machines_after_mutation": Cn,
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
            "network_name": args.net,
            "custom_network_folder": str(net),
            "sumo_type": "sumo",
            "simulation_timesteps": scene.last,
            "daily_reseed": False,
            "use_sumo_teleport": False,
            "stuck_time": 600,
            "use_libsumo": p["use_libsumo"],
        },
        plotter_parameters={
            "phases": [1, nw + 1, nw + nt + 1],
            "phase_names": ["Human stabilization", "CAV learning", "Testing"],
            "smooth_by": p["smooth_by"],
            "plot_choices": p["plot_choices"],
            "records_folder": str(out),
            "plots_folder": str(out / "plots"),
        },
        path_generation_parameters={
            "origins": scene.ends["origins"],
            "destinations": scene.ends["destinations"],
            "number_of_paths": p["number_of_paths"],
            "beta": p["path_gen_beta"],
            "weight": p["path_gen_weight"],
            "num_samples": p["num_samples"],
            "path_gen_workers": p["path_gen_workers"],
            "visualize_paths": False,
        },
    )
    base, _ = catalogue(out, scene)
    audit_file = out / "adaptive_software.json"
    manifest = json.loads(audit_file.read_text())
    manifest["initial_paths_sha256"] = digest(out / "routes.csv")
    dump(audit_file, manifest)
    config_out["network_sha256"] = digest(net / (args.net + ".net.xml"))
    dump(out / "exp_config.json", config_out)
    aa = np.empty((total, N), dtype=np.int8)
    tt = np.empty((total, N), dtype=np.int32)
    tel = np.zeros(total, dtype=np.int32)
    loss = []
    env.start()
    try:
        actual = env.simulator.sumo_connection.getVersion()[1].split()[-1]
        if not p["use_libsumo"]:
            config_out["sumo_version"] = actual
            dump(out / "exp_config.json", config_out)
        elif actual != config_out["sumo_version"]:
            raise ValueError(f"SUMO library and connection versions disagree: {actual}")
        if actual != "1.27.1":
            print(
                "This SUMO version differs from the pilot. Use the same version for all comparison arms.",
                flush=True,
            )
        env.reset()
        for d in range(nw):
            env.last_episode_had_teleports = False
            env.step()
            aa[d], tt[d] = extract(env, N)
            tel[d] = int(env.last_episode_had_teleports)
            if (d + 1) % 25 == 0 or d + 1 == nw:
                print("Human days", d + 1, flush=True)
        env.mutation(disable_human_learning=True, mutation_start_percentile=-1)
        ids = [int(m.id) for m in env.machine_agents]
        if len(set(ids)) != Cn:
            raise ValueError("Incorrect mutation")
        policy = Tabular(ids, model_seed, p)
        pool = Pool(
            scene,
            base,
            ids,
            {"after_days": p["after_days"], "smoothing": p["smoothing"]},
        )
        interface = RouteInterface(env, base, pool, out)
        for j in range(nt + ne):
            # Keep the environment random stream running across the train/test boundary.
            if j < nt:
                pool.before(j, policy.q)
            interface.begin(j)
            actions = policy.choose(j < nt)
            for _ in range(Cn):
                env.step(actions[env.agent_selection])
            if env.day != nw + j + 1:
                raise ValueError("Incomplete day")
            interface.finish()
            aa[nw + j], tt[nw + j] = extract(env, N)
            tel[nw + j] = int(env.last_episode_had_teleports)
            if j < nt:
                loss.append((nw + j + 1, policy.update(actions, env.rewards)))
                if args.save_model_every and (
                    (j + 1) % args.save_model_every == 0 or j + 1 == nt
                ):
                    saved_folder = out / "models"
                    saved_folder.mkdir(exist_ok=True)
                    np.savez_compressed(
                        saved_folder / f"day_{j + 1}.npz",
                        C=policy.ids,
                        Q=policy.q,
                        epsilon=policy.eps,
                        exchanges=json.dumps(pool.log),
                        initial_paths_sha256=manifest["initial_paths_sha256"],
                    )
            if (j + 1) % 25 == 0 or j + 1 == nt + ne:
                print("Mixed days", j + 1, "replacements", len(pool.log), flush=True)
    finally:
        env.stop_simulation()
    np.savez_compressed(
        out / "route_audit.npz",
        a=aa,
        tt=tt,
        C=policy.ids,
        Q=policy.q,
        days_with_removal=tel,
    )
    dump(out / "route_exchanges.json", pool.log)
    # SUMO action IDs alone do not identify a physical path in this setting.
    with (out / "cav_route_history.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["from_episode", "origin", "destination", "slot", "path"])
        for od in sorted(pool.groups):
            for k, edges in enumerate(base[od]):
                writer.writerow([nw + 1, *od, k, " ".join(edges)])
        for update in pool.log:
            writer.writerow(
                [
                    nw + p["after_days"][update["stage"] - 1] + 1,
                    update["origin"],
                    update["destination"],
                    update["slot"],
                    " ".join(update["new"]),
                ]
            )
    dump(out / "link_observations.json", pool.totals())
    (out / "losses").mkdir(exist_ok=True)
    with (out / "losses/losses.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "loss"])
        writer.writerows(loss)
    saved = np.arange(1, total + 1) % p["save_every"] == 0
    test = np.arange(total) >= nw + nt
    for i in np.flatnonzero(saved):
        if not (out / f"episodes/ep{i + 1}.csv").is_file():
            raise RuntimeError(f"No episode {i + 1}")
    local = float(np.round(tt[saved & test][:, ids] / 60, 2).mean() * 60)
    summary = {
        "t_CAV_local_s": local,
        "all_days_CAV_s": float(tt[test][:, ids].mean()),
        "test_days_with_removal": int(tel[test].sum()),
        "insertions_checked": (nt + ne) * N,
        "first_round": sum(v["stage"] == 1 for v in pool.log),
        "second_round": sum(v["stage"] == 2 for v in pool.log),
    }
    dump(out / "adaptive_check.json", summary)
    print("Local cross-check (s)", summary, flush=True)
    # Align output filenames with the RouteRL episode counter, as in stock IQL.
    # Reset loads can emit extra empty XML files.
    clear_SUMO_files(
        str(out / "SUMO_output"), str(out / "episodes"), remove_additional_files=True
    )
    for i in np.flatnonzero(saved):
        for prefix in ("detailed_sumo_stats", "sumo_stats"):
            if not (out / f"SUMO_output/{prefix}_{i + 1}.xml").is_file():
                raise RuntimeError(f"Missing SUMO data for day {i + 1}")
    if not args.no_plots:
        (out / "plots").mkdir(exist_ok=True)
        env.plot_results()
    if not args.skip_metrics:
        subprocess.run(
            [
                sys.executable,
                "analysis/metrics.py",
                "--id",
                args.id,
                "--results-folder",
                str(records),
            ],
            cwd=ROOT,
            check=True,
        )
        with (out / "metrics/BenchmarkMetrics.csv").open() as f:
            results = list(csv.DictReader(f))
        if len(results) != 1 or not all(
            np.isfinite(float(results[0][k])) for k in ("t_CAV", "t_test")
        ):
            raise RuntimeError("Missing or invalid URB metrics")
    if technical:
        tempdir.cleanup()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--id", type=tag, required=True)
    cli.add_argument("--project")
    cli.add_argument(
        "--net",
        choices=["ingolstadt_custom2", "saint_arnoult"],
        default="ingolstadt_custom2",
    )
    cli.add_argument("--env-conf", type=tag, default="ingolstadt_adaptive4")
    cli.add_argument("--alg-conf", type=tag, default="ing_600")
    cli.add_argument(
        "--task-conf", type=tag, default="selfish_40", choices=["selfish_40", "test"]
    )
    cli.add_argument("--env-seed", type=int, default=42)
    cli.add_argument(
        "--torch-seed",
        type=int,
        help="URB model seed flag. Seeds the NumPy CAV streams, defaults to env-seed",
    )
    cli.add_argument(
        "--save-model-every",
        type=int,
        default=0,
        help="Optional evaluation snapshots, in training days",
    )
    cli.add_argument("--skip-metrics", action="store_true")
    cli.add_argument("--no-plots", action="store_true", help="Skip RouteRL plots")
    cli.add_argument(
        "--check-config",
        action="store_true",
        help="Print resolved settings and stop before creating a run",
    )
    args = cli.parse_args()
    if args.check_config:
        print(json.dumps(config(args), indent=2))
    else:
        run(args)
