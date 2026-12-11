import argparse
from datetime import datetime, timezone
import xml.etree.ElementTree as ET

import matplotlib.pyplot as plt
import numpy as np
from common import evaluation_episodes, experiment_label, load_style, read_phase, save_plot


def sumo_totals(episodes, agent_ids):
    totals = []
    vehicle_ids = None
    for day, episode_path in episodes:
        folder = episode_path.parent.parent / "SUMO_output"
        stats_path = folder / f"sumo_stats_{day}.xml"
        trips_path = folder / f"detailed_sumo_stats_{day}.xml"
        if not stats_path.is_file() or not trips_path.is_file():
            raise ValueError(f"Missing SUMO logs for {episode_path}. Use --agents-only for CSV totals.")
        stats = ET.parse(stats_path).getroot()
        vehicles = stats.find("vehicles")
        trips = ET.parse(trips_path).getroot().findall("tripinfo")
        trip_ids = {trip.attrib["id"] for trip in trips}
        if (len(trip_ids) != len(trips) or len(trips) != int(vehicles.attrib["loaded"])
                or int(vehicles.attrib["running"]) or int(vehicles.attrib["waiting"])
                or not agent_ids <= trip_ids or (vehicle_ids is not None and trip_ids != vehicle_ids)):
            raise ValueError(f"Incomplete or changed SUMO vehicle cohort in episode {day} of {episode_path.parent.parent.name}")
        vehicle_ids = trip_ids

        # Count each vehicle from scheduled departure to arrival, including insertion delay.
        times = {trip.attrib["id"]: float(trip.attrib["duration"]) + float(trip.attrib["departDelay"])
                 for trip in trips}
        if (any(trip.attrib.get("vaporized") or float(trip.attrib["arrival"]) < 0 for trip in trips)
                or not np.isfinite(list(times.values())).all()):
            raise ValueError(f"Found incomplete SUMO trips in {episode_path}")
        totals.append([sum(time for vehicle, time in times.items() if vehicle in agent_ids), sum(times.values())])
    return np.array(totals) / 60, vehicle_ids


def draw_intervals(ax, samples, positions, color, marker, options, middle=1, label=None):
    tail = (1 - middle) / 2
    means = [values.mean() for values in samples]
    lower, upper = np.array([np.quantile(values, [tail, 1 - tail]) for values in samples]).T
    ax.hlines(positions, lower, upper, color=color, **options["interval"])
    ax.scatter(means, positions, color=color, marker=marker, label=label, **options["marker"])
    for value, high, position in zip(means, upper, positions):
        text = f"{value:+.1f}" if abs(value) >= 0.05 else "0.0"
        ax.annotate(text, (max(high, value), position), xytext=(6, 0), textcoords="offset points",
                    va="center", color=color, fontsize=options["value_fontsize"])


def main():
    parser = argparse.ArgumentParser(description="Compare travel-time outcomes against each run's own baseline.")
    parser.add_argument("experiment_ids", nargs="+")
    parser.add_argument("--labels", nargs="+", help="One display label per experiment, in input order")
    parser.add_argument("--agents-only", action="store_true", help="Use episode CSVs when SUMO trip logs are unavailable")
    args = parser.parse_args()
    if len(set(args.experiment_ids)) != len(args.experiment_ids) or len(args.experiment_ids) < 2:
        parser.error("Provide at least two distinct experiment IDs")
    if args.labels is not None and len(args.labels) != len(args.experiment_ids):
        parser.error("Provide one label per experiment ID")

    style = load_style()
    options = style["outcome_comparison"]
    middle = options["agent_interval_fraction"]
    if not 0 < middle <= 1:
        raise ValueError("agent_interval_fraction must be greater than 0 and at most 1")
    labels = args.labels or [experiment_label(experiment_id, style) for experiment_id in args.experiment_ids]
    human_changes, av_changes, human_gaps, agent_totals, network_totals = [], [], [], [], []
    for experiment_id in args.experiment_ids:
        config, baseline, testing = evaluation_episodes(experiment_id, style["baseline_days"])
        before = read_phase([path for _, path in baseline])
        after = read_phase([path for _, path in testing])
        agent_index = before[0].index
        humans = after[0]["kind"].eq("Human").to_numpy()
        if (not agent_index.equals(after[0].index) or len(agent_index) != int(config.get("num_agents", len(agent_index)))
                or not humans.any() or humans.all()):
            parser.error(f"{experiment_id} needs matching agent IDs across phases and both test cohorts")

        pre_times = np.stack([episode["travel_time"].to_numpy() for episode in before])
        test_times = np.stack([episode["travel_time"].to_numpy() for episode in after])
        agent_change = 60 * (test_times.mean(axis=0) - pre_times.mean(axis=0))
        human_changes.append(agent_change[humans])
        av_changes.append(agent_change[~humans])
        human_gaps.append(60 * (test_times[:, ~humans].mean(axis=1) - test_times[:, humans].mean(axis=1)))
        if args.agents_only:
            agent_totals.append(test_times.sum(axis=1) - pre_times.sum(axis=1).mean())
        else:
            agent_ids = set(agent_index.astype(str))
            pre_totals, pre_ids = sumo_totals(baseline, agent_ids)
            test_totals, test_ids = sumo_totals(testing, agent_ids)
            if test_ids != pre_ids:
                parser.error(f"{experiment_id} has different baseline and test SUMO vehicle cohorts")
            agent_delta, network_delta = (test_totals - pre_totals.mean(axis=0)).T
            agent_totals.append(agent_delta)
            network_totals.append(network_delta)
        print(f"{experiment_id}: {len(baseline)} saved baseline episodes, {len(testing)} saved test episodes")

    width, height = style["figsize"]["outcome_comparison"]
    fig, axes = plt.subplots(2, 2, sharey=True, figsize=(width, max(height, len(labels) * 1.35)),
                             layout="constrained")
    human_ax, av_ax, gap_ax, total_ax = axes.flat
    fig.suptitle("Travel-time outcomes by experiment\nMarkers show means")
    positions = np.arange(len(labels))
    titles = [f"Human travel time · middle {middle:.0%} of agents",
              f"AV travel time · middle {middle:.0%} of agents",
              "Human advantage over AVs · episode range",
              "Total travel time · episode range"]
    xlabels = ["Change from baseline (s/trip)"] * 2 + ["AV minus human time (s/trip)",
                                                    "Change from baseline (vehicle-min/episode)"]
    for ax, title, xlabel in zip(axes.flat, titles, xlabels):
        ax.set(title=title, xlabel=xlabel)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=style["grid_alpha"])
        ax.axvline(0, **style["zero_line"])
        ax.margins(x=0.23)
    human_ax.set_yticks(positions, labels)
    human_ax.set_ylim(len(labels) - 0.3, -0.7)
    draw_intervals(human_ax, human_changes, positions, style["colors"]["human"], "o", options, middle)
    draw_intervals(av_ax, av_changes, positions, style["colors"]["av"], "o", options, middle)
    draw_intervals(gap_ax, human_gaps, positions, options["gap_color"], "o", options)
    offset = 0 if args.agents_only else 0.14
    draw_intervals(total_ax, agent_totals, positions - offset, options["agent_color"], "o", options,
                   label="RouteRL agents")
    if not args.agents_only:
        draw_intervals(total_ax, network_totals, positions + offset, options["network_color"], "D", options,
                       label="All SUMO vehicles")
    total_ax.legend(loc="upper right")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ")
    save_plot(fig, f"travel_time_outcomes_{stamp}.png", style)


if __name__ == "__main__":
    main()
