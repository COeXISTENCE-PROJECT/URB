import json
import numpy as np
import os
import pytest
import shutil
import subprocess

from pathlib import Path

SCRIPTS_DIR = Path("scripts")
python_scripts = list(SCRIPTS_DIR.rglob("*.py"))
excluded_scripts = [
    "utils.py",
    "base_script.py",
    "greedy_utils.py",
    "manager.py",
    "controller.py",

    # Baselines use test_baselines.py
    "baselines.py",
    "baselines_clusters.py",

    # Assignment scripts have their own flow - not classic URB scripts
    "asgn_simulations.py",
    "asgn_aggregate.py",

    # Requires agent groups from iql_clusters.py - see test_iql_curriculum
    "iql_clusters_curriculum.py",

    # Clustered-route helpers - not experiment scripts
    "clustered_routes.py",
    "generate_clustered_routes.py",
    "centralized_wrapper.py",
]

special_scripts = ["iql_arh.py"]

print(f"[DEBUG] Looking for Python scripts in {SCRIPTS_DIR.resolve()}")
print(f"[DEBUG] Found {len(python_scripts)} Python scripts (excluding {len(excluded_scripts)} scripts).")
print(f"[DEBUG] Special scripts: {special_scripts}")

python_scripts = [script for script in python_scripts if script.name not in excluded_scripts]

selected_scripts = {
    Path(path).name
    for path in os.environ.get("URB_TEST_SCRIPTS", "").splitlines()
    if path.strip()
}
if selected_scripts:
    python_scripts = [script for script in python_scripts if script.name in selected_scripts]

@pytest.fixture(scope="session", autouse=True)
def check_sumo_installed():
    sumo_executable = shutil.which("sumo")
    if sumo_executable is None:
        pytest.exit("[SUMO ERROR] SUMO is not installed or not in PATH.")
    else:
        try:
            result = subprocess.run(
                ["sumo", "--version"], capture_output=True, text=True, check=True
            )
            print(f"[DEBUG] SUMO version: {result.stdout.strip()}")
        except subprocess.CalledProcessError as e:
            pytest.exit(f"[SUMO ERROR] Failed to get SUMO version: {e.stderr}")


@pytest.mark.parametrize("script_path", python_scripts)
def test_python_script_execution(script_path):
    try:
        script_filename = script_path.name
        print(script_filename)
        if script_filename not in special_scripts:
            result = subprocess.run(
                ["python", script_filename,
                "--id", f"test_{script_filename}", 
                "--alg-conf", "test", 
                "--env-conf", "test", 
                "--task-conf", "test", 
                "--net", "saint_arnoult"],
                capture_output=True, text=True, check=True, cwd=script_path.parent
            )
            print(f"[DEBUG] Successfully executed {script_path}")
        elif script_filename == "iql_arh.py":
            result = subprocess.run(
                ["python", script_filename,
                "--id", f"test_{script_filename}", 
                "--alg-conf", "test", 
                "--env-conf", "test", 
                "--task-conf", "test", 
                "--net", "ingolstadt21_10_30"],
                capture_output=True, text=True, check=True, cwd=script_path.parent
            )
            print(f"[DEBUG] Successfully executed {script_path}")
    except subprocess.CalledProcessError as e:
        pytest.fail(f"[FAIL] Script {script_path} failed to execute: {e.stderr}")


@pytest.mark.skipif(
    bool(selected_scripts) and selected_scripts.isdisjoint({"iql_clusters.py", "iql_clusters_curriculum.py"}),
    reason="IQL curriculum scripts not selected",
)
def test_iql_curriculum(tmp_path):
    common_args = ["--alg-conf", "test_ps", "--env-conf", "test", "--task-conf", "test",
                   "--net", "saint_arnoult", "--skip-metrics"]
    groups_path = tmp_path / "baseline" / "agent_groups.json"
    commands = [
        ["iql_clusters.py", "--id", "baseline", "--classify-agents", "--probe-every", "2"],
        ["iql_clusters_curriculum.py", "--id", "curriculum", "--groups-from", str(groups_path),
         "--stability-window", "1", "--max-group1-eps", "4"],
    ]
    for command in commands:
        result = subprocess.run(
            ["python", *command, *common_args],
            capture_output=True, text=True, cwd=SCRIPTS_DIR,
            env={**os.environ, "RESULTS_BASE_DIR": str(tmp_path)},
        )
        assert result.returncode == 0, result.stderr

    # Batch size 3: no weight update before episode 3, so the episode 2 checkpoint is skipped
    with np.load(tmp_path / "baseline" / "q_probe.npz") as q_probe:
        assert q_probe["episodes"].tolist() == [4, 6]

    curriculum = json.loads((tmp_path / "curriculum" / "exp_config.json").read_text())["curriculum"]
    assert curriculum["group_2_start_episode"] == 5
    assert (tmp_path / "curriculum" / "q_probe.npz").exists()
