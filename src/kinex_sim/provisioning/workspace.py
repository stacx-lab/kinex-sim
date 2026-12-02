"""Build a selected simulator's isolated ROS overlay inside its environment."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from kinex_sim.catalog import simulator


def interpreter():
    # Keep the environment path: resolving symlinks would collapse distinct venvs.
    return {"executable": os.path.abspath(sys.executable), "prefix": sys.prefix,
            "version": list(sys.version_info[:3])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulator", required=True)
    parser.add_argument("--project", type=Path)
    args = parser.parse_args()
    root, directory, config = simulator(args.simulator, args.project)
    workspace = root / ".workspaces" / args.simulator
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "interpreter.json").write_text(json.dumps(interpreter(), indent=2) + "\n")
    command = [sys.executable, "-m", "colcon", "--log-base", str(workspace / "log"),
               "build", "--symlink-install", "--build-base", str(workspace / "build"),
               "--install-base", str(workspace / "install"),
               # ros2/ holds kinex-sim's runtime and the interface package; a simulator variant such as
               # robotwin-plus builds the ROS package of the simulator it shares (ros_source).
               "--base-paths", str(root / "ros2"), str(root / config["ros_source"] if "ros_source" in config
                                                       else directory),
               "--packages-up-to", config["ros_package"], "--cmake-args",
               f"-DPython3_EXECUTABLE={sys.executable}", f"-DPYTHON_EXECUTABLE={sys.executable}"]
    raise SystemExit(subprocess.call(command, cwd=root))


if __name__ == "__main__":
    main()
