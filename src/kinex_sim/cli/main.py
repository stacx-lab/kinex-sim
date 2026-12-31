"""Prepare public simulators and manage their complete ROS 2 graphs."""
import argparse
import json
import math
from pathlib import Path
import sys

# Scene options a simulator may declare in its manifest (scene_options); launch passes the ones given to load.
SCENE_FLAGS = ("split", "layout_id", "style_id", "run_index_offset", "instruction_type",
               "init_pose_noise", "init_pose_objects", "init_pose_workspace",
               "randomize_background", "background_seed", "background", "lighting_selection",
               "lighting_intensity", "table_material", "camera_pose_variation", "renderer", "rendering_type")
CONFIGURATION_HELP = ("Device configuration the simulator declares, such as robodojo's depth (joint targets and RGB-D cameras) or "
                      "libero's osc (flange pose targets through upstream's OSC_POSE); default: its standard devices, "
                      "also selected by --config default or --config basic")


def positive(value):
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return result


def domain(value):
    from kinex_sim.runs.domains import check_domain
    try:
        return check_domain(int(value))
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def parser():
    root = argparse.ArgumentParser(prog="kinex-sim", description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    def common(command):
        command.add_argument("--project", type=Path)
        command.add_argument("--json", action="store_true", help="Machine-readable output")
    def camera_variation(command, help_text):
        command.add_argument("--camera-pose-variation", choices=("external", "wrist", "both"),
                             help=help_text)
    for name in ("prepare", "doctor"):
        command = commands.add_parser(name)
        common(command)
        command.add_argument("simulator")
        if name == "prepare":
            stage = command.add_mutually_exclusive_group()
            stage.add_argument("--runtime-only", action="store_true",
                               help="Install the runtime and ROS workspace without preparing assets")
            stage.add_argument("--assets-only", action="store_true",
                               help="Prepare assets and check an already installed runtime")
        default = "all cataloged tasks" if name == "prepare" else "simulator default task"
        command.add_argument("--task", help=f"Task slug or native task name; default: {default}")
    for name in ("launch", "demo"):
        command = commands.add_parser(name)
        common(command)
        command.add_argument("selection", metavar="SIMULATOR[/TASK]", help="Simulator or task ID")
        command.add_argument("--execution-mode", choices=("realtime", "stepped"))
        command.add_argument("--domain-id", type=domain, help="Explicit ROS domain; default: automatically leased")
        command.add_argument("--timeout", type=positive, default=900., help="Startup timeout in wall seconds")
        command.add_argument("--seed", type=int)
        command.add_argument("--config", dest="configuration", metavar="NAME", help=CONFIGURATION_HELP)
        command.add_argument("--split", choices=("pretrain", "target", "all"),
                             help="Scene split, for simulators that take one (RoboCasa: upstream's create_env "
                                  "split; default none, every kitchen and object); the seed picks within it")
        command.add_argument("--layout-id", type=int, metavar="ID",
                             help="Kitchen layout overriding the split's, for simulators that take one "
                                  "(RoboCasa: 1-60; default: the seed picks)")
        command.add_argument("--style-id", type=int, metavar="ID",
                             help="Kitchen style overriding the split's, for simulators that take one "
                                  "(RoboCasa: 1-60; default: the seed picks)")
        group = command.add_argument_group("RoboLab scene options")
        group.add_argument("--run-index-offset", type=int, metavar="N",
                           help="Run index for episode randomization (default 0)")
        group.add_argument("--instruction-type", nargs="+", metavar="FIELD",
                           help="Instruction fields to expose (default all)")
        group.add_argument("--init-pose-noise", type=float, nargs="+", metavar="X",
                           help="Initial object displacement in metres and optional yaw in degrees")
        group.add_argument("--init-pose-objects", nargs="+", metavar="NAME",
                           help="Objects eligible for --init-pose-noise")
        group.add_argument("--init-pose-workspace", type=float, nargs=4,
                           metavar=("X_MIN", "X_MAX", "Y_MIN", "Y_MAX"),
                           help="Bounds for --init-pose-noise in metres")
        group.add_argument("--randomize-background", action="store_true", default=None,
                           help="Sample one non-default background at registration")
        group.add_argument("--background-seed", type=int, help="Seed for --randomize-background")
        group.add_argument("--background", metavar="FILE", help="Bundled HDR or EXR filename")
        group.add_argument("--lighting-selection", metavar="NAME",
                           help="Complete lighting rig with its own HDR dome, e.g. window_warm or dark")
        group.add_argument("--lighting-intensity", type=float,
                           help="Use only the HDR dome at this intensity")
        group.add_argument("--table-material", choices=("Oak", "Walnut_Planks", "Bamboo", "Black_Matte"),
                           help="Override the tabletop material")
        camera_variation(group, "Randomize the left shoulder camera, wrist camera or both")
        group.add_argument("--renderer", choices=("realtime", "pathtracing"),
                           help="RTX renderer (default realtime)")
        group.add_argument("--rendering-type", choices=("performance", "balanced", "quality"),
                           help="Realtime renderer quality preset")
        command.add_argument("--record", type=Path, metavar="DIR",
                             help="Save spectator recordings to a new or empty directory")
        command.add_argument("--record-type", choices=("mp4", "bag", "both"),
                             help="Recording format (default: mp4); requires --record")
        command.add_argument("--record-rate", type=float, metavar="HZ",
                             help="Spectator frames per world second (default: 10); requires --record")
        command.add_argument("--record-size", metavar="WxH",
                             help="Spectator image size in pixels (default: 960x720); requires --record")
        command.add_argument("--record-views", metavar="NAME,...",
                             help="The spectator views to record (default: all the simulator offers); requires --record")
        command.add_argument("--record-quality", type=int, metavar="CRF",
                             help="H.264 constant rate factor, lower is sharper (default: 20); requires --record")
        command.add_argument("--early-stop", action="store_true",
                             help="End the episode where the simulator's own evaluator does, such as at a success "
                                  "or a task failure, and say why; without it only the step limit ends it")
        if name == "launch":
            command.add_argument("--detach", action="store_true")
    for name in ("status", "stop", "judge"):
        command = commands.add_parser(name)
        common(command)
        command.add_argument("run", nargs="?", help="Run ID or run.json; default: the only live local run")
    robots = commands.add_parser("robots")
    listing = robots.add_subparsers(dest="robots_command", required=True).add_parser("list")
    common(listing)
    setup = commands.add_parser("setup", help="Export the Kinex workspace of a task and seed, every device loaded")
    common(setup)
    setup.add_argument("selection", help="Task as launch takes it, such as handson/t24-place-ball-in-bowl")
    setup.add_argument("--seed", type=int, help="The launch seed whose devices to export (default: launch's)")
    setup.add_argument("--config", dest="configuration", metavar="NAME", help=CONFIGURATION_HELP)
    camera_variation(setup, "Read the sampled RoboLab camera mounts from the matching live --domain-id")
    setup.add_argument("--directory", type=Path)
    setup.add_argument("--domain-id", type=domain, default=0)
    describe = commands.add_parser("describe", help="Print the task description of the live run on a ROS domain, "
                                                    "as its run log states it")
    common(describe)
    describe.add_argument("--domain-id", type=domain, required=True,
                          help="The run's ROS domain, which launch prints")
    task = commands.add_parser("tasks")
    listing = task.add_subparsers(dest="tasks_command", required=True).add_parser("list")
    common(listing)
    listing.add_argument("--simulator")
    listing.add_argument("--robot", help="Filter tasks by robot catalog ID")
    command = commands.add_parser("exec", help="Join a run's environment and ROS domain")
    command.add_argument("--project", type=Path)
    command.add_argument("run")
    command.add_argument("argv", nargs=argparse.REMAINDER)
    return root


def described(description):
    """A task description as text: its task and seed, each instruction under its name, then its episode."""
    from kinex_sim.runtime.description import instructions
    lines = [f"Task: {description['task']}", f"Seed: {description['seed']}"]
    for name, text in instructions(description).items():
        label = name.replace("_", " ").capitalize()
        lines += ["", f"{label}:", str(text)] if "\n" in str(text) else [f"{label}: {text}"]
    if description.get("episode"):
        lines += ["", "Episode:", *(f"  {name}: {json.dumps(value)}" for name, value in description["episode"].items())]
    return "\n".join(lines)


def emit(value, machine=False):
    if machine:
        print(json.dumps(value, default=str, allow_nan=False), flush=True)
    elif "issues" in value:
        print(f"{value['simulator']}: {'ready' if value['ready'] else 'not ready'}")
        if value.get("tasks"):
            print(f"  Tasks checked: {len(value['tasks'])}")
        for item in value["issues"]:
            print(f"  {item}")
        for item in value["next_steps"]:
            print(f"Next: {item}")
    elif "domain_id" in value:
        print(f"Run: {value['id']}\nTask: {value['task']}\nState: {value['state']}\n"
              f"ROS domain: {value['domain_id']}\nLog: {value['log']}\n"
              f"Join: kinex-sim exec {value['id']} -- COMMAND", flush=True)
        if value.get("recording_dir"):
            print(f"Recording: {value['recording_dir']}", flush=True)
    else:
        print(json.dumps(value, indent=2, default=str), flush=True)


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command in ("prepare", "doctor"):
            from kinex_sim.provisioning.setup import doctor, prepare
            if args.command == "prepare":
                result = prepare(args.simulator, project=args.project, task=args.task,
                                 runtime_only=args.runtime_only, assets_only=args.assets_only)
            else:
                result = doctor(args.simulator, project=args.project, task=args.task)
            emit(result, args.json)
            return 0 if result["ready"] or result.get("runtime_installed") else 1
        if args.command == "tasks":
            from kinex_sim.catalog import tasks
            entries = tasks(args.project, args.simulator)
            if args.robot:
                from kinex_sim.catalog.robots import list_robots
                if args.robot not in list_robots(args.project):
                    raise ValueError(f"unknown robot {args.robot!r}")
                entries = {key: value for key, value in entries.items() if value.get("robot") == args.robot}
            if args.json:
                emit({"tasks": len(entries), "ids": sorted(entries),
                      "robots": {key: value.get("robot") for key, value in sorted(entries.items())},
                      # Each task's stepped step limit, upstream's evaluation horizon; null where upstream has none.
                      "max_steps": {key: value.get("max_steps") for key, value in sorted(entries.items())}}, True)
            else:
                print("\n".join(sorted(entries)))
            return 0
        if args.command in ("robots", "setup"):
            from kinex_sim.catalog.robots import list_robots, setup
            result = ({"robots": list_robots(args.project)} if args.command == "robots" else
                      setup(args.selection, args.directory, seed=args.seed, project=args.project,
                            domain_id=args.domain_id, configuration=args.configuration,
                            camera_pose_variation=args.camera_pose_variation))
            emit(result, args.json)
            return 0
        from kinex_sim.runs import api
        if args.command in ("launch", "demo"):
            for flag in ("record_type", "record_rate", "record_size", "record_views", "record_quality"):
                if getattr(args, flag, None) is not None and args.record is None:
                    raise ValueError(f"--{flag.replace('_', '-')} requires --record DIR")
            scene = {name: getattr(args, name) for name in SCENE_FLAGS if getattr(args, name) is not None}
            record, process = api.launch(args.selection, project=args.project,
                                         options=dict(vars(args), scene=scene), demo=args.command == "demo")
            emit(record, args.json)
            if getattr(args, "detach", False):
                return 0
            return api.follow(record, process)
        if args.command == "describe":
            description = api.describe(args.domain_id, project=args.project)
            if args.json:
                emit(description, True)
            else:
                print(described(description), flush=True)
            return 0
        if args.command in ("status", "stop", "judge"):
            result = {"status": api.status, "stop": api.stop, "judge": api.judge}[args.command](args.run, project=args.project)
            emit(result, args.json)
            return 0
        if args.command == "exec":
            command = args.argv[1:] if args.argv[:1] == ["--"] else args.argv
            if not command:
                raise ValueError("exec requires a command after --")
            code = api.execute(args.run, command, project=args.project)
            return code if code >= 0 else 128 - code
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        if getattr(args, "json", False):
            emit({"error": f"{type(error).__name__}: {error}"}, True)
        else:
            print(f"kinex-sim: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
