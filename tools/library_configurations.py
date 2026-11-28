"""Import the versions of a distilled tool and skill library as library configurations v1, v2, ...

    python tools/library_configurations.py robocasa ../rsi/libraries/robocasa
    python tools/library_configurations.py robodojo ../rsi/libraries/robodojo

SOURCE holds one directory per version, V1, V2, ..., each with lib/<module>.py and skill/<name>/SKILL.md, as the
RSI H13 runs write them. Version k becomes configuration vk of the simulator: a copy of the basic configuration's
profile changes (profiles.yaml), so the devices are basic's, and the version's library and skills, which setup
exports into the workspace as .kinex/lib and .kinex/skills. Each run replaces the configuration directories of the
versions SOURCE holds and appends a [configurations.vk] block for each version the manifest does not declare yet.
"""
import argparse
from pathlib import Path
import re
import shutil
import sys
import tomllib

PROJECT = Path(__file__).resolve().parents[1]
RIGS = {"robocasa": "robocasa/robocasa-panda-omron", "robodojo": "robodojo/robodojo-arx-x5"}
VERSION = re.compile(r"V([1-9][0-9]*)")
IGNORED = shutil.ignore_patterns("__pycache__", "*.pyc")


def versions(source):
    """The version directories under source, by number."""
    found = {int(match[1]): path for path in source.iterdir()
             if path.is_dir() and (match := VERSION.fullmatch(path.name))}
    if not found:
        raise SystemExit(f"{source} holds no version directories V1, V2, ...")
    return dict(sorted(found.items()))


def describe(path):
    modules = sorted(f"kinex.lib.{file.stem}" for file in (path / "lib").glob("*.py"))
    skills = sorted(file.parent.name for file in (path / "skill").glob("*/SKILL.md"))
    if not modules or not skills:
        raise SystemExit(f"{path} needs lib/*.py and skill/*/SKILL.md")
    return modules, skills


def write_configuration(rig, number, path):
    """Replace configurations/v<number>/ of the rig: basic's profile changes, the library and the skills."""
    configurations = rig / "configurations"
    target = configurations / f"v{number}"
    staging = configurations / f".v{number}.importing"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir()
    shutil.copy(configurations / "basic/profiles.yaml", staging / "profiles.yaml")
    shutil.copytree(path / "lib", staging / "lib", ignore=IGNORED)
    shutil.copytree(path / "skill", staging / "skills", ignore=IGNORED)
    shutil.rmtree(target, ignore_errors=True)
    staging.rename(target)


def inline(devices):
    return "{" + ", ".join(f'{name} = "{kind}"' for name, kind in devices.items()) + "}" if devices else "{}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("simulator", choices=sorted(RIGS))
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    manifest = PROJECT / "simulators" / args.simulator / "simulator.toml"
    declared = tomllib.loads(manifest.read_text())["configurations"]
    devices = declared["basic"].get("devices", {})
    rig = PROJECT / "catalog/robots" / RIGS[args.simulator]
    blocks = []
    for number, path in versions(args.source.resolve()).items():
        modules, skills = describe(path)
        write_configuration(rig, number, path)
        if f"v{number}" not in declared:
            blocks.append(f'\n[configurations.v{number}]\n'
                          f'description = "Basic devices with library V{number} of an RSI H13 run in the workspace: '
                          f'{", ".join(modules)} and {len(skills)} skills"\n'
                          f'devices = {inline(devices)}  # basic\'s\n')
        print(f"v{number}: {', '.join(modules)}; skills {', '.join(skills)}", file=sys.stderr)
    if blocks:
        with manifest.open("a") as stream:
            stream.write("".join(blocks))


if __name__ == "__main__":
    main()
