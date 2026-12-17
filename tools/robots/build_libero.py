"""Write the configurations of the LIBERO rigs: simulators/libero/libero_adapter/configurations, shared by every rig.

LIBERO's rigs predate the builders and need no measurement for their configurations, so this runs anywhere:
    pixi run --frozen python tools/robots/build_libero.py
"""
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "simulators/libero"), str(Path(__file__).parent)]

import rigs  # noqa: E402
from libero_adapter.configurations.osc.configuration import profile  # noqa: E402

CATALOG = ROOT / "simulators/libero/rigs"


def main():
    arms = {rig.parent.parent.parent.name: yaml.safe_load(rig.read_text())
            for rig in sorted(CATALOG.glob("libero-panda-*/devices/arm/profile.yaml"))}
    patches = {name: rigs.patch(arm, profile(rigs, arm)) for name, arm in arms.items()}
    first = next(iter(patches.values()))
    if any(patch != first for patch in patches.values()):
        raise ValueError("the LIBERO rigs' arms differ beyond their mounts; give each rig its own configuration")
    arm = next(iter(arms.values()))
    rigs.write_configuration(ROOT / "simulators/libero/libero_adapter", "osc", {"arm": arm}, {"arm": profile(rigs, arm)})
    print(f"osc written for {len(arms)} rigs", flush=True)


if __name__ == "__main__":
    main()
