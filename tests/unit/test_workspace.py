"""Selected-package builds and Python-environment isolation."""
import importlib.util
from pathlib import Path
import sys

import pytest

spec = importlib.util.spec_from_file_location(
    "workspace", Path(__file__).resolve().parents[2] / "src/kinex_sim/provisioning/workspace.py")
workspace = importlib.util.module_from_spec(spec)
spec.loader.exec_module(workspace)


def test_build_selects_one_simulator_and_kinex_sims_own_interfaces(tmp_path, monkeypatch):
    simulator = tmp_path / "simulators/fake"
    simulator.mkdir(parents=True)
    (simulator / "simulator.toml").write_text('ros_package="fake_ros"\n')
    (tmp_path / "simulators/other").mkdir()
    (tmp_path / "src/kinex_sim").mkdir(parents=True)
    (tmp_path / "pixi.toml").write_text("")
    monkeypatch.setattr(sys, "argv", ["workspace.py", "--simulator", "fake", "--project", str(tmp_path)])
    calls = []
    monkeypatch.setattr(workspace.subprocess, "call", lambda command, **_: calls.append(command) or 0)
    with pytest.raises(SystemExit) as finished:
        workspace.main()
    assert finished.value.code == 0
    command = calls[0]
    paths = command[command.index("--base-paths") + 1:command.index("--packages-up-to")]
    assert paths == [str(tmp_path / "ros2"), str(simulator)]
    assert command[command.index("--packages-up-to") + 1] == "fake_ros"
    assert str(tmp_path / ".workspaces/fake/install") in command
    assert (tmp_path / ".workspaces/fake/interpreter.json").is_file()


def test_launch_values_keep_the_declared_world_parameter_types():
    from kinex_sim_runtime.parameters import DEFAULTS, launch_value

    for name, value in DEFAULTS.items():
        converted = launch_value(name, str(value))
        assert type(converted) is type(value) and converted == value
    assert launch_value("task", "001") == "001"
    assert launch_value("early_stop", "TRUE") is True
    assert launch_value("early_stop", "false") is False
    with pytest.raises(KeyError):
        launch_value("early_stop", "yes")
