"""The world graph for one backend; omitted arguments keep the node's defaults."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from kinex_sim.runs.processes import STOP_S

TYPES = {"backend": str, "task": str, "seed": int, "scene": str, "configuration": str, "mode": str,
         "max_steps": int, "spectator_rate_hz": float, "spectator_width": int, "spectator_height": int,
         "spectator_select": str, "early_stop": lambda value: {"true": True, "false": False}[value.lower()]}


def world(context):
    values = {name: LaunchConfiguration(name).perform(context) for name in TYPES}
    parameters = {name: convert(values[name]) for name, convert in TYPES.items() if values[name]}
    node = Node(package="kinex_sim_runtime", executable="sim_node", name="world", output="screen",
                parameters=[parameters], sigterm_timeout=str(STOP_S), sigkill_timeout=str(STOP_S / 3))

    def exited(event, context):
        if not context.is_shutdown:
            raise RuntimeError(f"world process exited unexpectedly (exit {event.returncode})")
    return [RegisterEventHandler(OnProcessExit(target_action=node, on_exit=exited)), node]


def generate_launch_description():
    return LaunchDescription([*(DeclareLaunchArgument(name, default_value="") for name in TYPES),
                              OpaqueFunction(function=world)])
