"""Shared helpers for end-to-end CLI tests."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
CLI = [str(ROOT / ".venv/bin/python"), "-m", "kinex_sim"]


def invoke(*args, expected=0):
    result = subprocess.run([*CLI, *map(str, args)], cwd=ROOT, capture_output=True, text=True, timeout=90)
    assert result.returncode == expected, result.stdout + result.stderr
    return result


def start(runs, *args, selection="abc"):
    record = json.loads(invoke("launch", selection, "--execution-mode", "stepped", "--detach", "--json", *args).stdout)
    runs.append(record)
    return record


def start_pair(runs, first, second):
    with ThreadPoolExecutor(max_workers=2) as pool:
        return tuple(pool.map(lambda sim: start(runs, selection=sim), (first, second)))


def advance(record, seconds):
    controller = '''import sys, rclpy
from kinex_sim.clients import WorldClockClient
rclpy.init()
node = rclpy.create_node('integration_controller')
reply = WorldClockClient(node).wait(float(sys.argv[1]), timeout_s=60.)
assert reply.success, reply.message
print(reply.time_s)
node.destroy_node()
rclpy.shutdown()
'''
    return float(invoke('exec', record['id'], '--', 'python', '-c', controller, seconds).stdout.split()[-1])
