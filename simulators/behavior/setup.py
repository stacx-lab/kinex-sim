from setuptools import find_packages, setup

package = "behavior_adapter"

setup(
    name=package,
    version="0.1.0",
    packages=find_packages(),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package}"]),
        (f"share/{package}", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    entry_points={
        "kinex_sim.backends": ["behavior = behavior_adapter.worker:BehaviorWorker"],
        "console_scripts": ["control_demo = behavior_adapter.demos.control:main"],
    },
)
