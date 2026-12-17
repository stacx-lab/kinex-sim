from setuptools import find_packages, setup

package = "robotwin_adapter"

setup(
    name=package,
    version="0.2.0",
    packages=find_packages(),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package}"]),
        (f"share/{package}", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    entry_points={
        "kinex_sim.backends": ["robotwin = robotwin_adapter.backend:RoboTwinSim",
                               "robotwin-plus = robotwin_adapter.plus:RoboTwinPlusSim"],
        "console_scripts": ["control_demo = robotwin_adapter.demos.control:main"],
    },
)
