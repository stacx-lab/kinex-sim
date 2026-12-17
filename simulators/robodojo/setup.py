from setuptools import find_packages, setup

package = "robodojo_adapter"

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
        "kinex_sim.backends": ["robodojo = robodojo_adapter.worker:RoboDojoWorker"],
        "console_scripts": ["control_demo = robodojo_adapter.demos.control:main"],
    },
)
