from setuptools import find_packages, setup

package = "robocasa_adapter"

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
        "kinex_sim.backends": ["robocasa = robocasa_adapter.backend:RoboCasaSim"],
        "console_scripts": ["control_demo = robocasa_adapter.demos.control:main"],
    },
)
