from glob import glob
import os
from setuptools import find_packages, setup

package_name = "part2_nav_coordinator"

setup(
    name=package_name,
    version="0.2.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*")),
    ],
    install_requires=["setuptools", "PyYAML"],
    zip_safe=True,
    maintainer="changro",
    maintainer_email="changro@echo-trash.local",
    description="Echo Trash Part 2: Dual AMR navigation and multi-room coordinator.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "tray_nav_server = part2_nav_coordinator.tray_nav_task:main",
            "dual_amr_coordinator = part2_nav_coordinator.dual_amr_coordinator_task:main",
        ],
    },
)
