from setuptools import find_packages, setup

package_name = "arm_tray_amr_testing"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="changro",
    maintainer_email="changro@echo-trash.local",
    description="Dual AMR trash-based room dispatch with inline behind alignment (Task/Controller)",
    license="MIT",
    entry_points={
        "console_scripts": [
            "arm_tray_amr_testing = arm_tray_amr_testing.task.arm_tray_amr_testing_task:main",
        ],
    },
)
