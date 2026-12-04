from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'echo_trash_mission'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='jsb',
    maintainer_email='wjstoqur8@gmail.com',
    description='Echo Trash mission module: call queue, multi-bag FSM, unified launch',
    license='Apache-2.0',
    extras_require={'test': ['pytest']},
    entry_points={
        'console_scripts': [
            'mission_runner = echo_trash_mission.mission_runner:main',
            'test_mission_fsm = echo_trash_mission.tools.test_mission_fsm:main',
        ],
    },
)
