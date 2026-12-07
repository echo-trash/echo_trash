from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'echo_trash_navigation'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*')),
        (os.path.join('share', package_name, 'maps'), glob('maps/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='jsb',
    maintainer_email='wjstoqur8@gmail.com',
    description='Echo Trash dual-AMR Nav2 navigation configs, maps, coordinate utilities, and launches.',
    license='Apache-2.0',
    extras_require={'test': ['pytest']},
    entry_points={
        'console_scripts': [
            'go_to_bag = echo_trash_navigation.go_to_bag:main',
            'tray_follower = echo_trash_navigation.tray_follower:main',
            'viz_nav_trajectory = echo_trash_navigation.tools.viz_nav_trajectory:main',
        ],
    },
)
