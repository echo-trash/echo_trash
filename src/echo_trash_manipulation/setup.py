from setuptools import find_packages, setup

package_name = 'echo_trash_manipulation'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='jsb',
    maintainer_email='wjstoqur8@gmail.com',
    description='Echo Trash manipulation module: 2D PCA grasp, M0609 IK/collision, reposition, Isaac Sim adapter',
    license='Apache-2.0',
    extras_require={'test': ['pytest']},
    entry_points={
        'console_scripts': [
            'manipulation_node = echo_trash_manipulation.nodes.manipulation_node:main',
            'isaac_sim_adapter = echo_trash_manipulation.isaac_sim_adapter:main',
            'test_manipulation_viz = echo_trash_manipulation.tools.test_manipulation_viz:main',
            'test_grasp_planners = echo_trash_manipulation.tools.test_grasp_planners:main',
        ],
    },
)
