from setuptools import find_packages, setup

package_name = 'echo_trash_perception'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='jsb',
    maintainer_email='wjstoqur8@gmail.com',
    description='Echo Trash perception module: BaseSegPerceptor, Replicator SDG, training and benchmark',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'perception_node = echo_trash_perception.nodes.perception_node:main',
            'test_perception_node = echo_trash_perception.tools.test_perception_node:main',
            'live_frame_capturer = echo_trash_perception.tools.live_frame_capturer:main',
            'eval_live_samples = echo_trash_perception.tools.eval_live_samples:main',
        ],
    },
)
