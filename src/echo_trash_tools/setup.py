from setuptools import find_packages, setup

package_name = 'echo_trash_tools'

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
    description='Standalone ROS 2 test & utility nodes (webcam RGB-D/Compressed publisher, etc.)',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'webcam_publisher = echo_trash_tools.webcam_publisher:main',
        ],
    },
)
