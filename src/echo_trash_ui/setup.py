from setuptools import find_packages, setup

package_name = 'echo_trash_ui'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='jsb',
    maintainer_email='wjstoqur8@gmail.com',
    description='Echo Trash operator / resident call UI and monitoring nodes.',
    license='Apache-2.0',
    extras_require={'test': ['pytest']},
    entry_points={
        'console_scripts': [
            'call_button_ui = echo_trash_ui.call_button_ui:main',
        ],
    },
)
