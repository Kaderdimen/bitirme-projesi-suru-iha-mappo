from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'swarm_uav_bringup'

setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'worlds'), glob('worlds/*.sdf')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Kader Dimen',
    maintainer_email='kader@example.com',
    description='MAPPO Suru IHA ROS 2 ve Gazebo Dogrulama Paketi',
    license='MIT',
    entry_points={
        'console_scripts': [
            'mappo_swarm_node = swarm_uav_bringup.mappo_swarm_node:main',
        ],
    },
)
