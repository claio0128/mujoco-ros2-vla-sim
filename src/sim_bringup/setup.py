import os
from glob import glob
from setuptools import find_packages, setup

setup(
    name='sim_bringup',
    version='0.1.0',
    packages=find_packages(exclude=['tests']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/sim_bringup']),
        ('share/sim_bringup', ['package.xml']),
        (os.path.join('share', 'sim_bringup', 'launch'),
         glob('launch/*.py')),
        (os.path.join('share', 'sim_bringup', 'config'),
         ['../../config/params.yaml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    entry_points={'console_scripts': []},
)
