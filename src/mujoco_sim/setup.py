from setuptools import find_packages, setup

setup(
    name='mujoco_sim',
    version='0.1.0',
    packages=find_packages(exclude=['tests']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/mujoco_sim']),
        ('share/mujoco_sim', ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    entry_points={
        'console_scripts': [
            'sim_node = mujoco_sim.sim_node:main',
        ],
    },
)
