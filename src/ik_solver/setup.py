from setuptools import find_packages, setup

setup(
    name='ik_solver',
    version='0.1.0',
    packages=find_packages(exclude=['tests']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/ik_solver']),
        ('share/ik_solver', ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    entry_points={
        'console_scripts': [
            'ik_node = ik_solver.ik_node:main',
        ],
    },
)
