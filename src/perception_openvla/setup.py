from setuptools import find_packages, setup

setup(
    name='perception_openvla',
    version='0.1.0',
    packages=find_packages(exclude=['tests']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/perception_openvla']),
        ('share/perception_openvla', ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    entry_points={
        'console_scripts': [
            'openvla_node = perception_openvla.openvla_node:main',
        ],
    },
)
