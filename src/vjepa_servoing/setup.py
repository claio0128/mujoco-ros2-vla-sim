from setuptools import find_packages, setup

setup(
    name='vjepa_servoing',
    version='0.1.0',
    packages=find_packages(exclude=['tests']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/vjepa_servoing']),
        ('share/vjepa_servoing', ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    entry_points={
        'console_scripts': [
            'vjepa_node = vjepa_servoing.vjepa_node:main',
        ],
    },
)
