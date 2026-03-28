from setuptools import find_packages, setup

setup(
    name='joint_command_mixer',
    version='0.1.0',
    packages=find_packages(exclude=['tests']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/joint_command_mixer']),
        ('share/joint_command_mixer', ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    entry_points={
        'console_scripts': [
            'mixer_node = joint_command_mixer.mixer_node:main',
        ],
    },
)
