from setuptools import find_packages, setup

package_name = 'vla_ros'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/vla_simulation.launch.py']),
        ('share/' + package_name + '/config', ['config/params.yaml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='admin',
    maintainer_email='admin@example.com',
    description='ROS2 package for Vision-Language-Action (VLA) model deployment with IsaacLab',
    license='Apache License 2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'isaaclab_env_node = vla_ros.isaaclab_env_node:main',
            'smolvla_policy_node = vla_ros.smolvla_policy_node:main',
            'rl_policy_node = vla_ros.rl_policy_node:main',
            'data_collector_node = vla_ros.data_collector_node:main',
            'vla_controller_node = vla_ros.vla_controller_node:main',
        ],
    },
)
