from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch.conditions import IfCondition
from launch.substitutions import PythonExpression


def generate_launch_description():
    """Generate launch description for VLA simulation."""

    # Declare launch arguments
    declare_task = DeclareLaunchArgument(
        'task',
        default_value='OpenArm-Place-v0',
        description='Task name'
    )

    declare_camera_name = DeclareLaunchArgument(
        'camera_name',
        default_value='camera_top',
        description='Camera sensor name'
    )

    declare_model_path = DeclareLaunchArgument(
        'model_path',
        default_value='',
        description='Path to SmolVLA model'
    )

    declare_output_dir = DeclareLaunchArgument(
        'output_dir',
        default_value='./datasets',
        description='Output directory for collected data'
    )

    declare_max_episodes = DeclareLaunchArgument(
        'max_episodes',
        default_value='10',
        description='Maximum number of episodes'
    )

    declare_headless = DeclareLaunchArgument(
        'headless',
        default_value='false',
        description='Run in headless mode'
    )

    declare_use_rl_policy = DeclareLaunchArgument(
        'use_rl_policy',
        default_value='false',
        description='Use RL policy instead of SmolVLA'
    )

    declare_rl_config = DeclareLaunchArgument(
        'rl_config',
        default_value='',
        description='Path to RL config'
    )

    declare_rl_checkpoint = DeclareLaunchArgument(
        'rl_checkpoint',
        default_value='',
        description='Path to RL checkpoint'
    )

    # Environment node
    env_node = Node(
        package='vla_ros',
        executable='isaaclab_env_node',
        name='isaaclab_env',
        parameters=[{
            'task': LaunchConfiguration('task'),
            'camera_name': LaunchConfiguration('camera_name'),
            'publish_rate': 30.0,
            'headless': LaunchConfiguration('headless'),
        }],
        output='screen',
    )

    # Policy node (SmolVLA)
    smolvla_policy_node = Node(
        package='vla_ros',
        executable='smolvla_policy_node',
        name='smolvla_policy',
        parameters=[{
            'model_path': LaunchConfiguration('model_path'),
            'device': 'cuda',
            'inference_rate': 10.0,
        }],
        output='screen',
        condition=IfCondition(PythonExpression(['not ', LaunchConfiguration('use_rl_policy')]))
    )

    # Policy node (RL)
    rl_policy_node = Node(
        package='vla_ros',
        executable='rl_policy_node',
        name='rl_policy',
        parameters=[{
            'config_path': LaunchConfiguration('rl_config'),
            'checkpoint_path': LaunchConfiguration('rl_checkpoint'),
            'device': 'cuda',
            'inference_rate': 30.0,
        }],
        output='screen',
        condition=IfCondition(LaunchConfiguration('use_rl_policy'))
    )

    # Data collector node
    data_collector_node = Node(
        package='vla_ros',
        executable='data_collector_node',
        name='data_collector',
        parameters=[{
            'output_dir': LaunchConfiguration('output_dir'),
            'max_episodes': LaunchConfiguration('max_episodes'),
            'max_steps_per_episode': 500,
        }],
        output='screen',
    )

    # Controller node
    controller_node = Node(
        package='vla_ros',
        executable='vla_controller_node',
        name='vla_controller',
        parameters=[{
            'auto_start': True,
            'max_episodes': LaunchConfiguration('max_episodes'),
            'language_instruction': '将方块放到盘子上',
        }],
        output='screen',
    )

    return LaunchDescription([
        declare_task,
        declare_camera_name,
        declare_model_path,
        declare_output_dir,
        declare_max_episodes,
        declare_headless,
        declare_use_rl_policy,
        declare_rl_config,
        declare_rl_checkpoint,
        env_node,
        smolvla_policy_node,
        rl_policy_node,
        data_collector_node,
        controller_node,
    ])
