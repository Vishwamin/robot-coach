import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    args = dict(skill="0.6", lam="0.5", base_ms="100.0", jitter_ms="50.0", loss="0.1", burst="true",
                strategy="kalman", shield="bounded", blackout_start_s="-1.0", blackout_len_s="0.0", blackout_period_s="0.0", rviz="true")
    decl = [DeclareLaunchArgument(k, default_value=v) for k, v in args.items()]
    L = LaunchConfiguration
    f = lambda k: ParameterValue(L(k), value_type=float)
    urdf = os.path.join(get_package_share_directory("delay_arm"), "urdf", "arm2.urdf")
    with open(urdf) as fh:
        desc = fh.read()
    rviz_cfg = os.path.join(get_package_share_directory("delay_arm"), "rviz", "delay_arm.rviz")
    nodes = [
        Node(package="delay_arm", executable="operator_node", parameters=[{"skill": f("skill"), "lam": f("lam"), "base_ms": f("base_ms"), "jitter_ms": f("jitter_ms")}]),
        Node(package="delay_arm", executable="link_node", parameters=[{"base_ms": f("base_ms"), "jitter_ms": f("jitter_ms"), "loss": f("loss"),
             "burst": ParameterValue(L("burst"), value_type=bool), "blackout_start_s": f("blackout_start_s"), "blackout_len_s": f("blackout_len_s"), "blackout_period_s": f("blackout_period_s")}]),
        Node(package="delay_arm", executable="receiver_node", parameters=[{"strategy": L("strategy"), "shield": L("shield")}]),
        Node(package="delay_arm", executable="arm_node", output="screen"),
        Node(package="rviz2", executable="rviz2", arguments=["-d", rviz_cfg], condition=IfCondition(L("rviz"))),
        Node(package="robot_state_publisher", executable="robot_state_publisher", parameters=[{"robot_description": desc}]),
    ]
    return LaunchDescription(decl + nodes)
