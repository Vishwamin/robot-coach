# ROS 2 version (untested on ROS 2 when written)

The ROS-free core (`delay_arm/core.py`) was checked against the Python study in a sandbox without ROS 2
(`python3 ros2_ws/src/delay_arm/selftest.py`). **The ROS 2 nodes, launch file and URDF have never been run.**
Expect to fix small errors. Real-time ROS 2 timing is not the deterministic 10 ms loop of the study, so numbers will differ.

## Build and run (WSL2, Ubuntu 24.04, ROS 2 Jazzy)
```bash
mkdir -p ~/ros2_ws/src && cp -r ros2_ws/src/delay_arm ~/ros2_ws/src/
cd ~/ros2_ws && source /opt/ros/jazzy/setup.bash
colcon build --packages-select delay_arm && source install/setup.bash
ros2 launch delay_arm delay_arm.launch.py loss:=0.1 jitter_ms:=50 strategy:=kalman shield:=bounded
```
Change the link: `loss:=0.3 jitter_ms:=100`, a receiver: `strategy:=hold`, no shield: `shield:=none`.
A 0.6 s outage from 1 s in: `blackout_start_s:=1.0 blackout_len_s:=0.6`.

## See it
`rviz2`, set Fixed Frame to `base_link`, add RobotModel (topic `robot_description`) and a Marker display on `/hand_trail`.
Plot the error live: `ros2 run rqt_plot rqt_plot /path_error_cm/data`. The arm node logs the RMS error of each lap.
Check the packets: `ros2 topic echo /cmd_rx`, `ros2 topic hz /cmd_rx` (about 10% fewer messages than `/cmd_raw` at 10% loss).
Windows 11 WSLg shows RViz windows; on Windows 10 you need an X server.
