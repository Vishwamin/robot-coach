from setuptools import setup
import os
from glob import glob

package_name = "delay_arm"
setup(
    name=package_name, version="0.1.0", packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.py")),
        (os.path.join("share", package_name, "urdf"), glob("urdf/*.urdf")),
        (os.path.join("share", package_name, "rviz"), glob("rviz/*.rviz")),
    ],
    install_requires=["setuptools"], zip_safe=True, maintainer="maintainer", maintainer_email="you@example.com",
    description="Delay-aware shared control demo", license="MIT",
    entry_points={"console_scripts": [
        "operator_node = delay_arm.nodes:operator_main",
        "link_node = delay_arm.nodes:link_main",
        "receiver_node = delay_arm.nodes:receiver_main",
        "arm_node = delay_arm.nodes:arm_main",
    ]},
)
