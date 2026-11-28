from setuptools import setup

package_name = "perception_ros"
setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", [
            "launch/perception.launch.py",
            "launch/perception_mock.launch.py"
        ]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    entry_points={"console_scripts": [
        "carla_camera_node = perception_ros.carla_camera_node:main",
        "mock_camera_node = perception_ros.mock_camera_node:main",
        "perception_node = perception_ros.perception_node:main",
    ]},
)
