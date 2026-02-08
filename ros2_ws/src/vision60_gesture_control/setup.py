from setuptools import find_packages, setup

package_name = "vision60_gesture_control"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", ["launch/gesture_control.launch.py"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="matthew",
    maintainer_email="matthew@todo.com",
    description="Gesture command bridge for Vision Q60",
    license="MIT",
    entry_points={
        "console_scripts": [
            "gesture_bridge = vision60_gesture_control.gesture_bridge:main",
        ],
    },
)
