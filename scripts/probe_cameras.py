#!/usr/bin/env python3
import glob
import os
import shutil
import subprocess
from typing import List


def run(cmd: List[str]) -> str:
    result = subprocess.run(cmd, check=False, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return result.stdout.strip()


def list_sys_devices() -> None:
    devices = sorted(glob.glob("/dev/video*"))
    if not devices:
        print("No /dev/video* devices found.")
        return
    for dev in devices:
        name_path = f"/sys/class/video4linux/{os.path.basename(dev)}/name"
        name = "unknown"
        if os.path.exists(name_path):
            with open(name_path, "r", encoding="utf-8") as handle:
                name = handle.read().strip()
        print(f"{dev}: {name}")


def list_v4l2_formats() -> None:
    v4l2 = shutil.which("v4l2-ctl")
    if not v4l2:
        print("v4l2-ctl not found; install v4l-utils to see supported formats.")
        return

    devices = sorted(glob.glob("/dev/video*"))
    for dev in devices:
        print("\n===", dev, "===")
        info = run([v4l2, "--device", dev, "--all"])
        print(info)
        formats = run([v4l2, "--device", dev, "--list-formats-ext"])
        print(formats)


def main() -> None:
    print("Detected video devices:")
    list_sys_devices()
    print("\nFormat details:")
    list_v4l2_formats()


if __name__ == "__main__":
    main()
