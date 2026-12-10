"""Record a downsampled public RGB sensor stream outside mission control."""
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

folder = Path(sys.argv[1])
fps = 10
cv2.setNumThreads(1)
rclpy.init()
node = rclpy.create_node("hskim_public_rgb_recorder")
writer = None
frames = 0
first = last = None
size = None

def capture(msg):
    global writer, frames, first, last, size
    now = time.monotonic()
    if last is not None and now - last < .095:
        return
    if msg.encoding not in ("rgb8", "bgr8"):
        raise ValueError(f"Unsupported public RGB encoding: {msg.encoding}")
    rows = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    frame = rows[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
    if msg.encoding == "rgb8":
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    width = min(640, msg.width) & ~1
    height = round(msg.height * width / msg.width) & ~1
    frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    if writer is None:
        size = (width, height)
        writer = cv2.VideoWriter(str(folder / "public_rgb.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not writer.isOpened():
            raise RuntimeError("Could not open the MP4 recorder")
        first = now
    writer.write(frame)
    frames += 1
    last = now

node.create_subscription(Image, "/camera/color/image_raw", capture, qos_profile_sensor_data)
try:
    rclpy.spin(node)
except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
    pass
finally:
    if writer is not None:
        writer.release()
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
    (folder / "capture_info.json").write_text(json.dumps({
        "topic": "/camera/color/image_raw", "frames": frames, "fps": fps,
        "size": size, "sampled_wall_seconds": round(last - first, 3) if frames else 0,
    }, indent=2) + "\n")
