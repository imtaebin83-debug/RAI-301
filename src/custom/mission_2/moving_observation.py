"""M2-only moving RGB-D observations using public capture-time transforms."""
import math,time
import numpy as np
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Image,CameraInfo
from rclpy.time import Time
from rclpy.duration import Duration
from custom.mission_2.perception import ConeSensor,consensus,stamp
from custom.vision import RGBD

class TimedRGBD(RGBD):
    def __init__(self,snapshot,nav,mission):
        super().__init__(snapshot,self)
        self.owner=mission
    def camera_to_world(self, points, frame):
        # Main and draft RGBD versions use different projection hooks. Both
        # must project this immutable depth frame at its capture timestamp.
        depth = self.mission.messages['/camera/depth/image_raw']
        return self._project_depth(points, depth.header, None)
    def _project_depth(self,points,depth_header,rgb_header):
        t=self.owner._tf().lookup_transform('map',depth_header.frame_id,
            Time.from_msg(depth_header.stamp),timeout=Duration(seconds=.35)).transform
        p,q=t.translation,t.rotation
        return np.asarray(points)@Rotation.from_quat([q.x,q.y,q.z,q.w]).as_matrix().T+np.array([p.x,p.y,p.z])

def observe_moving(mission,nav,color,stop_event,result):
    sensor=ConeSensor(mission,nav)
    sensor._projection=TimedRGBD(sensor._snapshot,nav,mission)
    observations=[];last_rgb=last_depth=-1;counts={'pairs':0,'projected':0,'detections':0}
    result['counts']=counts
    try:
        while not stop_event.is_set():
            mission._check_respawn()
            rgb=mission.latest('/camera/color/image_raw',Image,timeout=0.)
            depth=mission.latest('/camera/depth/image_raw',Image,timeout=0.)
            info=mission.latest('/camera/camera_info',CameraInfo,timeout=0.)
            if rgb is not None and depth is not None and info is not None:
                a,b=stamp(rgb),stamp(depth)
                if (a>last_rgb and b>last_depth and abs(a-b)<=20_000_000
                        and rgb.encoding.lower() in ('rgb8','bgr8','rgba8','bgra8')
                        and depth.encoding.upper() in ('32FC1','16UC1')):
                    last_rgb,last_depth=a,b;counts['pairs']+=1
                    sensor._snapshot.messages={'/camera/color/image_raw':rgb,'/camera/depth/image_raw':depth,'/camera/camera_info':info}
                    data=sensor._projection.frame(timeout=0.)
                    if data is not None:
                        counts['projected']+=1
                        detection=sensor.cone(color,data=data)
                        if detection is not None:
                            observations.append(detection);observations=observations[-8:]
                            counts['detections']+=1
                            previous=result.get('estimate',{}).get('detection')
                            found=consensus(observations,previous)
                            if len(observations)>=4 and found is not None:
                                mission._check_respawn()
                                result['estimate']=dict(detection=found,observations=[[x.x,x.y] for x in observations],
                                              stamp_ns=b,received_at=time.monotonic())
            stop_event.wait(.025)
    except Exception as exc:
        result['error']=f'{type(exc).__name__}: {exc}'
