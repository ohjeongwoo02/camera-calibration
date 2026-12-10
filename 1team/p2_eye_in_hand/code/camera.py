from mecheye.shared import *
from mecheye.area_scan_3d_camera import *
from mecheye.area_scan_3d_camera_utils import find_and_connect, print_camera_intrinsics


def check(status) :
    if not status.is_ok():
        raise RuntimeError(f"{status.error_code}: {status.error_description}")

class MechEyeCamera :
    def __init__(self):
        self.camera = None
        

    def connect(self) : 
        cameras = Camera.discover_cameras()
        if not cameras : 
            raise RuntimeError("카메라를 찾지 못함")

        camera = Camera()
        check(camera.connect(cameras[0]))
        self.camera = camera 

    def disconnect(self) : 
        self.camera.disconnect()

    def info (self) :
        camera_info = CameraInfo()
        self.camera.get_camera_info(camera_info) 
        return {"model": camera_info.model, "serial_number": camera_info.serial_number}

    def capture_color (self) :
        frame_2d = Frame2D()
        check(self.camera.capture_2d(frame_2d))
        return frame_2d.get_color_image().data().copy()

    def capture_depth (self) : 
        frame_3d = Frame3D()
        check(self.camera.capture_3d(frame_3d))
        return frame_3d.get_depth_map().data().copy()

    def get_intrinsics (self) :
        intrinsics = CameraIntrinsics()
        check(self.camera.get_camera_intrinsics(intrinsics))
        print_camera_intrinsics(intrinsics)
        result = {}
        for name, part in (("texture", intrinsics.texture), ("depth", intrinsics.depth)):
            matrix = part.camera_matrix
            distortion = part.camera_distortion
            result[name] = {
                "fx": matrix.fx, "fy": matrix.fy, "cx": matrix.cx, "cy": matrix.cy,
                "distortion": [distortion.k1, distortion.k2, distortion.p1, distortion.p2, distortion.k3],
            }
        return result        
