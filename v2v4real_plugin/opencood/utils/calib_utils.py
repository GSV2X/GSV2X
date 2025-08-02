import yaml
import numpy as np

def load_camera_calib(yaml_path, cam_id='cam_0'):

    with open(yaml_path, 'r') as f:
        calib = yaml.unsafe_load(f)  

    intrinsics = calib[cam_id]['intrinsics']
    extrinsics = calib[cam_id]['extrinsics']
    return intrinsics, extrinsics
