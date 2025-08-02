import os
import cv2
import yaml
import numpy as np
from tqdm import tqdm

def load_numpy_from_yaml(path):
    with open(path, 'r') as f:
        content = yaml.safe_load(f)
    return np.array(content)

def draw_projected_boxes(image, boxes_3d, intrinsics, extrinsics):
    """
    将 3D bbox 从世界坐标系通过 extrinsics 和 intrinsics 投影到图像上
    boxes_3d: (N, 7), x, y, z, l, w, h, yaw
    """
    for box in boxes_3d:
        x, y, z, l, w, h, yaw = box
        # 8 corners in local box coordinate
        corners = np.array([
            [ l/2,  w/2, -h/2],
            [ l/2, -w/2, -h/2],
            [-l/2, -w/2, -h/2],
            [-l/2,  w/2, -h/2],
            [ l/2,  w/2,  h/2],
            [ l/2, -w/2,  h/2],
            [-l/2, -w/2,  h/2],
            [-l/2,  w/2,  h/2],
        ])  # shape: (8, 3)

        # rotate and translate to world coordinate
        R = np.array([
            [np.cos(yaw), -np.sin(yaw), 0],
            [np.sin(yaw),  np.cos(yaw), 0],
            [0,            0,           1]
        ])
        corners = corners @ R.T + np.array([x, y, z])  # (8, 3)

        # to homogeneous
        corners_hom = np.hstack((corners, np.ones((8, 1))))  # (8, 4)

        # lidar to camera
        cam_points = (extrinsics @ corners_hom.T).T  # (8, 4)
        # filter out points behind the camera
        cam_points = cam_points[cam_points[:, 2] > 0] 
        if cam_points.shape[0] < 8:
            continue

        # project
        pixel = (intrinsics @ cam_points[:, :3].T).T  # (8, 3)
        pixel = pixel[:, :2] / pixel[:, 2:3]  # divide by z

        for i in range(4):
            pt1 = tuple(pixel[i % 4].astype(int))
            pt2 = tuple(pixel[(i + 1) % 4].astype(int))
            cv2.line(image, pt1, pt2, (0, 255, 0), 2)

            pt1 = tuple(pixel[i % 4 + 4].astype(int))
            pt2 = tuple(pixel[(i + 1) % 4 + 4].astype(int))
            cv2.line(image, pt1, pt2, (0, 255, 0), 2)

            pt1 = tuple(pixel[i].astype(int))
            pt2 = tuple(pixel[i + 4].astype(int))
            cv2.line(image, pt1, pt2, (0, 255, 0), 2)
    return image

def visualize_dataset(dataset_root, save_dir):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    for scene in sorted(os.listdir(dataset_root)):
        scene_path = os.path.join(dataset_root, scene)
        if not os.path.isdir(scene_path):
            continue
        for agent in sorted(os.listdir(scene_path)):
            agent_path = os.path.join(scene_path, agent)
            if not os.path.isdir(agent_path):
                continue
            for fname in tqdm(os.listdir(agent_path), desc=f"{scene}/{agent}"):
                if not fname.endswith('_camera0.jpg'):
                    continue

                base_name = fname.replace('_camera0.jpg', '')
                image_path = os.path.join(agent_path, fname)
                label_path = os.path.join(agent_path, base_name + '.yaml')
                cam_yaml_path = os.path.join(agent_path, base_name + '_camera.yaml')

                if not os.path.exists(label_path) or not os.path.exists(cam_yaml_path):
                    continue

                # 读取图像和标注
                image = cv2.imread(image_path)
                label = yaml.unsafe_load(open(label_path))
                camera = yaml.unsafe_load(open(cam_yaml_path))

                intrinsics = camera['cam_0']['intrinsics']
                extrinsics = camera['cam_0']['extrinsics']

                intrinsics = np.array(intrinsics)
                extrinsics = np.array(extrinsics)

                # 读取 gt boxes
                boxes = []
                for obj in label['vehicles'].values():
                    x, y, z = obj['location']
                    l, w, h = obj['extent']
                    yaw = np.radians(obj['angle'][1])
                    boxes.append([x, y, z, l*2, w*2, h*2, yaw])  # 注意还原 size
                boxes = np.array(boxes)

                image_with_box = draw_projected_boxes(image, boxes, intrinsics, extrinsics)

                save_name = f"{scene}_{agent}_{base_name}_vis.jpg"
                save_path = os.path.join(save_dir, save_name)
                cv2.imwrite(save_path, image_with_box)

                # 如果想显示可以用：cv2.imshow("vis", image_with_box); cv2.waitKey(0)

# 示例使用
if __name__ == "__main__":
    dataset_root = "/data/dair-rcooper/v2v4real/data/intersection/train"
    save_dir = "/data/dair-rcooper/v2v4real/vis_IMG"
    visualize_dataset(dataset_root, save_dir)
