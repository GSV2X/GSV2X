import os

def check_pcd_image_pairs(root_dir):
    """

    """
    missing_pairs = []

    for scene_folder in sorted(os.listdir(root_dir)):
        scene_path = os.path.join(root_dir, scene_folder)
        if not os.path.isdir(scene_path):
            continue

        for cav_id in sorted(os.listdir(scene_path)):
            cav_path = os.path.join(scene_path, cav_id)
            if not os.path.isdir(cav_path):
                continue

            frames = set()
            for filename in os.listdir(cav_path):
                if filename.endswith('.pcd'):
                    frame_id = filename.replace('.pcd', '')
                    frames.add(frame_id)

            for frame_id in frames:
                pcd_file = os.path.join(cav_path, f"{frame_id}.pcd")
                img_file = os.path.join(cav_path, f"{frame_id}_camera0.jpg")
                yaml_file = os.path.join(cav_path, f"{frame_id}.yaml")
                cam_yaml_file = os.path.join(cav_path, f"{frame_id}_camera.yaml")

                if not os.path.exists(pcd_file):
                    missing_pairs.append((cav_path, frame_id, "Missing PCD"))
                if not os.path.exists(img_file):
                    missing_pairs.append((cav_path, frame_id, "Missing Image"))
                if not os.path.exists(yaml_file):
                    missing_pairs.append((cav_path, frame_id, "Missing YAML"))
                if not os.path.exists(cam_yaml_file):
                    missing_pairs.append((cav_path, frame_id, "Missing Camera YAML"))

    if missing_pairs:
        print(f"共发现 {len(missing_pairs)} 个不完整的数据：\n")
        for path, frame_id, reason in missing_pairs:
            print(f"[{reason}] Scene: {path}, Frame: {frame_id}")
    else:
        print("✅ 所有帧的 .pcd 和 _camera0.jpg 完整对应，没有缺失！")

if __name__ == "__main__":
    root_dir = "/data/dair-rcooper/v2v4real/data/intersection/train/"
    check_pcd_image_pairs(root_dir)