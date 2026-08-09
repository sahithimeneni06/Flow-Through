import os
import json
import cv2
from tqdm import tqdm
from ultralytics import YOLO


POSE_NAMES = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle"
]


class PoseDetector:

    def __init__(self, model_path="models/yolo11n-pose.pt"):

        self.model = YOLO(model_path)

    def process_frame(self, frame, draw=False):
        if frame is None or frame.size == 0:
            return frame, {"people": []}

        results = self.model(frame, verbose=False)
        output_frame = results[0].plot() if draw else frame
        
        frame_data = {
            "people": []
        }
        
        if len(results[0].boxes) > 0:
            keypoints = results[0].keypoints.xy.cpu().numpy()
            confidences = results[0].keypoints.conf.cpu().numpy()
            boxes = results[0].boxes.xyxy.cpu().numpy()

            for person_idx in range(len(keypoints)):
                person = {
                    "person_id": person_idx,
                    "bbox": {
                        "x1": float(boxes[person_idx][0]),
                        "y1": float(boxes[person_idx][1]),
                        "x2": float(boxes[person_idx][2]),
                        "y2": float(boxes[person_idx][3])
                    },
                    "keypoints": {}
                }

                for kp_id, kp_name in enumerate(POSE_NAMES):
                    person["keypoints"][kp_name] = {
                        "x": float(keypoints[person_idx][kp_id][0]),
                        "y": float(keypoints[person_idx][kp_id][1]),
                        "confidence": float(confidences[person_idx][kp_id])
                    }

                frame_data["people"].append(person)

        return output_frame, frame_data

    def process_video(self, video_path, output_folder="output"):

        pose_frame_folder = os.path.join(output_folder, "pose_frames")
        pose_video_folder = os.path.join(output_folder, "pose_video")

        os.makedirs(pose_frame_folder, exist_ok=True)
        os.makedirs(pose_video_folder, exist_ok=True)

        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise Exception(f"Unable to open video : {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)

        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        pose_profile = {

            "video_info": {

                "fps": fps,

                "frame_count": frame_count,

                "width": width,

                "height": height,

                "duration": frame_count / fps if fps > 0 else 0

            },

            "frames": []

        }

        frame_id = 0

        while True:

            success, frame = cap.read()

            if not success:
                break

            annotated, result = self.process_frame(frame, draw=True)

            cv2.imwrite(
                os.path.join(
                    pose_frame_folder,
                    f"frame_{frame_id:05d}.jpg"
                ),
                annotated
            )

            frame_data = {
                "frame_id": frame_id,
                "timestamp": round(frame_id / fps, 3),
                "people": result["people"]
            }

            pose_profile["frames"].append(frame_data)

            frame_id += 1

        cap.release()

        with open(

            os.path.join(output_folder, "pose_profile.json"),

            "w"

        ) as f:

            json.dump(

                pose_profile,

                f,

                indent=4

            )

        self.create_pose_video(

            pose_frame_folder,

            os.path.join(

                pose_video_folder,

                "output.mp4"

            ),

            fps

        )

        print("✅ Pose Profile Saved")

        print("✅ Pose Video Saved")

        return pose_profile

    def create_pose_video(self, frame_folder, output_path, fps):

        frames = sorted(os.listdir(frame_folder))

        if len(frames) == 0:
            return

        first = cv2.imread(

            os.path.join(

                frame_folder,

                frames[0]

            )

        )

        height, width, _ = first.shape

        writer = cv2.VideoWriter(

            output_path,

            cv2.VideoWriter_fourcc(*"mp4v"),

            fps,

            (width, height)

        )

        for frame_name in tqdm(frames):

            img = cv2.imread(

                os.path.join(

                    frame_folder,

                    frame_name

                )

            )

            writer.write(img)

        writer.release()

        print("✅ Pose video saved successfully")