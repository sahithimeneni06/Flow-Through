import cv2
import os
import json
import random
import numpy as np
import matplotlib.pyplot as plt


class Camera:

    def __init__(self, video_path):

        self.video_path = video_path
        self.video = cv2.VideoCapture(video_path)

        if not self.video.isOpened():
            raise Exception(f"Cannot open video: {video_path}")

    def get_video_info(self):

        fps = self.video.get(cv2.CAP_PROP_FPS)

        frame_count = int(self.video.get(cv2.CAP_PROP_FRAME_COUNT))

        width = int(self.video.get(cv2.CAP_PROP_FRAME_WIDTH))

        height = int(self.video.get(cv2.CAP_PROP_FRAME_HEIGHT))

        duration = frame_count / fps

        return {

            "fps": fps,

            "frame_count": frame_count,

            "duration": duration,

            "width": width,

            "height": height

        }

    def read_first_frame(self):

        success, frame = self.video.read()

        if not success:
            raise Exception("Cannot read frame.")

        return frame

    def show_frame(self, frame):

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        plt.figure(figsize=(8,8))
        plt.imshow(rgb)
        plt.axis("off")
        plt.show()

    def count_frames(self):

        cap = cv2.VideoCapture(self.video_path)

        count = 0

        while True:

            success, frame = cap.read()

            if not success:
                break

            count += 1

        cap.release()

        return count

    def extract_frames(self, output_folder):

        os.makedirs(output_folder, exist_ok=True)

        cap = cv2.VideoCapture(self.video_path)

        frame_id = 0

        while True:

            success, frame = cap.read()

            if not success:
                break

            filename = os.path.join(

                output_folder,

                f"frame_{frame_id:05d}.jpg"

            )

            cv2.imwrite(filename, frame)

            frame_id += 1

        cap.release()

        return frame_id

    def extract_sampled_frames(self, output_folder, interval=10):

        os.makedirs(output_folder, exist_ok=True)

        cap = cv2.VideoCapture(self.video_path)

        frame_id = 0

        saved = 0

        while True:

            success, frame = cap.read()

            if not success:
                break

            if frame_id % interval == 0:

                filename = os.path.join(

                    output_folder,

                    f"frame_{saved:05d}.jpg"

                )

                cv2.imwrite(filename, frame)

                saved += 1

            frame_id += 1

        cap.release()

        return saved

    def show_random_frame(self, folder):

        files = os.listdir(folder)

        image = random.choice(files)

        img = cv2.imread(

            os.path.join(folder, image)

        )

        img = cv2.cvtColor(

            img,

            cv2.COLOR_BGR2RGB

        )

        plt.figure(figsize=(7,7))

        plt.imshow(img)

        plt.axis("off")

        plt.show()

    def save_metadata(self, output_file):

        metadata = self.get_video_info()

        with open(output_file, "w") as f:

            json.dump(

                metadata,

                f,

                indent=4

            )

        return metadata

    def release(self):

        self.video.release()