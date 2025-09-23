import cv2
import numpy as np
import pandas as pd
import ast


def euclidean_dist(p1, p2):
    p1 = np.array(p1, dtype=float)
    p2 = np.array(p2, dtype=float)
    return np.linalg.norm(p1 - p2)

def calc_ear(eye):
    return (euclidean_dist(eye[1], eye[5]) + euclidean_dist(eye[2], eye[4])) / (2.0 * euclidean_dist(eye[0], eye[3]))

def calc_mar(mouth):
    return (euclidean_dist(mouth[2], mouth[6]) + euclidean_dist(mouth[3], mouth[5])) / (2.0 * euclidean_dist(mouth[0], mouth[4]))


def estimate_head_pose(landmarks, img_size=(640, 480)):
    idxs = {
        "nose": 1,
        "chin": 152,
        "left_eye": 33,
        "right_eye": 263,
        "left_mouth": 61,
        "right_mouth": 291,
    }

    pts_2d = np.array(
        [
            landmarks[idxs["nose"]][:2],
            landmarks[idxs["chin"]][:2],
            landmarks[idxs["left_eye"]][:2],
            landmarks[idxs["right_eye"]][:2],
            landmarks[idxs["left_mouth"]][:2],
            landmarks[idxs["right_mouth"]][:2],
        ],
        dtype=np.float64,
    )

    pts_3d = np.array(
        [
            (0.0, 0.0, 0.0),  # nose
            (0.0, -63.6, -12.5),  # chin
            (-43.3, 32.7, -26.0),  # left_eye
            (43.3, 32.7, -26.0),  # right_eye
            (-28.9, -28.9, -24.1),  # left_mouth
            (28.9, -28.9, -24.1),  # right_mouth
        ],
        dtype=np.float64,
    )

    focal_length = img_size[1]
    center = (img_size[1] // 2, img_size[0] // 2)
    cam_metrix = np.array(
        [
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1],
        ],
        dtype=np.float64
    )

    dist_coeffs = np.zeros((4,1))
    success, rotation_vec, _ = cv2.solvePnP(
        pts_3d, pts_2d, cam_metrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        return None, None, None
    
    rot_mat, _ = cv2.Rodrigues(rotation_vec)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rot_mat)
    pitch,yaw, roll = angles 
    return pitch, yaw, roll


def extract_features(row):
    # 문자열 → 리스트 변환
    if isinstance(row["keypoints"], str):
        kps = ast.literal_eval(row["keypoints"])
    else:
        kps = row["keypoints"]

    # 문자열 → float
    kps = list(map(float, kps))

    # 2개씩 묶어서 (x,y) 좌표 만들기
    coords = [(kps[i], kps[i+1]) for i in range(0, len(kps), 2)]

    # 눈 좌표 (예: 36~41, 42~47 번 점)
    leye = [coords[i] for i in [36, 37, 38, 39, 40, 41]]
    reye = [coords[i] for i in [42, 43, 44, 45, 46, 47]]

    ear = (calc_ear(leye) + calc_ear(reye)) / 2.0

    # 입 좌표 (예: 60~67 번 점)
    mouth = [coords[i] for i in [60, 61, 62, 63, 64, 65, 66, 67]]
    mar = calc_mar(mouth)

    return {"ear": ear, "mar": mar, "pitch": 0.0, "yaw": 0.0, "roll": 0.0}