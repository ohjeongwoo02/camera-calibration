"""ChArUco 보드 정의, 검출, 자세(solvePnP), 4x4 변환 도구.

보드: 5 x 7 칸, 칸 48 mm, 마커 36 mm, DICT_4X4
"""
import json

import cv2
import numpy as np

SQUARES = (5, 7)  # 가로 칸, 세로 칸 (보드에 적힌 5x7)
SQUARE_MM = 48.0
MARKER_MM = 36.0
DICTIONARY = cv2.aruco.DICT_4X4_50
MIN_CORNERS = 8  # 이보다 적게 찾으면 그 사진은 쓰지 않는다


def make_board(squares, legacy):
    dictionary = cv2.aruco.getPredefinedDictionary(DICTIONARY)
    board = cv2.aruco.CharucoBoard(squares, SQUARE_MM, MARKER_MM, dictionary)
    board.setLegacyPattern(legacy)
    return board


# 5x7 을 가로로 셀지 세로로 셀지, 옛 OpenCV 배치인지 확실하지 않으므로 후보 넷을 둔다
BOARDS = {}
for _squares in (SQUARES, SQUARES[::-1]):
    for _legacy in (False, True):
        _name = f"{_squares[0]}x{_squares[1]}" + (" legacy" if _legacy else "")
        BOARDS[_name] = make_board(_squares, _legacy)


def detect(image, board):
    # 사진에서 ChArUco 코너를 찾는다 -> (코너, id, 개수)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    detector = cv2.aruco.CharucoDetector(board)
    corners, ids, _, _ = detector.detectBoard(gray)
    if ids is None or len(ids) == 0:
        return None, None, 0
    # OpenCV 버전마다 모양이 (N, 2) 또는 (N, 1, 2) 라서 (N, 1, 2) 로 맞춘다
    corners = np.asarray(corners, dtype=np.float32).reshape(-1, 1, 2)
    ids = np.asarray(ids, dtype=np.int32).reshape(-1, 1)
    return corners, ids, len(ids)


def best_board(image):
    # 후보 보드 중 코너를 가장 많이 찾은 것
    best = None
    for name, board in BOARDS.items():
        corners, ids, count = detect(image, board)
        if best is None or count > best[4]:
            best = (name, board, corners, ids, count)
    return best


def to_T(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.ravel(t)
    return T


def inv(T):
    # 변환 행렬의 역: R 은 전치, t 는 -R^T t
    R, t = T[:3, :3], T[:3, 3]
    return to_T(R.T, -R.T @ t)


def board_pose(corners, ids, board, K, dist):
    # 카메라에서 본 보드의 자세 T_cam_board (mm) 와 재투영 오차 (픽셀)
    obj, img = board.matchImagePoints(corners, ids)
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist)
    if not ok:
        raise RuntimeError("solvePnP 실패")
    projected, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    error = float(np.sqrt(np.mean(np.sum((projected.reshape(-1, 2) - img.reshape(-1, 2)) ** 2, axis=1))))
    R, _ = cv2.Rodrigues(rvec)
    return to_T(R, tvec), error, rvec, tvec


def draw(image, corners, ids, K, dist, rvec, tvec):
    # 찾은 코너와 보드 좌표축(100 mm)을 그린 사진
    out = image.copy()
    cv2.aruco.drawDetectedCornersCharuco(out, corners, ids, (0, 255, 0))
    cv2.drawFrameAxes(out, K, dist, rvec, tvec, 100)
    return out


def load_camera(folder):
    # camera.json (M4 GET /intrinsics) 의 texture = 컬러 사진용 내부 파라미터
    texture = json.loads((folder / "camera.json").read_text())["texture"]
    K = np.array([[texture["fx"], 0, texture["cx"]],
                  [0, texture["fy"], texture["cy"]],
                  [0, 0, 1]], dtype=np.float64)
    dist = np.array(texture["distortion"], dtype=np.float64)  # k1 k2 p1 p2 k3 = OpenCV 순서
    return K, dist
