"""카메라 설치 확인용: Enter 마다 한 장 찍어 보드를 찾고 창에 보여 준다. 로봇은 필요 없다.

필요한 것: 카메라 서비스 (M4, :8001)
"""
import cv2
import numpy as np
import requests

from board import MIN_CORNERS, best_board, board_pose, draw

CAMERA = "http://127.0.0.1:8001"

# 컬러 사진용 내부 파라미터 (texture)
texture = requests.get(CAMERA + "/intrinsics", timeout=15).json()["texture"]
K = np.array([[texture["fx"], 0, texture["cx"]],
              [0, texture["fy"], texture["cy"]],
              [0, 0, 1]], dtype=np.float64)
dist = np.array(texture["distortion"], dtype=np.float64)

while True:
    key = input("\nEnter: 찍기, q: 끝 > ").strip()
    if key == "q":
        break
    photo = requests.post(CAMERA + "/capture?kind=color", timeout=15)
    if photo.status_code != 200:
        print("카메라 실패:", photo.status_code, photo.text)
        continue
    image = cv2.imdecode(np.frombuffer(photo.content, np.uint8), cv2.IMREAD_COLOR)

    name, board, corners, ids, count = best_board(image)
    if count >= 4:
        T_cam_board, error, rvec, tvec = board_pose(corners, ids, board, K, dist)
        shown = draw(image, corners, ids, K, dist, rvec, tvec)
        distance = np.linalg.norm(T_cam_board[:3, 3])
        tilt = np.degrees(np.arccos(abs(T_cam_board[2, 2])))
        verdict = "OK" if count >= MIN_CORNERS else "코너 부족"
        print(f"코너 {count}/24 ({name})  재투영 {error:.2f}px  보드 거리 {distance:.0f}mm  기울기 {tilt:.0f}°  -> {verdict}")
    else:
        shown = image
        print(f"보드를 못 찾았다 (코너 {count}). 보드가 화면에 다 보이는지, 반사가 없는지 확인")

    cv2.imshow("preview (아무 키나 누르면 닫힘)", cv2.resize(shown, None, fx=0.6, fy=0.6))
    cv2.waitKey(0)
    cv2.destroyAllWindows()
