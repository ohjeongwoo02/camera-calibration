"""데이터셋 수집: Enter 마다 (컬러 사진, 로봇 pose) 한 쌍을 dataset/ 에 저장한다.

필요한 것: 카메라 서비스 (M4, :8001), 로봇 서비스 (M7, :8002) + 로봇 스크립트(s02)
M8 의 t02_save_pair_real.py 에 보드 검출 확인을 더한 것.
"""
import json
import time
from pathlib import Path

import cv2
import numpy as np
import requests

from board import MIN_CORNERS, best_board, board_pose, draw, load_camera

CAMERA = "http://127.0.0.1:8001"
ROBOT = "http://127.0.0.1:8002"

folder = Path(__file__).parent / "dataset"
folder.mkdir(exist_ok=True)

# 처음 한 번: 카메라 내부 파라미터 (이미 있으면 그대로 쓴다)
if not (folder / "camera.json").exists():
    response = requests.get(CAMERA + "/intrinsics", timeout=15)
    response.raise_for_status()
    (folder / "camera.json").write_text(json.dumps(response.json(), indent=2))
    print("camera.json 저장")
K, dist = load_camera(folder)

# 이어서 찍을 수 있게, 있는 쌍 다음 번호부터
n = len(list(folder.glob("[0-9][0-9][0-9][0-9].json")))
print("지금까지", n, "쌍")
last = None

while True:
    key = input("\nEnter: 한 쌍 찍기, v: 마지막 사진 보기, q: 끝 > ").strip()
    if key == "q":
        break
    if key == "v":
        if last is not None:
            cv2.imshow("last", cv2.resize(last, None, fx=0.6, fy=0.6))
            print("창에서 아무 키나 누르면 닫힌다")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        continue

    try:
        state = requests.get(ROBOT + "/state", timeout=5).json()
        photo = requests.post(CAMERA + "/capture?kind=color", timeout=15)
    except requests.ConnectionError as error:
        print("서비스에 연결할 수 없다 (m4, m7 app.py 를 켰나?):", error)
        continue
    if not state["connected"]:
        print("로봇이 연결되어 있지 않다. s02 를 실행했나?")
        continue
    if photo.status_code != 200:
        print("카메라 실패:", photo.status_code, photo.text)
        continue

    image = cv2.imdecode(np.frombuffer(photo.content, np.uint8), cv2.IMREAD_COLOR)
    name, board, corners, ids, count = best_board(image)
    if count < MIN_CORNERS:
        print(f"보드 코너를 {count} 개만 찾았다 (최소 {MIN_CORNERS}). 보드가 다 보이게 다시 잡아서 찍자")
        last = image
        continue

    T_cam_board, error, rvec, tvec = board_pose(corners, ids, board, K, dist)
    last = draw(image, corners, ids, K, dist, rvec, tvec)

    n += 1
    stem = f"{n:04d}"
    (folder / f"{stem}.png").write_bytes(photo.content)
    record = {"pose": state["pose"], "joints": state["joints"], "time": time.time(),
              "image": f"{stem}.png", "corners": count}
    (folder / f"{stem}.json").write_text(json.dumps(record, indent=2))

    # 보드 법선(z)과 카메라 시선의 각도: 여러 기울기로 찍고 있는지 보는 용도
    tilt = np.degrees(np.arccos(abs(T_cam_board[2, 2])))
    distance = np.linalg.norm(T_cam_board[:3, 3])
    print(f"{stem} 저장  코너 {count} ({name})  재투영 {error:.2f}px  "
          f"보드 거리 {distance:.0f}mm  기울기 {tilt:.0f}°")
    print("      pose", [round(v, 1) for v in state["pose"]])

print(f"\n총 {n} 쌍:", folder)
