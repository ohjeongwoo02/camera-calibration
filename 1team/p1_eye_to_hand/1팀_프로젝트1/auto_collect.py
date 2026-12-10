"""자동 수집: 로봇이 손목 관절을 조금씩 돌려 여러 자세를 잡고, 자세마다 (사진, pose) 한 쌍을 dataset/ 에 저장한다.

필요한 것
- 카메라 서비스 (M4, :8001), 로봇 서비스 (M7, :8002, 이동이 채워진 app.py)
- 펜던트에서 motion_bridge.script 실행 (s02 는 이동을 못 한다)
- 시작 자세: 보드가 카메라를 정면으로 보고 화면에 다 들어오게, 펜던트로 미리 잡아 둔다

관절 공간에서 움직이는 까닭: pose 의 Rx, Ry, Rz 규칙을 아직 모르므로 (Challenge)
J4, J5, J6 (손목) 을 돌리면 규칙과 상관없이 보드가 여러 축으로 기울어진다. J1 ~ J3 는 위치를 조금 바꾼다.
"""
import json
import time
from pathlib import Path

import cv2
import numpy as np
import requests

from board import MIN_CORNERS, best_board, board_pose, load_camera

CAMERA = "http://127.0.0.1:8001"
ROBOT = "http://127.0.0.1:8002"
JOINT_SPEED = 10  # deg/s. 펜던트 속도 슬라이더가 한 번 더 줄인다
SETTLE_S = 1.0  # 멈춘 뒤 떨림이 가라앉을 때까지
MAX_STEP = 40  # 한 번에 이보다 많이 돌아야 하면 시작 자세를 거쳐 간다 (safety.py 상한 45°)

# 시작 관절에 더할 값 (deg):  J1   J2   J3   J4   J5   J6
PLAN = [
    [0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 20, 0],
    [0, 0, 0, 0, -20, 0],
    [0, 0, 0, 20, 0, 0],
    [0, 0, 0, -20, 0, 0],
    [0, 0, 0, 0, 0, 30],
    [0, 0, 0, 0, 0, -30],
    [0, 0, 0, 15, 15, 0],
    [0, 0, 0, -15, 15, 0],
    [0, 0, 0, 15, -15, 0],
    [0, 0, 0, -15, -15, 0],
    [8, 0, 0, 0, 10, 20],
    [-8, 0, 0, 0, -10, -20],
    [0, 5, -5, 10, 0, 15],
    [0, -5, 5, -10, 0, -15],
    [5, 3, -3, -10, 15, -25],
]

folder = Path(__file__).parent / "dataset"
folder.mkdir(exist_ok=True)


def wait_until_still(timeout=120):
    # /ping 은 이동 중이면 409, 로봇이 없으면 503. 200 이 오면 멈춘 것이고 최신 자세가 온다
    start = time.time()
    while time.time() - start < timeout:
        response = requests.get(ROBOT + "/ping", timeout=10)
        if response.status_code == 200:
            return response.json()
        if response.status_code != 409:
            raise RuntimeError(f"{response.status_code} {response.json().get('detail')}")
        time.sleep(0.3)
    raise RuntimeError("이동이 끝나지 않는다")


def move_joints(target):
    response = requests.post(ROBOT + "/move/joint", json={"joints": target, "speed": JOINT_SPEED}, timeout=10)
    if response.status_code != 200:
        raise RuntimeError(f"{response.status_code} {response.json().get('detail')}")
    time.sleep(0.3)
    return wait_until_still()


def save_pair(K, dist):
    state = wait_until_still()  # 멈춰 있을 때의 최신 자세
    photo = requests.post(CAMERA + "/capture?kind=color", timeout=15)
    if photo.status_code != 200:
        print("   카메라 실패:", photo.status_code, photo.text)
        return False
    image = cv2.imdecode(np.frombuffer(photo.content, np.uint8), cv2.IMREAD_COLOR)
    name, board, corners, ids, count = best_board(image)
    if count < MIN_CORNERS:
        print(f"   보드 코너 {count} 개뿐이라 저장하지 않는다")
        return False
    T_cam_board, error, _, _ = board_pose(corners, ids, board, K, dist)

    n = len(list(folder.glob("[0-9][0-9][0-9][0-9].json"))) + 1
    stem = f"{n:04d}"
    (folder / f"{stem}.png").write_bytes(photo.content)
    record = {"pose": state["pose"], "joints": state["joints"], "time": time.time(),
              "image": f"{stem}.png", "corners": count}
    (folder / f"{stem}.json").write_text(json.dumps(record, indent=2))
    tilt = np.degrees(np.arccos(abs(T_cam_board[2, 2])))
    print(f"   {stem} 저장  코너 {count}  재투영 {error:.2f}px  "
          f"거리 {np.linalg.norm(T_cam_board[:3, 3]):.0f}mm  기울기 {tilt:.0f}°")
    print("        pose", [round(v, 1) for v in state["pose"]])
    return True


# 카메라 내부 파라미터 (처음 한 번)
if not (folder / "camera.json").exists():
    response = requests.get(CAMERA + "/intrinsics", timeout=15)
    response.raise_for_status()
    (folder / "camera.json").write_text(json.dumps(response.json(), indent=2))
    print("camera.json 저장")
K, dist = load_camera(folder)

state = wait_until_still()
start = list(state["joints"])
print("시작 관절", [round(v, 1) for v in start])
print("시작 TCP ", [round(v, 1) for v in state["pose"]])
print(f"\n자세 {len(PLAN)} 개를 돈다. 관절 속도 {JOINT_SPEED} deg/s, 손목 최대 ±30°")
print("확인: 펜던트 속도 20% 이하 / 한 명은 비상 정지 버튼 / 로봇 주변에 사람 없음 / 삼각대 고정")
if input("시작하려면 yes 입력 > ").strip().lower() != "yes":
    raise SystemExit("취소")

saved = 0
current = start
try:
    for i, delta in enumerate(PLAN, 1):
        target = [s + d for s, d in zip(start, delta)]
        print(f"\n[{i}/{len(PLAN)}] 관절 변화 {delta}")
        try:
            if max(abs(t - c) for t, c in zip(target, current)) > MAX_STEP:
                current = move_joints(start)["joints"]
            if max(abs(t - c) for t, c in zip(target, current)) > 0.5:  # 이미 그 자리면 움직이지 않는다
                current = move_joints(target)["joints"]
        except RuntimeError as error:
            print("   이동 거절 -> 이 자세는 건너뛴다:", error)
            continue
        time.sleep(SETTLE_S)
        saved += save_pair(K, dist)
finally:
    print("\n시작 자세로 돌아간다")
    try:
        if max(abs(s - c) for s, c in zip(start, current)) > 0.5:
            move_joints(start)
    except (RuntimeError, requests.RequestException) as error:
        print("돌아가기 실패:", error, "-> 펜던트로 옮기자")

total = len(list(folder.glob("[0-9][0-9][0-9][0-9].json")))
print(f"\n이번에 {saved} 쌍 저장, dataset 에 모두 {total} 쌍. 다음: python calibrate.py")
