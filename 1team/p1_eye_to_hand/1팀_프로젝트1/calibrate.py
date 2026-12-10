"""eye-to-hand 캘리브레이션: dataset/ 을 읽어 T_base_cam (베이스에서 본 카메라) 을 출력한다.

    python calibrate.py            # ./dataset
    python calibrate.py 폴더이름

순서
1. 사진마다 ChArUco 검출 -> solvePnP -> T_cam_board
2. 로봇 pose [x, y, z, Rx, Ry, Rz] -> T_base_tcp (회전 규칙 후보 여럿)
3. 미지수 둘: X = T_base_cam, Y = T_tcp_board (둘 다 고정)
      T_base_tcp_i · Y = X · T_cam_board_i        (i = 모든 쌍)
   두 쌍 i, j 를 묶으면 Y 가 사라진다
      (A_j A_i^-1) X = X (B_j B_i^-1)    ->  AX = XB
   회전: 회전벡터끼리 맞추기 (Park-Martin / Kabsch), 이동: 최소제곱
4. 검증: 쌍마다 Y_i = T_tcp_base_i · X · T_cam_board_i 가 얼마나 같은지 (mm, °)
5. 회전 규칙 후보 중 오차가 가장 작은 것을 고른다 (PPT 4쪽 Challenge)
"""
import csv
import itertools
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from board import BOARDS, MIN_CORNERS, board_pose, detect, draw, inv, load_camera, to_T


# ---------- 회전 ----------
def Rx(a):
    c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def Ry(a):
    c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def Rz(a):
    c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def from_rotvec_deg(a, b, c):
    R, _ = cv2.Rodrigues(np.radians([a, b, c]).reshape(3, 1))
    return R


# 로봇이 주는 Rx, Ry, Rz (deg) 를 회전행렬로 만드는 후보들
CONVENTIONS = {
    "Rz·Ry·Rx (익스트린직 고정축 X→Y→Z, RPY)": lambda a, b, c: Rz(c) @ Ry(b) @ Rx(a),
    "Rx·Ry·Rz (인트린직 이동축 X→Y'→Z'')": lambda a, b, c: Rx(a) @ Ry(b) @ Rz(c),
    "Rz·Ry·Rz (ZYZ 오일러)": lambda a, b, c: Rz(a) @ Ry(b) @ Rz(c),
    "회전벡터 (deg)": from_rotvec_deg,
}


def to_angles(R, convention):
    # 회전행렬 -> 같은 규칙의 세 각도 (deg)
    if convention.startswith("Rz·Ry·Rx"):
        b = -np.arcsin(np.clip(R[2, 0], -1, 1))
        a = np.arctan2(R[2, 1], R[2, 2])
        c = np.arctan2(R[1, 0], R[0, 0])
    elif convention.startswith("Rx·Ry·Rz"):
        b = np.arcsin(np.clip(R[0, 2], -1, 1))
        a = np.arctan2(-R[1, 2], R[2, 2])
        c = np.arctan2(-R[0, 1], R[0, 0])
    elif convention.startswith("Rz·Ry·Rz"):
        b = np.arccos(np.clip(R[2, 2], -1, 1))
        a = np.arctan2(R[1, 2], R[0, 2])
        c = np.arctan2(R[2, 1], -R[2, 0])
    else:
        rotvec, _ = cv2.Rodrigues(R)
        return np.degrees(rotvec.ravel())
    return np.degrees([a, b, c])


def pose_to_T(pose, convention):
    x, y, z, a, b, c = pose
    return to_T(CONVENTIONS[convention](a, b, c), [x, y, z])


def rotation_log(R):
    rotvec, _ = cv2.Rodrigues(R)
    return rotvec.ravel()


def angle_between(R1, R2):
    cos = (np.trace(R1.T @ R2) - 1) / 2
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def mean_rotation(rotations):
    # 회전행렬 여러 개의 평균 (합의 SVD 로 가장 가까운 회전)
    U, _, Vt = np.linalg.svd(sum(rotations))
    D = np.diag([1, 1, np.linalg.det(U @ Vt)])
    return U @ D @ Vt


# ---------- AX = XB ----------
def solve_ax_xb(A_list, B_list):
    # T_base_tcp_i · Y = X · T_cam_board_i  에서 X = T_base_cam 을 구한다
    C_list, D_list = [], []
    for i, j in itertools.combinations(range(len(A_list)), 2):
        C = A_list[j] @ inv(A_list[i])
        D = B_list[j] @ inv(B_list[i])
        # 회전이 거의 없는 짝은 회전 정보가 없다
        if np.linalg.norm(rotation_log(C[:3, :3])) > np.radians(2):
            C_list.append(C)
            D_list.append(D)
    if len(C_list) < 2:
        raise RuntimeError("회전이 다른 쌍이 부족하다. 보드를 여러 방향으로 기울여 더 찍자")

    # 회전: R_C R_X = R_X R_D  ->  log(R_C) = R_X log(R_D)   (Kabsch)
    alpha = np.array([rotation_log(C[:3, :3]) for C in C_list])
    beta = np.array([rotation_log(D[:3, :3]) for D in D_list])
    H = beta.T @ alpha
    U, _, Vt = np.linalg.svd(H)
    S = np.diag([1, 1, np.linalg.det(Vt.T @ U.T)])
    R_X = Vt.T @ S @ U.T

    # 이동: (R_C - I) t_X = R_X t_D - t_C   (최소제곱)
    M = np.vstack([C[:3, :3] - np.eye(3) for C in C_list])
    v = np.hstack([R_X @ D[:3, 3] - C[:3, 3] for C, D in zip(C_list, D_list)])
    t_X, *_ = np.linalg.lstsq(M, v, rcond=None)
    return to_T(R_X, t_X)


def check(X, A_list, B_list):
    # 쌍마다 Y_i = T_tcp_board 를 다시 구해, 평균에서 얼마나 벗어나는지
    Y_list = [inv(A) @ X @ B for A, B in zip(A_list, B_list)]
    t = np.array([Y[:3, 3] for Y in Y_list])
    t_mean = t.mean(axis=0)
    R_mean = mean_rotation([Y[:3, :3] for Y in Y_list])
    t_err = np.linalg.norm(t - t_mean, axis=1)
    r_err = np.array([angle_between(R_mean, Y[:3, :3]) for Y in Y_list])
    return to_T(R_mean, t_mean), t_err, r_err


def describe(v):
    # 단위벡터를 '베이스의 어느 쪽' 말로
    names = ["X", "Y", "Z"]
    order = np.argsort(-np.abs(v))
    main = order[0]
    text = f"{'+' if v[main] > 0 else '-'}{names[main]}"
    if abs(v[order[1]]) > 0.35:
        text += f" (조금 {'+' if v[order[1]] > 0 else '-'}{names[order[1]]})"
    return text


# ---------- 1. 데이터 읽기 + 보드 검출 ----------
folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "dataset"
K, dist = load_camera(folder)
records = sorted(folder.glob("[0-9][0-9][0-9][0-9].json"))
data = []
for path in records:
    record = json.loads(path.read_text())
    image = cv2.imread(str(folder / record["image"]))
    data.append((path.stem, record, image))
print(f"{folder}: {len(data)} 쌍")

# 보드 배치 후보 중 모든 사진에서 코너를 가장 많이 찾는 것
totals = {name: sum(detect(image, board)[2] for _, _, image in data) for name, board in BOARDS.items()}
board_name = max(totals, key=totals.get)
board = BOARDS[board_name]
print("보드 배치:", board_name, totals)

check_folder = folder / "check"
check_folder.mkdir(exist_ok=True)
names, poses, B_list = [], [], []
print(f"\n{'쌍':>6}{'코너':>6}{'재투영px':>10}{'보드거리mm':>12}{'기울기°':>9}")
for stem, record, image in data:
    corners, ids, count = detect(image, board)
    if count < MIN_CORNERS:
        print(f"{stem:>6}{count:>6}   -> 코너가 적어 뺀다")
        continue
    T_cam_board, error, rvec, tvec = board_pose(corners, ids, board, K, dist)
    cv2.imwrite(str(check_folder / f"{stem}.jpg"), draw(image, corners, ids, K, dist, rvec, tvec))
    tilt = np.degrees(np.arccos(abs(T_cam_board[2, 2])))
    print(f"{stem:>6}{count:>6}{error:>10.2f}{np.linalg.norm(T_cam_board[:3, 3]):>12.0f}{tilt:>9.0f}")
    names.append(stem)
    poses.append(record["pose"])
    B_list.append(T_cam_board)

if len(names) < 3:
    raise SystemExit("쓸 수 있는 쌍이 3개보다 적다")

# 자세 표 (제출용)
with open(folder / "poses.csv", "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow(["pair", "x_mm", "y_mm", "z_mm", "Rx_deg", "Ry_deg", "Rz_deg"])
    for stem, pose in zip(names, poses):
        writer.writerow([stem] + [round(v, 3) for v in pose])

# 회전 다양성: 첫 쌍 대비 로봇 TCP 가 얼마나 돌았나
spread = [angle_between(pose_to_T(poses[0], list(CONVENTIONS)[0])[:3, :3],
                        pose_to_T(p, list(CONVENTIONS)[0])[:3, :3]) for p in poses]
print(f"\n로봇 회전 범위: 첫 쌍 대비 최대 {max(spread):.0f}°  (20~40° 이상, 여러 축이면 좋다)")

# ---------- 2~5. 회전 규칙 후보마다 풀고 비교 ----------
results = {}
print(f"\n{'회전 규칙':<30}{'이동 오차 mm':>14}{'회전 오차 °':>12}")
for convention in CONVENTIONS:
    A_list = [pose_to_T(p, convention) for p in poses]
    try:
        X = solve_ax_xb(A_list, B_list)
    except (RuntimeError, np.linalg.LinAlgError) as error:
        print(f"{convention:<30}  실패: {error}")
        continue
    Y, t_err, r_err = check(X, A_list, B_list)
    results[convention] = (X, Y, t_err, r_err)
    print(f"{convention:<30}{t_err.mean():>14.2f}{r_err.mean():>12.2f}")

if not results:
    raise SystemExit("어느 규칙으로도 풀지 못했다")
best = min(results, key=lambda c: results[c][2].mean())
X, Y, t_err, r_err = results[best]
R, t = X[:3, :3], X[:3, 3]

# ---------- 출력 ----------
np.set_printoptions(precision=4, suppress=True)
print("\n" + "=" * 60)
print("로봇 pose 회전 규칙:", best)
print("\nT_base_cam (베이스에서 본 카메라 광학 좌표계, 단위 mm)")
print(X)
print(f"\n카메라 원점 (베이스 기준): x {t[0]:.1f}  y {t[1]:.1f}  z {t[2]:.1f} mm   거리 {np.linalg.norm(t):.0f} mm")
print("카메라 축 방향 (베이스 기준 단위벡터)")
print(f"  X_cam (사진 오른쪽) {R[:, 0].round(3)}  -> 베이스 {describe(R[:, 0])}")
print(f"  Y_cam (사진 아래)   {R[:, 1].round(3)}  -> 베이스 {describe(R[:, 1])}")
print(f"  Z_cam (보는 방향)   {R[:, 2].round(3)}  -> 베이스 {describe(R[:, 2])}")
angles = to_angles(R, best)
print(f"회전 ({best}): {angles.round(2)} deg")
rpy = to_angles(R, "Rz·Ry·Rx")
print(f"회전 (RPY, R = Rz·Ry·Rx): Rx {rpy[0]:.2f}  Ry {rpy[1]:.2f}  Rz {rpy[2]:.2f} deg")
print(f"\n검증: 쌍마다 구한 T_tcp_board 의 흩어짐  이동 평균 {t_err.mean():.2f} mm (최대 {t_err.max():.2f}),"
      f"  회전 평균 {r_err.mean():.2f}° (최대 {r_err.max():.2f})")
print("  쌍별 이동 오차 mm:", "  ".join(f"{n} {e:.1f}" for n, e in zip(names, t_err)))
print(f"보드 (플랜지 기준) 위치: {Y[:3, 3].round(1)} mm")

result = {
    "T_base_cam": X.round(6).tolist(),
    "unit": "mm",
    "angle_unit": "deg",
    "rotation_convention": "robot pose 의 Rx, Ry, Rz (deg): 익스트린직 (베이스 고정축) 으로 X -> Y -> Z 순서로 Rx, Ry, Rz 만큼 회전, R = Rz·Ry·Rx. "
                           "같은 행렬을 인트린직 (움직이는 축) 으로 읽으면 Z -> Y' -> X'' 순서",
    "frames": "base = 로봇 베이스, cam = 카메라 광학 좌표계 (Z 보는 방향, X 사진 오른쪽, Y 사진 아래)",
    "meaning": "T_base_cam 은 카메라 좌표의 점을 베이스 좌표로 옮긴다 (베이스에서 본 카메라 자세)",
    "robot_rotation_convention": best,
    "camera_position_mm": t.round(2).tolist(),
    "camera_angles_deg_same_convention": angles.round(3).tolist(),
    "camera_rpy_deg_Rz_Ry_Rx": rpy.round(3).tolist(),
    "T_tcp_board": Y.round(6).tolist(),
    "check_mean_mm": round(float(t_err.mean()), 3),
    "check_mean_deg": round(float(r_err.mean()), 3),
    "pairs_used": names,
    "board": board_name,
}
(folder / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
print("\n저장:", folder / "result.json", ",", folder / "poses.csv", ",", check_folder)
