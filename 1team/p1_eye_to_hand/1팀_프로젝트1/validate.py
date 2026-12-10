"""검증: python validate.py  (calibrate.py 의 함수를 그대로 쓴다)

계산에 쓰지 않은 자세를 예측해 보고 (하나 빼기, 앞 16쌍으로 계산해 뒤 12쌍 예측), 데이터를 나눠 따로 계산해도 카메라 위치가 같은지,
같은 숫자를 rad 로 읽으면 어떻게 되는지 본다. 보드 검출이 필요해서 cv2.aruco 가 있는 python 으로 돌린다.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(__file__).parent
sys.path.insert(0, str(PROJECT))
src = (PROJECT / "calibrate.py").read_text(encoding="utf-8")
ns = {"__name__": "calib"}
exec(compile(src.split("# ---------- 1. 데이터 읽기 + 보드 검출 ----------")[0], "calibrate_head", "exec"), ns)
from board import BOARDS, MIN_CORNERS, board_pose, detect, inv, load_camera, to_T  # noqa: E402

folder = PROJECT / "dataset"
K, dist = load_camera(folder)
recs = [json.loads(p.read_text()) for p in sorted(folder.glob("[0-9][0-9][0-9][0-9].json"))]
imgs = [cv2.imread(str(folder / r["image"])) for r in recs]
totals = {n: sum(detect(i, b)[2] for i in imgs) for n, b in BOARDS.items()}
board = BOARDS[max(totals, key=totals.get)]
poses, B = [], []
for r, im in zip(recs, imgs):
    c, ids, n = detect(im, board)
    if n < MIN_CORNERS:
        continue
    B.append(board_pose(c, ids, board, K, dist)[0])
    poses.append(r["pose"])
N = len(B)
print(f"{N}쌍")
conv = next(iter(ns["CONVENTIONS"]))  # 첫 번째 = Rz·Ry·Rx (익스트린직 고정축 X→Y→Z)
A = [ns["pose_to_T"](p, conv) for p in poses]
ang = ns["angle_between"]


def fit(idx, A_=A):
    Ai, Bi = [A_[i] for i in idx], [B[i] for i in idx]
    X = ns["solve_ax_xb"](Ai, Bi)
    Y = ns["check"](X, Ai, Bi)[0]
    return X, Y


def err(X, Y, i, A_=A):
    # 카메라가 실제로 본 보드 자세(B[i]) 와, 로봇 pose + X + Y 로 예측한 보드 자세의 차이
    P = inv(X) @ A_[i] @ Y
    return np.linalg.norm(P[:3, 3] - B[i][:3, 3]), ang(P[:3, :3], B[i][:3, :3])


# 1) 하나씩 빼고 나머지로 계산 -> 뺀 쌍을 예측 (28번)
loo = np.array([err(*fit([j for j in range(N) if j != i]), i) for i in range(N)])
print(f"[하나 빼고 예측 x{N}]  위치 오차 평균 {loo[:,0].mean():.2f} mm (최대 {loo[:,0].max():.2f}),  회전 오차 평균 {loo[:,1].mean():.2f}° (최대 {loo[:,1].max():.2f})")

# 2) 1차(작은 회전) 16쌍으로 계산 -> 2차(더 큰 회전) 12쌍을 예측
X1, Y1 = fit(range(16))
e = np.array([err(X1, Y1, i) for i in range(16, N)])
print(f"[앞 16쌍으로 계산 -> 뒤 {N-16}쌍 예측]  위치 오차 평균 {e[:,0].mean():.2f} mm (최대 {e[:,0].max():.2f}),  회전 오차 평균 {e[:,1].mean():.2f}° (최대 {e[:,1].max():.2f})")

# 3) 데이터를 나눠 따로 계산해도 카메라 위치가 같은가
Xa, _ = fit(range(N))
Xb, _ = fit(range(16, N))
Xe, _ = fit(range(0, N, 2))
Xo, _ = fit(range(1, N, 2))
print("카메라 위치 (mm)  [x, y, z]")
for name, Xs in (("전체 28쌍", Xa), ("1차 16쌍", X1), ("2차 12쌍", Xb), ("홀수번째 14쌍", Xe), ("짝수번째 14쌍", Xo)):
    d = np.linalg.norm(Xs[:3, 3] - Xa[:3, 3])
    print(f"  {name:<12} {np.round(Xs[:3, 3], 1)}   전체 결과와 {d:.1f} mm 차이, 회전 {ang(Xs[:3, :3], Xa[:3, :3]):.2f}° 차이")

# 4) 단위가 rad 이었다면?
Rx, Ry, Rz = ns["Rx"], ns["Ry"], ns["Rz"]
A_rad = [to_T(Rz(np.degrees(c)) @ Ry(np.degrees(b)) @ Rx(np.degrees(a)), [x, y, z]) for x, y, z, a, b, c in poses]
Xr = ns["solve_ax_xb"](A_rad, B)
_, tr, rr = ns["check"](Xr, A_rad, B)
print(f"[참고: 같은 숫자를 rad 로 읽으면] 이동 오차 평균 {tr.mean():.1f} mm, 회전 오차 평균 {rr.mean():.1f}°  (deg 로 읽으면 0.84 mm, 0.15°)")
