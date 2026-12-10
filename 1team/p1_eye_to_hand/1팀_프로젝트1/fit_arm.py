"""로봇 기구 값 맞추기: python fit_arm.py  (scipy 필요)

dataset/ 의 (관절각 -> TCP pose) 로 UR 형 6축 기구의 링크 길이 d1 a2 a3 d4 d5 d6 을 맞춘다. 관절 오프셋은 0 으로 고정.
잔차가 0.001 mm 이하면 (1) 구조가 맞고 (2) pose 의 Rx, Ry, Rz 는 deg 이며 R = Rz·Ry·Rx 로 읽는 것이 맞다는 뜻이다 (카메라와 무관한 확인).
결과는 report.py 의 D6, A6 에 쓴다.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

folder = Path(__file__).parent / "dataset"
Q, P = [], []
for f in sorted(folder.glob("[0-9][0-9][0-9][0-9].json")):
    r = json.loads(f.read_text())
    Q.append(np.radians(r["joints"]))
    P.append(r["pose"])
Q = np.array(Q)
P = np.array(P)
print("samples", len(Q))
# 로봇 pose 회전 = Rz(c) Ry(b) Rx(a)  (calibrate.py 에서 확인한 규칙)


def rot_pose(a, b, c):
    return Rot.from_euler("ZYX", [c, b, a], degrees=True).as_matrix()  # Rz(c) Ry(b) Rx(a)


Rpose = np.array([rot_pose(*v) for v in P[:, 3:]])

ALPHA = np.array([np.pi / 2, 0, 0, np.pi / 2, -np.pi / 2, 0])


def dh(theta, d, a, alpha):
    ct, st, ca, sa = np.cos(theta), np.sin(theta), np.cos(alpha), np.sin(alpha)
    return np.array([[ct, -st * ca, st * sa, a * ct], [st, ct * ca, -ct * sa, a * st], [0, sa, ca, d], [0, 0, 0, 1]])


def fk(q, p, joints=False):
    d1, a2, a3, d4, d5, d6 = p[:6]
    off = p[6:12]
    tool_rot = Rot.from_rotvec(p[12:15]).as_matrix()
    D = [d1, 0, 0, d4, d5, d6]
    A = [0, a2, a3, 0, 0, 0]
    T = np.eye(4)
    pts = [T[:3, 3].copy()]
    for i in range(6):
        T = T @ dh(q[i] + off[i], D[i], A[i], ALPHA[i])
        pts.append(T[:3, 3].copy())
    T[:3, :3] = T[:3, :3] @ tool_rot
    return (T, pts) if joints else T


def residual(p):
    out = []
    for q, pose, R in zip(Q, P, Rpose):
        T = fk(q, p)
        out.extend((T[:3, 3] - pose[:3]) / 1.0)  # mm
        out.extend(Rot.from_matrix(T[:3, :3].T @ R).as_rotvec() * 200)  # rad -> 200 mm 팔 길이로 환산
    return np.array(out)



def full(x):  # 관절 오프셋은 0 으로 고정, 길이 6개 + 공구 회전 3개만 맞춘다
    return np.concatenate([x[:6], np.zeros(6), x[6:9]])

def res0(x, Qs, Ps, Rs):
    p = full(x)
    out = []
    for q, pose, R in zip(Qs, Ps, Rs):
        T = fk(q, p)
        out.extend(T[:3, 3] - pose[:3])
        out.extend(Rot.from_matrix(T[:3, :3].T @ R).as_rotvec() * 200)
    return np.array(out)

rng = np.random.default_rng(1)
for name, sl in (("전체 28쌍", slice(0, 28)), ("앞 16쌍", slice(0, 16))):
    best = None
    for trial in range(8):
        x0 = np.concatenate([[170, -270, -230, 100, 90, 80] * rng.uniform(0.7, 1.3, 6), rng.normal(0, 0.3, 3)])
        lo = [50, -450, -450, 20, 20, 20] + [-np.pi] * 3
        hi = [350, 450, 450, 250, 250, 250] + [np.pi] * 3
        x0 = np.clip(x0, np.array(lo) + 1e-6, np.array(hi) - 1e-6)
        r = least_squares(res0, x0, bounds=(lo, hi), args=(Q[sl], P[sl], Rpose[sl]), max_nfev=80)
        rms = np.sqrt(np.mean(r.fun ** 2))
        if best is None or rms < best[0]:
            best = (rms, r.x)
    rms, x = best
    p = full(x)
    e = np.array([(np.linalg.norm(fk(q, p)[:3, 3] - pose[:3]), np.degrees(np.linalg.norm(Rot.from_matrix(fk(q, p)[:3, :3].T @ R).as_rotvec()))) for q, pose, R in zip(Q, P, Rpose)])
    print(f"{name}: rms {rms:.4f}  d1 a2 a3 d4 d5 d6 = {np.round(x[:6], 2)}  공구회전 deg {np.round(np.degrees(x[6:9]), 2)}")
    print(f"   전체 28쌍에 적용한 오차: 위치 평균 {e[:,0].mean():.4f} 최대 {e[:,0].max():.4f} mm, 회전 평균 {e[:,1].mean():.4f} 최대 {e[:,1].max():.4f} deg", flush=True)
