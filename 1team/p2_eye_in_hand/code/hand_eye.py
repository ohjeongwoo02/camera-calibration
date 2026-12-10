"""P2 eye-in-hand calibration: 카메라가 로봇 플랜지(툴 장착면) 기준 어디에 붙어 있는지 구한다.

입력: dataset/ 의 NNNN.png + NNNN.json (로봇 pose, joints) + camera.json (내부 파라미터)
출력: result.json (T_flange_cam 4x4), figure.png (구성 그림)

사용: python hand_eye.py [dataset 폴더]
"""
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).parent
folder = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "dataset"
EULER = "xyz"  # 로봇 pose 의 rx,ry,rz: 고정축 X→Y→Z (R = Rz·Ry·Rx), 도. 기구식 회전과 오차 0 으로 일치
# 한화로보틱스 HCR-3A (UR형 6축) DH (mm). 공식 DH 가 공개돼 있지 않아 pose·joints 쌍에서 역산(오차 0.001mm). a2+a3+d5 = 630 = 공식 도달거리. d6 에 툴 길이가 포함 → pose 는 TCP
# 펜던트 툴(TCP) 설정: 플랜지 → TCP 는 z 로 90mm(9cm) 이동만 (x, y, 회전은 0. 위 DH 가 오차 0 으로 맞는 것이 근거)
TOOL_Z = 90.0  # 로봇 시스템 툴 설정값: TCP 기준 z 90mm
DH_A = [0, -201.0, -281.5, 0, 0, 0]
DH_D = [139.6, 0, 0, 148.6, 147.5, 242.0]
DH_ALPHA = [np.pi / 2, 0, 0, np.pi / 2, -np.pi / 2, 0]
BOARD_W, BOARD_H = 6 * 34.0, 4 * 34.0

cam = json.loads((folder / "camera.json").read_text())["texture"]
K = np.array([[cam["fx"], 0, cam["cx"]], [0, cam["fy"], cam["cy"]], [0, 0, 1]])
dist = np.array(cam["distortion"], float)

# calib.io 보드: 4x6 칸, 칸 34mm, 마커 25mm, DICT_5X5
board = cv2.aruco.CharucoBoard((6, 4), 34.0, 25.0, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100))
detector = cv2.aruco.CharucoDetector(board)


def T(Rm, t):
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = Rm, np.ravel(t)
    return M


def pose_to_T(pose):
    return T(R.from_euler(EULER, pose[3:], degrees=True).as_matrix(), pose[:3])


def fk_chain(joints):
    """베이스부터 각 관절 좌표계까지의 변환 목록 (마지막 = TCP)."""
    out, M = [np.eye(4)], np.eye(4)
    for a, d, al, q in zip(DH_A, DH_D, DH_ALPHA, np.radians(joints)):
        ct, st, ca, sa = np.cos(q), np.sin(q), np.cos(al), np.sin(al)
        M = M @ np.array([[ct, -st * ca, st * sa, a * ct], [st, ct * ca, -ct * sa, a * st], [0, sa, ca, d], [0, 0, 0, 1]])
        out.append(M)
    return out


names, T_base_tcp, T_cam_board, points, joints = [], [], [], [], []
for js in sorted(folder.glob("[0-9]*.json")):
    rec = json.loads(js.read_text())
    gray = cv2.imread(str(folder / rec["image"]), cv2.IMREAD_GRAYSCALE)
    corners, ids, _, _ = detector.detectBoard(gray)
    if ids is None or len(ids) < 6:
        print(js.stem, "보드 못 찾음, 건너뜀")
        continue
    obj, img = board.matchImagePoints(corners, ids)
    _, rvec, tvec = cv2.solvePnP(obj, img, K, dist)
    err = np.linalg.norm(cv2.projectPoints(obj, rvec, tvec, K, dist)[0].reshape(-1, 2) - img.reshape(-1, 2), axis=1).mean()
    print(f"{js.stem}: 코너 {len(ids)}개, 재투영 오차 {err:.2f}px")
    names.append(js.stem)
    points.append((obj.reshape(-1, 3), img.reshape(-1, 2)))
    joints.append(rec["joints"])
    T_base_tcp.append(pose_to_T(rec["pose"]))
    T_cam_board.append(T(cv2.Rodrigues(rvec)[0], tvec))
img_h, img_w = gray.shape

# 기구식 확인: 그림의 팔이 실제 pose 와 맞는지
fk_err = max(np.linalg.norm(fk_chain(q)[-1][:3, 3] - Tb[:3, 3]) for q, Tb in zip(joints, T_base_tcp))
assert fk_err < 1, f"DH 값이 pose 와 {fk_err:.1f}mm 어긋난다"

Rc, tc = cv2.calibrateHandEye([M[:3, :3] for M in T_base_tcp], [M[:3, 3] for M in T_base_tcp],
                              [M[:3, :3] for M in T_cam_board], [M[:3, 3] for M in T_cam_board],
                              method=cv2.CALIB_HAND_EYE_PARK)
T_tcp_cam = T(Rc, tc)

# 정밀화: Park 해는 회전 변화가 작은 이 데이터에서 z 가 약하게 잡힌다(재투영 rms ~6px).
# T_tcp_cam 과 보드 위치(베이스 기준)를 같이 풀어 모든 사진의 코너 재투영 오차를 최소화한다
vec = lambda M: np.r_[R.from_matrix(M[:3, :3]).as_rotvec(), M[:3, 3]]
mat = lambda p: T(R.from_rotvec(p[:3]).as_matrix(), p[3:])


def residual(p):
    X, B = mat(p[:6]), mat(p[6:])
    out = []
    for Tb, (o, im) in zip(T_base_tcp, points):
        Tc = np.linalg.inv(Tb @ X) @ B
        proj, _ = cv2.projectPoints(o, cv2.Rodrigues(Tc[:3, :3])[0], Tc[:3, 3], K, dist)
        out.append((proj.reshape(-1, 2) - im).ravel())
    return np.concatenate(out)


p0 = np.r_[vec(T_tcp_cam), vec(T_base_tcp[0] @ T_tcp_cam @ T_cam_board[0])]
fit = least_squares(residual, p0)
rms0, rms = np.sqrt((residual(p0) ** 2).mean()), np.sqrt((fit.fun ** 2).mean())
print(f"재투영 rms: Park {rms0:.2f}px → 정밀화 {rms:.2f}px")
T_tcp_cam = mat(fit.x[:6])
Rc, tc = T_tcp_cam[:3, :3], T_tcp_cam[:3, 3]
euler = R.from_matrix(Rc).as_euler(EULER, degrees=True)

# 검증: 보드는 바닥에 고정 → 모든 사진에서 T_base_board 가 같아야 한다
T_base_board = [Tb @ T_tcp_cam @ Tc for Tb, Tc in zip(T_base_tcp, T_cam_board)]
pos = np.array([M[:3, 3] for M in T_base_board])
spread = np.linalg.norm(pos - pos.mean(0), axis=1)
assert spread.max() < 10, f"보드 위치가 사진마다 {spread.max():.1f}mm 까지 흔들린다: 데이터나 EULER 확인"

# 캘리브레이션은 로봇이 돌려주는 TCP 기준으로 풀고, 툴 오프셋으로 플랜지 기준으로 옮긴다
T_flange_tcp = T(np.eye(3), [0, 0, TOOL_Z])
T_flange_cam = T_flange_tcp @ T_tcp_cam
Rf, tf = T_flange_cam[:3, :3], T_flange_cam[:3, 3]

np.set_printoptions(suppress=True, precision=4)
print("\nT_flange_cam (카메라 좌표 → 플랜지 좌표, 이동 mm):\n", T_flange_cam)
print("회전 (xyz 고정축, 도):", euler.round(2))
print(f"검증: 베이스 기준 보드 원점 {pos.mean(0).round(1)} mm, 사진별 편차 평균 {spread.mean():.2f} / 최대 {spread.max():.2f} mm")

(HERE / "result.json").write_text(json.dumps({
    "T_flange_cam": T_flange_cam.round(6).tolist(),
    "meaning": "p_flange = T_flange_cam @ p_cam (카메라 좌표계의 점을 플랜지 좌표계로 옮긴다)",
    "translation_unit": "mm",
    "rotation_euler_deg": euler.round(3).tolist(),
    "rotation_convention": "고정축(extrinsic) X→Y→Z 순서 = R = Rz·Ry·Rx, 단위 도. 로봇 pose 의 rx,ry,rz 와 같은 규약. 행렬 3x3 부분은 회전행렬",
    "camera_frame": "OpenCV 규약: +x 이미지 오른쪽, +y 이미지 아래, +z 광축(앞), 원점은 광학 중심",
    "flange_frame": "로봇 손목 끝 툴 장착면. TCP = 플랜지에서 z 로 tool_offset 만큼 이동한 점 (로봇 pose 의 기준)",
    "tool_offset_mm": [0, 0, TOOL_Z],
    "T_tcp_cam": T_tcp_cam.round(6).tolist(),
    "images_used": names,
    "check_reprojection_rms_px": round(float(rms), 3),
    "check_board_in_base_mm": pos.mean(0).round(2).tolist(),
    "check_spread_mm": {"mean": round(float(spread.mean()), 2), "max": round(float(spread.max()), 2)},
}, indent=2, ensure_ascii=False), encoding="utf-8")

# ---- 구성 그림 (마지막 사진 자세) ----
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
COLORS = ("tab:red", "tab:green", "tab:blue")

SHOT = -1  # 그림에 쓸 자세: 마지막으로 찍은 사진
chain = fk_chain(joints[SHOT])
T_t, T_c, T_bd = T_base_tcp[SHOT] @ np.linalg.inv(T_flange_tcp), T_base_tcp[SHOT] @ T_tcp_cam, T_base_board[SHOT]  # T_t = 플랜지
O = [M[:3, 3] for M in chain]
side = O[4] - O[3]  # d4 옆 오프셋: 실제 팔처럼 손목이 아니라 어깨에서 옆으로 빼서 그린다 (관절 위치는 같음)
arm = np.array([O[0], O[1], O[1] + side, O[2] + side, O[4], O[5]])  # 베이스, 어깨, 어깨 옆, 팔꿈치, 손목1, 손목2
wrist_to_tcp = np.array([chain[5][:3, 3], T_t[:3, 3]])
board_pts = (T_bd @ np.array([[0, 0, 0, 1], [BOARD_W, 0, 0, 1], [BOARD_W, BOARD_H, 0, 1], [0, BOARD_H, 0, 1], [0, 0, 0, 1]]).T)[:3].T
depth = (np.linalg.inv(T_c) @ np.r_[T_bd[:3, 3], 1])[2]  # 광축 방향으로 보드까지 거리
rays = np.array([[(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1] for u, v in [(0, 0), (img_w, 0), (img_w, img_h), (0, img_h)]])
frustum = (T_c[:3, :3] @ (rays * depth).T).T + T_c[:3, 3]  # 사진 네 귀퉁이가 보드 면에 닿는 점
box = np.array([[x, y, z] for z in (-45, 0) for x, y in [(-25, -18), (25, -18), (25, 18), (-25, 18), (-25, -18)]])
box = (T_c[:3, :3] @ box.T).T + T_c[:3, 3]  # 카메라 몸체(크기 임의), 광학 중심 뒤쪽
# ㄱ자 브라켓(개략): 플랜지 → 옆으로 → 아래로 카메라 몸체 위까지
bracket = np.array([T_t[:3, 3], (T_t @ np.r_[tf[0], tf[1], 0, 1])[:3], box[:4].mean(0)])  # box[:4] = 몸체 윗면
frames = [(np.eye(4), 120, "베이스 {B}", (0, 0, -45), (-15, -45)), (T_t, 70, "플랜지 {F}", (-75, 0, -50), (-75, -40)),
          (T_c, 70, "카메라 {C}", (10, 0, 60), (15, 25))]


def draw(ax, ij=None):
    """ij=None 이면 3D, (0,1)/(0,2) 면 그 두 축으로 투영한 2D."""
    P = (lambda a: a.T) if ij is None else (lambda a: np.asarray(a)[..., list(ij)].T)
    ax.plot(*P(arm), color="tab:orange", linewidth=9, solid_capstyle="round", zorder=1)
    ax.plot(*P(arm[1:]), "o", color="#333", markersize=8, zorder=2)
    ax.plot(*P(arm[:1]), "o", color="#333", markersize=22, zorder=2)
    ax.plot(*P(wrist_to_tcp), color="gray", linewidth=4, zorder=1)
    ax.plot(*P(bracket), color="dimgray", linewidth=3, zorder=1)
    ax.plot(*P(board_pts), "k-", linewidth=1.5)
    for c in frustum:
        ax.plot(*P(np.array([T_c[:3, 3], c])), color="tab:blue", linewidth=0.7, alpha=0.6)
    ax.plot(*P(np.vstack([frustum, frustum[:1]])), color="tab:blue", linewidth=0.7, alpha=0.6)
    ax.plot(*P(np.array([T_c[:3, 3], T_c[:3, 3] + T_c[:3, 2] * depth])), ":", color="tab:blue", linewidth=1)
    ax.plot(*P(box[:5]), color="navy", linewidth=1.5)
    ax.plot(*P(box[5:]), color="navy", linewidth=1.5)
    for k in range(4):
        ax.plot(*P(box[[k, k + 5]]), color="navy", linewidth=1.5)
    for M, size, label, off3, off2 in frames:
        o = M[:3, 3]
        for k in range(3):
            if ij is None:
                ax.quiver(*o, *(M[:3, k] * size), color=COLORS[k], linewidth=2, arrow_length_ratio=0.2)
            else:
                d = M[:3, k][list(ij)] * size
                if np.hypot(*d) > size * 0.15:
                    ax.annotate("", o[list(ij)] + d, o[list(ij)], arrowprops=dict(arrowstyle="-|>", color=COLORS[k], lw=1.8))
                ax.text(*(o[list(ij)] + d * 1.12), "XYZ"[k], color=COLORS[k], fontsize=8, clip_on=True)
        ax.text(*(P(o[None])[:, 0] + np.array(off3 if ij is None else off2)), label,
                fontsize=10, fontweight="bold")
    ax.text(*P(board_pts[2][None])[:, 0], " 보드", fontsize=9)


fig = plt.figure(figsize=(18, 13))
fig.suptitle(f"eye-in-hand 결과 (한화 HCR-3A): 로봇 베이스 {{B}}, 플랜지 {{F}} (사진 {names[SHOT]} 자세), 카메라 {{C}}    (빨강 X, 초록 Y, 파랑 Z)",
             fontsize=15, y=0.98)
gs = fig.add_gridspec(3, 2, width_ratios=[1.15, 1], height_ratios=[1, 1, 0.75], hspace=0.3, wspace=0.12)

ax = fig.add_subplot(gs[0:2, 0], projection="3d")
draw(ax)
ax.set(xlabel="X (mm)", ylabel="Y (mm)", zlabel="Z (mm)", title="3D (베이스 기준, mm)")
ax.set_aspect("equal")
ax.view_init(elev=18, azim=-35)

for row, ij, title, ylabel in [(0, (0, 1), "위에서 본 모습 (X-Y)", "Y (mm)"), (1, (0, 2), "옆에서 본 모습 (X-Z)", "Z (mm)")]:
    ax = fig.add_subplot(gs[row, 1])
    draw(ax, ij)
    ax.set(title=title, xlabel="X (mm)", ylabel=ylabel)
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.3)

Tw = T_c[:3, 3]
tilt = np.degrees(np.arccos(np.clip(Rc[2, 2], -1, 1)))
mtx = "\n".join("[ " + "  ".join(f"{v:9.4f}" for v in row) + " ]" for row in T_flange_cam)
axis_lines = "\n".join(
    f"{n:<16} = [{Rf[0, k]:6.3f} {Rf[1, k]:6.3f} {Rf[2, k]:6.3f}]  → 플랜지 {'+-'[int(Rf[np.argmax(abs(Rf[:, k])), k] < 0)]}{'XYZ'[np.argmax(abs(Rf[:, k]))]}"
    for k, n in enumerate(["X_cam (사진 오른쪽)", "Y_cam (사진 아래)", "Z_cam (보는 방향)"]))
fig.text(0.06, 0.255, "T_flange_cam  (카메라 광학 좌표계의 점 → 플랜지 좌표계의 점, 이동 mm)", fontsize=11)
fig.text(0.06, 0.165, mtx, family="Consolas", fontsize=11, va="bottom")
fig.text(0.06, 0.03, (
    f"카메라 위치 (플랜지 기준)   x {tf[0]:.1f}   y {tf[1]:.1f}   z {tf[2]:.1f} mm      (TCP 기준 z {tc[2]:.1f} mm + 툴 오프셋 z {TOOL_Z} mm)\n"
    f"카메라 회전 (Rx, Ry, Rz; R = Rz·Ry·Rx, deg) = ({euler[0]:.2f}, {euler[1]:.2f}, {euler[2]:.2f})\n"
    f"{axis_lines}   (광축이 플랜지 Z 에서 {tilt:.1f}° 기울어짐)\n"
    f"카메라 위치 (베이스 기준, 사진 {names[SHOT]})  [{Tw[0]:.1f}, {Tw[1]:.1f}, {Tw[2]:.1f}] mm   |   "
    f"보드 원점 (베이스 기준) [{pos.mean(0)[0]:.1f}, {pos.mean(0)[1]:.1f}, {pos.mean(0)[2]:.1f}] mm\n"
    f"검증: 재투영 rms {rms:.2f} px,  사진 {len(names)}장의 보드 위치 편차 평균 {spread.mean():.2f} / 최대 {spread.max():.2f} mm"),
    fontsize=11, va="bottom", linespacing=1.6)
fig.text(0.06, 0.005, "※ 팔 모양은 관절각과 HCR-3A 기구식(링크 길이는 pose·관절 데이터에서 역산, a2+a3+d5 = 630mm = 공식 도달거리)으로 그린 개략도. 회색 = 마지막 관절~플랜지, 진회색 = ㄱ자 브라켓(개략). "
         "카메라 몸체 크기는 임의, 파란 사각뿔 = 내부 파라미터로 계산한 시야가 보드 면에 닿는 범위.", fontsize=9, color="gray")
fig.savefig(HERE / "figure.png", dpi=130)
print("저장: result.json, figure.png")
