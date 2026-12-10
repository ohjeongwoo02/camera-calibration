"""제출용 그림: python report.py [dataset 폴더]   (calibrate.py 를 먼저 돌려 result.json 이 있어야 한다)

report/config.png    평가 2: 로봇 · 카메라 배치와 두 좌표계 (3D + 위 + 옆), 숫자 포함
report/coverage.png  평가 1: 로봇 회전이 얼마나 다양한가
report/photos.png    평가 1: 사진 모음과 pose
report/summary.txt   그림에 쓴 숫자
전역 python (matplotlib 필요)으로 돌린다.
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from itertools import combinations, product
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False})
COLOR = ("tab:red", "tab:green", "tab:blue")  # X Y Z 축
SQUARE_MM = 48  # board.py 와 같다

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "dataset"
out = folder.parent / "report"
out.mkdir(exist_ok=True)
result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
assert result["robot_rotation_convention"].startswith("Rz·Ry·Rx"), "이 스크립트는 RPY(Rz·Ry·Rx) 만 그린다"
X = np.array(result["T_base_cam"])  # 베이스에서 본 카메라
Y = np.array(result["T_tcp_board"])  # TCP 에서 본 보드
rows = list(csv.DictReader(open(folder / "poses.csv", encoding="utf-8-sig")))


def rot(a, b, c):
    # R = Rz(c) Ry(b) Rx(a), 각도는 deg (로봇 pose 의 Rx, Ry, Rz)
    a, b, c = np.radians([a, b, c])
    Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    Ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    Rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def T_of(row):
    T = np.eye(4)
    T[:3, :3] = rot(float(row["Rx_deg"]), float(row["Ry_deg"]), float(row["Rz_deg"]))
    T[:3, 3] = [float(row["x_mm"]), float(row["y_mm"]), float(row["z_mm"])]
    return T


Ts = [T_of(r) for r in rows]
T0 = Ts[0]  # 첫 쌍 = 시작 자세를 그린다
T_base_board = T0 @ Y
cols, rws = (int(v) for v in result["board"].split()[0].split("x"))
W, H = cols * SQUARE_MM, rws * SQUARE_MM
board = np.array([[0, 0, 0, 1], [W, 0, 0, 1], [W, H, 0, 1], [0, H, 0, 1]]).T
board = (T_base_board @ board)[:3].T  # 보드 네 모서리 (베이스 기준)
center = board.mean(axis=0)


def axis_word(v):
    names = "XYZ"
    k = int(np.argmax(np.abs(v)))
    return f"{'+' if v[k] > 0 else '-'}{names[k]}"


# ---------- 1. 배치도 ----------
ORANGE, DARK = "#F28C28", "#3B3B3B"  # 실제 로봇처럼 주황 팔, 짙은 회색 관절
# UR 형 6축 기구 (mm). 28쌍의 (관절각 -> pose) 에 맞춘 값: 오차 0.001 mm 이하, 앞 16쌍만으로 맞춰도 같은 값
D6 = [139.6, 0, 0, 148.6, 147.5, 242.0]
A6 = [0, -201.0, -281.5, 0, 0, 0]
TWIST = [np.pi / 2, 0, 0, np.pi / 2, -np.pi / 2, 0]


def arm_points(q_deg):
    # 관절각 -> 각 관절 좌표계의 원점 (베이스 기준 7개: 베이스, 어깨, 팔꿈치, 손목1, 손목2, 손목3, TCP)
    T, pts = np.eye(4), [np.zeros(3)]
    for q, d, a, tw in zip(np.radians(q_deg), D6, A6, TWIST):
        c, s, ct, st = np.cos(q), np.sin(q), np.cos(tw), np.sin(tw)
        T = T @ np.array([[c, -s * ct, s * st, a * c], [s, c * ct, -c * st, a * s], [0, st, ct, d], [0, 0, 0, 1]])
        pts.append(T[:3, 3].copy())
    return np.array(pts)


arm = arm_points(json.loads((folder / f"{rows[0]['pair']}.json").read_text())["joints"])
assert np.allclose(arm[-1], T0[:3, 3], atol=0.5), "계산한 팔 끝이 로봇이 알려 준 TCP 와 다르다"
u = (arm[6] - arm[5]) / np.linalg.norm(arm[6] - arm[5])
flange = arm[5] + u * np.dot(center - arm[5], u)  # 보드가 플랜지에 붙어 있다고 보고 팔을 보드 면까지만 그린다
chain = np.vstack([arm[:6], flange])
tcp_gap = np.linalg.norm(arm[6] - flange)  # 보드 면에서 TCP 까지 (TCP 오프셋 추정)

# 카메라 몸체, 시야, 삼각대 (개략)
tex = json.loads((folder / "camera.json").read_text())["texture"]
tan_x, tan_y = tex["cx"] / tex["fx"], tex["cy"] / tex["fy"]
to_world = lambda p: (X @ np.append(p, 1))[:3]
corners = list(product((-90, 90), (-30, 30), (-70, 0)))
box_edges = [(to_world(a), to_world(b)) for a, b in combinations(corners, 2) if sum(p != q for p, q in zip(a, b)) == 1]
far = [to_world((sx * tan_x * 380, sy * tan_y * 380, 380)) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
cam_o = X[:3, 3]
frustum_edges = [(cam_o, f) for f in far] + [(far[k], far[(k + 1) % 4]) for k in range(4)]
mount = to_world((0, 30, -35))  # 카메라 아래 (Y_cam 이 아래)
feet = [np.array([mount[0] + 320 * np.cos(np.radians(a)), mount[1] + 320 * np.sin(np.radians(a)), -250])
        for a in (180, 60, 300)]  # 다리 길이와 높이는 임의


def scene(seg, dot):
    # seg(P, Q, **kw) 선분, dot(P, **kw) 점. 3D 와 2D 에서 같은 장면을 그린다
    for P, Q in zip(chain[:-1], chain[1:]):
        seg(P, Q, color=ORANGE, lw=13, solid_capstyle="round", zorder=3)
    dot(np.zeros(3), color=DARK, ms=26, zorder=4)  # 베이스
    for P in chain[1:6]:
        dot(P, color=DARK, ms=11, zorder=4)  # 관절
    seg(flange, arm[6], color="k", ls=":", lw=2, zorder=4)  # TCP 오프셋 구간
    for P, Q in box_edges:
        seg(P, Q, color="navy", lw=1.5, zorder=3)
    for P, Q in frustum_edges:
        seg(P, Q, color="tab:blue", lw=0.8, alpha=0.6, zorder=2)
    for foot in feet:
        seg(mount, foot, color="dimgray", lw=2.5, zorder=2)
    seg(cam_o, center, color="tab:blue", ls=":", lw=1.2, zorder=2)  # 카메라 시선


def frame3d(ax, T, name, length):
    o = T[:3, 3]
    for i in range(3):
        d = T[:3, i] * length
        ax.quiver(*o, *d, color=COLOR[i], arrow_length_ratio=0.18, linewidth=2)
        ax.text(*(o + d * 1.15), "XYZ"[i], color=COLOR[i], fontsize=9)
    ax.text(*(o - np.array([0, 0, length * 0.65])), name, fontsize=10, fontweight="bold")


def frame2d(ax, T, name, length, i, j):
    # (i, j) 평면에 정사영. 보는 쪽으로 향한 축은 ., 반대는 x 로 표시
    k = 3 - i - j
    toward = 1 if (i, j, k) in ((0, 1, 2), (1, 2, 0), (2, 0, 1)) else -1
    o = T[:3, 3]
    for n in range(3):
        d = T[:3, n] * length
        if np.hypot(d[i], d[j]) < 0.3 * length:
            ax.plot(o[i], o[j], "o", ms=11, mfc="none", mec=COLOR[n], zorder=6)
            ax.plot(o[i], o[j], "." if d[k] * toward > 0 else "x", color=COLOR[n], ms=6, zorder=6)
            ax.text(o[i] + length * 0.12, o[j] + length * 0.12, "XYZ"[n], color=COLOR[n], fontsize=9, zorder=6)
        else:
            ax.annotate("", xy=(o[i] + d[i], o[j] + d[j]), xytext=(o[i], o[j]), zorder=6,
                        arrowprops=dict(arrowstyle="-|>", color=COLOR[n], lw=2))
            ax.text(o[i] + d[i] * 1.12, o[j] + d[j] * 1.12, "XYZ"[n], color=COLOR[n], fontsize=9, zorder=6)
    ax.text(o[i], o[j] - length * 0.5, name, fontsize=10, fontweight="bold", ha="center", zorder=6)


frames = [(np.eye(4), "베이스 {B}", 250), (T0, "TCP {T}", 150), (X, "카메라 {C}", 250)]
fig = plt.figure(figsize=(17, 11))
gs = fig.add_gridspec(2, 2, width_ratios=[1.3, 1], bottom=0.3, top=0.93, left=0.04, right=0.98, hspace=0.2)

ax = fig.add_subplot(gs[:, 0], projection="3d")
scene(lambda P, Q, **kw: ax.plot(*np.array([P, Q]).T, **kw),
      lambda P, **kw: ax.plot([P[0]], [P[1]], [P[2]], "o", **kw))
ax.add_collection3d(Poly3DCollection([board], facecolors=(0.85, 0.85, 0.85, 0.7), edgecolors="k"))
for T, name, length in frames:
    frame3d(ax, T, name, length)
ax.text(center[0], center[1], board[:, 2].max() + 40, "보드", fontsize=9)
ax.text(*(cam_o + np.array([0, 0, 120])), "삼각대 + 카메라", fontsize=9, color="navy")
ax.set_xlabel("X (mm)")
ax.set_ylabel("Y (mm)")
ax.set_zlabel("Z (mm)")
ax.set_xlim(-200, 1700)
ax.set_ylim(-700, 500)
ax.set_zlim(-300, 800)
ax.set_box_aspect((1900, 1200, 1100))
ax.view_init(elev=24, azim=-58)
ax.set_title("3D (베이스 기준, mm)")

for g, (i, j, title) in zip((gs[0, 1], gs[1, 1]), ((0, 1, "위에서 본 모습 (X-Y)"), (0, 2, "옆에서 본 모습 (X-Z)"))):
    a = fig.add_subplot(g)
    scene(lambda P, Q, i=i, j=j, a=a, **kw: a.plot([P[i], Q[i]], [P[j], Q[j]], **kw),
          lambda P, i=i, j=j, a=a, **kw: a.plot([P[i]], [P[j]], "o", **kw))
    a.fill(board[:, i], board[:, j], alpha=0.35, color="gray", zorder=5)
    for T, name, length in frames:
        frame2d(a, T, name, length, i, j)
    a.set_aspect("equal")
    a.grid(alpha=0.3)
    a.set_xlabel("X (mm)")
    a.set_ylabel("YZ"[j - 1] + " (mm)")
    a.set_title(title)
    a.set_xlim(-150, 1650)
    a.set_ylim(*((-450, 350) if j == 1 else (-300, 750)))  # annotate 는 축 범위를 늘리지 않아서 직접 정한다

R, t = X[:3, :3], X[:3, 3]
rpy = result["camera_rpy_deg_Rz_Ry_Rx"]
yaw = abs(np.degrees(np.arctan2(R[1, 2], R[0, 2])) % 360 - 180)  # Z_cam 이 -X 에서 좌우로 벗어난 각
pitch = np.degrees(np.arcsin(np.clip(R[2, 2], -1, 1)))
matrix = "\n".join("[" + " ".join(f"{v:9.4f}" for v in row) + "]" for row in X)
text_left = matrix
text_right = (
    f"카메라 위치 (베이스 기준)  x {t[0]:.1f}   y {t[1]:.1f}   z {t[2]:.1f} mm\n"
    f"카메라 회전 (Rx, Ry, Rz; R = Rz·Ry·Rx, deg)  =  ({rpy[0]:.1f}, {rpy[1]:.1f}, {rpy[2]:.1f})\n"
    f"X_cam (사진 오른쪽) = {R[:, 0].round(3)}  → 베이스 {axis_word(R[:, 0])}\n"
    f"Y_cam (사진 아래)   = {R[:, 1].round(3)}  → 베이스 {axis_word(R[:, 1])}\n"
    f"Z_cam (보는 방향)   = {R[:, 2].round(3)}  → 베이스 {axis_word(R[:, 2])}  "
    f"(수평에서 {abs(pitch):.1f}° {'아래' if pitch < 0 else '위'}, 좌우 {yaw:.1f}° 틀어짐)\n"
    f"보드 (TCP 기준) 위치 {Y[:3, 3].round(1)} mm   |   검증: 이동 {result['check_mean_mm']} mm, 회전 {result['check_mean_deg']}°"
)
fig.text(0.04, 0.245, "T_base_cam  (카메라 광학 좌표계의 점 → 베이스 좌표계의 점, 이동 mm)", fontsize=11, va="center")
fig.text(0.04, 0.185, text_left, family="Consolas", fontsize=11, va="center")
fig.text(0.04, 0.085, text_right, family="Malgun Gothic", fontsize=11, va="center")
fig.text(0.04, 0.008, f"※ 팔 모양은 시작 자세의 관절각과 기구 값으로 계산한 개략도 (팔 굵기, 삼각대 다리와 높이는 임의). 점선 = 보드 면에서 TCP 까지 약 {tcp_gap:.0f} mm (TCP 오프셋 추정)", fontsize=9, color="dimgray")
fig.suptitle("eye-to-hand 결과: 로봇 베이스 {B}, TCP {T} (시작 자세), 카메라 {C}   (빨강 X, 초록 Y, 파랑 Z)", fontsize=14)
fig.savefig(out / "config.png", dpi=110)
plt.close(fig)

# ---------- 2. 회전 다양성 ----------
Rs = [T[:3, :3] for T in Ts]
rotvec = lambda M: cv2.Rodrigues(M)[0].ravel()
rel = np.array([np.degrees(rotvec(Rs[0].T @ M)) for M in Rs])  # 첫 자세 대비, 첫 자세 TCP 좌표계에서 본 회전벡터
angle = np.linalg.norm(rel, axis=1)
axes = []
for a in range(len(Rs)):
    for b in range(a + 1, len(Rs)):
        v = rotvec(Rs[a].T @ Rs[b])
        if np.linalg.norm(v) > np.radians(2):
            axes.append(v / np.linalg.norm(v))
share = np.linalg.eigvalsh(sum(np.outer(v, v) for v in axes) / len(axes))[::-1]  # 세 방향에 회전이 얼마씩 쓰였나 (합 1)

fig = plt.figure(figsize=(17, 5.6))
ax = fig.add_subplot(1, 3, 1, projection="3d")
u, v = np.mgrid[0:2 * np.pi:30j, 0:np.pi:15j]
ax.plot_wireframe(np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v), color="lightgray", lw=0.4)
for n in range(3):
    pts = np.array([M[:, n] for M in Rs])
    ax.scatter(*pts.T, color=COLOR[n], s=22, label=f"TCP {'XYZ'[n]} 축 끝")
ax.set_box_aspect((1, 1, 1))
ax.set_title("TCP 축이 가리킨 방향 (베이스 기준 단위 구)")
ax.legend(fontsize=8, loc="upper left")

ax = fig.add_subplot(1, 3, 2, projection="3d")
ax.scatter(*rel.T, c=angle, cmap="viridis", s=30)
lim = max(40, np.abs(rel).max() * 1.1)
for n in range(3):
    e = np.zeros(3)
    e[n] = lim
    ax.plot(*np.array([-e, e]).T, color=COLOR[n], lw=1)
ax.set_xlabel("회전벡터 x (deg)")
ax.set_ylabel("y (deg)")
ax.set_zlabel("z (deg)")
ax.set_title("첫 자세 대비 회전벡터 (축 방향 × 각도)")

ax = fig.add_subplot(1, 3, 3)
ax.bar([r["pair"] for r in rows], angle, color="tab:blue")
ax.axhline(20, color="gray", ls="--")
ax.axhline(40, color="gray", ls="--")
ax.set_ylabel("첫 자세 대비 회전 각도 (deg)")
ax.tick_params(axis="x", rotation=90, labelsize=7)
ax.set_title("쌍마다 얼마나 돌렸나 (점선 20°, 40°)")
fig.suptitle(f"회전 다양성: {len(rows)} 쌍, 최대 {angle.max():.0f}°, 평균 {angle.mean():.0f}°, "
             f"세 축에 쓰인 회전 비율 {np.round(share / share.sum(), 2).tolist()}", fontsize=13)
fig.tight_layout()
fig.savefig(out / "coverage.png", dpi=110)
plt.close(fig)

# ---------- 3. 사진 모음 ----------
check = sorted((folder / "check").glob("*.jpg"))
n_col = 6
n_row = int(np.ceil(len(check) / n_col))
fig, axs = plt.subplots(n_row, n_col, figsize=(n_col * 3.2, n_row * 2.9))
for a in np.ravel(axs):
    a.axis("off")
byname = {r["pair"]: r for r in rows}
for a, path in zip(np.ravel(axs), check):
    image = cv2.resize(cv2.imread(str(path)), None, fx=0.3, fy=0.3)
    a.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    r = byname[path.stem]
    a.set_title(f"{path.stem}  Rx {float(r['Rx_deg']):.0f} Ry {float(r['Ry_deg']):.0f} Rz {float(r['Rz_deg']):.0f}", fontsize=8)
fig.suptitle("수집한 사진 (보드 검출 표시)과 로봇 pose (deg)", fontsize=13)
fig.tight_layout()
fig.savefig(out / "photos.png", dpi=100)
plt.close(fig)

(out / "summary.txt").write_text(
    f"pairs {len(rows)}\nmax rotation from first pose {angle.max():.1f} deg, mean {angle.mean():.1f} deg\n"
    f"rotation axis share (sorted eigenvalues, sum 1) {np.round(share / share.sum(), 3).tolist()}\n"
    f"camera position mm {t.round(1).tolist()}\ncamera rpy deg {rpy}\n"
    f"X_cam {axis_word(R[:, 0])}  Y_cam {axis_word(R[:, 1])}  Z_cam {axis_word(R[:, 2])}\n"
    f"camera pitch {pitch:.2f} deg, yaw offset {yaw:.2f} deg\n", encoding="utf-8")
print((out / "summary.txt").read_text(encoding="utf-8"))
print("저장:", out)


# ---------- 4. 한 페이지 리포트 (숫자 + 그림 + 사진) ----------
import html
import re

CSS = """body{font:15px 'Malgun Gothic',sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;color:#222}
h1{border-bottom:3px solid #F28C28;padding-bottom:6px}h2{margin-top:32px}img{max-width:100%;border:1px solid #ddd}
.big{background:#fff6ec;border-left:6px solid #F28C28;padding:12px 16px;font-size:18px;line-height:1.7}
table{border-collapse:collapse;margin:8px 0}td,th{border:1px solid #bbb;padding:3px 10px;text-align:right}th{background:#f0f0f0}
td:first-child{text-align:left}pre{background:#f6f6f6;padding:10px;font-size:15px}.warn{background:#fff0f0;border-left:6px solid #c00;padding:8px 14px}"""
log_file = folder / "calibrate_log.txt"
conv = []
for line in (log_file.read_text(encoding="utf-8-sig", errors="replace").splitlines() if log_file.exists() else []):
    m = re.match(r"^(Rz·Ry·Rx|Rx·Ry·Rz|Rz·Ry·Rz|회전벡터)(.*?)\s+([\d.]+)\s+([\d.]+)\s*$", line)
    if m:
        conv.append((m[1] + m[2], m[3], m[4]))


def table(head, body):
    return ("<table><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr>"
            + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in body) + "</table>")


val_file = folder / "validation_log.txt"  # validate.py 의 출력
val = val_file.read_text(encoding="utf-8-sig", errors="replace") if val_file.exists() else "(python validate.py 를 돌리면 여기에 나온다)"
page = f"""<!doctype html><html lang="ko"><meta charset="utf-8"><title>프로젝트 1 결과 리포트</title><style>{CSS}</style>
<h1>프로젝트 1 (eye-to-hand) 결과 리포트</h1>
<div class="big">카메라 위치 (로봇 베이스 기준) &nbsp;<b>x {t[0]:.1f} mm, y {t[1]:.1f} mm, z {t[2]:.1f} mm</b><br>
카메라 회전 (Rx, Ry, Rz) &nbsp;<b>({rpy[0]:.1f}°, {rpy[1]:.1f}°, {rpy[2]:.1f}°)</b>
&nbsp;<small>R = Rz·Ry·Rx, 익스트린직 (베이스 고정축) X→Y→Z, deg</small><br>
검증 (쌍마다 다시 구한 T_tcp_board 의 흩어짐) &nbsp;이동 {result['check_mean_mm']} mm, 회전 {result['check_mean_deg']}°</div>
<p>카메라는 로봇 베이스에서 앞(+X)으로 {t[0] / 1000:.2f} m, 높이 {t[2] / 1000:.2f} m 에 있고 로봇 쪽(-X)을 바라본다.
사진 오른쪽이 베이스 +Y, 사진 아래가 베이스 -Z 이다. 시선은 수평에서 {abs(pitch):.1f}° {'아래' if pitch < 0 else '위'}, 좌우로 {yaw:.1f}° 틀어져 있다.</p>
<h2>1. 결과 행렬 T_base_cam</h2>
<p>카메라 광학 좌표계(Z 보는 방향, X 사진 오른쪽, Y 사진 아래)의 점을 베이스 좌표계의 점으로 옮긴다. 이동 단위 mm.</p>
<pre>{html.escape(matrix)}</pre>
<h2>2. 구성 그림</h2><img src="config.png">
<h2>3. 로봇 Rx, Ry, Rz 를 읽는 규칙 (PPT 4쪽 Challenge)</h2>
{table(["규칙", "이동 오차 mm", "회전 오차 °"], conv)}
<p>가장 잘 맞는 것은 <b>Rz·Ry·Rx</b>: 단위 deg, <b>익스트린직</b> (베이스 고정축) 으로 X축 Rx → Y축 Ry → Z축 Rz 순서로 돌린 것이다.
같은 행렬을 <b>인트린직</b> (움직이는 축) 으로 읽으면 Z → Y' → X'' 순서의 회전이다. 4가지 해석으로 같은 28쌍을 풀어 오차가 가장 작은 것을 골랐다.</p>
<h2>3-1. 단위와 검증</h2>
<p><b>Rx, Ry, Rz 의 단위가 deg 인 근거</b> (표만 봐서는 알 수 없어서 데이터로 확인했다):
① 값이 -125 ~ 44 로 rad 범위 (±3.14) 를 벗어난다. ② 같은 숫자를 rad 로 읽고 계산하면 오차가 크게 나온다 (아래 로그 마지막 줄).
③ 로봇 관절각 J1~J6 으로 계산한 손끝 자세가 로봇이 알려 준 Rx, Ry, Rz 와 0.0001° 이내로 일치한다 (deg, Rz·Ry·Rx 로 읽을 때. <code>fit_arm.py</code>, 카메라와 무관한 확인).</p>
<p><b>계산에 쓰지 않은 자세로 확인</b>: 카메라 위치를 구한 뒤, 그 계산에 넣지 않은 자세에서 "로봇 pose 로 예측한 보드 자세"와 "카메라가 실제로 본 보드 자세"를 비교했다.
데이터를 나눠 따로 계산해도 카메라 위치가 같은지도 본다 (<code>validate.py</code>).</p>
<pre>{html.escape(val)}</pre>
<h2>4. 데이터셋 (평가 1)</h2>
<p>{len(rows)}쌍. 로봇 회전은 첫 자세 대비 최대 {angle.max():.0f}°, 평균 {angle.mean():.0f}°. 세 축에 쓰인 회전 비율 {np.round(share / share.sum(), 2).tolist()}.</p>
<img src="coverage.png"><br><img src="photos.png">
{table(["쌍", "x mm", "y mm", "z mm", "Rx °", "Ry °", "Rz °"], [[r["pair"]] + [f"{float(r[k]):.1f}" for k in ("x_mm", "y_mm", "z_mm", "Rx_deg", "Ry_deg", "Rz_deg")] for r in rows])}
<h2>파일</h2>
<ul><li><a href="../dataset/result.json">dataset/result.json</a> (결과 전체), <a href="../dataset/poses.csv">poses.csv</a>, <a href="../dataset/calibrate_log.txt">calibrate_log.txt</a></li>
<li>사진 + pose: dataset/0001~{rows[-1]['pair']}.png, .json &nbsp;|&nbsp; <a href="../결과_설명.md">결과_설명.md</a></li></ul></html>"""
(out / "report.html").write_text(page, encoding="utf-8")
print("리포트:", out / "report.html")
