"""캘리브레이션 UI: python ui.py  ->  http://127.0.0.1:8080

카메라 라이브(보드 검출 표시) + 로봇 관절 조그 + 한 쌍 저장 + 자동 수집 + calibrate.py 실행.
필요한 것: 카메라 서비스 :8001, 로봇 서비스 :8002 (+ 펜던트에서 motion_bridge.script)
표준 라이브러리 http.server 만 쓴다 (새 의존성 없음). 동시 접속 하나만 가정.
"""
import json
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import requests

from board import MIN_CORNERS, best_board, board_pose, draw, load_camera

CAMERA = "http://127.0.0.1:8001"
ROBOT = "http://127.0.0.1:8002"
HERE = Path(__file__).parent
FOLDER = HERE / "dataset"
FOLDER.mkdir(exist_ok=True)
JOINT_SPEED = 10  # deg/s (auto_collect.py 와 같다)
MAX_STEP = 40  # auto_collect.py 와 같다: 이보다 크면 시작 자세를 거친다

# auto_collect.py 와 같은 PLAN: 시작 관절에 더할 값 (deg)  J1~J6. 보드가 구면의 여러 방향을 보게 한다
PLAN = [
    [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 20, 0], [0, 0, 0, 0, -20, 0],
    [0, 0, 0, 20, 0, 0], [0, 0, 0, -20, 0, 0], [0, 0, 0, 0, 0, 30], [0, 0, 0, 0, 0, -30],
    [0, 0, 0, 15, 15, 0], [0, 0, 0, -15, 15, 0], [0, 0, 0, 15, -15, 0], [0, 0, 0, -15, -15, 0],
    [8, 0, 0, 0, 10, 20], [-8, 0, 0, 0, -10, -20],
    [0, 5, -5, 10, 0, 15], [0, -5, 5, -10, 0, -15], [5, 3, -3, -10, 15, -25],
]

lock = threading.Lock()  # 카메라/로봇 호출과 상태를 한 번에 하나만
last_raw = None  # 마지막으로 본 원본 프레임 (png bytes)
auto = {"running": False, "log": [], "stop": False}


def say(text):
    auto["log"].append(text)
    print(text)


def intrinsics():
    if not (FOLDER / "camera.json").exists():
        r = requests.get(CAMERA + "/intrinsics", timeout=15)
        r.raise_for_status()
        (FOLDER / "camera.json").write_text(json.dumps(r.json(), indent=2))
    return load_camera(FOLDER)


def grab():
    r = requests.post(CAMERA + "/capture?kind=color", timeout=15)
    if r.status_code != 200:
        raise RuntimeError(f"카메라 {r.status_code}: {r.text[:120]}")
    return r.content


def frame():
    # 라이브 한 장: 보드 검출 표시를 그린 JPEG + 정보
    global last_raw
    raw = grab()
    last_raw = raw
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    _, board, corners, ids, count = best_board(image)
    info = {"corners": count, "ok": count >= MIN_CORNERS}
    if count >= 4:
        K, dist = intrinsics()
        T, err, rvec, tvec = board_pose(corners, ids, board, K, dist)
        image = draw(image, corners, ids, K, dist, rvec, tvec)
        info.update(error=round(err, 2), dist=round(float(np.linalg.norm(T[:3, 3]))),
                    tilt=round(float(np.degrees(np.arccos(abs(T[2, 2]))))))
    small = cv2.resize(image, None, fx=0.5, fy=0.5)
    return cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes(), info


def robot_state():
    return requests.get(ROBOT + "/state", timeout=5).json()


def wait_still(timeout=120):
    # /ping: 이동 중 409, 로봇 없음 503, 멈춤 200 (auto_collect.py 와 같다)
    start = time.time()
    while time.time() - start < timeout:
        r = requests.get(ROBOT + "/ping", timeout=10)
        if r.status_code == 200:
            return r.json()
        if r.status_code != 409:
            raise RuntimeError(f"로봇 {r.status_code}: {r.json().get('detail')}")
        time.sleep(0.3)
    raise RuntimeError("이동이 끝나지 않는다")


def move_joints(target):
    r = requests.post(ROBOT + "/move/joint", json={"joints": target, "speed": JOINT_SPEED}, timeout=10)
    if r.status_code != 200:
        raise RuntimeError(f"이동 거절 {r.status_code}: {r.json().get('detail')}")
    time.sleep(0.3)
    return wait_still()


def save_pair():
    # 멈춘 상태의 pose + 새로 찍은 사진 한 쌍. 보드 코너가 모자라면 저장하지 않는다
    state = wait_still()
    raw = grab()
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    _, board, corners, ids, count = best_board(image)
    if count < MIN_CORNERS:
        return False, f"보드 코너 {count}개뿐이라 저장 안 함 (최소 {MIN_CORNERS})"
    K, dist = intrinsics()
    T, err, _, _ = board_pose(corners, ids, board, K, dist)
    n = len(list(FOLDER.glob("[0-9][0-9][0-9][0-9].json"))) + 1
    stem = f"{n:04d}"
    (FOLDER / f"{stem}.png").write_bytes(raw)
    (FOLDER / f"{stem}.json").write_text(json.dumps(
        {"pose": state["pose"], "joints": state["joints"], "time": time.time(),
         "image": f"{stem}.png", "corners": count}, indent=2))
    tilt = np.degrees(np.arccos(abs(T[2, 2])))
    return True, f"{stem} 저장  코너 {count}  재투영 {err:.2f}px  기울기 {tilt:.0f}°"


def run_auto(plan=PLAN):
    # 현재 자세를 시작 자세로 삼아 plan (기본 PLAN) 을 돈다. 끝나면 (또는 중단하면) 시작 자세로 복귀
    try:
        start = list(wait_still()["joints"])
        current = start
        say(f"시작 관절 {[round(v, 1) for v in start]}")
        for i, delta in enumerate(plan, 1):
            if auto["stop"]:
                say("중단됨")
                break
            target = [s + d for s, d in zip(start, delta)]
            say(f"[{i}/{len(plan)}] 관절 변화 {delta}")
            try:
                if max(abs(t - c) for t, c in zip(target, current)) > MAX_STEP:
                    current = move_joints(start)["joints"]
                if max(abs(t - c) for t, c in zip(target, current)) > 0.5:
                    current = move_joints(target)["joints"]
            except RuntimeError as error:
                say(f"   건너뜀: {error}")
                continue
            time.sleep(1.0)  # 떨림이 가라앉을 때까지
            say("   " + save_pair()[1])
        if max(abs(s - c) for s, c in zip(start, current)) > 0.5:
            say("시작 자세로 복귀")
            move_joints(start)
    except (RuntimeError, requests.RequestException) as error:
        say(f"오류: {error}")
    finally:
        auto["running"] = False
        say("끝")


PAGE = """<!doctype html><meta charset=utf-8><title>hand-eye UI</title>
<style>
body{font:14px system-ui;margin:12px;background:#111;color:#eee}
#cam{width:640px;max-width:60vw;background:#000;display:block}
.row{display:flex;gap:16px;flex-wrap:wrap}
button{margin:2px;padding:6px 10px;background:#2a2a2a;color:#eee;border:1px solid #555;cursor:pointer}
button:hover{background:#3a3a3a}.stop{background:#a00;font-weight:bold}
pre{background:#000;padding:8px;max-height:260px;overflow:auto;white-space:pre-wrap}
.ok{color:#6f6}.bad{color:#f66}td{padding:2px 8px}
</style>
<div class=row>
 <div><img id=cam><div id=info>카메라 연결 중...</div></div>
 <div>
  <h3>로봇 <span id=conn></span></h3>
  <div id=st></div>
  <p>관절 조그 (한 번에 ±<select id=step><option>2<option selected>5<option>10</select>°, 속도 10°/s)</p>
  <table id=jog></table>
  <button class=stop onclick="post('/api/stop')">긴급 정지</button>
  <h3>수집</h3>
  <button onclick="save()">이 자세로 한 쌍 저장</button>
  <button onclick="auto()">자동 수집 (16자세)</button>
  <button onclick="post('/api/auto_stop')">자동 중단</button>
  <button onclick="calib()">calibrate.py 실행</button>
  <div>dataset: <b id=n>?</b> 쌍</div>
 </div>
</div>
<pre id=log></pre>
<script>
const $=id=>document.getElementById(id);
const log=t=>{$('log').textContent+=t+'\\n';$('log').scrollTop=1e9};
async function post(u,b){const r=await fetch(u,{method:'POST',body:JSON.stringify(b||{})});return r.json()}
for(let j=0;j<6;j++){const tr=$('jog').insertRow();tr.insertCell().textContent='J'+(j+1);
 for(const s of [-1,1]){const b=document.createElement('button');b.textContent=s>0?'+':'-';
  b.onclick=async()=>{const d=[0,0,0,0,0,0];d[j]=s*+$('step').value;const r=await post('/api/jog',{delta:d});if(r.error)log(r.error)};
  tr.insertCell().appendChild(b)}}
async function save(){const r=await post('/api/save');log(r.msg||r.error)}
async function calib(){log('calibrate.py 실행 중...');const r=await post('/api/calibrate');log(r.out)}
async function auto(){if(!confirm('로봇이 자동으로 움직입니다.\\n펜던트 속도 20% 이하, 비상정지 준비, 주변에 사람 없음, 삼각대 고정, 시작 자세에서 보드가 카메라에 잘 보임. 시작할까요?'))return;
 const r=await post('/api/auto');if(r.error)log(r.error)}
let seen=0;
async function poll(){try{
 const s=await (await fetch('/api/state')).json();
 $('conn').textContent=s.connected?'연결됨':'연결 안 됨 (펜던트에서 motion_bridge.script?)';
 $('conn').className=s.connected?'ok':'bad';
 $('st').textContent='TCP '+s.pose.map(v=>v.toFixed(1))+'  |  관절 '+s.joints.map(v=>v.toFixed(1));
 $('n').textContent=s.pairs;
 const a=await (await fetch('/api/auto')).json();for(;seen<a.log.length;seen++)log(a.log[seen]);
}catch(e){$('st').textContent='로봇 서비스 오류'}setTimeout(poll,1000)}
async function live(){try{
 const r=await fetch('/api/frame?'+Date.now());
 if(!r.ok){$('info').innerHTML='<span class=bad>'+(await r.text())+'</span>'}
 else{const i=JSON.parse(r.headers.get('X-Info'));$('cam').src=URL.createObjectURL(await r.blob());
  $('info').innerHTML=`코너 <b class=${i.ok?'ok':'bad'}>${i.corners}</b>`+(i.error!==undefined?`  재투영 ${i.error}px  거리 ${i.dist}mm  기울기 ${i.tilt}°`:'  보드 못 찾음')}
}catch(e){$('info').textContent='카메라 오류'}setTimeout(live,500)}
poll();live();
</script>"""


class Handler(BaseHTTPRequestHandler):
    def send(self, body, ctype="application/json", status=200, headers=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False)
        if isinstance(body, str):
            body = body.encode()
        self.send_response(status)
        self.send_header("Content-Type", ctype + ("; charset=utf-8" if "text" in ctype or "json" in ctype else ""))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        try:
            if path == "/":
                self.send(PAGE, "text/html")
            elif path == "/api/frame":
                jpg, info = frame()
                self.send(jpg, "image/jpeg", headers={"X-Info": json.dumps(info)})
            elif path == "/api/state":
                s = robot_state()
                s["pairs"] = len(list(FOLDER.glob("[0-9][0-9][0-9][0-9].json")))
                self.send(s)
            elif path == "/api/auto":
                self.send({"running": auto["running"], "log": auto["log"]})
            else:
                self.send("not found", "text/plain", 404)
        except (RuntimeError, requests.RequestException) as error:
            self.send(str(error), "text/plain", 503)

    def do_POST(self):
        path = self.path
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        try:
            if path == "/api/jog":
                if auto["running"]:
                    raise RuntimeError("자동 수집 중")
                with lock:
                    state = wait_still()
                    move_joints([c + d for c, d in zip(state["joints"], body["delta"])])
                self.send({"ok": True})
            elif path == "/api/save":
                if auto["running"]:
                    raise RuntimeError("자동 수집 중")
                with lock:
                    ok, msg = save_pair()
                self.send({"ok": ok, "msg": msg})
            elif path == "/api/stop":
                auto["stop"] = True
                requests.post(ROBOT + "/stop", timeout=5)
                self.send({"ok": True})
            elif path == "/api/auto":
                if auto["running"]:
                    raise RuntimeError("이미 실행 중")
                auto.update(running=True, stop=False, log=[])
                threading.Thread(target=run_auto, args=(body.get("plan") or PLAN,), daemon=True).start()
                self.send({"ok": True})
            elif path == "/api/auto_stop":
                auto["stop"] = True
                self.send({"ok": True})
            elif path == "/api/calibrate":
                p = subprocess.run([sys.executable, "calibrate.py"], cwd=HERE, capture_output=True,
                                   text=True, encoding="utf-8", errors="replace", timeout=300)
                self.send({"out": p.stdout + p.stderr})
            else:
                self.send("not found", "text/plain", 404)
        except (RuntimeError, requests.RequestException, KeyError) as error:
            self.send({"error": str(error)})

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print("http://127.0.0.1:8080")
    ThreadingHTTPServer(("127.0.0.1", 8080), Handler).serve_forever()
