import asyncio
import time
from contextlib import asynccontextmanager

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, Response, WebSocket, WebSocketDisconnect

from camera import MechEyeCamera
from frames import pack

camera = MechEyeCamera()
lock = asyncio.Lock()  # 카메라는 한 번에 한 요청만 (스트림과 /capture 가 겹치지 않게)


async def use_camera(method):
    async with lock:
        return await asyncio.to_thread(method)


@asynccontextmanager
async def lifespan(app):
    # 스트림 도중 끊기지 않게 켜질 때 한 번 연결해 두고 계속 쓴다
    await asyncio.to_thread(camera.connect)
    yield
    await asyncio.to_thread(camera.disconnect)


app = FastAPI(lifespan=lifespan)


@app.post("/capture")
async def capture():
    image = await use_camera(camera.capture_color)
    _, png = cv2.imencode(".png", image)
    return Response(content=png.tobytes(), media_type="image/png")


@app.post("/capture_depth")
async def capture_depth():
    depth_map = await use_camera(camera.capture_depth)
    depth16 = np.nan_to_num(depth_map, nan=0).round().astype(np.uint16)
    _, png = cv2.imencode(".png", depth16)
    return Response(content=png.tobytes(), media_type="image/png")


@app.get("/intrinsics")
async def get_intrinsics():
    return await use_camera(camera.get_intrinsics)


@app.websocket("/ws/color")
async def ws_color(websocket: WebSocket):
    # 실시간 컬러: 한 장 찍어 JPG 로, 머리글(seq, time)을 붙여 보낸다
    await websocket.accept()
    seq = 0
    try:
        while True:
            image = await use_camera(camera.capture_color)
            _, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
            seq += 1
            await websocket.send_bytes(pack({"kind": "color", "seq": seq, "time": time.time()}, jpg.tobytes()))
    except WebSocketDisconnect:
        print("color 끊김")


@app.websocket("/ws/status")
async def ws_status(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            await websocket.send_json(await use_camera(camera.info))
            await asyncio.sleep(1)
    except WebSocketDisconnect:
        print("끊김")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8001)
