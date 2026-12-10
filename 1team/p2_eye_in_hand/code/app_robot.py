import asyncio
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect

from robot_link import RobotError, RobotLink

link = RobotLink(12345)


@asynccontextmanager
async def lifespan(app):
    # 켜질 때 로봇용 TCP 서버를 연다. 로봇이 접속해 오는 쪽이다
    await link.start()
    yield
    await link.close()


app = FastAPI(lifespan=lifespan)


async def ask(kind):
    try:
        return await link.request(kind)
    except (RobotError, TimeoutError) as error:
        raise HTTPException(status_code=503, detail=str(error) or "로봇이 답하지 않는다")


@app.get("/state")
async def get_state():
    return await ask("get_state")


@app.get("/ping")
async def ping():
    return await ask("ping")


@app.websocket("/ws/status")
async def ws_status(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            await websocket.send_json({"connected": link.connected})
            await asyncio.sleep(1)
    except WebSocketDisconnect:
        print("연결 끊김")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
