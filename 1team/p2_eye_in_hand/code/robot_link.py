import asyncio
import json
import time


class RobotError(Exception):
    pass


class RobotLink:
    """로봇의 Rodi 프로그램이 접속해 오는 TCP 서버. 로봇은 하나."""

    def __init__(self, port=12345):
        self.port = port
        self.server = None
        self.writer = None
        self.connected = False
        self.hello = None
        self.next_id = 1
        self.pending = {}  # 요청 번호 -> 답이 들어올 우편함
        self.last_sent = 0.0
        self.keepalive_task = None

    async def start(self):
        self.server = await asyncio.start_server(self.on_connect, "0.0.0.0", self.port)
        self.keepalive_task = asyncio.create_task(self.keepalive())
        print("로봇을 기다린다: 포트", self.port)

    async def close(self):
        self.keepalive_task.cancel()
        self.drop()
        self.server.close()
        await self.server.wait_closed()

    def drop(self):
        if self.writer is not None:
            self.writer.close()
        self.writer = None
        self.connected = False
        for box in self.pending.values():
            if not box.done():
                box.set_exception(RobotError("로봇 연결이 끊겼다"))
        self.pending.clear()

    async def on_connect(self, reader, writer):
        try:
            hello = json.loads(await asyncio.wait_for(reader.readline(), 5))
        except (OSError, ValueError, TimeoutError):
            hello = None
        if not isinstance(hello, dict) or hello.get("type") != "hello" or hello.get("version") != 1:
            print("hello 가 아니다:", hello)
            try:
                writer.write((json.dumps({"type": "error", "message": "hello version 1 needed"}) + "\n").encode("utf-8"))
                await writer.drain()
            except OSError:
                pass
            writer.close()
            return
        self.drop()  # 로봇이 다시 접속해 오면 옛 연결은 버린다
        self.writer = writer
        self.hello = hello
        self.connected = True
        print("로봇 연결됨:", writer.get_extra_info("peername"))
        try:
            while True:
                line = await reader.readline()
                if not line:
                    break
                message = json.loads(line)
                box = self.pending.get(message.get("reply_to"))
                if box is not None and not box.done():
                    box.set_result(message)
        except (OSError, ValueError) as error:
            print("읽기 실패:", error)
        if self.writer is writer:  # 그사이 새 연결로 바뀌지 않았으면
            self.drop()
            print("로봇 끊김")

    async def send(self, message):
        self.writer.write((json.dumps(message) + "\n").encode("utf-8"))
        self.last_sent = time.monotonic()
        await self.writer.drain()

    async def request(self, kind, **fields):
        if not self.connected:
            raise RobotError("로봇이 연결되어 있지 않다")
        number = self.next_id
        self.next_id += 1
        box = asyncio.get_running_loop().create_future()
        self.pending[number] = box
        try:
            await self.send({"id": number, "type": kind, **fields})
            reply = await asyncio.wait_for(box, 2)
        except TimeoutError:
            self.drop()
            raise RobotError("2초 동안 답이 없다")
        except OSError as error:
            self.drop()
            raise RobotError(f"보내기 실패: {error}")
        finally:
            self.pending.pop(number, None)
        if reply["type"] == "error":
            raise RobotError(reply["message"])
        return reply

    async def keepalive(self):
        # 1초 동안 보낸 것이 없으면 ping. 답이 없으면 request 가 연결을 버린다
        while True:
            await asyncio.sleep(0.25)
            if self.connected and time.monotonic() - self.last_sent > 1:
                try:
                    await self.request("ping")
                except RobotError as error:
                    print("ping 실패:", error)
