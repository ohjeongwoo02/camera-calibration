import json
import time

import cv2
import numpy as np


def pack(header, payload):
    head = json.dumps(header).encode("utf-8")
    return len(head).to_bytes(4, "big") + head + payload


def unpack(message):
    size = int.from_bytes(message[:4], "big")
    header = json.loads(message[4:4 + size])
    return header, message[4 + size:]


if __name__ == "__main__":
    image = np.zeros((480, 640, 3), np.uint8)
    cv2.putText(image, "hello", (170, 260), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 0), 6)
    ok, jpg = cv2.imencode(".jpg", image)

    message = pack({"kind": "color", "seq": 1, "time": time.time()}, jpg.tobytes())
    print("메시지", len(message), "바이트, 앞 4바이트:", message[:4])

    header, payload = unpack(message)
    print("머리글", header)
    back = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
    cv2.imshow("unpacked", back)
    cv2.waitKey(0)
