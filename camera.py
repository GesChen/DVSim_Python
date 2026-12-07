import cv2
import time
from dvs import DVS

cv2.namedWindow("preview")
vc = cv2.VideoCapture(0)
vc.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
vc.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
vc.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
vc.set(cv2.CAP_PROP_FPS, 60)
vc.set(cv2.CAP_PROP_BUFFERSIZE, 1)

assert vc.isOpened(), "VideoCapture Failed"

_, frame = vc.read()
dvs = DVS(frame.shape[1], frame.shape[0])

last = time.perf_counter()
count = 0

try:
    while True:
        ret, frame = vc.read()
        rgb = frame[:, :, ::-1].copy()

        state = dvs.update(rgb)
        events = state[..., 3]
        frame[events.get() > 0] = [0, 0, 255]
        frame[events.get() < 0] = [255, 0, 0]

        if not ret:
            break

        cv2.flip(frame, 1, dst=frame)
        cv2.imshow("preview", frame)

        if cv2.waitKey(1) == 27:
            break

        count += 1
        now = time.perf_counter()
        dt = now - last

        if dt >= 1.0:
            print(f"FPS: {count / dt:.2f}")
            count = 0
            last = now

finally:
    vc.release()
    cv2.destroyAllWindows()