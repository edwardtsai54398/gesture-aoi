import cv2

from stream import open_camera

KEY_Q = ord("q")


def main() -> None:
    with open_camera(0) as cap:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            cv2.imshow("video", frame)
            if cv2.waitKey(30) == KEY_Q:
                break


if __name__ == "__main__":
    main()
