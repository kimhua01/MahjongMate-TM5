#!/usr/bin/env python3
"""LOGITECH 拍照工具。

使用方式：
    python3 tools/logitech_photo.py

相機 USB ID：046d:081b，序號：9F905960
設定：手動曝光 80、增益 0。
照片位置：專案資料夾/data/lab_MMDD/webcam/
請先結束其他正在使用這台相機的程式，再執行拍照。
需要現有環境中的 cv2 和 v4l2-ctl。
"""

import subprocess
from datetime import datetime
from pathlib import Path

import cv2


DEVICE = "/dev/v4l/by-id/usb-046d_081b_9F905960-video-index0"
EXPOSURE = 80
GAIN = 0
PROJECT_DIR = Path(__file__).resolve().parent.parent


def control(argument):
    subprocess.run(
        ["v4l2-ctl", "-d", DEVICE, argument],
        check=True,
    )


def main():
    cap = cv2.VideoCapture(DEVICE, cv2.CAP_V4L2)
    try:
        if not cap.isOpened():
            raise RuntimeError("無法開啟 LOGITECH，請確認 USB 已插好且相機未被占用")

        ok, frame = cap.read()
        if not ok:
            raise RuntimeError("無法讀取影像")

        # 先開始串流，再設定曝光，避免開啟相機時設定被重設。
        control("--set-ctrl=auto_exposure=1")
        control(
            f"--set-ctrl=exposure_time_absolute={EXPOSURE},gain={GAIN}"
        )

        # 丟棄前 60 幀，等待設定生效。
        for _ in range(60):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("讀取影像失敗")

        control("--get-ctrl=auto_exposure,exposure_time_absolute,gain")

        now = datetime.now()
        folder = PROJECT_DIR / "data" / now.strftime("lab_%m%d") / "webcam"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"logitech_exp{EXPOSURE}_{now:%Y%m%d_%H%M%S_%f}.png"

        if not cv2.imwrite(str(path), frame):
            raise RuntimeError("照片儲存失敗")

        print(f"saved {path}")
        print(f"影像尺寸：{frame.shape[1]} x {frame.shape[0]}")
    finally:
        cap.release()

    subprocess.Popen(["xdg-open", str(path)])


if __name__ == "__main__":
    main()
