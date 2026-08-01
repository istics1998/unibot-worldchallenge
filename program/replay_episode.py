"""把某任务某 episode 的 4 路相机帧拼成 2x2 网格回放视频。

用法:
    python replay_episode.py <TASK> [EP] [FPS] [OUT.mp4]
    python replay_episode.py G1_Dex1_HangCup ep0000 20 /tmp/hangcup.mp4

数据来源:datasets/<TASK>/frames/<EP>/{head_stereo_left,head_stereo_right,
wrist_left,wrist_right}/NNNN.jpg —— 这是真实示教录像,不是仿真渲染。
"""
import os
import sys
import cv2
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAMS = ["head_stereo_left", "head_stereo_right", "wrist_left", "wrist_right"]


def load_frame(ep_dir, cam, idx):
    p = os.path.join(ep_dir, cam, f"{idx:04d}.jpg")
    img = cv2.imread(p)
    if img is None:
        return None
    return img


def label(img, text):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(img, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (0, 255, 0), 1, cv2.LINE_AA)
    return img


def main():
    task = sys.argv[1] if len(sys.argv) > 1 else "G1_Dex1_HangCup"
    ep = sys.argv[2] if len(sys.argv) > 2 else "ep0000"
    fps = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    out = sys.argv[4] if len(sys.argv) > 4 else f"/tmp/{task}_{ep}.mp4"

    ep_dir = os.path.join(REPO, "datasets", task, "frames", ep)
    if not os.path.isdir(ep_dir):
        print(f"ERROR: not found {ep_dir}")
        sys.exit(1)

    # 以第一路相机的帧数为准
    idxs = sorted(int(os.path.splitext(f)[0])
                  for f in os.listdir(os.path.join(ep_dir, CAMS[0]))
                  if f.endswith(".jpg"))
    if not idxs:
        print("ERROR: no frames")
        sys.exit(1)

    # 探测单帧尺寸
    probe = load_frame(ep_dir, CAMS[0], idxs[0])
    h, w = probe.shape[:2]
    grid_w, grid_h = w * 2, h * 2

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(out, fourcc, fps, (grid_w, grid_h))

    written = 0
    for i in idxs:
        tiles = []
        for cam in CAMS:
            img = load_frame(ep_dir, cam, i)
            if img is None:
                img = np.zeros((h, w, 3), np.uint8)
            if img.shape[:2] != (h, w):
                img = cv2.resize(img, (w, h))
            tiles.append(label(img, cam))
        top = np.hstack([tiles[0], tiles[1]])
        bot = np.hstack([tiles[2], tiles[3]])
        grid = np.vstack([top, bot])
        # 顶部帧号
        cv2.putText(grid, f"{task}  {ep}  frame {i:04d}/{idxs[-1]:04d}",
                    (8, grid_h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 255, 255), 1, cv2.LINE_AA)
        vw.write(grid)
        written += 1

    vw.release()

    # cv2 的 mp4v 编码 GNOME 自带播放器(Totem)不认,H.264 也常缺解码器 ——
    # 本机自带 vp9dec,转成 WebM(VP9)可双击直接播,无需装解码器。
    import shutil, subprocess
    if shutil.which("ffmpeg"):
        webm = os.path.splitext(out)[0] + ".webm"
        r = subprocess.run(
            ["ffmpeg", "-y", "-i", out, "-c:v", "libvpx-vp9",
             "-b:v", "0", "-crf", "32", "-pix_fmt", "yuv420p", webm],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if r.returncode == 0:
            os.remove(out)  # 删掉不能播的 mp4v 版
            print(f"OK: {written} frames -> {webm}  ({grid_w}x{grid_h} @ {fps}fps, VP9/WebM)")
        else:
            print(f"OK: {written} frames -> {out}  ({grid_w}x{grid_h} @ {fps}fps, mp4v — WebM 转码失败)")
    else:
        print(f"OK: {written} frames -> {out}  ({grid_w}x{grid_h} @ {fps}fps, mp4v)")


if __name__ == "__main__":
    main()
