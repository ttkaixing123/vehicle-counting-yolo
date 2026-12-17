# -*- coding: utf-8 -*-
"""
基于 Ultralytics YOLO + ByteTrack 的车辆检测与越线自动计数系统

功能（在原开源项目目标检测的基础上的功能扩展）：
1. 多类别车辆检测：小汽车 / 卡车 / 公交车 / 摩托车
2. 多目标跟踪：为每辆车分配稳定 ID，结合质心轨迹做越线判定
3. 双向自动计数：区分“驶近”和“驶远”，每个 ID 只计一次，避免重复计数
4. 分类统计 + 实时 HUD 显示（总数、分类数、方向数、帧率）
5. 逐帧统计数据与计数事件导出 CSV，并绘制累计计数曲线
6. 输出带标注的演示视频与关键帧截图

运行示例：
    python main.py --source assets/vehicles.mp4 --model yolo11n.pt
"""

import argparse
import csv
import os
import time

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

from counter import LineCounter, DIR_DOWN, DIR_UP

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

# COCO 数据集中与车辆相关的类别
VEHICLE_CLASSES = {
    2: ("car", "小汽车", (70, 220, 70)),      # BGR
    3: ("motorcycle", "摩托车", (0, 215, 255)),
    5: ("bus", "公交车", (255, 170, 0)),
    7: ("truck", "卡车", (80, 120, 255)),
}

FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
]


def find_font():
    for p in FONT_CANDIDATES:
        if os.path.exists(p):
            return p
    raise FileNotFoundError("未找到可用的中文字体")


FONT_PATH = find_font()


def render_texts(bgr, texts):
    """用 PIL 渲染中文文本；texts: [(x, y, 文本, 字号, RGB 颜色), ...]"""
    pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    cache = {}
    for x, y, text, size, rgb in texts:
        if size not in cache:
            cache[size] = ImageFont.truetype(FONT_PATH, size)
        draw.text((x, y), text, font=cache[size], fill=rgb)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def draw_detections(frame, tracks, counter, y_line):
    """画检测框、跟踪 ID、计数线与实时统计面板"""
    for tid, cls_id, x1, y1, x2, y2, conf in tracks:
        _, cn, color = VEHICLE_CLASSES.get(cls_id, ("vehicle", "车辆", (200, 200, 200)))
        counted = tid in counter._counted
        # 已计数的车辆用细线，未计数的用粗线，便于观察
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2 if counted else 3)
        label = "#%d %s %.2f" % (tid, cn, conf)
        cv2.putText(frame, label, (x1, max(y1 - 6, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)

    # 计数线
    h, w = frame.shape[:2]
    cv2.line(frame, (0, y_line), (w, y_line), (0, 255, 255), 3)
    cv2.putText(frame, "Counting Line", (12, y_line - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)

    # 半透明统计面板
    panel = frame.copy()
    cv2.rectangle(panel, (0, 0), (300, 170), (0, 0, 0), -1)
    frame = cv2.addWeighted(panel, 0.55, frame, 0.45, 0)
    return frame


def hud_texts(counter, frame_idx, total_frames, fps):
    """生成 HUD 文本（中文）"""
    texts = [
        (14, 10, "车辆总数：%d" % counter.total, 26, (255, 255, 0)),
        (14, 48, "小汽车：%d    卡车：%d" % (counter.by_class.get(2, 0),
                                          counter.by_class.get(7, 0)), 20, (255, 255, 255)),
        (14, 76, "公交车：%d    摩托车：%d" % (counter.by_class.get(5, 0),
                                            counter.by_class.get(3, 0)), 20, (255, 255, 255)),
        (14, 104, "驶近：%d    驶远：%d" % (counter.by_dir[DIR_DOWN],
                                         counter.by_dir[DIR_UP]), 20, (255, 255, 255)),
        (14, 136, "帧 %d/%d   处理帧率 %.1f FPS" % (frame_idx, total_frames, fps),
         18, (180, 220, 255)),
    ]
    return texts


def main():
    parser = argparse.ArgumentParser(description="基于 YOLO 的车辆检测与越线自动计数")
    parser.add_argument("--source", default="assets/vehicles.mp4", help="输入视频路径")
    parser.add_argument("--model", default="yolo11n.pt", help="YOLO 权重，首次运行会自动下载")
    parser.add_argument("--out", default="outputs/vehicles_counted.mp4", help="输出演示视频")
    parser.add_argument("--csv", default="outputs/frame_stats.csv", help="逐帧统计 CSV")
    parser.add_argument("--events", default="outputs/count_events.csv", help="计数事件 CSV")
    parser.add_argument("--plot", default="outputs/count_curve.png", help="累计计数曲线")
    parser.add_argument("--shots", default="outputs/screenshots", help="关键帧截图目录")
    parser.add_argument("--line", type=float, default=0.62, help="计数线位置（占画面高度的比例）")
    parser.add_argument("--width", type=int, default=1280, help="处理分辨率宽度")
    parser.add_argument("--imgsz", type=int, default=960, help="推理输入尺寸")
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    parser.add_argument("--max-frames", type=int, default=0, help="最多处理帧数，0 表示全部")
    args = parser.parse_args()

    for d in [os.path.dirname(args.out), os.path.dirname(args.csv),
              os.path.dirname(args.events), os.path.dirname(args.plot), args.shots]:
        if d:
            os.makedirs(d, exist_ok=True)

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise RuntimeError("无法打开视频：%s" % args.source)
    src_w, src_h = int(cap.get(3)), int(cap.get(4))
    src_fps = cap.get(5) or 25.0
    total_frames = int(cap.get(7))
    if args.max_frames:
        total_frames = min(total_frames, args.max_frames) if total_frames else args.max_frames

    out_w = args.width
    out_h = int(round(src_h * out_w / src_w / 2) * 2)
    y_line = int(round(args.line * out_h))

    print("=" * 72)
    print("输入视频：%s  (%dx%d, %.1f fps, %d 帧)"
          % (args.source, src_w, src_h, src_fps, total_frames))
    print("处理分辨率：%dx%d，计数线 y = %d（画面高度 %.0f%%）"
          % (out_w, out_h, y_line, args.line * 100))
    print("=" * 72)

    model = YOLO(args.model)
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"),
                             src_fps, (out_w, out_h))

    counter = LineCounter(y_line, {c: v[1] for c, v in VEHICLE_CLASSES.items()})
    rows = []
    shot_ratios = [0.25, 0.5, 0.75]
    shot_done = set()

    frame_idx = 0
    t_start = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if args.max_frames and frame_idx >= args.max_frames:
            break
        frame_idx += 1

        frame = cv2.resize(frame, (out_w, out_h))
        result = model.track(frame, persist=True, classes=list(VEHICLE_CLASSES.keys()),
                             conf=args.conf, imgsz=args.imgsz, tracker="bytetrack.yaml",
                             verbose=False)[0]

        tracks = []
        boxes = result.boxes
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy().astype(int)
            cls = boxes.cls.cpu().numpy().astype(int)
            conf = boxes.conf.cpu().numpy()
            ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [None] * len(xyxy)
            for (x1, y1, x2, y2), c, cf, tid in zip(xyxy, cls, conf, ids):
                if tid is None:
                    continue
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                tracks.append((int(tid), int(c), int(x1), int(y1), int(x2), int(y2),
                               float(cf), int(cx), int(cy)))

        counter.update([(t[0], t[1], t[7], t[8]) for t in tracks], frame_idx,
                       frame_idx / src_fps)

        frame = draw_detections(frame, [t[:7] for t in tracks], counter, y_line)
        elapsed = time.time() - t_start
        fps = frame_idx / elapsed if elapsed > 0 else 0.0
        frame = render_texts(frame, hud_texts(counter, frame_idx, total_frames, fps))
        writer.write(frame)

        rows.append({
            "frame": frame_idx,
            "time_s": round(frame_idx / src_fps, 2),
            "active_vehicles": len(tracks),
            "total": counter.total,
            "car": counter.by_class.get(2, 0),
            "truck": counter.by_class.get(7, 0),
            "bus": counter.by_class.get(5, 0),
            "motorcycle": counter.by_class.get(3, 0),
            "down": counter.by_dir[DIR_DOWN],
            "up": counter.by_dir[DIR_UP],
        })

        # 关键帧截图
        if total_frames:
            for r in shot_ratios:
                if r not in shot_done and frame_idx >= r * total_frames:
                    shot_done.add(r)
                    cv2.imwrite(os.path.join(args.shots, "shot_%02d%%_frame%04d.jpg"
                                             % (int(r * 100), frame_idx)), frame)

        if frame_idx % 50 == 0:
            print("已处理 %d 帧 | 当前计数 %d | %.1f FPS"
                  % (frame_idx, counter.total, fps))

    cap.release()
    writer.release()
    total_time = time.time() - t_start

    # ---------------- 结果统计 ----------------
    print("-" * 72)
    print("处理完成：%d 帧，耗时 %.1f 秒，平均 %.1f FPS"
          % (frame_idx, total_time, frame_idx / max(total_time, 1e-6)))
    print("车辆总数 = %d" % counter.total)
    for cid, (en, cn, _) in VEHICLE_CLASSES.items():
        print("  %s(%s) = %d" % (cn, en, counter.by_class.get(cid, 0)))
    print("  驶近 = %d，驶远 = %d" % (counter.by_dir[DIR_DOWN], counter.by_dir[DIR_UP]))
    print("演示视频：%s" % args.out)

    with open(args.csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(args.events, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["frame", "time_s", "track_id",
                                          "class_id", "class_name", "direction"])
        w.writeheader()
        w.writerows(counter.events)
    print("逐帧统计：%s（%d 行）" % (args.csv, len(rows)))
    print("计数事件：%s（%d 条）" % (args.events, len(counter.events)))

    # ---------------- 累计计数曲线 ----------------
    times = [r["time_s"] for r in rows]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.step(times, [r["total"] for r in rows], where="post", color="#C44E52",
            linewidth=2.2, label="车辆总数")
    for key, label, color in [("car", "小汽车", "#4C72B0"), ("truck", "卡车", "#DD8452"),
                             ("bus", "公交车", "#55A868"), ("motorcycle", "摩托车", "#8172B3")]:
        values = [r[key] for r in rows]
        if values[-1] > 0:
            ax.step(times, values, where="post", linewidth=1.4, label=label, color=color)
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("累计计数（辆）")
    ax.set_title("车辆累计计数曲线（总计 %d 辆）" % counter.total)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(args.plot, dpi=200)
    plt.close(fig)
    print("累计计数曲线：%s" % args.plot)
    print("=" * 72)


if __name__ == "__main__":
    main()
