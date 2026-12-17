# 基于 YOLO 的车辆检测与越线自动计数系统

在开源项目 [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)（YOLO11 目标检测）的基础上，
自主扩展实现的一个小型计算机视觉应用：**对交通视频中的车辆进行检测、跟踪、双向越线自动计数，
并输出带标注的演示视频、逐帧统计数据和累计计数曲线**。

## 1. 与原开源项目的关系

| 项目 | 内容 |
|---|---|
| 原开源项目 | Ultralytics YOLO：https://github.com/ultralytics/ultralytics |
| 原项目能力 | 通用目标检测 / 跟踪模型与训练推理框架，官方示例仅做逐帧检测与画框 |
| 本项目扩展 | ① 车辆类别筛选（car / truck / bus / motorcycle）；② 基于跟踪 ID 质心的双向越线计数，并做去重；③ 分类、分方向统计；④ 实时 HUD 数据面板；⑤ 逐帧统计与计数事件导出 CSV；⑥ 累计计数曲线可视化；⑦ 可配置计数线位置、分辨率、置信度等参数的命令行工具 |

## 2. 目录结构

```
vehicle_counter/
├── main.py            # 主程序：检测 + 跟踪 + 计数 + 可视化 + 导出结果
├── counter.py         # 越线计数核心模块（LineCounter）
├── requirements.txt   # 依赖
├── assets/            # 演示视频（vehicles.mp4，来自 supervision 公开示例）
└── outputs/           # 运行结果：演示视频、截图、CSV、曲线
```

## 3. 环境配置

- Python 3.10
- PyTorch（CPU 或 CUDA 均可，本项目在 CUDA 环境下运行）
- 其余依赖见 `requirements.txt`

```bash
pip install -r requirements.txt
```

首次运行会自动下载 YOLO 权重 `yolo11n.pt`（约 5 MB）。

## 4. 运行方式

```bash
# 默认参数运行（输入 assets/vehicles.mp4）
python main.py

# 完整参数示例
python main.py --source assets/vehicles.mp4 --model yolo11n.pt \
               --line 0.62 --width 1280 --imgsz 960 --conf 0.25 \
               --out outputs/vehicles_counted.mp4
```

参数说明：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--source` | assets/vehicles.mp4 | 输入视频路径 |
| `--model` | yolo11n.pt | YOLO 权重文件 |
| `--line` | 0.62 | 计数线在画面中的高度比例 |
| `--width` | 1280 | 处理分辨率宽度（原视频会等比缩放） |
| `--imgsz` | 960 | 推理输入尺寸 |
| `--conf` | 0.25 | 置信度阈值 |
| `--max-frames` | 0 | 最多处理帧数，0 表示全部 |
| `--out/--csv/--events/--plot/--shots` | outputs/… | 各类结果输出路径 |

## 5. 输出结果

- `outputs/vehicles_counted.mp4`：带检测框、跟踪 ID、计数线和实时统计面板的演示视频
- `outputs/screenshots/shot_*.jpg`：25% / 50% / 75% 处的关键帧截图
- `outputs/frame_stats.csv`：逐帧统计（车辆数、总计数、分类计数、方向计数）
- `outputs/count_events.csv`：每次越线计数事件（帧号、时间、跟踪 ID、类别、方向）
- `outputs/count_curve.png`：车辆累计计数曲线

## 6. 计数原理

1. YOLO 逐帧检测车辆，ByteTrack 为每辆车分配稳定 ID；
2. 计算每个 ID 检测框的中心点 `(cx, cy)`，与上一帧位置比较；
3. 若 `上一帧 cy < y_line ≤ 当前 cy`，判定为向下越线（驶近）；反向则为向上越线（驶远）；
4. 每个 ID 计数后锁定，避免同一辆车反复计数。

## 7. 实验结果（示例视频 538 帧 / 21.5 s / 3840×2160 输入，缩放至 1280×720 处理）

| 指标 | 数值 |
|---|---|
| 车辆总数 | 11 |
| 小汽车 / 卡车 | 8 / 3 |
| 驶近 / 驶远 | 8 / 3 |
| 处理速度 | 6.4 FPS（YOLO11n，imgsz=960，CUDA） |

## 8. 局限与改进方向

- 车辆被遮挡或检测短暂中断时跟踪 ID 会切换，可能漏计；可结合轨迹预测或降低置信度阈值改善；
- 计数线为水平线，斜向道路可扩展为任意线段；
- 可进一步扩展为测速、拥堵检测、车流量统计报表，或使用 TensorRT/ONNX 加速实时处理。

## 9. 说明

- 本项目基于 Ultralytics YOLO（AGPL-3.0 许可）进行功能扩展，仅用于课程学习；
- 演示视频来自 supervision 公开示例（https://media.roboflow.com/supervision/video-examples/vehicles.mp4）。
