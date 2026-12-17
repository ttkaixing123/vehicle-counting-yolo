# -*- coding: utf-8 -*-
"""越线计数核心模块：根据跟踪 ID 的质心轨迹判断车辆穿越计数线的方向。"""

from collections import defaultdict

DIR_DOWN = "down"   # 图像中向下运动（车辆驶近）
DIR_UP = "up"       # 图像中向上运动（车辆驶远）
DIR_CN = {DIR_DOWN: "驶近", DIR_UP: "驶远"}


class LineCounter:
    """水平计数线计数器

    - 每个跟踪 ID 只计一次（穿越后锁定，避免同一辆车反复计数）
    - 同时按类别、按方向统计
    """

    def __init__(self, y_line, class_names=None):
        self.y_line = float(y_line)
        self.class_names = class_names or {}
        self._prev_y = {}          # track_id -> 上一帧质心 y
        self._counted = set()      # 已计数的 track_id
        self.total = 0
        self.by_class = defaultdict(int)
        self.by_dir = {DIR_DOWN: 0, DIR_UP: 0}
        self.events = []           # 计数事件记录

    def update(self, tracks, frame_idx, timestamp):
        """tracks: [(track_id, class_id, cx, cy), ...]

        返回本帧新发生越线的列表 [(track_id, direction), ...]
        """
        crossed = []
        for tid, cls_id, cx, cy in tracks:
            prev_y = self._prev_y.get(tid)
            if prev_y is not None and tid not in self._counted:
                if prev_y < self.y_line <= cy:
                    self._count(tid, cls_id, DIR_DOWN, frame_idx, timestamp)
                    crossed.append((tid, DIR_DOWN))
                elif prev_y > self.y_line >= cy:
                    self._count(tid, cls_id, DIR_UP, frame_idx, timestamp)
                    crossed.append((tid, DIR_UP))
            self._prev_y[tid] = cy
        return crossed

    def _count(self, tid, cls_id, direction, frame_idx, timestamp):
        self._counted.add(tid)
        self.total += 1
        self.by_class[cls_id] += 1
        self.by_dir[direction] += 1
        self.events.append({
            "frame": frame_idx,
            "time_s": round(timestamp, 2),
            "track_id": tid,
            "class_id": cls_id,
            "class_name": self.class_names.get(cls_id, str(cls_id)),
            "direction": DIR_CN[direction],
        })
