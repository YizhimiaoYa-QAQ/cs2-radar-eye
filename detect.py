#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M2 红点检测：在雷达区域里用 HSV 阈值 + 连通域挑出敌方红点。

纯只读屏幕：不注入游戏、不模拟输入、不发网络请求。
实时模式只抓 config.json 里 region 指定的小块，不整屏拷贝。

用法：
    python detect.py --image captures/frame_0001.png     # 离线跑一张 PNG
    python detect.py --seconds 10                        # 实时跑 10 秒
    python detect.py --calibrate                         # 存一张带 ROI 绿框的标定图

首次运行没有 config.json 时会写入默认配置。
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    import cv2
except Exception as exc:  # opencv 是 M2 的必需依赖，但导入失败也要给人话
    cv2 = None
    CV2_IMPORT_ERROR = exc
else:
    CV2_IMPORT_ERROR = None

_CV2_THREADS_SET = False

from capture_probe import (
    _describe_exc,
    parse_region,
    positive_float,
    select_backend,
)


DEFAULT_CONFIG_PATH = "config.json"
DEFAULT_CALIB_IMAGE = "calib/region_preview.png"

# 默认值说明（2026-11 用 captures/rt 的 10 帧实拍调过）：
# - region 是本机 2560x1440、默认 HUD 实测值（左上角圆形雷达 376x364）；
#   换分辨率/HUD 缩放后用 --calibrate 重对。
# - 红点取“正红 + 高饱和 + 高亮”的双区间红（HSV 色相 0-8 / 168-179）。
#   实测真红点 RGB≈(246,14,12)：H≈0、S≈245、V≈252；橙色队友图标 H≈13-14，
#   地图棕色边缘 H≈9-11 且 S≈120-160、V≈130-180，收紧 H/S/V 后先去掉大部分。
# - 连通域再过滤面积、外接框长宽比、圆度（面积/外接框面积）和平均 HSV：
#   真红点是 15x15 左右的菱形，面积 77-214、fill≈0.53-0.60、mean S/V>=243；
#   橙色图标只剩一圈 H=8 的锯齿，面积≈27、fill≈0.14；大块红 HUD fill≈1。
# - 面积下限 60 px 是为了保留被烟雾遮掉一半的红点（实测 77-80 px）；
#   上限 400 px 允许两颗红点贴在一起，同时挡掉大块红色贴图。
# - 形态学默认关闭，避免把已经缩到 77 px 的遮挡红点开没；有噪点再调大。
DEFAULT_CONFIG: dict[str, Any] = {
    "_help": [
        "region: 雷达区域，像素坐标 x,y,w,h，相对主屏左上角。",
        "backend: auto=前台窗口铺满显示器时先用 DXGI（独占全屏下 mss 会读到旧桌面），否则 mss；首帧全黑仍会回退。",
        "fps: 实时采集目标帧率。",
        "hsv_ranges: OpenCV HSV 区间列表；H 0-179、S/V 0-255。可加第三段适配色盲模式。",
        "min_area/max_area: 连通域面积（像素）上下限，闭区间。",
        "max_aspect_ratio: 外接框长边/短边上限，用来滤掉细长红线；0=不限制。",
        "min_fill_ratio/max_fill_ratio: 圆度=面积/外接框面积；菱形≈0.5、圆≈0.785、实心方≈1。",
        "min_mean_saturation/min_mean_value: 连通域像素平均 S/V 下限；滤暗棕边和半透明图标。",
        "max_mean_hue_distance: 连通域像素平均“离红色轴的色相距离”，0=正红、90=青；滤橙色。",
        "morph_open/morph_close: 形态学核大小；0=关闭，常用 3。",
        "preview_margin: --calibrate 时在 ROI 外多抓多少像素的上下文。",
    ],
    "region": {"x": 0, "y": 0, "w": 376, "h": 364},
    "backend": "auto",
    "fps": 20.0,
    "hsv_ranges": [
        {
            "h_min": 0,
            "h_max": 8,
            "s_min": 190,
            "s_max": 255,
            "v_min": 180,
            "v_max": 255,
        },
        {
            "h_min": 168,
            "h_max": 179,
            "s_min": 190,
            "s_max": 255,
            "v_min": 180,
            "v_max": 255,
        },
    ],
    "min_area": 60,
    "max_area": 400,
    "max_aspect_ratio": 2.0,
    "min_fill_ratio": 0.40,
    "max_fill_ratio": 0.85,
    "min_mean_saturation": 220,
    "min_mean_value": 220,
    "max_mean_hue_distance": 6.0,
    "morph_open": 0,
    "morph_close": 0,
    "preview_margin": 160,
}


class ConfigError(RuntimeError):
    """config.json 内容不合法。"""


class DetectError(RuntimeError):
    """检测流程无法继续。"""


@dataclass
class Dot:
    x: float
    y: float
    area: int
    mean_rgb: tuple[int, int, int]
    bbox: tuple[int, int, int, int]
    mean_hsv: tuple[int, int, int] = (0, 0, 0)
    fill_ratio: float = 0.0
    hue_distance: float = 0.0


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------


def _require_cv2() -> None:
    global _CV2_THREADS_SET
    if cv2 is None:
        raise DetectError(
            "M2 需要 opencv-python（cv2）做 HSV 转换和连通域："
            f"{_describe_exc(CV2_IMPORT_ERROR)}。"
            "请只装进当前 venv："
            f'"{sys.executable}" -m pip install '
            "opencv-python -i https://mirrors.aliyun.com/pypi/simple"
        )
    if not _CV2_THREADS_SET:
        # 雷达图只有几百像素见方，OpenCV 默认开满线程反而费 CPU（实测多核
        # 总 CPU 可达单帧 wall time 的 5 倍以上）。单线程足够，也符合单核预算。
        try:
            cv2.setNumThreads(1)
        except Exception:
            pass
        _CV2_THREADS_SET = True


def _merge_dict(default: dict, user: dict) -> dict:
    merged = copy.deepcopy(default)
    for key, value in user.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, dict)
        ):
            merged[key] = _merge_dict(merged[key], value)
        else:
            merged[key] = value
    return merged


def _as_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ConfigError(f"{name} 必须是整数，实际是布尔值")
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if not isinstance(value, int):
        raise ConfigError(f"{name} 必须是整数，实际是 {value!r}")
    return value


def _as_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{name} 必须是数字，实际是 {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise ConfigError(f"{name} 必须是有限数字，实际是 {value!r}")
    return value


def _normalize_range(item: Any, index: int) -> dict[str, int]:
    name = f"hsv_ranges[{index}]"
    if isinstance(item, (list, tuple)):
        if len(item) != 6:
            raise ConfigError(
                f"{name} 若是数组，需要 6 个数：h_min,h_max,s_min,s_max,v_min,v_max"
            )
        item = dict(zip(("h_min", "h_max", "s_min", "s_max", "v_min", "v_max"), item))
    if not isinstance(item, dict):
        raise ConfigError(f"{name} 必须是对象或 6 元数组")

    keys = ("h_min", "h_max", "s_min", "s_max", "v_min", "v_max")
    values = {}
    for key in keys:
        if key not in item:
            raise ConfigError(f"{name} 缺少字段 {key}")
        values[key] = _as_int(item[key], f"{name}.{key}")

    if not 0 <= values["h_min"] <= values["h_max"] <= 179:
        raise ConfigError(
            f"{name} 的 H 必须在 0-179 且 h_min<=h_max，实际 "
            f"{values['h_min']}-{values['h_max']}"
        )
    for channel in ("s", "v"):
        low, high = values[f"{channel}_min"], values[f"{channel}_max"]
        if not 0 <= low <= high <= 255:
            raise ConfigError(
                f"{name} 的 {channel.upper()} 必须在 0-255 且 min<=max，实际 {low}-{high}"
            )
    return values


def normalize_config(raw: dict) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ConfigError("config.json 顶层必须是 JSON 对象")

    merged = _merge_dict(DEFAULT_CONFIG, raw)

    region_raw = merged.get("region")
    if not isinstance(region_raw, dict):
        raise ConfigError("region 必须是对象，例如 {\"x\":0,\"y\":0,\"w\":360,\"h\":360}")
    region = {}
    for key in ("x", "y", "w", "h"):
        if key not in region_raw:
            raise ConfigError(f"region 缺少字段 {key}")
        region[key] = _as_int(region_raw[key], f"region.{key}")
    if region["x"] < 0 or region["y"] < 0:
        raise ConfigError("region.x / region.y 不能为负（相对主屏左上角）")
    if region["w"] <= 0 or region["h"] <= 0:
        raise ConfigError("region.w / region.h 必须大于 0")

    fps = _as_float(merged.get("fps"), "fps")
    if fps <= 0:
        raise ConfigError("fps 必须大于 0")

    backend = merged.get("backend", "auto")
    if backend not in ("auto", "dxgi", "dxcam", "mss"):
        raise ConfigError(
            f"backend 只能是 auto/dxgi/dxcam/mss，实际是 {backend!r}"
        )

    ranges_raw = merged.get("hsv_ranges")
    if not isinstance(ranges_raw, (list, tuple)) or not ranges_raw:
        raise ConfigError("hsv_ranges 必须是非空数组")
    ranges = [_normalize_range(item, i) for i, item in enumerate(ranges_raw)]

    min_area = _as_int(merged.get("min_area"), "min_area")
    max_area = _as_int(merged.get("max_area"), "max_area")
    if min_area < 1:
        raise ConfigError("min_area 必须 >= 1")
    if max_area < min_area:
        raise ConfigError(f"max_area（{max_area}）不能小于 min_area（{min_area}）")

    max_aspect_ratio = _as_float(merged.get("max_aspect_ratio"), "max_aspect_ratio")
    if max_aspect_ratio < 0:
        raise ConfigError("max_aspect_ratio 不能为负；0 表示不限制")

    min_fill_ratio = _as_float(merged.get("min_fill_ratio"), "min_fill_ratio")
    max_fill_ratio = _as_float(merged.get("max_fill_ratio"), "max_fill_ratio")
    if not 0.0 <= min_fill_ratio <= max_fill_ratio <= 1.0:
        raise ConfigError(
            "圆度必须在 0-1 且 min_fill_ratio <= max_fill_ratio，实际 "
            f"{min_fill_ratio}..{max_fill_ratio}"
        )

    min_mean_saturation = _as_float(
        merged.get("min_mean_saturation"), "min_mean_saturation"
    )
    min_mean_value = _as_float(merged.get("min_mean_value"), "min_mean_value")
    for name, value in (
        ("min_mean_saturation", min_mean_saturation),
        ("min_mean_value", min_mean_value),
    ):
        if not 0.0 <= value <= 255.0:
            raise ConfigError(f"{name} 必须在 0-255，实际 {value}")

    max_mean_hue_distance = _as_float(
        merged.get("max_mean_hue_distance"), "max_mean_hue_distance"
    )
    if not 0.0 <= max_mean_hue_distance <= 90.0:
        raise ConfigError(
            "max_mean_hue_distance 必须在 0-90（OpenCV H 的一圈是 180，"
            f"离红色轴最远 90），实际 {max_mean_hue_distance}"
        )

    morph_open = _as_int(merged.get("morph_open"), "morph_open")
    morph_close = _as_int(merged.get("morph_close"), "morph_close")
    if morph_open < 0 or morph_close < 0:
        raise ConfigError("morph_open / morph_close 不能为负")
    if morph_open == 1 or morph_close == 1:
        raise ConfigError("形态学核为 1 没有意义；用 0 关闭，或用 3/5")

    preview_margin = _as_int(merged.get("preview_margin"), "preview_margin")
    if preview_margin < 0:
        raise ConfigError("preview_margin 不能为负")

    return {
        "_help": merged.get("_help", DEFAULT_CONFIG["_help"]),
        "region": region,
        "backend": backend,
        "fps": fps,
        "hsv_ranges": ranges,
        "min_area": min_area,
        "max_area": max_area,
        "max_aspect_ratio": max_aspect_ratio,
        "min_fill_ratio": min_fill_ratio,
        "max_fill_ratio": max_fill_ratio,
        "min_mean_saturation": min_mean_saturation,
        "min_mean_value": min_mean_value,
        "max_mean_hue_distance": max_mean_hue_distance,
        "morph_open": morph_open,
        "morph_close": morph_close,
        "preview_margin": preview_margin,
    }


def load_config(path: Path) -> tuple[dict[str, Any], bool]:
    """读取配置；不存在就用默认值并写文件。返回 (config, 是否新建)。"""
    created = False
    if path.exists():
        try:
            # utf-8-sig 兼容记事本另存时带的 BOM。
            raw = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(f"读不了 {path}：{_describe_exc(exc)}") from exc
    else:
        raw = copy.deepcopy(DEFAULT_CONFIG)
        created = True

    config = normalize_config(raw)
    if created:
        try:
            path.write_text(
                json.dumps(config, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        except OSError as exc:
            raise ConfigError(f"无法写入默认配置 {path}：{_describe_exc(exc)}") from exc
    return config, created


# ---------------------------------------------------------------------------
# 检测
# ---------------------------------------------------------------------------


def detect_red_dots(
    rgb: np.ndarray, config: dict[str, Any]
) -> tuple[list[Dot], np.ndarray]:
    """返回 (红点列表, 二值 mask)。rgb 必须是 HxWx3 uint8、RGB 顺序。"""
    _require_cv2()
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise DetectError(f"图像格式异常，期望 HxWx3 uint8，实际 {rgb.shape}/{rgb.dtype}")

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for rng in config["hsv_ranges"]:
        lower = np.array(
            [rng["h_min"], rng["s_min"], rng["v_min"]], dtype=np.uint8
        )
        upper = np.array(
            [rng["h_max"], rng["s_max"], rng["v_max"]], dtype=np.uint8
        )
        mask |= cv2.inRange(hsv, lower, upper)

    morph_open = config["morph_open"]
    morph_close = config["morph_close"]
    if morph_open > 1:
        kernel = np.ones((morph_open, morph_open), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    if morph_close > 1:
        kernel = np.ones((morph_close, morph_close), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    dots: list[Dot] = []
    min_area = config["min_area"]
    max_area = config["max_area"]
    max_aspect = float(config["max_aspect_ratio"])
    min_fill = float(config["min_fill_ratio"])
    max_fill = float(config["max_fill_ratio"])
    min_mean_s = float(config["min_mean_saturation"])
    min_mean_v = float(config["min_mean_value"])
    max_hue_distance = float(config["max_mean_hue_distance"])
    for idx in range(1, count):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue

        bx = int(stats[idx, cv2.CC_STAT_LEFT])
        by = int(stats[idx, cv2.CC_STAT_TOP])
        bw = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[idx, cv2.CC_STAT_HEIGHT])

        # 圆度（fill ratio）：面积 / 外接框面积。
        # 真红点菱形≈0.5-0.6；细线/文字边缘很低；实心方块≈1。
        fill_ratio = area / float(max(1, bw * bh))
        if fill_ratio < min_fill or fill_ratio > max_fill:
            continue

        if max_aspect > 0:
            long_side, short_side = max(bw, bh), max(1, min(bw, bh))
            if long_side / short_side > max_aspect:
                continue
        # 只在 bbox 内取均值，避免为每个连通域分配整幅布尔 mask。
        local_labels = labels[by : by + bh, bx : bx + bw]
        local_rgb = rgb[by : by + bh, bx : bx + bw]
        local_hsv = hsv[by : by + bh, bx : bx + bw]
        selected = local_labels == idx
        pixels = local_rgb[selected]
        hsv_pixels = local_hsv[selected]
        if pixels.size:
            mean_rgb = tuple(int(round(v)) for v in pixels.mean(axis=0))
            mean_s = float(hsv_pixels[:, 1].mean())
            mean_v = float(hsv_pixels[:, 2].mean())
            hues = hsv_pixels[:, 0].astype(np.float32)
            # OpenCV H 一圈是 180（0 和 179 都在红色附近）。每个像素到红色轴
            # 的距离为 min(H, 180-H)：正红=0，橙色≈13，青色=90。
            hue_distance = float(np.minimum(hues, 180.0 - hues).mean())
            # 圆周平均只用于展示，避免 H=179 和 H=1 直接平均成 90。
            angles = hues * (math.pi / 90.0)
            mean_hue = (
                math.degrees(math.atan2(float(np.sin(angles).mean()), float(np.cos(angles).mean())))
                * 0.5
            ) % 180.0
            mean_hsv = (int(round(mean_hue)), int(round(mean_s)), int(round(mean_v)))
        else:  # 理论上不会发生
            mean_rgb = (0, 0, 0)
            mean_s = mean_v = 0.0
            hue_distance = 180.0
            mean_hsv = (0, 0, 0)

        # 连通域本身的平均 HSV：橙队友 S/V 很高但 H 偏橙，棕边 S/V 都低。
        if (
            mean_s < min_mean_s
            or mean_v < min_mean_v
            or hue_distance > max_hue_distance
        ):
            continue

        cx, cy = centroids[idx]
        dots.append(
            Dot(
                x=float(cx),
                y=float(cy),
                area=area,
                mean_rgb=mean_rgb,  # type: ignore[arg-type]
                bbox=(bx, by, bw, bh),
                mean_hsv=mean_hsv,
                fill_ratio=fill_ratio,
                hue_distance=hue_distance,
            )
        )

    dots.sort(key=lambda d: (d.x, d.y))
    return dots, mask


def format_dot(index: int, dot: Dot) -> str:
    r, g, b = dot.mean_rgb
    h, s, v = dot.mean_hsv
    return (
        f"#{index} 质心=({dot.x:.1f},{dot.y:.1f}) "
        f"面积={dot.area}px 平均RGB=({r},{g},{b}) "
        f"平均HSV=({h},{s},{v}) 离红轴={dot.hue_distance:.1f} "
        f"圆度={dot.fill_ratio:.2f}"
    )


def annotate(rgb: np.ndarray, dots: list[Dot]) -> np.ndarray:
    """在图上画框/编号，返回 BGR 图（方便 cv2.imwrite）。"""
    _require_cv2()
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    for index, dot in enumerate(dots, start=1):
        bx, by, bw, bh = dot.bbox
        cv2.rectangle(image, (bx, by), (bx + bw - 1, by + bh - 1), (0, 255, 0), 1)
        cx, cy = int(round(dot.x)), int(round(dot.y))
        cv2.circle(image, (cx, cy), 2, (0, 255, 255), -1)
        cv2.putText(
            image,
            str(index),
            (bx, max(10, by - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
    return image


# ---------------------------------------------------------------------------
# 自检：把每个检出点裁成小图拼成一张 PNG
# ---------------------------------------------------------------------------

CROP_SIDE = 16  # 常规裁 16x16；点更大时自动放大到能包住 bbox
CROP_SCALE = 4  # 16x16 -> 64x64，像素边界保持清晰
CROP_MAX_TILES = 240  # 实时跑 10 秒可能上千个点，拼图只留前 240 个


@dataclass
class CropTile:
    tag: str
    index: int
    dot: Dot
    image: np.ndarray  # 已放大到 64x64 的 RGB 小图


class CropCollector:
    """收集检出点的小图，结束时拼成一张带标签的 PNG，便于肉眼核对。"""

    def __init__(self, max_tiles: int = CROP_MAX_TILES):
        self.max_tiles = max(1, int(max_tiles))
        self.tiles: list[CropTile] = []
        self.skipped = 0

    def add(self, rgb: np.ndarray, dots: list[Dot], tag: str) -> None:
        if not dots:
            return
        height, width = rgb.shape[:2]
        for index, dot in enumerate(dots, start=1):
            if len(self.tiles) >= self.max_tiles:
                self.skipped += 1
                continue
            bx, by, bw, bh = dot.bbox
            side = max(CROP_SIDE, max(bw, bh) + 4)
            side = min(side, width, height)
            if side <= 0:
                self.skipped += 1
                continue
            half = side // 2
            cx = int(round(dot.x))
            cy = int(round(dot.y))
            x0 = min(max(0, cx - half), width - side)
            y0 = min(max(0, cy - half), height - side)
            crop = rgb[y0 : y0 + side, x0 : x0 + side]
            resized = cv2.resize(
                crop, (CROP_SIDE * CROP_SCALE, CROP_SIDE * CROP_SCALE),
                interpolation=cv2.INTER_NEAREST,
            )
            # 把连通域 bbox 按比例画到小图上：绿框里应当是一颗红点。
            scale = (CROP_SIDE * CROP_SCALE) / float(side)
            x1 = int(round((bx - x0) * scale))
            y1 = int(round((by - y0) * scale))
            x2 = int(round((bx + bw - x0) * scale)) - 1
            y2 = int(round((by + bh - y0) * scale)) - 1
            cv2.rectangle(resized, (x1, y1), (x2, y2), (0, 255, 0), 1)
            self.tiles.append(CropTile(tag=tag, index=index, dot=dot, image=resized))

    def write(self, directory: str | Path) -> Path | None:
        """把收集到的小图拼成 <directory>/crops.png。没有点则返回 None。"""
        if not self.tiles:
            return None
        out_dir = Path(directory).expanduser()
        out_dir.mkdir(parents=True, exist_ok=True)

        crop_px = CROP_SIDE * CROP_SCALE
        tile_w, tile_h = 170, 104
        gap = 4
        columns = 8
        rows = (len(self.tiles) + columns - 1) // columns
        header_h = 26
        canvas = np.zeros(
            (header_h + rows * tile_h + gap, columns * tile_w + gap, 3), dtype=np.uint8
        )
        header = f"M2 detection crops: {len(self.tiles)}"
        if self.skipped:
            header += f" (truncated {self.skipped})"
        cv2.putText(
            canvas, header, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
            (230, 230, 230), 1, cv2.LINE_AA,
        )
        for slot, tile in enumerate(self.tiles):
            row, column = divmod(slot, columns)
            left = gap + column * tile_w
            top = header_h + row * tile_h
            cv2.rectangle(
                canvas, (left, top), (left + tile_w - 2, top + tile_h - 2),
                (55, 55, 55), 1,
            )
            canvas[top + 4 : top + 4 + crop_px, left + 4 : left + 4 + crop_px] = tile.image
            dot = tile.dot
            h, s, v = dot.mean_hsv
            lines = (
                f"{tile.tag} #{tile.index}",
                f"({dot.x:.0f},{dot.y:.0f}) a={dot.area}",
                f"H{h} S{s} V{v} d={dot.hue_distance:.1f}",
                f"fill={dot.fill_ratio:.2f} rgb={dot.mean_rgb[0]},{dot.mean_rgb[1]},{dot.mean_rgb[2]}",
            )
            for line_index, line in enumerate(lines):
                cv2.putText(
                    canvas,
                    line,
                    (left + crop_px + 8, top + 18 + line_index * 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.32,
                    (215, 215, 215),
                    1,
                    cv2.LINE_AA,
                )
        out_path = out_dir / "crops.png"
        if not cv2.imwrite(str(out_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)):
            raise DetectError(f"写小图拼图失败：{out_path}")
        return out_path


def write_crop_dump(collector: CropCollector, directory: str | Path) -> bool:
    """写小图拼图并打印结果；成功返回 True（没有点也算成功，只是不写文件）。"""
    try:
        crops_path = collector.write(directory)
    except (OSError, DetectError) as exc:
        print(f"写小图失败：{_describe_exc(exc)}")
        return False
    if crops_path is None:
        print(f"小图拼图: {Path(directory).expanduser().resolve()}（没有检出点，未生成）")
    else:
        extra = f"，截断 {collector.skipped} 个" if collector.skipped else ""
        print(
            f"小图拼图: {crops_path.resolve()}"
            f"（{len(collector.tiles)} 个{extra}）"
        )
    return True


# ---------------------------------------------------------------------------
# 离线模式
# ---------------------------------------------------------------------------


def run_offline(args: argparse.Namespace, config: dict[str, Any]) -> int:
    _require_cv2()
    path = Path(args.image).expanduser()
    if not path.is_file():
        print(f"找不到图像：{path}")
        return 2

    image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        print(f"读不了图像（不是 PNG/JPG，或文件损坏）：{path}")
        return 2
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    t0 = time.perf_counter()
    try:
        dots, _ = detect_red_dots(rgb, config)
    except DetectError as exc:
        print(f"检测失败：{exc}")
        return 1
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    print()
    print(f"图像: {path.resolve()}  ({rgb.shape[1]}x{rgb.shape[0]})")
    print(
        f"阈值: HSV {[(r['h_min'], r['h_max'], r['s_min'], r['s_max'], r['v_min'], r['v_max']) for r in config['hsv_ranges']]}"
    )
    print(f"面积: {config['min_area']}..{config['max_area']} px")
    print(f"长宽比上限: {config['max_aspect_ratio']:g}（0=不限）")
    print(
        f"圆度: {config['min_fill_ratio']:.2f}..{config['max_fill_ratio']:.2f}，"
        f"连通域平均 S>={config['min_mean_saturation']:g} "
        f"V>={config['min_mean_value']:g} "
        f"离红轴<={config['max_mean_hue_distance']:g}"
    )
    print(f"检出: {len(dots)} 个红点（耗时 {elapsed_ms:.2f} ms）")
    for index, dot in enumerate(dots, start=1):
        print(f"  {format_dot(index, dot)}")
    if not dots:
        print("  （没有命中；调低 hsv_ranges 的 s_min/v_min，或改 region/面积上下限）")

    if args.dump_crops:
        collector = CropCollector()
        collector.add(rgb, dots, tag=path.stem)
        if not write_crop_dump(collector, args.dump_crops):
            return 1

    if args.save_annotated:
        out_path = Path(args.save_annotated).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(out_path), annotate(rgb, dots)):
            print(f"写标注图失败：{out_path}")
            return 1
        print(f"标注图: {out_path.resolve()}")
    return 0


# ---------------------------------------------------------------------------
# 实时模式
# ---------------------------------------------------------------------------


@dataclass
class ForegroundInfo:
    hwnd: int
    title: str
    window_rect: tuple[int, int, int, int]  # left, top, right, bottom
    monitor_rect: tuple[int, int, int, int]
    covers_monitor: bool


def _rect_covers_monitor(
    window_rect: tuple[int, int, int, int],
    monitor_rect: tuple[int, int, int, int],
    tolerance: int = 2,
) -> bool:
    """窗口矩形是否盖住整个显示器（独占全屏/无边框全屏都算）。

    单独拆成纯函数，方便不接 Windows API 也能写回归测试。
    """
    wl, wt, wr, wb = window_rect
    ml, mt, mr, mb = monitor_rect
    return (
        wl <= ml + tolerance
        and wt <= mt + tolerance
        and wr >= mr - tolerance
        and wb >= mb - tolerance
    )


def get_foreground_window_info() -> ForegroundInfo | None:
    """前台窗口 + 所在显示器矩形；拿不到返回 None（非 Windows 也返回 None）。

    只用 user32 的只读查询：GetForegroundWindow / GetWindowRect /
    MonitorFromWindow / GetMonitorInfoW，不注入、不 hook。
    """
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32

        class MONITORINFO(ctypes.Structure):
            _fields_ = [
                ("cbSize", wintypes.DWORD),
                ("rcMonitor", wintypes.RECT),
                ("rcWork", wintypes.RECT),
                ("dwFlags", wintypes.DWORD),
            ]

        # 物理像素坐标：避免 125%/150% 缩放下窗口矩形和屏幕矩形对不上。
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            try:
                user32.SetProcessDPIAware()
            except Exception:
                pass

        hwnd = int(user32.GetForegroundWindow())
        if not hwnd:
            return None

        rect = wintypes.RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return None

        title_length = int(user32.GetWindowTextLengthW(hwnd))
        title_buffer = ctypes.create_unicode_buffer(max(1, title_length + 1))
        user32.GetWindowTextW(hwnd, title_buffer, len(title_buffer))
        title = title_buffer.value

        # MONITOR_DEFAULTTONEAREST = 2
        hmonitor = int(user32.MonitorFromWindow(hwnd, 2))
        if not hmonitor:
            return None
        monitor_info = MONITORINFO()
        monitor_info.cbSize = ctypes.sizeof(MONITORINFO)
        if not user32.GetMonitorInfoW(hmonitor, ctypes.byref(monitor_info)):
            return None

        window_rect = (
            int(rect.left),
            int(rect.top),
            int(rect.right),
            int(rect.bottom),
        )
        monitor_rect = (
            int(monitor_info.rcMonitor.left),
            int(monitor_info.rcMonitor.top),
            int(monitor_info.rcMonitor.right),
            int(monitor_info.rcMonitor.bottom),
        )
        return ForegroundInfo(
            hwnd=hwnd,
            title=title,
            window_rect=window_rect,
            monitor_rect=monitor_rect,
            covers_monitor=_rect_covers_monitor(window_rect, monitor_rect),
        )
    except Exception:
        return None


def _first_available_backend(
    region: tuple[int, int, int, int],
    keys: tuple[str, ...],
    failures: list[tuple[str, str]],
):
    for key in keys:
        backend, more_failures = select_backend(region, preferred=key)
        failures.extend(more_failures)
        if backend is not None:
            return backend
    return None


def _mss_frame_reason(backend) -> str | None:
    """mss 第一帧是否明显不可用（空帧/全黑）。返回原因或 None。"""
    try:
        frame = backend.grab(timeout_s=1.0)
    except Exception as exc:
        return _describe_exc(exc)
    if frame is None:
        return "首帧为空"
    if float(frame.mean()) < 2.0:
        return f"首帧全黑（mean={float(frame.mean()):.2f}，独占全屏？）"
    return None


def select_live_backend(region: tuple[int, int, int, int], preferred: str):
    """选择采集后端。auto 的判断逻辑：

    1. 查前台窗口矩形是否覆盖所在显示器（GetForegroundWindow + GetMonitorInfo）。
    2. 覆盖 -> 这是独占全屏/无边框全屏，mss(GDI) 在独占全屏下会读到“旧桌面”，
       所以先用 DXGI（windows-capture），再 dxcam。
    3. 不覆盖 -> 普通窗口化，mss 只抓 ROI、CPU 最低，优先 mss。
       首帧仍会检查全黑；全黑再回退 DXGI/dxcam。
    4. 前台信息拿不到 -> 保守按“可能是独占全屏”处理，先 DXGI，避免抓到旧桌面。

    注意：这里必须用“窗口是否铺满显示器”而不是“首帧是否全黑”。实测
    独占全屏下 mss 返回的是桌面旧画面，不是黑屏，全黑判断不会触发。
    """
    if preferred != "auto":
        return select_backend(region, preferred=preferred)

    failures: list[tuple[str, str]] = []
    info = get_foreground_window_info()
    if info is None:
        print("auto: 拿不到前台窗口信息，保守先试 DXGI（避免独占全屏下 mss 抓到旧桌面）")
        fullscreen = True
    else:
        fullscreen = info.covers_monitor
        wl, wt, wr, wb = info.window_rect
        ml, mt, mr, mb = info.monitor_rect
        title = info.title or "(无标题)"
        if fullscreen:
            print(
                "auto: 前台窗口覆盖整个显示器 "
                f"('{title}' {wr - wl}x{wb - wt}，显示器 {mr - ml}x{mb - mt})，"
                "优先 DXGI（独占全屏下 mss 可能读到旧桌面）"
            )
        else:
            print(
                "auto: 前台窗口没有铺满显示器 "
                f"('{title}' {wr - wl}x{wb - wt}，显示器 {mr - ml}x{mb - mt})，"
                "优先 mss（只抓 ROI）"
            )

    if fullscreen:
        backend = _first_available_backend(region, ("dxgi", "dxcam"), failures)
        if backend is not None:
            return backend, failures
        print("auto: DXGI/dxcam 都不可用，回退 mss；独占全屏下可能抓到旧桌面")
        backend = _first_available_backend(region, ("mss",), failures)
        return backend, failures

    backend = _first_available_backend(region, ("mss",), failures)
    if backend is not None:
        reason = _mss_frame_reason(backend)
        if reason is None:
            return backend, failures
        print(f"mss 不可用：{reason}，自动改 DXGI/dxcam")
        failures.append((backend.label, reason))
        backend.close()

    backend = _first_available_backend(region, ("dxgi", "dxcam"), failures)
    return backend, failures


def run_live(args: argparse.Namespace, config: dict[str, Any]) -> int:
    _require_cv2()
    region = config["region"]
    x, y, w, h = region["x"], region["y"], region["w"], region["h"]
    fps = float(args.fps) if args.fps is not None else float(config["fps"])
    interval = 1.0 / fps
    expected_frames = max(1, int(round(args.seconds * fps)))

    backend, failures = select_live_backend((x, y, w, h), config["backend"])
    if backend is None:
        print()
        print("采集后端都不可用：")
        for label, reason in failures:
            print(f"  - {label}: {reason}")
        print("提示：CS2 建议无边框窗口化；独占全屏时 mss 可能抓到旧桌面，请用 DXGI。")
        return 2

    print(f"实际使用后端: {backend.label}")
    print(f"实时检测 {args.seconds:g} 秒 @ {fps:g} fps（计划 {expected_frames} 帧）")
    print(
        "阈值: HSV "
        f"{[(r['h_min'], r['h_max'], r['s_min'], r['s_max'], r['v_min'], r['v_max']) for r in config['hsv_ranges']]}"
        f"，面积 {config['min_area']}..{config['max_area']} px"
        f"，长宽比 <= {config['max_aspect_ratio']:g}"
        f"，圆度 {config['min_fill_ratio']:.2f}..{config['max_fill_ratio']:.2f}"
        f"，平均 S/V >= {config['min_mean_saturation']:g}/{config['min_mean_value']:g}"
        f"，离红轴 <= {config['max_mean_hue_distance']:g}"
    )
    print()

    start = time.perf_counter()
    deadline = start + args.seconds
    next_at = start
    cpu_start = time.process_time()

    frames = 0
    misses = 0
    black_frames = 0
    frames_with_dots = 0
    total_dots = 0
    grab_ms: list[float] = []
    detect_ms: list[float] = []
    total_ms: list[float] = []
    counts: list[int] = []
    crop_collector = CropCollector() if args.dump_crops else None

    try:
        while True:
            now = time.perf_counter()
            if now >= deadline:
                break
            if now < next_at:
                time.sleep(next_at - now)
                now = time.perf_counter()
                if now >= deadline:
                    break

            timeout_s = max(0.001, min(interval, deadline - now))
            t0 = time.perf_counter()
            frame = backend.grab(timeout_s=timeout_s)
            t1 = time.perf_counter()

            if frame is None:
                misses += 1
                print(f"[{t1 - start:7.3f}s] 未取到新帧")
            else:
                dots, _ = detect_red_dots(frame, config)
                t2 = time.perf_counter()
                frames += 1
                total_dots += len(dots)
                if dots:
                    frames_with_dots += 1
                    if crop_collector is not None:
                        crop_collector.add(frame, dots, tag=f"{t1 - start:.2f}s")
                if float(frame.mean()) < 2.0:
                    black_frames += 1
                counts.append(len(dots))
                grab_ms.append((t1 - t0) * 1000.0)
                detect_ms.append((t2 - t1) * 1000.0)
                total_ms.append((t2 - t0) * 1000.0)

                if dots:
                    detail = "; ".join(
                        f"({d.x:.1f},{d.y:.1f}) 面积={d.area} "
                        f"RGB={d.mean_rgb} HSV={d.mean_hsv} fill={d.fill_ratio:.2f}"
                        for d in dots
                    )
                    print(f"[{t1 - start:7.3f}s] 检出 {len(dots)} 个: {detail}")
                else:
                    print(f"[{t1 - start:7.3f}s] 检出 0 个")

            next_at += interval
            now = time.perf_counter()
            if next_at < now:
                missed = int((now - next_at) // interval) + 1
                next_at += missed * interval
    except KeyboardInterrupt:
        print("\n已中断。")
        backend.close()
        if crop_collector is not None:
            write_crop_dump(crop_collector, args.dump_crops)
        return 130
    except DetectError as exc:
        backend.close()
        print(f"\n检测失败：{exc}")
        return 1
    except Exception as exc:
        backend.close()
        print(f"\n实时采集失败：{_describe_exc(exc)}")
        return 1

    backend.close()
    if crop_collector is not None:
        write_crop_dump(crop_collector, args.dump_crops)
    elapsed = time.perf_counter() - start
    cpu_seconds = time.process_time() - cpu_start

    def median_ms(values: list[float]) -> str:
        return f"{statistics.median(values):.2f} ms" if values else "n/a"

    actual_fps = frames / elapsed if elapsed > 0 else 0.0
    cpu_percent = (cpu_seconds / elapsed * 100.0) if elapsed > 0 else 0.0
    black_ratio = (black_frames / frames * 100.0) if frames else 0.0

    print()
    print("===== M2 实时检测结果 =====")
    print(f"后端: {backend.label}")
    print(f"区域: x={x} y={y} w={w} h={h}")
    print(
        f"帧数: {frames}（计划 {expected_frames}，空抓 {misses} 次）"
        f"  实际平均 fps: {actual_fps:.2f}"
    )
    print(
        f"单帧耗时中位数: {median_ms(total_ms)}"
        f"（抓取 {median_ms(grab_ms)} + 检测 {median_ms(detect_ms)}）"
    )
    print(f"进程 CPU: {cpu_percent:.1f}%（单核口径，含采集+检测）")
    print(
        f"检出合计: {total_dots} 个；有红点的帧 {frames_with_dots}/{frames}；"
        f"每帧最多 {max(counts) if counts else 0} 个"
    )
    print(f"全黑帧占比: {black_frames}/{frames}（{black_ratio:.1f}%，阈值 < 2）")

    if frames == 0:
        print("没有采到任何帧：检查区域/显示模式，或换后端。")
        return 1
    if black_frames == frames:
        print(
            "警告：所有帧都接近全黑，抓图大概率不可用。"
            "若当前是 mss，独占全屏请试 --backend dxgi。"
        )
    if actual_fps < 15:
        print("警告：实际 fps 低于 SPEC 的 15 fps 下限。")
    if not total_dots:
        print(
            f"提示：{args.seconds:g} 秒内没有检出红点。若雷达上确实有敌人，可能是"
            " region 没套住雷达、阈值过严，或游戏 HDR/色盲模式改了红点颜色。"
        )
    return 0


# ---------------------------------------------------------------------------
# 标定：把 region 画成绿框存图
# ---------------------------------------------------------------------------


def get_screen_size() -> tuple[int, int] | None:
    """主屏物理像素尺寸。失败返回 None。"""
    try:
        import ctypes

        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            pass
        width = int(ctypes.windll.user32.GetSystemMetrics(0))
        height = int(ctypes.windll.user32.GetSystemMetrics(1))
        if width > 0 and height > 0:
            return width, height
    except Exception:
        pass
    return None


def run_calibrate(args: argparse.Namespace, config: dict[str, Any]) -> int:
    _require_cv2()
    region = config["region"]
    x, y, w, h = region["x"], region["y"], region["w"], region["h"]
    margin = (
        args.margin if args.margin is not None else int(config["preview_margin"])
    )
    if margin < 0:
        print("--margin 不能为负")
        return 2

    screen = get_screen_size()
    if screen is None:
        print("警告：拿不到主屏尺寸，按不加边距处理。")
        x0, y0 = x, y
        x1, y1 = x + w, y + h
    else:
        screen_w, screen_h = screen
        if x + w > screen_w or y + h > screen_h:
            print(
                f"region 超出主屏 {screen_w}x{screen_h}："
                f"x={x} y={y} w={w} h={h}"
            )
            return 2
        x0 = max(0, x - margin)
        y0 = max(0, y - margin)
        x1 = min(screen_w, x + w + margin)
        y1 = min(screen_h, y + h + margin)
        print(f"主屏: {screen_w}x{screen_h}")

    if x1 <= x0 or y1 <= y0:
        print("region 不在主屏范围内，无法标定。")
        return 2

    ctx_w, ctx_h = x1 - x0, y1 - y0
    print(f"ROI: x={x} y={y} w={w} h={h}")
    print(f"标定截图上下文: x={x0} y={y0} w={ctx_w} h={ctx_h}（ROI 外留 {margin}px）")

    backend, failures = select_live_backend(
        (x0, y0, ctx_w, ctx_h), config["backend"]
    )
    if backend is None:
        print("采集后端都不可用：")
        for label, reason in failures:
            print(f"  - {label}: {reason}")
        return 2

    try:
        frame = backend.grab(timeout_s=2.0)
    except Exception as exc:
        backend.close()
        print(f"抓标定帧失败：{_describe_exc(exc)}")
        return 1
    finally:
        backend.close()

    if frame is None:
        print("没有抓到标定帧。")
        return 1

    image = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    left, top = x - x0, y - y0
    right, bottom = left + w - 1, top + h - 1
    cv2.rectangle(image, (left, top), (right, bottom), (0, 255, 0), 2)
    label = f"ROI {x},{y},{w},{h}"
    label_y = top - 8 if top >= 14 else top + 16
    cv2.putText(
        image,
        label,
        (max(2, left + 2), label_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (0, 255, 0),
        1,
        cv2.LINE_AA,
    )
    # 四角小刻度，方便看清边界。
    tick = 8
    for px, py in ((left, top), (right, top), (left, bottom), (right, bottom)):
        cv2.line(image, (px, py), (min(right, px + tick), py), (0, 255, 255), 1)
        cv2.line(image, (px, py), (px, min(bottom, py + tick)), (0, 255, 255), 1)

    out_path = Path(args.out or DEFAULT_CALIB_IMAGE).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out_path), image):
        print(f"写标定图失败：{out_path}")
        return 1

    print(f"标定图: {out_path.resolve()}（{ctx_w}x{ctx_h}）")
    print("打开图确认绿框是否套住雷达；不对就改 config.json 的 region 再跑 --calibrate。")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "M2 红点检测：HSV 阈值 + 连通域，输出质心/面积/平均 RGB。"
            "默认实时跑 10 秒。"
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG_PATH,
        metavar="PATH",
        help="配置文件；不存在时写入默认值",
    )
    parser.add_argument(
        "--image",
        metavar="PNG",
        help="离线处理一张 PNG/JPG，不实时抓屏",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "dxgi", "dxcam", "mss"),
        default=None,
        help="覆盖 config.json 的采集后端；auto=前台铺满显示器时先 DXGI，否则 mss",
    )
    parser.add_argument(
        "--seconds",
        type=positive_float,
        default=10.0,
        metavar="N",
        help="实时检测时长（秒）",
    )
    parser.add_argument(
        "--fps",
        type=positive_float,
        default=None,
        metavar="N",
        help="覆盖 config.json 的采集帧率",
    )
    parser.add_argument(
        "--region",
        type=parse_region,
        default=None,
        metavar="X,Y,W,H",
        help="覆盖 config.json 的雷达区域",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="抓一张带 ROI 绿框的标定图后退出",
    )
    parser.add_argument(
        "--margin",
        type=int,
        default=None,
        metavar="PX",
        help="标定图在 ROI 外保留的上下文像素",
    )
    parser.add_argument(
        "--out",
        default=None,
        metavar="PATH",
        help=f"标定图输出路径（默认 {DEFAULT_CALIB_IMAGE}）",
    )
    parser.add_argument(
        "--save-annotated",
        metavar="PNG",
        help="离线模式把检出框画到这张图",
    )
    parser.add_argument(
        "--dump-crops",
        metavar="DIR",
        help="把每个检出点裁成 16x16 放大 4 倍的小图，拼成 DIR/crops.png 供肉眼核对",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    print("cs-train M2 红点检测（只读屏幕，不注入、不模拟输入、不联网）")
    config_path = Path(args.config).expanduser()
    try:
        config, created = load_config(config_path)
    except ConfigError as exc:
        print(f"配置错误：{exc}")
        return 2

    if args.region is not None:
        rx, ry, rw, rh = args.region
        config["region"] = {"x": rx, "y": ry, "w": rw, "h": rh}
    if args.fps is not None:
        config["fps"] = float(args.fps)
    if args.backend is not None:
        config["backend"] = args.backend

    region = config["region"]
    print(
        f"配置: {config_path.resolve()}"
        f"（{'首次生成默认值' if created else '已读取'}）"
    )
    print(
        f"区域: x={region['x']} y={region['y']} "
        f"w={region['w']} h={region['h']}"
    )
    print(f"后端偏好: {config['backend']}")

    if args.calibrate:
        return run_calibrate(args, config)
    if args.image:
        return run_offline(args, config)
    return run_live(args, config)


if __name__ == "__main__":
    sys.exit(main())
