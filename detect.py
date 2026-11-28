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

# 默认值说明：
# - region 沿用 M1 的 1080p/左上角假设；实际雷达位置和大小用 --calibrate 对。
# - 红点取“高饱和 + 较亮”的双区间红（HSV 色相 0-12 / 168-179）。
#   S>=160、V>=140 是为了排除暗红壁纸和粉色图标边缘；真红点通常是 S/V 接近 255。
# - 面积下限 6 px 来自 SPEC；上限 600 px 用来滤掉大片红色 HUD/贴图。
# - max_aspect_ratio 过滤细长红线/文字边缘（红点外接框接近正方形）。
# - 形态学默认关闭，避免把 2~3 px 的小点开没了；有噪点再调大。
DEFAULT_CONFIG: dict[str, Any] = {
    "_help": [
        "region: 雷达区域，像素坐标 x,y,w,h，相对主屏左上角。",
        "backend: auto=先 mss（只抓 ROI、CPU 低），首帧全黑自动改 DXGI→dxcam；也可强制 dxgi/dxcam/mss。",
        "fps: 实时采集目标帧率。",
        "hsv_ranges: OpenCV HSV 区间列表；H 0-179、S/V 0-255。可加第三段适配色盲模式。",
        "min_area/max_area: 连通域面积（像素）上下限，闭区间。",
        "max_aspect_ratio: 外接框长边/短边上限，用来滤掉细长红线；0=不限制。",
        "morph_open/morph_close: 形态学核大小；0=关闭，常用 3。",
        "preview_margin: --calibrate 时在 ROI 外多抓多少像素的上下文。",
    ],
    "region": {"x": 0, "y": 0, "w": 360, "h": 360},
    "backend": "auto",
    "fps": 20.0,
    "hsv_ranges": [
        {
            "h_min": 0,
            "h_max": 12,
            "s_min": 160,
            "s_max": 255,
            "v_min": 140,
            "v_max": 255,
        },
        {
            "h_min": 168,
            "h_max": 179,
            "s_min": 160,
            "s_max": 255,
            "v_min": 140,
            "v_max": 255,
        },
    ],
    "min_area": 6,
    "max_area": 600,
    "max_aspect_ratio": 3.0,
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
    for idx in range(1, count):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue

        bx = int(stats[idx, cv2.CC_STAT_LEFT])
        by = int(stats[idx, cv2.CC_STAT_TOP])
        bw = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
        if max_aspect > 0:
            long_side, short_side = max(bw, bh), max(1, min(bw, bh))
            if long_side / short_side > max_aspect:
                continue
        # 只在 bbox 内取均值，避免为每个连通域分配整幅布尔 mask。
        local_labels = labels[by : by + bh, bx : bx + bw]
        local_rgb = rgb[by : by + bh, bx : bx + bw]
        pixels = local_rgb[local_labels == idx]
        if pixels.size:
            mean_rgb = tuple(int(round(v)) for v in pixels.mean(axis=0))
        else:  # 理论上不会发生
            mean_rgb = (0, 0, 0)

        cx, cy = centroids[idx]
        dots.append(
            Dot(
                x=float(cx),
                y=float(cy),
                area=area,
                mean_rgb=mean_rgb,  # type: ignore[arg-type]
                bbox=(bx, by, bw, bh),
            )
        )

    dots.sort(key=lambda d: (d.x, d.y))
    return dots, mask


def format_dot(index: int, dot: Dot) -> str:
    r, g, b = dot.mean_rgb
    return (
        f"#{index} 质心=({dot.x:.1f},{dot.y:.1f}) "
        f"面积={dot.area}px 平均RGB=({r},{g},{b})"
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
    print(f"检出: {len(dots)} 个红点（耗时 {elapsed_ms:.2f} ms）")
    for index, dot in enumerate(dots, start=1):
        print(f"  {format_dot(index, dot)}")
    if not dots:
        print("  （没有命中；调低 hsv_ranges 的 s_min/v_min，或改 region/面积上下限）")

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


def select_live_backend(region: tuple[int, int, int, int], preferred: str):
    """M2 的 auto：先 mss（只抓 ROI、CPU 低），首帧全黑再回退 DXGI/dxcam。

    SPEC 的抓屏顺序仍是 DXGI 优先（capture_probe 用那个）；但 M2 有
    “只在雷达区域处理 + 单核 <10%”的硬约束，mss 在这台机器上实测更合适。
    独占全屏时 mss 会黑屏，这里自动回退，不至于一启动就没数据。
    """
    if preferred != "auto":
        return select_backend(region, preferred=preferred)

    failures: list[tuple[str, str]] = []
    backend, mss_failures = select_backend(region, preferred="mss")
    failures.extend(mss_failures)
    if backend is not None:
        reason = None
        try:
            frame = backend.grab(timeout_s=1.0)
        except Exception as exc:
            reason = _describe_exc(exc)
        else:
            if frame is None:
                reason = "首帧为空"
            elif float(frame.mean()) < 2.0:
                reason = f"首帧全黑（mean={float(frame.mean()):.2f}，独占全屏？）"
        if reason is None:
            return backend, failures
        print(f"mss 不可用：{reason}，自动改 DXGI/dxcam")
        failures.append((backend.label, reason))
        backend.close()

    for key in ("dxgi", "dxcam"):
        backend, more_failures = select_backend(region, preferred=key)
        failures.extend(more_failures)
        if backend is not None:
            return backend, failures
    return None, failures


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
        print("提示：CS2 建议无边框窗口化；独占全屏时 mss 可能黑屏。")
        return 2

    print(f"实际使用后端: {backend.label}")
    print(f"实时检测 {args.seconds:g} 秒 @ {fps:g} fps（计划 {expected_frames} 帧）")
    print(
        "阈值: HSV "
        f"{[(r['h_min'], r['h_max'], r['s_min'], r['s_max'], r['v_min'], r['v_max']) for r in config['hsv_ranges']]}"
        f"，面积 {config['min_area']}..{config['max_area']} px"
        f"，长宽比 <= {config['max_aspect_ratio']:g}"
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
                if float(frame.mean()) < 2.0:
                    black_frames += 1
                counts.append(len(dots))
                grab_ms.append((t1 - t0) * 1000.0)
                detect_ms.append((t2 - t1) * 1000.0)
                total_ms.append((t2 - t0) * 1000.0)

                if dots:
                    detail = "; ".join(
                        f"({d.x:.1f},{d.y:.1f}) 面积={d.area} RGB={d.mean_rgb}"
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
        help="覆盖 config.json 的采集后端；auto 先 mss，首帧全黑再 DXGI→dxcam",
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
