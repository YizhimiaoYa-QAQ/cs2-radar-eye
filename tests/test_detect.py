#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M2 检测器的离线回归测试：不抓屏、不联网。

前半部分用合成图测面积/长宽比/圆度等几何过滤；后半部分直接用
captures/rt 实拍裁出来的 tests/fixtures/rt_frame_0006_radar.png
（376x260，约 33 KB）跑真实红点与橙色误检的回归。
"""

from __future__ import annotations

import copy
import io
import shutil
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from detect import (  # noqa: E402
    DEFAULT_CONFIG,
    ConfigError,
    CropCollector,
    ForegroundInfo,
    _rect_covers_monitor,
    detect_red_dots,
    normalize_config,
    select_live_backend,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
REAL_RADAR = FIXTURES / "rt_frame_0006_radar.png"
PROJECT_ROOT = Path(__file__).resolve().parents[1]


class FakeBackend:
    """不碰真实屏幕的假后端，只用于测 auto 分支选择。"""

    def __init__(self, key: str):
        self.label = f"fake-{key}"
        self.closed = False

    def grab(self, timeout_s: float):
        return np.full((4, 4, 3), 100, dtype=np.uint8)

    def close(self) -> None:
        self.closed = True


def make_radar() -> np.ndarray:
    """360x360 的合成雷达：3 个真红点 + 若干应被过滤的干扰项。"""
    image = np.zeros((360, 360, 3), dtype=np.uint8)
    image[:] = (18, 26, 24)
    for x in range(0, 360, 40):
        cv2.line(image, (x, 0), (x, 360), (32, 44, 40), 1)
    for y in range(0, 360, 40):
        cv2.line(image, (0, y), (360, y), (32, 44, 40), 1)
    cv2.circle(image, (180, 180), 170, (60, 80, 72), 1)
    cv2.rectangle(image, (60, 60), (150, 140), (44, 58, 52), -1)
    cv2.rectangle(image, (200, 180), (300, 280), (52, 66, 58), -1)

    # 半径 5-7，面积约 80-150；比旧默认（min_area=6）时更接近实拍红点大小。
    for (cx, cy), radius, color in (
        ((80, 90), 6, (10, 10, 240)),
        ((250, 140), 5, (10, 10, 245)),
        ((170, 270), 7, (10, 10, 240)),
    ):
        cv2.circle(image, (cx, cy), radius, color, -1, lineType=cv2.LINE_AA)

    image[300, 300] = (0, 0, 255)  # 1px 噪点：面积过小
    cv2.line(image, (40, 200), (40, 230), (0, 0, 255), 1)  # 细红线：面积/长宽比过小
    cv2.rectangle(image, (280, 20), (340, 100), (20, 20, 200), -1)  # 红块：面积过大

    # 20x20 实心红方块：面积 400 刚好在上下限内，靠圆度上限（1.0 > 0.85）滤掉。
    cv2.rectangle(image, (20, 20), (39, 39), (0, 0, 255), -1)

    # 非红色干扰项：橙、蓝、白
    cv2.circle(image, (120, 300), 5, (0, 140, 255), -1, lineType=cv2.LINE_AA)
    cv2.circle(image, (60, 300), 5, (255, 120, 0), -1, lineType=cv2.LINE_AA)
    cv2.circle(image, (330, 300), 5, (240, 240, 240), -1, lineType=cv2.LINE_AA)
    # cv2 按 BGR 理解颜色；检测器要 RGB。
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


class DetectTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = normalize_config(copy.deepcopy(DEFAULT_CONFIG))

    def test_three_red_dots(self) -> None:
        dots, mask = detect_red_dots(make_radar(), self.config)
        self.assertEqual(mask.dtype, np.uint8)
        self.assertEqual(len(dots), 3, [d for d in dots])

        expected = [(80.0, 90.0), (170.0, 270.0), (250.0, 140.0)]
        by_x = sorted(dots, key=lambda d: d.x)
        for dot, (ex, ey) in zip(by_x, expected):
            self.assertAlmostEqual(dot.x, ex, delta=0.8)
            self.assertAlmostEqual(dot.y, ey, delta=0.8)
            self.assertGreaterEqual(dot.area, 60)
            self.assertLessEqual(dot.area, 250)
            r, g, b = dot.mean_rgb
            self.assertGreater(r, 200)
            self.assertLess(g, 60)
            self.assertLess(b, 60)
            # 合成图是实心圆，圆度接近 pi/4；平均 S/V 和离红轴距离也应像真红点。
            self.assertGreater(dot.fill_ratio, 0.6)
            self.assertLess(dot.fill_ratio, 0.85)
            self.assertGreater(dot.mean_hsv[1], 220)
            self.assertGreater(dot.mean_hsv[2], 220)
            self.assertLess(dot.hue_distance, 3.0)

    def test_area_and_aspect_filters(self) -> None:
        image = np.zeros((120, 120, 3), dtype=np.uint8)
        image[:] = (18, 26, 24)
        image[20, 20] = (0, 0, 255)  # 面积 1
        cv2.line(image, (10, 50), (10, 90), (0, 0, 255), 1)  # 1x41
        cv2.rectangle(image, (60, 10), (110, 60), (0, 0, 255), -1)  # 51x51
        dots, _ = detect_red_dots(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), self.config)
        self.assertEqual(dots, [])

    def test_fill_ratio_filter(self) -> None:
        image = np.zeros((140, 140, 3), dtype=np.uint8)
        image[:] = (18, 26, 24)
        # 20x20 = 400 px，面积刚好在上限；实心方块圆度 1.0，必须被圆度上限挡掉。
        cv2.rectangle(image, (40, 40), (59, 59), (0, 0, 255), -1)
        dots, _ = detect_red_dots(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), self.config)
        self.assertEqual(dots, [])

    def test_real_sample_red_dots(self) -> None:
        self.assertTrue(REAL_RADAR.is_file(), f"缺少实拍 fixture：{REAL_RADAR}")
        rgb = cv2.cvtColor(cv2.imread(str(REAL_RADAR), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        dots, _ = detect_red_dots(rgb, self.config)
        self.assertEqual(len(dots), 7, [d for d in dots])

        expected = [
            (98.8, 190.2),
            (114.3, 192.9),
            (139.9, 16.6),
            (154.2, 86.2),
            (175.9, 241.8),
            (204.0, 141.5),
            (253.3, 202.9),
        ]
        by_xy = sorted(dots, key=lambda d: (d.x, d.y))
        for dot, (ex, ey) in zip(by_xy, expected):
            self.assertAlmostEqual(dot.x, ex, delta=1.5)
            self.assertAlmostEqual(dot.y, ey, delta=1.5)
            self.assertGreaterEqual(dot.area, 60)
            self.assertLessEqual(dot.area, 400)
            r, g, b = dot.mean_rgb
            self.assertGreater(r, 240)
            self.assertLess(g, 25)
            self.assertLess(b, 25)
            self.assertGreater(dot.mean_hsv[1], 220)
            self.assertGreater(dot.mean_hsv[2], 220)
            self.assertLess(dot.hue_distance, 3.0)
            self.assertGreater(dot.fill_ratio, 0.45)
            self.assertLess(dot.fill_ratio, 0.7)

    def test_real_sample_false_positives_are_filtered(self) -> None:
        self.assertTrue(REAL_RADAR.is_file(), f"缺少实拍 fixture：{REAL_RADAR}")
        rgb = cv2.cvtColor(cv2.imread(str(REAL_RADAR), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        # 坐标已换算到 fixture（原 frame_0006 裁掉顶部 80 px）。
        false_regions = {
            "橙色方块图标": (180, 198, 225, 240),  # 原 (200,299)
            "橙色队友图标": (315, 130, 376, 180),  # 原 (340,233)
            "地图棕色边缘/左侧边框": (0, 0, 40, 200),
        }
        for name, (x0, y0, x1, y1) in false_regions.items():
            with self.subTest(name=name):
                dots, _ = detect_red_dots(rgb[y0:y1, x0:x1], self.config)
                self.assertEqual(dots, [], f"{name} 不应检出红点：{[d for d in dots]}")

    def test_crop_dump_writes_montage(self) -> None:
        rgb = cv2.cvtColor(cv2.imread(str(REAL_RADAR), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        dots, _ = detect_red_dots(rgb, self.config)
        self.assertEqual(len(dots), 7)
        collector = CropCollector()
        collector.add(rgb, dots, tag="fixture")
        out_dir = PROJECT_ROOT / ".tmp_test_crop_dump"
        try:
            out_path = collector.write(out_dir)
            self.assertIsNotNone(out_path)
            self.assertTrue(out_path.is_file())
            montage = cv2.imread(str(out_path), cv2.IMREAD_COLOR)
            self.assertIsNotNone(montage)
            # 7 个点排 1 行、8 列；单格 170x104，表头 26，底部留 4。
            self.assertEqual(montage.shape[0], 26 + 104 + 4)
            self.assertEqual(montage.shape[1], 8 * 170 + 4)
        finally:
            # 只清理测试自己创建的固定目录；Windows 下 TemporaryDirectory
            # 的 chmod 在受限环境里会被拒绝，所以手动建/删。
            shutil.rmtree(out_dir, ignore_errors=True)

    def test_auto_backend_branches(self) -> None:
        calls: list[str] = []
        monitor = (0, 0, 2560, 1440)

        def fake_select(region, preferred="auto", verbose=True):
            calls.append(preferred)
            return FakeBackend(preferred), []

        infos = {
            "fullscreen": ForegroundInfo(
                1, "Counter-Strike 2", (0, 0, 2560, 1440), monitor, True
            ),
            "windowed": ForegroundInfo(
                2, "Some Window", (100, 100, 1200, 900), monitor, False
            ),
            "unknown": None,
        }
        expected = {"fullscreen": "dxgi", "windowed": "mss", "unknown": "dxgi"}
        with mock.patch("detect.select_backend", side_effect=fake_select), mock.patch(
            "detect.get_foreground_window_info", side_effect=lambda: infos[current[0]]
        ), redirect_stdout(io.StringIO()):
            for name in ("fullscreen", "windowed", "unknown"):
                current = [name]
                calls.clear()
                backend, failures = select_live_backend((0, 0, 376, 364), "auto")
                self.assertIsNotNone(backend, failures)
                self.assertEqual(calls, [expected[name]], name)
                backend.close()

    def test_rect_covers_monitor(self) -> None:
        monitor = (0, 0, 2560, 1440)
        self.assertTrue(_rect_covers_monitor((0, 0, 2560, 1440), monitor))
        self.assertTrue(_rect_covers_monitor((-8, -8, 2568, 1448), monitor))
        # 无边框窗口化但没盖住任务栏/只占窗口，不能当成全屏。
        self.assertFalse(_rect_covers_monitor((0, 0, 2560, 1360), monitor))
        self.assertFalse(_rect_covers_monitor((100, 100, 2000, 1200), monitor))

    def test_defaults_are_complete(self) -> None:
        config = normalize_config({})
        self.assertEqual(config["backend"], "auto")
        self.assertEqual(config["min_area"], 60)
        self.assertEqual(config["max_area"], 400)
        self.assertEqual(config["min_fill_ratio"], 0.4)
        self.assertEqual(config["max_fill_ratio"], 0.85)
        self.assertEqual(config["min_mean_saturation"], 220)
        self.assertEqual(config["min_mean_value"], 220)
        self.assertEqual(config["max_mean_hue_distance"], 6.0)
        self.assertEqual(len(config["hsv_ranges"]), 2)
        self.assertEqual(config["hsv_ranges"][0]["h_max"], 8)
        self.assertGreater(config["max_aspect_ratio"], 0)

    def test_invalid_config_rejected(self) -> None:
        with self.assertRaises(ConfigError):
            normalize_config({"min_area": 0})
        with self.assertRaises(ConfigError):
            normalize_config({"backend": "bogus"})
        with self.assertRaises(ConfigError):
            normalize_config({"region": {"x": -1, "y": 0, "w": 10, "h": 10}})
        with self.assertRaises(ConfigError):
            normalize_config(
                {"hsv_ranges": [{"h_min": 10, "h_max": 5, "s_min": 0, "s_max": 255, "v_min": 0, "v_max": 255}]}
            )
        with self.assertRaises(ConfigError):
            normalize_config({"min_fill_ratio": 0.9, "max_fill_ratio": 0.5})
        with self.assertRaises(ConfigError):
            normalize_config({"max_mean_hue_distance": 120})
        with self.assertRaises(ConfigError):
            normalize_config({"min_mean_saturation": 300})


if __name__ == "__main__":
    unittest.main(verbosity=2)
