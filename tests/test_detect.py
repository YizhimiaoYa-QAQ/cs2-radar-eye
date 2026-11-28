#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M2 检测器的离线回归测试：不抓屏、不联网，纯合成图。"""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from detect import (  # noqa: E402
    DEFAULT_CONFIG,
    ConfigError,
    detect_red_dots,
    normalize_config,
)


def make_radar() -> np.ndarray:
    """360x360 的雷达样图：3 个真红点 + 若干应被过滤的干扰项。"""
    image = np.zeros((360, 360, 3), dtype=np.uint8)
    image[:] = (18, 26, 24)
    for x in range(0, 360, 40):
        cv2.line(image, (x, 0), (x, 360), (32, 44, 40), 1)
    for y in range(0, 360, 40):
        cv2.line(image, (0, y), (360, y), (32, 44, 40), 1)
    cv2.circle(image, (180, 180), 170, (60, 80, 72), 1)
    cv2.rectangle(image, (60, 60), (150, 140), (44, 58, 52), -1)
    cv2.rectangle(image, (200, 180), (300, 280), (52, 66, 58), -1)

    for (cx, cy), radius, color in (
        ((80, 90), 4, (30, 30, 235)),
        ((250, 140), 3, (40, 40, 225)),
        ((170, 270), 5, (20, 25, 240)),
    ):
        cv2.circle(image, (cx, cy), radius, color, -1, lineType=cv2.LINE_AA)

    image[300, 300] = (0, 0, 255)  # 1px 噪点：面积过小
    cv2.line(image, (40, 200), (40, 230), (0, 0, 255), 1)  # 细红线：长宽比过大
    cv2.rectangle(image, (280, 20), (340, 100), (20, 20, 200), -1)  # 红块：面积过大

    # 非红色干扰项：橙、蓝、白
    cv2.circle(image, (120, 300), 4, (0, 140, 255), -1, lineType=cv2.LINE_AA)
    cv2.circle(image, (60, 300), 4, (255, 120, 0), -1, lineType=cv2.LINE_AA)
    cv2.circle(image, (330, 300), 3, (240, 240, 240), -1, lineType=cv2.LINE_AA)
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
            self.assertAlmostEqual(dot.x, ex, delta=0.6)
            self.assertAlmostEqual(dot.y, ey, delta=0.6)
            self.assertGreaterEqual(dot.area, 30)
            self.assertLessEqual(dot.area, 120)
            r, g, b = dot.mean_rgb
            self.assertGreater(r, 200)
            self.assertLess(g, 60)
            self.assertLess(b, 60)

    def test_area_and_aspect_filters(self) -> None:
        image = np.zeros((120, 120, 3), dtype=np.uint8)
        image[:] = (18, 26, 24)
        image[20, 20] = (0, 0, 255)  # 面积 1
        cv2.line(image, (10, 50), (10, 90), (0, 0, 255), 1)  # 1x41
        cv2.rectangle(image, (60, 10), (110, 60), (0, 0, 255), -1)  # 51x51
        dots, _ = detect_red_dots(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), self.config)
        self.assertEqual(dots, [])

    def test_defaults_are_complete(self) -> None:
        config = normalize_config({})
        self.assertEqual(config["backend"], "auto")
        self.assertEqual(config["min_area"], 6)
        self.assertEqual(config["max_area"], 600)
        self.assertEqual(len(config["hsv_ranges"]), 2)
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
