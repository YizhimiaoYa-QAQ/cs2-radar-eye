#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M1 抓图可行性探针：把屏幕上的雷达区域按目标 fps 存成 PNG。

只读屏幕：不注入游戏、不模拟输入、不改内存。
后端按 windows-capture(DXGI) -> dxcam -> mss 的顺序尝试，用到第一个可用的就停。
"""

from __future__ import annotations

import argparse
import math
import statistics
import struct
import sys
import time
import zlib
from dataclasses import dataclass
from pathlib import Path

try:
    import numpy as np
except Exception as exc:  # 没有 numpy 时也要能优雅退出，不能抛 traceback
    np = None
    NUMPY_IMPORT_ERROR = exc
else:
    NUMPY_IMPORT_ERROR = None

# 1080p、默认 HUD 下左上角雷达的大致范围（含一点边距，避免把雷达裁掉）。
DEFAULT_REGION = (0, 0, 360, 360)
DEFAULT_SECONDS = 10.0
DEFAULT_FPS = 20.0
DEFAULT_OUT = "./captures"

# 平均亮度低于这个值（0-255，RGB 通道均值）视为全黑帧。
BLACK_LEVEL = 2.0


class BackendUnavailable(RuntimeError):
    """后端不可用；消息会原样展示给用户。"""


def _describe_exc(exc: object) -> str:
    """把异常压成一行，避免把 traceback 甩给用户。"""
    if exc is None:
        return "未知错误"
    text = " ".join(str(exc).split())
    if not text:
        text = exc.__class__.__name__
    if isinstance(exc, BackendUnavailable):
        return text
    return f"{exc.__class__.__name__}: {text}"


def _require_numpy() -> None:
    if np is None:
        raise BackendUnavailable(
            f"缺少 numpy（{_describe_exc(NUMPY_IMPORT_ERROR)}），请先执行 pip install numpy"
        )


def parse_region(text: str) -> tuple[int, int, int, int]:
    parts = text.split(",")
    if len(parts) != 4:
        raise argparse.ArgumentTypeError(
            "--region 需要 4 个整数：X,Y,W,H，例如 0,0,360,360"
        )
    try:
        x, y, w, h = (int(part.strip()) for part in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"--region 含非整数：{text}") from exc
    if x < 0 or y < 0:
        raise argparse.ArgumentTypeError(
            "--region 的 X、Y 不能为负数（坐标相对主屏左上角）"
        )
    if w <= 0 or h <= 0:
        raise argparse.ArgumentTypeError("--region 的 W、H 必须大于 0")
    return x, y, w, h


def positive_float(text: str) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"需要大于 0 的数字：{text}") from exc
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError(f"需要大于 0 的数字：{text}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="M1 抓图可行性探针：按目标 fps 截取雷达区域并存 PNG，统计亮度与丢帧。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--region",
        type=parse_region,
        default=DEFAULT_REGION,
        metavar="X,Y,W,H",
        help="雷达区域（像素），相对主屏左上角。1080p 默认 0,0,360,360，按实际 HUD 调整",
    )
    parser.add_argument(
        "--seconds",
        type=positive_float,
        default=DEFAULT_SECONDS,
        metavar="N",
        help="采集时长（秒）",
    )
    parser.add_argument(
        "--fps",
        type=positive_float,
        default=DEFAULT_FPS,
        metavar="N",
        help="目标采集帧率",
    )
    parser.add_argument(
        "--out",
        default=DEFAULT_OUT,
        metavar="DIR",
        help="PNG 输出目录",
    )
    return parser


# ---------------------------------------------------------------------------
# 帧格式处理
# ---------------------------------------------------------------------------


def _crop_dxgi_to_rgb(
    frame,
    region: tuple[int, int, int, int],
    source: str,
    color_format: str,
):
    """把 DXGI 全屏帧裁成区域并转成 HxWx3 uint8 RGB。

    只对 ROI 做 dtype 转换和通道处理，不对整屏做拷贝/转换。
    windows-capture 2.x 在 HDR/10bit 桌面上返回 rgba16f；实测直接
    clip 到 [0,1] 再 *255 与 GDI 截图的观感最接近，所以不要再做二次
    sRGB 伽马（会把暗部整体提亮，颜色阈值也会飘）。
    """
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[2] != 4:
        raise RuntimeError(f"{source} 帧形状异常，期望 HxWx4，实际 {arr.shape}")

    x, y, w, h = region
    frame_h, frame_w = arr.shape[:2]
    if x + w > frame_w or y + h > frame_h:
        raise RuntimeError(
            f"区域 {x},{y},{w},{h} 超出画面 {frame_w}x{frame_h}，"
            "请调小 --region 或修正坐标"
        )

    crop = arr[y : y + h, x : x + w]
    if crop.dtype == np.uint8:
        rgb = crop[:, :, :3]
        if color_format.startswith("bgra"):
            rgb = rgb[:, :, ::-1]
        return np.ascontiguousarray(rgb)

    if crop.dtype == np.float16:
        normalized = np.clip(crop[:, :, :3].astype(np.float32), 0.0, 1.0)
        rgb = np.clip(normalized * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
        return np.ascontiguousarray(rgb)

    raise RuntimeError(f"{source} 帧 dtype 不支持：{crop.dtype}")


def _frame_to_rgb(frame, source: str):
    """dxcam 通常已经返回 RGB；若拿到 4 通道则按 BGRA 兜底。"""
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise RuntimeError(f"{source} 帧形状异常：{arr.shape}")
    if arr.dtype != np.uint8:
        raise RuntimeError(f"{source} 帧 dtype 不是 uint8：{arr.dtype}")
    if arr.shape[2] == 4:
        arr = arr[:, :, 2::-1]
    else:
        arr = arr[:, :, :3]
    return np.ascontiguousarray(arr)


def _validate_frame(frame, expected_shape: tuple[int, int, int], source: str) -> None:
    if frame is None:
        raise RuntimeError(f"{source} 没有返回帧")
    if not isinstance(frame, np.ndarray):
        raise RuntimeError(f"{source} 返回的不是 numpy 数组：{type(frame)!r}")
    if frame.shape != expected_shape:
        raise RuntimeError(
            f"{source} 帧尺寸 {frame.shape}，期望 {expected_shape}"
        )
    if frame.dtype != np.uint8:
        raise RuntimeError(f"{source} 帧 dtype 不是 uint8：{frame.dtype}")


# ---------------------------------------------------------------------------
# PNG 输出：opencv 可选，缺失时用标准库 + zlib 写 PNG
# ---------------------------------------------------------------------------

_CV2 = None
_CV2_STATE = "untried"  # untried / ok / missing / broken


def _write_png(path: Path, rgb) -> None:
    global _CV2, _CV2_STATE

    if _CV2_STATE == "untried":
        try:
            import cv2  # 可选依赖，必须放在 try/except 里
        except Exception:
            _CV2_STATE = "missing"
        else:
            _CV2 = cv2
            _CV2_STATE = "ok"

    if _CV2_STATE == "ok":
        try:
            if _CV2.imwrite(str(path), _CV2.cvtColor(rgb, _CV2.COLOR_RGB2BGR)):
                return
        except Exception:
            _CV2_STATE = "broken"

    _write_png_stdlib(path, rgb)


def _png_chunk(tag: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)


def _write_png_stdlib(path: Path, rgb) -> None:
    height, width = rgb.shape[:2]
    stride = width * 3
    raw = bytearray((stride + 1) * height)
    pos = 0
    for row in range(height):
        raw[pos] = 0  # PNG filter type 0（None）
        pos += 1
        raw[pos : pos + stride] = rgb[row].tobytes()
        pos += stride

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(bytes(raw), 6))
        + _png_chunk(b"IEND", b"")
    )
    path.write_bytes(png)


# ---------------------------------------------------------------------------
# 采集后端
# ---------------------------------------------------------------------------


class CaptureBackend:
    label = "unknown"

    def grab(self, timeout_s: float):
        raise NotImplementedError

    def close(self) -> None:
        pass


class WindowsCaptureDxgiBackend(CaptureBackend):
    label = "windows-capture (DXGI Desktop Duplication)"

    def __init__(self, region: tuple[int, int, int, int]):
        try:
            from windows_capture import DxgiDuplicationSession
        except Exception as exc:
            raise BackendUnavailable(
                "不可用（需要 windows-capture>=2.0，并提供 DxgiDuplicationSession）："
                f"{_describe_exc(exc)}"
            ) from exc

        _require_numpy()
        self._region = region
        self._expected_shape = (region[3], region[2], 3)
        try:
            self._session = DxgiDuplicationSession()
        except Exception as exc:
            raise BackendUnavailable(f"DXGI 会话创建失败：{_describe_exc(exc)}") from exc
        self._last = None
        self._warmup()

    def _warmup(self) -> None:
        """丢掉会话刚建立时的全黑帧。

        DXGI 桌面复制建立后的第一帧经常是空缓冲（全 0），不是屏幕真实内容。
        这里最多等 1 秒，拿到的第一帧有内容就缓存起来；一直黑也接受，
        交给采集循环按“全黑帧”统计，不在这里吞掉真实黑屏。
        """
        deadline = time.perf_counter() + 1.0
        while time.perf_counter() < deadline:
            frame = self._acquire(200)
            if frame is None:
                continue
            rgb = self._decode(frame)
            self._last = rgb
            if rgb.max() > 0:
                return

    def _acquire(self, timeout_ms: int):
        try:
            return self._session.acquire_frame(timeout_ms=timeout_ms)
        except RuntimeError:
            # 分辨率切换 / 访问丢失时，按官方 README 重建会话再试一次。
            self._session.recreate()
            return self._session.acquire_frame(timeout_ms=timeout_ms)

    def _decode(self, frame):
        try:
            arr = frame.to_numpy(copy=False)
        except TypeError:  # 兼容极老版本的 to_numpy()
            arr = frame.to_numpy()
        color_format = getattr(frame, "color_format", "bgra8")
        rgb = _crop_dxgi_to_rgb(arr, self._region, self.label, color_format)
        _validate_frame(rgb, self._expected_shape, self.label)
        return rgb

    def grab(self, timeout_s: float):
        if self._last is None:
            deadline = time.perf_counter() + max(0.0, timeout_s)
            while True:
                remaining_ms = max(1, int((deadline - time.perf_counter()) * 1000))
                frame = self._acquire(remaining_ms)
                if frame is not None:
                    self._last = self._decode(frame)
                    return self._last
                if time.perf_counter() >= deadline:
                    return None

        # 已经有缓存时用 1ms 轮询：有更新就换，没有就复用，保证采样节奏不被卡住。
        frame = self._acquire(1)
        if frame is not None:
            self._last = self._decode(frame)
        return self._last

    def close(self) -> None:
        self._last = None
        for name in ("close", "stop"):
            fn = getattr(self._session, name, None)
            if callable(fn):
                try:
                    fn()
                except Exception:
                    pass
                break


class DxcamBackend(CaptureBackend):
    label = "dxcam (DXGI Desktop Duplication)"

    def __init__(self, region: tuple[int, int, int, int]):
        try:
            import dxcam
        except Exception as exc:
            raise BackendUnavailable(f"未安装或导入失败：{_describe_exc(exc)}") from exc

        _require_numpy()
        x, y, w, h = region
        self._region = region
        self._grab_region = (x, y, x + w, y + h)
        self._expected_shape = (h, w, 3)
        try:
            try:
                self._camera = dxcam.create(
                    device_idx=0, output_idx=0, output_color="RGB"
                )
            except TypeError:
                # 老版本 dxcam 没有 output_color 参数，默认就是 RGB。
                self._camera = dxcam.create(device_idx=0, output_idx=0)
        except Exception as exc:
            raise BackendUnavailable(f"dxcam 初始化失败：{_describe_exc(exc)}") from exc
        if self._camera is None:
            raise BackendUnavailable("dxcam.create() 返回 None（没有可用的显示器/显卡）")

    def grab(self, timeout_s: float):
        deadline = time.perf_counter() + max(0.0, timeout_s)
        while True:
            frame = self._camera.grab(region=self._grab_region)
            if frame is not None:
                rgb = _frame_to_rgb(frame, self.label)
                _validate_frame(rgb, self._expected_shape, self.label)
                return rgb
            if time.perf_counter() >= deadline:
                return None
            time.sleep(0.005)

    def close(self) -> None:
        for name in ("stop", "close", "release"):
            fn = getattr(self._camera, name, None)
            if callable(fn):
                try:
                    fn()
                except Exception:
                    pass
                break


class MssBackend(CaptureBackend):
    label = "mss (GDI/BitBlt，CS2 需无边框窗口化)"

    def __init__(self, region: tuple[int, int, int, int]):
        try:
            import mss
        except Exception as exc:
            raise BackendUnavailable(f"未安装或导入失败：{_describe_exc(exc)}") from exc

        _require_numpy()
        x, y, w, h = region
        self._region = region
        self._expected_shape = (h, w, 3)
        self._monitor = {"left": x, "top": y, "width": w, "height": h}
        try:
            # mss>=10 用 mss.MSS()，旧版只有 mss.mss()。
            factory = getattr(mss, "MSS", None) or mss.mss
            self._sct = factory()
        except Exception as exc:
            raise BackendUnavailable(f"mss 初始化失败：{_describe_exc(exc)}") from exc

    def grab(self, timeout_s: float):
        shot = self._sct.grab(self._monitor)
        arr = np.frombuffer(shot.rgb, dtype=np.uint8)
        try:
            frame = arr.reshape(shot.height, shot.width, 3)
        except ValueError as exc:
            raise RuntimeError(
                f"mss 返回的 RGB 数据长度异常：{len(shot.rgb)} 字节，"
                f"{shot.width}x{shot.height}"
            ) from exc
        _validate_frame(frame, self._expected_shape, self.label)
        return frame

    def close(self) -> None:
        try:
            self._sct.close()
        except Exception:
            pass


BACKENDS = (WindowsCaptureDxgiBackend, DxcamBackend, MssBackend)
BACKEND_BY_KEY = {
    "dxgi": WindowsCaptureDxgiBackend,
    "dxcam": DxcamBackend,
    "mss": MssBackend,
}


def select_backend(
    region: tuple[int, int, int, int],
    preferred: str = "auto",
    verbose: bool = True,
):
    """按顺序尝试后端；返回 (backend, failures)。全失败时 backend 为 None。

    preferred: auto 按 SPEC 顺序（DXGI -> dxcam -> mss）；也可指定单个后端。
    """
    if preferred not in ("auto", *BACKEND_BY_KEY):
        raise ValueError(f"未知后端：{preferred}")
    candidates = BACKENDS if preferred == "auto" else (BACKEND_BY_KEY[preferred],)

    failures: list[tuple[str, str]] = []
    for backend_cls in candidates:
        label = backend_cls.label
        if verbose:
            print(f"尝试后端: {label} ...", end="", flush=True)
        backend = None
        try:
            backend = backend_cls(region)
            frame = backend.grab(timeout_s=2.0)
            _validate_frame(frame, (region[3], region[2], 3), label)
        except Exception as exc:
            reason = _describe_exc(exc)
            if verbose:
                print(f" 失败：{reason}")
            failures.append((label, reason))
            if backend is not None:
                backend.close()
            continue
        if verbose:
            print(" 成功")
        return backend, failures
    return None, failures


# ---------------------------------------------------------------------------
# 采集循环与统计
# ---------------------------------------------------------------------------


@dataclass
class CaptureStats:
    frames: int
    elapsed_s: float
    expected_frames: int
    grab_misses: int
    brightness: list[float]
    black_frames: int
    capture_ms: list[float]
    process_ms: list[float]
    total_ms: list[float]


def capture_loop(
    backend: CaptureBackend,
    region: tuple[int, int, int, int],
    seconds: float,
    fps: float,
    out_dir: Path,
) -> CaptureStats:
    interval = 1.0 / fps
    expected_frames = max(1, int(round(seconds * fps)))
    expected_shape = (region[3], region[2], 3)

    start = time.perf_counter()
    deadline = start + seconds
    next_at = start

    frame_index = 0
    grab_misses = 0
    brightness: list[float] = []
    capture_ms: list[float] = []
    process_ms: list[float] = []
    total_ms: list[float] = []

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
            # 这一拍没拿到新帧（例如 dxcam 没有更新），按时隙算作丢失。
            grab_misses += 1
        else:
            _validate_frame(frame, expected_shape, backend.label)
            brightness_value = float(frame.mean())
            frame_index += 1
            _write_png(out_dir / f"frame_{frame_index:04d}.png", frame)
            t2 = time.perf_counter()

            brightness.append(brightness_value)
            capture_ms.append((t1 - t0) * 1000.0)
            process_ms.append((t2 - t1) * 1000.0)
            total_ms.append((t2 - t0) * 1000.0)

        next_at += interval
        now = time.perf_counter()
        if next_at < now:
            # 已经落后，跳过错过的时隙，避免突然补拍一串。
            missed_slots = int((now - next_at) // interval) + 1
            next_at += missed_slots * interval

    elapsed_s = time.perf_counter() - start
    black_frames = sum(1 for value in brightness if value < BLACK_LEVEL)
    return CaptureStats(
        frames=frame_index,
        elapsed_s=elapsed_s,
        expected_frames=expected_frames,
        grab_misses=grab_misses,
        brightness=brightness,
        black_frames=black_frames,
        capture_ms=capture_ms,
        process_ms=process_ms,
        total_ms=total_ms,
    )


def _median_ms(values: list[float]) -> str:
    if not values:
        return "n/a"
    return f"{statistics.median(values):.2f} ms"


def print_summary(
    stats: CaptureStats,
    backend: CaptureBackend,
    region: tuple[int, int, int, int],
    seconds: float,
    fps: float,
    out_dir: Path,
) -> None:
    x, y, w, h = region
    frames = stats.frames
    average_fps = frames / stats.elapsed_s if stats.elapsed_s > 0 else 0.0
    dropped = max(0, stats.expected_frames - frames)
    black_ratio = (stats.black_frames / frames * 100.0) if frames else 0.0

    print()
    print("===== M1 抓图结果 =====")
    print(f"实际后端: {backend.label}")
    print(f"区域: x={x} y={y} w={w} h={h}")
    print(
        f"目标: {seconds:g} 秒 @ {fps:g} fps"
        f"（计划 {stats.expected_frames} 帧）"
    )
    print(f"实际帧数: {frames}")
    print(f"实际平均 fps: {average_fps:.2f}")
    print(
        f"丢帧估计: {dropped}"
        f"（计划 {stats.expected_frames}，实际 {frames}，空抓 {stats.grab_misses} 次）"
    )
    print(
        "单帧耗时中位数: "
        f"{_median_ms(stats.total_ms)}"
        f"（抓取 {_median_ms(stats.capture_ms)}"
        f" + 判定/存盘 {_median_ms(stats.process_ms)}）"
    )

    if stats.brightness:
        print(
            "每帧平均亮度: "
            f"首帧 {stats.brightness[0]:.2f} / "
            f"中位 {statistics.median(stats.brightness):.2f} / "
            f"最小 {min(stats.brightness):.2f} / "
            f"最大 {max(stats.brightness):.2f}"
            "（0-255，RGB 通道均值）"
        )
    else:
        print("每帧平均亮度: n/a（没有帧）")

    print(
        f"全黑帧占比: {stats.black_frames}/{frames}"
        f"（{black_ratio:.1f}%，阈值 < {BLACK_LEVEL:g}）"
    )
    if frames == 0:
        print("全黑帧判定: 无法判定（没有采到帧）")
    elif stats.black_frames == frames:
        print("全黑帧判定: 是（所有帧平均亮度都低于阈值，抓图大概率不可用）")
    elif stats.black_frames == 0:
        print("全黑帧判定: 否（没有全黑帧）")
    else:
        print(
            f"全黑帧判定: 部分全黑（{stats.black_frames}/{frames} 帧，"
            f"占 {black_ratio:.1f}%）"
        )

    print(f"输出目录: {out_dir}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    region = args.region
    x, y, w, h = region
    out_dir = Path(args.out).expanduser()

    print("cs-train M1 抓图探针（只读屏幕，不注入、不模拟输入）")
    print(f"区域: x={x} y={y} w={w} h={h}（相对主屏左上角）")
    print(
        f"计划: {args.seconds:g} 秒 @ {args.fps:g} fps"
        f" ≈ {max(1, int(round(args.seconds * args.fps)))} 帧"
    )
    print(f"输出: {args.out}")
    if np is None:
        print(f"依赖检查: numpy 不可用（{_describe_exc(NUMPY_IMPORT_ERROR)}）")

    backend, failures = select_backend(region)
    if backend is None:
        print()
        print("三个采集后端都不可用：")
        for label, reason in failures:
            print(f"  - {label}: {reason}")
        print()
        print("本脚本不会自动安装依赖。请先安装 numpy，再按 requirements.txt 任选一个后端安装：")
        print("  pip install numpy")
        print("  pip install windows-capture   # 首选（>=2.0，DXGI）")
        print("  pip install dxcam            # 备选（DXGI）")
        print("  pip install mss              # 兜底（GDI，需无边框窗口化）")
        print("提示：CS2 建议用无边框窗口化；独占全屏可能抓到黑屏。")
        return 2

    print(f"实际使用后端: {backend.label}")

    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        print(f"无法创建输出目录 {out_dir}：{_describe_exc(exc)}")
        backend.close()
        return 1

    print(f"输出目录: {out_dir.resolve()}")
    print(f"开始采集 {args.seconds:g} 秒（Ctrl+C 可中断）...")

    stats = None
    try:
        stats = capture_loop(backend, region, args.seconds, args.fps, out_dir)
    except KeyboardInterrupt:
        print("\n已中断。")
        return 130
    except Exception as exc:
        print(f"\n采集失败：{_describe_exc(exc)}")
        return 1
    finally:
        backend.close()

    print_summary(stats, backend, region, args.seconds, args.fps, out_dir)
    if stats.frames == 0:
        print("没有采到任何帧：请检查区域、显示器选择、游戏显示模式，或换一个后端再试。")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
