# cs2-radar-eye

读 CS2 左上角小地图，把敌人红点的出现位置按时间写成日志。纯图像识别，不用 AI 模型，不注入游戏、不读内存、不模拟输入——只是看屏幕。

**状态**：M1（抓图）和 M2（红点检测）已跑通；M3 标定/坐标转换还没做。

## 它做什么

- 实时截取雷达区域（≥15 fps），逐帧挑出敌方红点
- 每个红点输出像素质心、面积、平均 RGB
- 后续里程碑再做地图坐标、地名、轨迹去重、JSONL 日志

## 它不做什么

- 不预测没被点亮的位置（没红点就是没信息）
- 不做回合识别、不读游戏内存、不发送任何网络请求
- 不提供任何自动化操作（不瞄准、不移动）

## 依赖

Python 3.11+（当前验证环境是 3.15），numpy；M2 检测需要 opencv-python。截屏优先 DXGI（windows-capture / dxcam），退路 mss。

```powershell
python -m pip install -r requirements.txt
```

抓屏后端三选一即可。M1 的 `capture_probe.py` 按 SPEC 顺序 windows-capture(DXGI) → dxcam → mss 尝试；mss 需要 CS2 用**无边框窗口化**，独占全屏时 GDI 可能黑屏。

## M1：抓图怎么测

```powershell
python capture_probe.py --seconds 3
```

默认抓主屏左上角 `0,0,360,360`，按 20 fps 存 `captures/frame_0001.png ...`。结束会打印：

- 实际使用的后端
- 实际帧数、实际平均 fps、丢帧估计
- 单帧耗时中位数（抓取 / 存盘分开）
- 每帧平均亮度和全黑帧占比（平均亮度 < 2 视为全黑）

常用参数：

```powershell
python capture_probe.py --region 0,0,360,360 --seconds 10 --fps 20 --out captures
```

`--region` 是 `X,Y,W,H`，相对主屏左上角。换分辨率/HUD 缩放后要重调。

## M2：红点检测怎么测

### 1) 离线跑一张图（先调阈值）

```powershell
python detect.py --image captures/frame_0001.png --save-annotated out_annotated.png
```

输入应当是雷达区域的裁图（`capture_probe.py` 存下来的就是）。输出每个红点的质心、面积、平均 RGB，可另存带框标注图。

### 2) 实时跑

```powershell
python detect.py --seconds 10
```

每帧打印一行：时间、检出个数、每个点的坐标/面积/平均 RGB。结束打印实际 fps、抓取/检测耗时中位数、进程 CPU、全黑帧占比。

默认 `auto`：先试 mss（只抓 ROI、CPU 最低），如果 mss 首帧全黑（常见于独占全屏）会自动回退 DXGI → dxcam。也可以强制指定：

```powershell
python detect.py --seconds 10 --backend mss    # 无边框窗口化，CPU 最低
python detect.py --seconds 10 --backend dxgi   # 独占全屏/高兼容
```

### 3) 标定雷达区域

```powershell
python detect.py --calibrate
```

会抓一张「ROI 外扩 `preview_margin` 像素」的上下文图，在 ROI 位置画绿框，存到 `calib/region_preview.png`。打开图确认绿框是否套住雷达；不对就改 `config.json` 的 `region` 再跑。也可以用 `--margin`、`--region`、`--out` 临时覆盖。

### 4) 配置

首次运行没有 `config.json` 会写入默认值（该文件被 `.gitignore` 忽略）。关键字段：

| 字段 | 默认 | 说明 |
|---|---|---|
| `region` | `0,0,360,360` | 雷达区域像素 `x,y,w,h`，相对主屏左上角 |
| `backend` | `auto` | `auto`/`dxgi`/`dxcam`/`mss` |
| `fps` | `20` | 实时采集目标帧率 |
| `hsv_ranges` | 两段红 | OpenCV HSV：H 0-179、S/V 0-255；默认 `0-12` 和 `168-179`，`S>=160`、`V>=140` |
| `min_area` / `max_area` | `6` / `600` | 连通域面积上下限（像素，闭区间） |
| `max_aspect_ratio` | `3.0` | 外接框长边/短边上限，滤掉细红线；`0` 不限 |
| `morph_open` / `morph_close` | `0` | 形态学核大小；`0` 关闭，常用 `3` |
| `preview_margin` | `160` | `--calibrate` 在 ROI 外多抓多少像素 |

调参建议：漏检先降 `s_min`/`v_min` 或加宽 `hsv_ranges`；误检先收紧 `s_min`/`v_min`、缩小 `max_area`；红点在 HDR 或色盲模式下颜色变了，就改 `hsv_ranges`（色盲黄色约 H 25-35，紫色约 H 130-150）。

## 测试

```powershell
python -m unittest discover -s tests -v
```

测试用合成雷达图，不抓屏、不联网。

## 运行（规划）

```
python main.py --config config.json
```

首次运行会询问 CS2 安装路径，并保存在 `config.json`。这是 M5 的内容，当前还没实现。

## 许可

**非商业 + 署名 + 相同方式共享。** 个人使用免费；转载、再分发、引用（教程、视频、文章、公开演示）必须在显著位置注明作者与**原始仓库链接**并保留本许可；任何商业使用（含企业内部生产环境、付费服务、托管/订阅、捆绑、变现内容）须事先取得书面授权。详见 [LICENSE](LICENSE)。

## 免责

仅供学习研究。使用风险自负，请自行遵守游戏服务条款与当地法律。
