# cs2-radar-eye

读 CS2 左上角小地图，把敌人红点的出现位置按时间写成日志。纯图像识别，不用 AI 模型，不注入游戏、不读内存、不模拟输入——只是看屏幕。

**状态**：M1（抓图）和 M2（红点检测）已跑通，真机实测每帧 7 个敌人红点全部命中、0 误检；M3 地图坐标/地名/轨迹还没做。

> **项目搁置，暂停更新**（2026-11-29）。M1 + M2 的代码是能跑的，`v0.2.0` 就是它现在的样子；M3 之后的东西暂时不往下做了。想要接着写可以直接 fork。

## 定位（未来）

这个项目是「**AI CS 教练 / 战术指挥**」的一个小分块工具：把雷达上的敌人位置读成带时间戳的数据。

它只解决「人在哪」这一件事，不做任何决策：未来那套东西要拿这份位置序列（加上局势、经济、团队信息）去做战术建议与指挥，那不在本仓库范围内。

那个上层长什么样：**局里实时开口布置战术**——「A 去三个、B 留两个」，看人往哪堆就提醒「中路夹 B」还是「直接转点」，甚至点名「你去把这颗烟丢到 B 门口」。不是赛后复盘，是当场能用的那一句。

依赖关系上它是底层的感知模块：输入画面，输出带时间的坐标序列，不向上层强绑任何模型或推理方式。

## 现支持的地图

| 地图 | 状态 | 说明 |
|---|---|---|
| de_mirage | ✅ 已实测 | 2560×1440 主屏、默认 HUD 缩放、非 HDR、暗色雷达主题；`region = 0,0,376,364` 正好套住左上角雷达 |

其它地图、其它分辨率、HDR、色盲模式、改过 HUD 缩放的情况**都没有验证过**，换环境要先跑 `detect.py --calibrate` 对雷达区域，再看 `--dump-crops` 的小图确认阈值。

## 安装与使用（三步）

```powershell
# 1) 装依赖（Python 3.11+）
git clone https://github.com/YizhimiaoYa-QAQ/cs2-radar-eye.git
cd cs2-radar-eye
python -m pip install -r requirements.txt

# 2) 进游戏后标定雷达区域，确认 calib/region_preview.png 的绿框套住了雷达
python detect.py --calibrate

# 3) 实时检测（独占全屏会自动走 DXGI，无边框窗口化走 mss）
python detect.py --seconds 10 --dump-crops out/live_crops
```

`out/live_crops/crops.png` 是每个检出点裁出来的小图拼图，肉眼核一遍就知道框住的是不是真红点。

## 它做什么

- 实时截取雷达区域（≥15 fps），逐帧挑出敌方红点
- 每个红点输出像素质心、面积、平均 RGB/HSV、圆度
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

抓屏后端三选一即可。M1 的 `capture_probe.py` 按 SPEC 顺序 windows-capture(DXGI) → dxcam → mss 尝试；mss 需要 CS2 用**无边框窗口化**，独占全屏下 GDI 可能抓到旧桌面而不是黑屏。M2 的 `auto` 会先看前台窗口是否铺满显示器，独占全屏时直接走 DXGI（见下）。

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

输入应当是雷达区域的裁图（`capture_probe.py` 存下来的就是）。输出每个红点的质心、面积、平均 RGB、平均 HSV、离红色轴的色相距离和圆度，可另存带框标注图。

自检小图：把每个检出点裁 16x16、放大 4 倍，按标签拼成一张 PNG，方便肉眼核对“框住的到底是不是红点”：

```powershell
python detect.py --image captures/rt/frame_0006.png --dump-crops out/crops
# 输出 out/crops/crops.png；每格带坐标、面积、HSV、圆度、RGB
```

### 2) 实时跑

```powershell
python detect.py --seconds 10
python detect.py --seconds 10 --dump-crops out/live_crops
```

每帧打印一行：时间、检出个数、每个点的坐标/面积/平均 RGB/HSV/圆度。结束打印实际 fps、抓取/检测耗时中位数、进程 CPU、全黑帧占比。实时模式的小图拼图默认只留前 240 个点（10 秒 @20fps 可能上千个），被截断的数量会打印出来。

默认 `auto` 的后端判断（重点：**不能靠“首帧全黑”判断独占全屏**，实测 mss 在独占全屏下返回的是旧桌面，不是黑屏）：

1. 用 `GetForegroundWindow` + `GetWindowRect` + `MonitorFromWindow`/`GetMonitorInfoW` 取前台窗口和所在显示器矩形。
2. 窗口矩形覆盖整个显示器 → 判为独占全屏/无边框全屏，先试 `windows-capture(DXGI)`，再 `dxcam`；都不可用才退回 mss，并提示可能抓到旧桌面。
3. 没有铺满显示器 → 普通窗口化，先试 mss（只抓 ROI、CPU 最低）；首帧为空或全黑时再回退 DXGI/dxcam。
4. 拿不到前台窗口信息 → 保守按“可能是独占全屏”处理，先 DXGI，避免抓到旧桌面。

也可以强制指定：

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
| `region` | `0,0,376,364` | 雷达区域像素 `x,y,w,h`，相对主屏左上角（本机 2560x1440 实测值） |
| `backend` | `auto` | `auto`/`dxgi`/`dxcam`/`mss`；auto 逻辑见上 |
| `fps` | `20` | 实时采集目标帧率 |
| `hsv_ranges` | 两段红 | OpenCV HSV：H 0-179、S/V 0-255；默认 `0-8` 和 `168-179`，`S>=190`、`V>=180` |
| `min_area` / `max_area` | `60` / `400` | 连通域面积上下限（像素，闭区间）；60 是为了保留被烟雾遮掉一半的红点 |
| `max_aspect_ratio` | `2.0` | 外接框长边/短边上限，滤掉细红线/文字；`0` 不限 |
| `min_fill_ratio` / `max_fill_ratio` | `0.40` / `0.85` | 圆度=面积/外接框面积；菱形≈0.5、圆≈0.785、实心方块≈1 |
| `min_mean_saturation` / `min_mean_value` | `220` / `220` | 连通域像素平均 S/V 下限；滤暗棕边和半透明图标 |
| `max_mean_hue_distance` | `6.0` | 连通域像素平均“离红色轴的色相距离”，0=正红、90=青；滤橙色队友/HUD |
| `morph_open` / `morph_close` | `0` | 形态学核大小；`0` 关闭，常用 `3` |
| `preview_margin` | `160` | `--calibrate` 在 ROI 外多抓多少像素 |

调参建议：漏检先看 `--dump-crops` 里的小图，再降 `s_min`/`v_min` 或放宽 `max_mean_hue_distance`；误检先收紧 `min_mean_saturation`/`min_mean_value`、缩小 `max_area`、收窄 `max_fill_ratio`。红点在 HDR 或色盲模式下颜色变了，就改 `hsv_ranges`（色盲黄色约 H 25-35，紫色约 H 130-150）。

### 5) 实拍验证（`captures/rt`）

10 张 376x364 实拍图（frame_0001..0010.png，5 组近似重复画面），每张有 **7 个真红点**：

`(135,94)`、`(155,164)`（被烟雾遮掉一半，面积只剩 ~80）、`(204,222)`、`(99,270)`、`(114,273)`、`(253,283)`、`(176,322)`。

同一批图里的误检来源：地图棕色边缘 RGB≈(143,62,29)、橙色队友图标 RGB≈(255,104,6)、橙色方块图标 RGB≈(217,99,54)、文字/HUD。参数演进与命中数：

| 参数阶段 | 命中（10 帧合计） | 误检 |
|---|---|---|
| 旧默认（H≤12、S≥160、V≥140、面积 6-600） | 70/70 | 85（每帧 4-13） |
| 只收紧像素阈值（H≤8、S≥190、V≥180） | 70/70 | 10（每帧 1，橙色方块图标的 H=8 边缘） |
| + 面积 60..400 | 70/70 | 0 |
| + 长宽比≤2.0、圆度 0.40..0.85 | 70/70 | 0 |
| + 平均 S/V≥220、离红轴≤6（最终默认） | 70/70 | 0 |

## 测试

```powershell
python -m unittest discover -s tests -v
```

10 个测试：合成图测面积/长宽比/圆度/配置校验/全屏矩形判断/auto 后端分支/小图拼图；另外直接用实拍裁图 `tests/fixtures/rt_frame_0006_radar.png`（376x260，约 33 KB）回归 7 个真红点，并单独断言橙色队友、橙色方块图标、棕色边框三块裁图都检出 0 个。测试不抓屏、不联网。

## 运行（规划）

```
python main.py --config config.json
```

首次运行会询问 CS2 安装路径，并保存在 `config.json`。这是 M5 的内容，当前还没实现。

## 许可

[GPL-3.0](LICENSE)（GitHub 标准许可证）。可以自由使用、修改、再分发，但派生作品必须也以 GPL-3.0 开源，并保留版权与许可声明；软件按现状提供，不担保、不担责。

## 免责（用之前请先读完）

- 本项目**只读屏幕、不注入游戏、不读游戏内存、不模拟任何输入、不联网**，但它仍然是一个运行在游戏旁边的第三方程序。
- **是否会被 VAC / 反作弊判定为违规，作者没有实测过，也无法保证。** 不要以为“只截图就一定安全”：反作弊条款的解释权和判定权在游戏与平台方，不在本项目。
- 使用前请自行确认风险：**一旦账号被限制、封禁或产生其它后果，作者不承担任何责任**，也不提供申诉协助。
- 只在你自己拥有/有权使用的账号与电脑上、按当地法律与游戏服务条款允许的范围内使用。
- 项目按现状提供（AS IS），不附带任何明示或暗示的担保，包括可用性与特定用途适用性。
