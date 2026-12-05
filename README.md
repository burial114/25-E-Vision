# 25-e-vision — 2025 电赛 E 题《简易自行瞄准装置》MaixCAM2 视觉端

> 运行平台：**Sipeed MaixCAM2（AX630C / `aarch64`）**  
> 核心技术栈：**硬件 ISP/VO + OpenCV ARM64 NEON SIMD + MaixPy C++ LUT/RLE + 纯 Python `memoryview` 零调度采样**  
> 性能表现：端到端核心视觉算法实测 **`14.97 ms/帧`**（理论算力上限约 **`66.8 FPS`**，相机按 **`60 FPS`** @ `320×240` 闭环运行），支持 A4 黑框靶纸抗反光/抗阴影识别、蓝紫光激光光斑闭环、半径 `6 cm` 透视圆周胡萝卜牵引跟踪、红色靶心检测、触摸屏任务切换与 `UART2` 主控通信。

---

## 1. 开发环境配置（推荐 VS Code + Conda `cv` 环境）

强烈建议在 **VS Code** 中配置好 Python 开发环境（安装 **Python** 与 **Pylance** 扩展）进行代码编写、类型补全和 Git 版本管理，再通过 **MaixVision** 在线调试或打包为 MaixCAM2 脱机桌面 App（`app.yaml`）运行。

> **说明**：PC 端安装的 `MaixPy` 包主要用于 VS Code 内的 API 语法补全与静态检查；实际视觉推理、硬件 ISP/VO 与 `UART2` 通信在 **MaixCAM2 板端运行时** 上执行。

### 1.1 本机已就绪的 `cv` 环境信息

项目 [`.vscode/settings.json`](file:///D:/VSCODE/32/25-e-Gimbal/25-e-vision/.vscode/settings.json) 已默认将环境管理器与包管理器设置为 Conda（`ms-python.python:conda`）。本机已检测到名为 **`cv`** 的 Conda 环境，关键依赖如下：

| 项目 | 实测版本 / 路径 | 说明 |
| :--- | :--- | :--- |
| **Conda 环境路径** | `E:\Miniconda3\envs\cv` | Python 解释器：`E:\Miniconda3\envs\cv\python.exe` |
| **Python** | `3.11.17` | 推荐开发版本 |
| **MaixPy** | `4.12.1` | Sipeed MaixPy Python SDK（`maix` 模块补全与接口定义） |
| **opencv-contrib-python** | `5.1.0.95` | OpenCV Python 绑定（PC 端代码补全与本地算法原型验证） |
| **numpy** | `2.4.6` | 矩阵与透视变换运算 |
| **pyserial** | `3.5` | 可选，用于 PC 端串口联调测试 |
| **pillow / matplotlib** | `13.0.0` / `3.11.2` | 可选，用于本地图像读取与可视化调试 |

### 1.2 VS Code 快速切换步骤

#### 方式 A：直接选用本机已有 `cv` 环境
1. 在 VS Code 中打开项目目录 `D:\VSCODE\32\25-e-Gimbal\25-e-vision`。
2. 按快捷键 `Ctrl + Shift + P`，输入并选择 **`Python: Select Interpreter`**。
3. 在列表中选择 Conda 环境 **`cv`**（`E:\Miniconda3\envs\cv\python.exe`）。

#### 方式 B：在新电脑从零复现环境
```powershell
conda create -n cv python=3.11 -y
conda activate cv
pip install MaixPy opencv-contrib-python numpy pyserial
```

### 1.3 板端调试与脱机 App 部署

1. **在线调试**：使用 MaixVision 连接 MaixCAM2，打开并运行 [`main.py`](file:///D:/VSCODE/32/25-e-Gimbal/25-e-vision/main.py)。  
   > 注意：连接 MaixVision 开启图传时，后台 `maixvision_server` 会额外执行软件 JPEG 编码与回传，表观显示 FPS 会低于脱机满血帧率。
2. **脱机 App 部署（推荐上车/比赛使用）**：按 [`app.yaml`](file:///D:/VSCODE/32/25-e-Gimbal/25-e-vision/app.yaml) 清单将 `app.yaml`、`main.py`、`icon.png` 打包部署到板载应用目录（如 `/maixapp/apps/aim_25e/`）：
   - 启动时先显示 `"25E Aiming Loading..."` 加载提示屏，随后进入主循环。
   - 支持点击屏幕底部 **`EXIT`** 触控按钮，或按下 MaixCAM2 物理按键（`key.Key` 回调触发 `app.set_exit_flag(True)`）安全退出并返回系统桌面 Launcher。

---

## 2. 项目整体框架与模块说明

### 2.1 目录结构

| 文件 | 追踪状态 | 作用说明 |
| :--- | :---: | :--- |
| [`main.py`](file:///D:/VSCODE/32/25-e-Gimbal/25-e-vision/main.py) | Git 追踪 | **主力生产程序**：快慢双路抗反光/抗阴影 A4 黑框识别、5 种任务模式（`0x00`~`0x04`）、蓝紫光斑闭环、`0x03` 透视画圆（EMA 在线偏置兜底 + 胡萝卜牵引）、触控按钮与物理按键退出、`UART2` 协议通信 |
| [`app.yaml`](file:///D:/VSCODE/32/25-e-Gimbal/25-e-vision/app.yaml) | Git 追踪 | MaixCAM 桌面 App 清单配置（`id: aim_25e`、`name[zh]: 25E自动瞄准`、`version: 1.0.0`，打包 `app.yaml`、`main.py`、`icon.png`） |
| [`icon.png`](file:///D:/VSCODE/32/25-e-Gimbal/25-e-vision/icon.png) | Git 追踪 | 桌面应用图标 |
| [`simple_main.py`](file:///D:/VSCODE/32/25-e-Gimbal/25-e-vision/simple_main.py) | `.gitignore` 忽略 | **轻量高帧率精简版**：单路 OpenCV NEON 边缘黑框检测 + MaixPy 原生 ROI `find_blobs` 激光与红色靶心检测，省去路 B 兜底与 `0x03` 胡萝卜牵引，适合性能对照测试 |
| [`Mymain.py`](file:///D:/VSCODE/32/25-e-Gimbal/25-e-vision/Mymain.py) | `.gitignore` 忽略 | 早期混合检测原型与练习草稿（未完善闭环主循环） |
| [`.vscode/settings.json`](file:///D:/VSCODE/32/25-e-Gimbal/25-e-vision/.vscode/settings.json) | Git 追踪 | VS Code 默认 Python/Conda 环境管理配置 |
| [`.gitignore`](file:///D:/VSCODE/32/25-e-Gimbal/25-e-vision/.gitignore) | Git 追踪 | 忽略 `.vscode`、`__pycache__`、`Mymain.py`、`simple_main.py` |

### 2.2 主循环运行流程（`main.py`）

```mermaid
flowchart TD
    A["硬件初始化: VO先显Loading -> ISP相机320x240@60fps -> 触摸/物理按键 -> UART2(B0/B1) -> GPIO B3补光灯"] --> B["可选上电自检: UART_SELFTEST=True 发送 (0,0,flag)"]
    B --> C["主循环: cam.read() 硬件DMA取帧"]
    C --> D["1. 触摸边沿检测 PREV / EXIT / NEXT + 物理按键退回桌面"]
    D --> E["2. receive_cmd() 解析 UART2 3字节指令帧 0xB3 <cmd> 0x5B"]
    E --> F{"3. 按 TASKS 分发任务 flag"}
    F -->|0x00 Idle| T0["熄灭补光灯 + 每100ms发送待机心跳 (0,0,0x00)"]
    F -->|0x01 AimRect| T1["快慢双路识别A4黑框 -> 3帧平滑对角线靶心 -> 发准星误差"]
    F -->|0x02 LaserLoop| T2["识别黑框靶心 + 靶内蓝紫光斑 -> 光斑闭环(丢光斑降级准星开环)"]
    F -->|0x03 Circle6cm| T3["透视投影6cm圆 + 绘制前抓光斑 -> EMA偏置兜底 + 胡萝卜牵引步进"]
    F -->|0x04 RedDot| T4["黑框内缩75%掩膜 + HSV双区间提取红靶心 -> 3帧平滑发误差"]
    T0 --> G["4. draw_ui_overlay() MaixPy原地绘制状态/FPS/准星/触控按钮"]
    T1 --> G
    T2 --> G
    T3 --> G
    T4 --> G
    G --> H["disp.show(img) 硬件VO直推屏幕"]
    H --> C
```

### 2.3 `UART2` 通信协议

* **硬件接口**：**仅使用 `UART2`**（MaixCAM2 左侧 2.54mm 排针 `B0` / `B1`，丝印 `U2T` / `U2R`，设备 `/dev/ttyS2`，波特率 `115200`）。
  > 切勿使用 `UART0`（`/dev/ttyS0`，`A28`/`A29`），该串口为系统终端与日志输出口。
* **接收指令帧（主控 STM32/MSPM0 → MaixCAM2，3 字节）**：
  ```text
  0xB3  <cmd>  0x5B
  ```
  `receive_cmd()` 使用全局累积缓冲 `rx_buf`（上限裁剪 128 字节防止堆积），连续扫描全部完整 3 字节帧并取最新有效 `cmd`，同时保留末尾不足 3 字节的潜在半包。
* **发送误差帧（MaixCAM2 → 主控，7 字节）**：
  ```text
  0xB3  <err_x高8位>  <err_x低8位>  <err_y高8位>  <err_y低8位>  <task_flag>  0x5B
  ```
  * `err_x`、`err_y` 为有符号 16 位整数（大端序，限幅 `[-32768, 32767]`）。
  * 开环误差定义为 `err = SET_CENTER - target`（目标在准星右/下方时误差为负，在左/上方时为正）；闭环模式下为 `laser - target`。
  * 备注：`main.py` 函数签名为 `send_error(err_x, err_y, task_flag=0x01)`，精简版 `simple_main.py` 为 `send_error(task_flag, err_x, err_y)`，二者实际发出的 7 字节串口帧格式完全一致。

### 2.4 五种任务模式说明

可通过串口指令 `0x00`~`0x04` 或触摸屏底部 **`PREV` / `NEXT`** 按钮切换任务（仅当任务号真正变化时清空跨帧状态字典 `task_state`）：

| `task_flag` | 模式名 | 核心逻辑与控制策略 |
| :---: | :--- | :--- |
| **`0x00`** | `Idle` | **空闲与准星校准**：熄灭补光灯（`GPIO B3`），仅显示画面、蓝色准星十字与 UI；每 `100 ms` 发送一次 `(0, 0, 0x00)` 心跳帧通知主控待机不搜靶。 |
| **`0x01`** | `AimRect` | **基础瞄准（A4 黑框靶心）**：识别 A4 靶纸黑框四顶点，计算对角线透视交点作为靶心，经 `smooth_point(window=3)` 平滑后向主控发送 `(SET_CENTER - center)`。 |
| **`0x02`** | `LaserLoop` | **闭环瞄准（靶心 + 激光光斑）**：识别黑框靶心 `(tx, ty)` 后，在靶纸四边形内部用 `detect_laser_spot()` 搜索蓝紫光斑 `(lx, ly)`；命中时发闭环误差 `(lx - tx, ly - ty)`，未检出光斑时平滑降级为 `(SET_CENTER - tx, SET_CENTER - ty)`。 |
| **`0x03`** | `Circle6cm` | **发挥画圆（半径 6 cm 透视圆周跟踪）**：基于黑框四顶点解算单应矩阵 `H`，自动判断 A4 横/竖放并将物理圆映射为画面椭圆轨迹（绘制黄色参考圆 + 橙色目标点）。**先在原图抓激光斑再画叠加图形**；结合 **EMA 在线偏置兜底**（连续丢光斑 `<= 6` 帧时用 `SET_CENTER + laser_offset` 续接）与 **胡萝卜牵引步进**（`hypot(err_x, err_y) <= 12.0 px` 时才推进 `theta += 3.0°`，防止云台滞后导致画圆缩水）。 |
| **`0x04`** | `RedDot` | **红色靶心识别**：先定位黑框并将多边形内缩 `75%` 构造 ROI 掩膜（避开黑框与环境红色杂物），再提取最大红色连通域质心并作 3 帧滑动平滑（`main.py` 采用 OpenCV 双区间 HSV 掩膜 + 图像矩；`simple_main.py` 采用 MaixPy ROI `find_blobs` LAB）。 |

### 2.5 A4 黑框快慢双路抗反光/抗阴影识别（`detect_target_rect`）

为同时兼顾 **60 FPS 高帧率** 与 **强反光断边 / 墙面阴影干扰下的高鲁棒性**，`main.py` 采用快慢双路级联漏斗架构：

1. **路 A（快速主通道，约 `3.4 ~ 3.9 ms`）**：
   * `cv2.GaussianBlur(5×5)` → `cv2.Canny(50, 150)` → `cv2.dilate(3×3, 1)` → `cv2.findContours(RETR_LIST)`。
   * `_extract_quad_from_contour()` 进行面积（`800 ~ 65000`）、周长（`>= 80`）、`approxPolyDP` 多边形拟合；遇到强反光缺口未成 4 顶点时自动用 `cv2.convexHull` 凸包拉直补回；随后检查最小边长（`>= 15 px`）、长宽比（`1.05 ~ 2.15`）、对边比例（`<= 1.6`）和内角余弦（`_max_abs_cos < 0.45`，约 `63° ~ 117°`）。
   * 对膨胀粗边产生的内外壁 Twin 轮廓进行中心与面积比去重，送入 `_select_best_quad()`；命中即直接返回，完全跳过路 B。
2. **路 B（抗阴影兜底回退，约 `9.8 ms`）**：
   * 仅当路 A 未命中任何合格靶框时才触发，并直接复用路 A 的 `blur_cv`。
   * `cv2.adaptiveThreshold(block=31, C=10)` → `MORPH_CLOSE(5×5 椭圆核)` 桥接反光断边 → `MORPH_OPEN(3×3)` → `cv2.findContours(RETR_TREE)` 构建父子轮廓树，识别黑胶带内外同心双框（中心距 `< 0.12 * min_edge` 且面积比在 `0.40 ~ 0.88`，满足给予 `+45.0` 优先级加分）。
3. **统一环带与 4 边独立抗阴影打分（`_quad_ring_and_edge_stats`）**：
   * 使用 `memoryview(gray_cv).cast("B")` 纯 Python 零调度采样：内部 `5×5` 网格采样白纸核心（内缩 `55%`），并在 `0.92 / 1.00 / 1.08` 三档环带中自动锁定中位数最黑的一档，统计 4 条边中段（`18% ~ 82%`）独立黑边数。
   * 淘汰条件：`border_med > 95`、对比度 `interior_med - border_med < 45`、对比度比 `< 1.65`、白纸标准差 `interior_std > 38` 或真黑边数 `dark_edges < 3`（容忍 1 条边严重反光发白，同时拦截只有单边黑影的墙面误检）。
   * 若传入 `last_center` 且距上一帧中心 `< 25 px`，额外加 `+20.0` 分防多框跳变。

### 2.6 `main.py` 核心可调参数速查

| 参数名 | 默认值 | 说明与调参建议 |
| :--- | :--- | :--- |
| `IMG_W`, `IMG_H` | `320`, `240` | 图像分辨率，直接影响帧率与远距像素尺寸 |
| `OFFSET_X`, `OFFSET_Y` | `0`, `0` | 准星像素偏置；当摄像头光轴与激光束不重合时，在 `0x00` 模式下实测校准 |
| `TARGET_W_CM`, `TARGET_H_CM` | `26.1`, `17.4` | A4 靶纸黑框物理尺寸（标准 A4 `29.7×21.0 cm` 扣除四周 `1.8 cm` 黑胶带）；若贴合外沿可改为 `29.7` / `21.0` |
| `CIRCLE_RADIUS_CM` | `6.0` | `0x03` 发挥题圆周轨迹物理半径（cm） |
| `CIRCLE_STEP_DEG` | `3.0` | `0x03` 胡萝卜牵引每次推进角度（度），越大画圆越快 |
| `CIRCLE_CARROT_TOL_PX` | `12.0` | `0x03` 胡萝卜牵引判定半径（px），光斑距目标点 `<=` 该值才推进 `theta` |
| `CIRCLE_OFFSET_ALPHA` | `0.25` | `0x03` 在线光斑-准星偏置 EMA 平滑系数（`0~1`） |
| `CIRCLE_OFFSET_MAX_PX` | `80.0` | `0x03` 在线偏置安全限幅（px），防止偶发反光拉偏兜底基准 |
| `CIRCLE_FALLBACK_MAX_LOST` | `6` | `0x03` 光斑短暂丢检时允许使用在线偏置继续平滑推进的最大连续帧数 |
| `UART_SELFTEST` | `True` | 上电后发送一帧 `(0, 0, flag)` 自检帧，联调确认后可设为 `False` |
| `_LASER_LAB_THRESHOLDS` | 3 组 LAB 阈值 | 分别匹配极亮过曝白芯（`L>=96`）、冰蓝光晕、深蓝/蓝紫光晕，去掉红光阈值防止误锁红色靶心 |

---

## 3. 硬件与软件加速函数说明（MaixCAM2 / AX630C 真机实测）

在 MaixCAM2（`AX630C` 双核 `aarch64` `1.2 GHz` / `320×240`）上，并非 `maix.image` 下的所有函数都带硬件加速。决定帧率上限的关键在于调用的 API 落在以下哪一层算力上（以下实测数据来自真机跑表基准）：

### 3.1 MaixCAM2 四层算力架构

```mermaid
flowchart LR
    L1["1. 专用硬件链路层 (零CPU占用)"] --> L2["2. ARM64 NEON SIMD 向量层 (OpenCV cv2)"]
    L2 --> L3["3. MaixCDK C++ LUT/RLE 快速层 (find_blobs 等)"]
    L3 --> L4["4. OpenMV 标量 imlib 慢速层 (掉帧重灾区)"]
```

1. **第 1 层 — 专用硬件链路（零 CPU 负荷 / 硬件协处理）**：
   * `camera.Camera(IMG_W, IMG_H, fps=60)` + `cam.read()`：**ISP 硬件缩放裁剪 + DMA 环形缓冲**直接出图，零 CPU 缩放拷贝开销。
   * `display.Display().show(img)`：**硬件 VO 显示控制图层**直推 MIPI/LCD 屏幕。
   * `maix.nn.YOLO11` 等（本项目预留扩展能力）：**AXera 硬件 NPU** 推理，实测 `640×480` `yolo11n.mud`（`dual_buff=False`）单次仅 `15.60 ms`（`64.1 FPS`）。
2. **第 2 层 — ARM64 NEON SIMD 向量指令层（板载 OpenCV `cv2`）**：
   * 板载 `cv2` 针对 `aarch64` 全面开启 **ARM64 NEON 128-bit SIMD**，单指令并行处理 8~16 个像素字节。灰度化、高斯模糊、Canny、形态学滤波、自适应阈值与 HSV 掩膜均跑在 NEON 上，比纯标量 C 快 **5~10 倍**。
3. **第 3 层 — MaixCDK C++ 查表（LUT）与游程（RLE）快速层**：
   * `image.image2cv(..., copy=False)`、`img.find_blobs(...)`、`img.get_statistics(...)`、以及 `img.draw_line()` / `draw_cross()` / `draw_string()` 直接操作共享内存缓冲，在局部 ROI 上延迟极低（`0.01 ~ 3.1 ms`）。
4. **第 4 层 — OpenMV 移植标量 `imlib` 慢速层（掉帧元凶）**：
   * `find_rects()`、`gaussian()` + `find_edges()`、`find_circles()` 等源自早期 STM32 OpenMV 的单核纯 C 标量逐像素循环，**无 NEON 加速**；在真实室内噪声纹理画面下耗时成倍暴涨。

### 3.2 本项目核心函数与真机 `320×240` 耗时红黑榜

| 类别 | API / 本项目调用位置 | 实测耗时 | 等效单算子上限 | 底层加速机制 | 结论 |
| :--- | :--- | :---: | :---: | :--- | :---: |
| **零拷贝桥接** | `image.image2cv(img, ensure_bgr=False, copy=False)` (`_to_gray_cv`) | **0.01 ms** | >70,000 FPS | 共享底层物理内存视图 | **强烈推荐** |
| **透视矩阵解算** | `cv2.getPerspectiveTransform` / `perspectiveTransform` (`project_circle_points`) | **< 0.2 ms** | >5,000 FPS | OpenCV C++ 矩阵解算 | **推荐** |
| **局部统计** | `img.get_statistics(roi=...).mean()` | **0.14 ms** | ~7,381 FPS | MaixPy C++ 局部直方图 | **推荐** |
| **标准 BGR 拷贝** | `image.image2cv(img, ensure_bgr=True, copy=True)` (`task_red_bullseye`) | **0.20 ms** | ~4,977 FPS | C++ 整图深拷贝并重排 BGR | 仅需独立 BGR 图时用 |
| **零调度字节直读** | `memoryview(gray_cv).cast("B")` + `math.hypot` + `sorted` (`_quad_ring_and_edge_stats`) | **< 0.2 ms** | — | 绕开 ARM64 Python 碎小 NumPy C-API 调度税（原耗时 `~50 ms`） | **极度推荐** |
| **原地矢量绘制** | `img.draw_line` / `draw_cross` / `draw_string` / `draw_rect` | **< 0.1 ms** | — | MaixPy C++ 在底层缓冲直接叠加 | **强烈推荐** |
| **NEON 灰度化** | `cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)` (`_to_gray_cv`) | **0.34 ms** | ~2,975 FPS | **ARM64 NEON SIMD** | **首选** |
| **激光/色块 ROI** | `img.find_blobs(_LASER_LAB_THRESHOLDS, roi=roi, x_stride=1, y_stride=1)` (`detect_laser_spot`) | **2.0 ~ 3.1 ms** | ~326 ~ 510 FPS | C++ **预编译 LAB LUT + RLE 游程**（局部 ROI 免全图拷贝） | **首选（不漏远小光斑）** |
| **黑框主路 A** | `cv2` `GaussianBlur(5×5)` + `Canny(50,150)` + `dilate(3×3)` + `findContours(RETR_LIST)` (`detect_target_rect`) | **3.36 ms**（干净） / **3.85 ms**（噪点） | **~260 FPS** | **ARM64 NEON SIMD** | **极度推荐（找矩形首选）** |
| **红色靶心 HSV** | `cv2.cvtColor(BGR2HSV)` + 双区间 `cv2.inRange` + `MORPH_OPEN` (`detect_red_bullseye`) | **4.26 ms** | ~235 FPS | **ARM64 NEON SIMD** | 推荐（或用 ROI `find_blobs`） |
| **黑框兜底路 B** | `cv2` `adaptiveThreshold(31,10)` + `Close(5×5)` + `Open(3×3)` + `RETR_TREE` (`detect_target_rect`) | **9.81 ms** | ~102 FPS | **ARM64 NEON SIMD** | **仅路 A 丢锁时兜底触发** |
| **黑榜 · 圆检测** | `img.find_circles(...)` | **25.48 ms** | ~39.3 FPS | OpenMV 标量霍夫圆 | **慎用**（改用轮廓或小 ROI） |
| **黑榜 · 标量边缘** | `img.copy().gaussian(2).find_edges(EDGE_CANNY).dilate(1)` | **37.31 ~ 40.50 ms** | **~24.7 FPS** | OpenMV 标量卷积 + Canny | **禁用**，改用 `cv2` 路 A |
| **黑榜 · 标量矩形** | `img.find_rects(threshold=10000)` | `8.12 ms`（纯色假图） / **63.11 ms**（实景噪点） | **~15.8 FPS** | OpenMV 标量四边拟合 | **禁用**，真机实景掉帧元凶 |

> **系统级优化收益**：通过将「MaixPy 标量矩形/边缘」替换为「OpenCV NEON 路 A + 仅丢锁触发路 B」，并将候选框循环内的碎小 `np.linalg.norm` / `np.median` / `np.std` 替换为 **`memoryview` + `math` + `sorted`**，单帧核心算法总耗时从 **`62.19 ms`（~16.1 FPS）** 降至 **`14.97 ms`（理论上限 ~66.8 FPS）**。

### 3.3 黄金混血加速范式

本项目全链路遵循的 MaixCAM2 黄金加速模式：

> **硬件 ISP 取图** → **`image2cv(..., copy=False)` 零拷贝借壳** → **OpenCV NEON 啃密集矩阵（滤波/Canny/轮廓）** → **`memoryview` + `math` 纯 Python 筛少量候选框** → **`find_blobs` 局部 ROI 抓激光斑** → **MaixPy 原生 `draw_*` 原地叠加** → **硬件 VO 直显**

### 3.4 七大真机实测避雷点

1. **禁用 `find_rects()` 与 MaixPy 标量 `gaussian() + find_edges()`**：在真实纹理与 CMOS 噪点下，标量枚举量暴涨导致帧率雪崩至 `15 FPS` 左右；务必使用 `cv2` NEON 管线。
2. **消除候选框循环内的“碎小 NumPy 调用税”**：NumPy 仅擅长整张大图批处理；在循环内频繁对 4 点或 25 点小数组调用 `np.linalg.norm` / `np.median` / `np.std` 会触发高达 `~50 ms/帧` 的 C-API 调度开销。改用 **`memoryview(gray).cast("B")`** + **`math.hypot`** + **`sorted`** 可将统计筛选压至 `< 0.2 ms`。
3. **`image.image2cv(..., copy=False)` 会静默忽略 `ensure_bgr=True`**：底层 C++ 实现在 `copy=False`（零拷贝）时强制保持原始 **RGB888** 字节序；误按 `BGR2GRAY` 或 `BGR2HSV` 处理会导致红蓝通道反转。零拷贝一律按 RGB 处理；需标准 BGR 图（如 `task_red_bullseye`）须显式传 `ensure_bgr=True, copy=True`（仅多花 `0.20 ms`）。
4. **`img.dilate()` / `erode()` 为二值计数原地膨胀**：直接对灰度图调用会让整图瞬间变全白 `255` 且覆盖原图；用于连接断边时请对二值 `Canny` 图调用 `cv2.dilate()`。
5. **`img.gaussian(2, True)` 的第二参数是 `unsharp`（反锐化），不是拷贝**：需要保留原图时必须写 `img.copy().gaussian(2)`，切勿顺手传 `True`。
6. **激光 `find_blobs` 白芯亮度阈值不可过宽**：室内灯光下 A4 白纸亮度约 `L ≈ 85~93`，若白芯阈值设为 `L >= 82` 会把整张白纸连成巨块拉偏光斑中心；本项目收紧至 `L ∈ [96, 100]`，配合 `1 <= pix <= 450` 上限、`cv2.pointPolygonTest` 靶纸内裁剪及 RGB 峰值评分。
7. **图传降帧误判与串口引脚防踩坑**：MaixVision 在线图传因软件 JPEG 编码会拉低表观 FPS，测试满血闭环帧率需打包为脱机桌面 App 运行；主板串口通信必须接左侧排针 **`B0 (U2T) / B1 (U2R)` -> `UART2`（`/dev/ttyS2`）**，避免与系统控制台 `UART0` 冲突。
