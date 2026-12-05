# ============================================================================
# 2025年全国大学生电子设计竞赛 E题《简易自行瞄准装置》MaixCAM 视觉端代码
# ----------------------------------------------------------------------------
# 硬件与通信说明:
#   - 仅使用 UART2 (MaixCAM2 左侧排针 B0/B1 = U2T/U2R, /dev/ttyS2, 115200) 与主控(STM32/MSPM0)通信
#     注意: MaixCAM2 的 UART0 (/dev/ttyS0, A28/A29) 是系统终端和日志串口，不要用于业务通信
#   - 协议帧格式:
#       接收指令(3字节): 0xB3 <cmd> 0x5B
#       发送误差(7字节): 0xB3 <err_x高8位> <err_x低8位> <err_y高8位> <err_y低8位> <task_flag> 0x5B
#         err_x, err_y 为有符号16位整数 (大端序), task_flag 为当前任务号 (0x00~0x04)
#         err_x = ref_x - target_x, err_y = ref_y - target_y
#         (目标在准星右/下方时 err_x < 0, err_y < 0; 在左/上方时 err > 0)
#
# 任务列表 (可通过 UART2 指令或屏幕 PREV/NEXT 按钮切换, EXIT 或物理按键退出回桌面):
#   0x00 : 空闲/准星校准 (只显示画面与准星，不发送误差)
#   0x01 : 基础瞄准 — 识别 A4 靶纸矩形黑框，对角线交点求透视靶心并发送误差
#   0x02 : 闭环瞄准 — 同时识别矩形黑框靶心与激光光斑，优先用光斑作闭环反馈
#   0x03 : 发挥画圆 — 透视投影半径 6cm 圆轨迹，蓝紫光斑闭环 + 在线偏置兜底 + 胡萝卜牵引步进
#   0x04 : 红色靶心 — 识别靶纸中心红色圆点标记(矩形框内优先ROI)
# ============================================================================

from maix import image, camera, display, uart, pinmap, time, touchscreen, gpio, app, err, key

IMG_W = 320
IMG_H = 240

# [硬件 VO 显示层] 直连 MIPI/LCD 显示控制图层输出，开机点击 App 后先显加载提示
disp = display.Display()
try:
    _boot_img = image.Image(IMG_W, IMG_H, bg=image.COLOR_BLACK)
    _boot_img.draw_string(52, 102, "25E Aiming Loading...", image.COLOR_GREEN, scale=1.2)
    disp.show(_boot_img)
    del _boot_img
except Exception:
    pass

import cv2
import numpy as np
import math


# ==================== 基础参数配置 ====================
# 准星偏置校准 (摄像头光轴与固定激光点不重合时，实测后修改此处)
OFFSET_X = 0
OFFSET_Y = 0
SET_CENTER = [IMG_W // 2 + OFFSET_X, IMG_H // 2 + OFFSET_Y]

# A4靶纸黑框内沿尺寸(cm): 标准A4为 29.7 x 21.0 cm, 扣除四周1.8cm黑胶带约 26.1 x 17.4 cm
# 若实测四顶点贴合黑框外沿，可改为 29.7 和 21.0
TARGET_W_CM = 26.1
TARGET_H_CM = 17.4
CIRCLE_RADIUS_CM = 6.0        # 发挥题要求沿半径 6cm 圆弧同步画圆
CIRCLE_STEP_DEG = 3.0         # 0x03 胡萝卜牵引每次步进角度(度)，越大画圆越快
CIRCLE_CARROT_TOL_PX = 12.0   # 0x03 胡萝卜牵引判定半径(px)：光斑距目标点 <= 该值才推进 theta，防圆缩水
CIRCLE_OFFSET_ALPHA = 0.25    # 0x03 在线光斑-准星偏置 EMA 平滑系数 (0~1)
CIRCLE_OFFSET_MAX_PX = 80.0   # 0x03 在线偏置安全限幅(px)，防偶发反光拉偏兜底基准
CIRCLE_FALLBACK_MAX_LOST = 6  # 0x03 光斑短暂丢检 <= 该帧数时允许用在线偏置继续平滑推进 theta

# UART2 协议常量 (MaixCAM2: B0/B1 = UART2, 左侧 2.54mm 排针丝印 U2T/U2R, 设备 /dev/ttyS2)
UART_DEVICE = "/dev/ttyS2"
UART_BAUD = 115200
FRAME_HEAD = 0xB3
FRAME_TAIL = 0x5B

# 上电自检: 启动时向主控发一帧误差(0,0)，用于确认串口链路是否打通；确认没问题后可改为 False
UART_SELFTEST = True


# ==================== 硬件初始化 ====================
# [硬件 ISP 加速] 传感器硬件缩放裁剪并经 DMA 环形缓冲直出 320x240 图像，零 CPU 缩放开销
cam = camera.Camera(IMG_W, IMG_H, fps=60)
ts = touchscreen.TouchScreen()

def _on_key(key_id, state):
    """MaixCAM2 物理按键按下即触发安全退出并返回系统桌面 Launcher。"""
    if state == key.State.KEY_PRESSED:
        app.set_exit_flag(True)

btn_key = None
try:
    btn_key = key.Key(_on_key)
except Exception as e:
    print("Key init skip:", e)

# MaixCAM2 引脚映射: B0 -> UART2_TX, B1 -> UART2_RX (左侧排针丝印 U2T/U2R)
# 必须和 UART_DEVICE="/dev/ttyS2" 保持一致，否则数据会从别的引脚发出去
serial = None
uart_ready = False
try:
    err.check_raise(pinmap.set_pin_function("B0", "UART2_TX"), "set B0 -> UART2_TX failed")
    err.check_raise(pinmap.set_pin_function("B1", "UART2_RX"), "set B1 -> UART2_RX failed")
    serial = uart.UART(UART_DEVICE, UART_BAUD)
    uart_ready = serial.is_open()
    print("UART:", UART_DEVICE, "baud:", UART_BAUD, "open:", uart_ready)
except Exception as e:
    print("UART2 init skip:", e)

# 补光灯初始化 (兼容不同板型引脚差异)
led = None
try:
    pinmap.set_pin_function("B3", "GPIOB3")
    led = gpio.GPIO("GPIOB3", gpio.Mode.OUT)
    led.value(0)
except Exception as e:
    print("GPIO B3 skip:", e)


# ==================== UART2 通信函数 ====================
rx_buf = bytearray()


def receive_cmd():
    """从 UART2 累积缓冲读取命令帧 (0xB3 <cmd> 0x5B)，返回最新有效 cmd 或 None。"""
    global rx_buf
    if serial is None:
        return None
    try:
        data = serial.read()
        if data:
            rx_buf.extend(data)
    except Exception:
        return None

    # 限制缓冲区最大长度，防止异常数据堆积
    if len(rx_buf) > 128:
        rx_buf = rx_buf[-64:]

    latest_cmd = None
    i = 0
    while i <= len(rx_buf) - 3:
        if rx_buf[i] == FRAME_HEAD and rx_buf[i + 2] == FRAME_TAIL:
            latest_cmd = rx_buf[i + 1]
            i += 3
        else:
            i += 1

    # 仅移除已扫描/已消费的前缀，保留末尾未满3字节的潜在半包
    if i > 0:
        del rx_buf[:i]

    return latest_cmd


def send_data(data):
    """通过 UART2 发送带帧头帧尾的数据帧。"""
    if serial is None:
        return
    frame = bytes([FRAME_HEAD] + list(data) + [FRAME_TAIL])
    try:
        n = serial.write(frame)
    except Exception as e:
        print("UART2 write exception:", e)
        return
    if n != len(frame):
        # write 返回实际写入长度，<0 表示错误码 (-err.Err)
        print(f"UART2 write failed: {n}/{len(frame)}")


def send_error(err_x, err_y, task_flag=0x01):
    """发送 X/Y 像素误差与任务号 (7字节: 0xB3 ex_hi ex_lo ey_hi ey_lo task_flag 0x5B)。"""
    ex = max(-32768, min(32767, int(round(err_x))))
    ey = max(-32768, min(32767, int(round(err_y))))
    send_data([
        (ex >> 8) & 0xFF, ex & 0xFF,
        (ey >> 8) & 0xFF, ey & 0xFF,
        task_flag & 0xFF,
    ])


# ==================== 核心视觉算法 ====================
_MORPH_KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
_KERNEL_CLOSE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
# 纯 Python 采样参数 (避免 ARM64 上小数组 NumPy 调度开销)
_SAMPLE_UV = (0.10, 0.30, 0.50, 0.70, 0.90)
_EDGE_TS = (0.18, 0.26, 0.34, 0.42, 0.50, 0.58, 0.66, 0.74, 0.82)
# 3 档环带中心缩放比例：外框内侧 / Canny 中心线 / 内框外侧
_RING_SCALES = (0.92, 1.00, 1.08)
# 蓝色激光 LAB 阈值: [L_min, L_max, A_min, A_max, B_min, B_max] (去掉红光阈值以防靶面红靶心误检)
_LASER_LAB_THRESHOLDS = [
    [96, 100, -15,  15,  -25,  12],  # 过曝极亮白芯/冰白芯 (L>=96避开普通白纸 L≈85~93)
    [72, 100, -25,  45, -128, -22],  # 亮冰蓝/青蓝光晕
    [30, 100, -15, 127, -128, -32],  # 深蓝(450nm)/蓝紫(405nm)强光晕
]


def _order_points_list(pts):
    """纯 Python 将 4 个顶点排成 [TL, TR, BR, BL] 浮点二元组列表，避免小数组 NumPy 开销。"""
    raw = pts.reshape(4, 2).tolist() if isinstance(pts, np.ndarray) else np.asarray(pts).reshape(4, 2).tolist()
    pts_f = [(float(p[0]), float(p[1])) for p in raw]
    tl = min(pts_f, key=lambda p: p[0] + p[1])
    br = max(pts_f, key=lambda p: p[0] + p[1])
    tr = min(pts_f, key=lambda p: p[1] - p[0])
    bl = max(pts_f, key=lambda p: p[1] - p[0])
    return [tl, tr, br, bl]


def order_points(pts):
    """将 4 个顶点排序为 [左上(TL), 右上(TR), 右下(BR), 左下(BL)]。"""
    return np.array(_order_points_list(pts), dtype=np.float32)


def line_intersection(p1, p2, p3, p4):
    """计算线段 p1-p2 与 p3-p4 的交点；平行/退化时回退为四点均值。"""
    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])
    x3, y3 = float(p3[0]), float(p3[1])
    x4, y4 = float(p4[0]), float(p4[1])

    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-6:
        return (x1 + x2 + x3 + x4) * 0.25, (y1 + y2 + y3 + y4) * 0.25

    det1 = x1 * y2 - y1 * x2
    det2 = x3 * y4 - y3 * x4
    px = (det1 * (x3 - x4) - (x1 - x2) * det2) / denom
    py = (det1 * (y3 - y4) - (y1 - y2) * det2) / denom
    return px, py


def _to_gray_cv(img_mp):
    """零拷贝取出底层图像并用 OpenCV NEON 转为 2D 灰度数组。"""
    # [零拷贝内存视图 ~0.01ms] 直接映射 Maix Image 底层物理内存，零像素拷贝 (copy=False 时会强制保持原色彩顺序)
    arr = image.image2cv(img_mp, ensure_bgr=False, copy=False)
    fmt = img_mp.format()
    if fmt == image.Format.FMT_GRAYSCALE:
        return arr[:, :, 0] if arr.ndim == 3 else arr
    # [ARM64 NEON 加速 ~0.34ms] OpenCV SIMD 向量指令整图灰度转换
    if fmt == image.Format.FMT_BGR888:
        return cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)


def _max_abs_cos(pts_list):
    """纯 Python 计算四边形四个内角余弦绝对值的最大值，正矩形为 0。"""
    max_cos = 0.0
    for i in range(4):
        px, py = pts_list[i]
        ax, ay = pts_list[(i - 1) & 3]
        bx, by = pts_list[(i + 1) & 3]
        v1x, v1y = ax - px, ay - py
        v2x, v2y = bx - px, by - py
        denom = math.hypot(v1x, v1y) * math.hypot(v2x, v2y)
        if denom < 1e-6:
            return 1.0
        c = abs((v1x * v2x + v1y * v2y) / denom)
        if c > max_cos:
            max_cos = c
    return max_cos


def _quad_ring_and_edge_stats(mv, w, h, pts_list):
    """
    纯 Python memoryview 采样白纸核心 + 3 档自适应环带 + 4 边独立中位数 (<0.2ms/quad):
      返回 (interior_med, interior_std, border_med, dark_edges, band_idx)。
    """
    p0, p1, p2, p3 = pts_list
    cx = (p0[0] + p1[0] + p2[0] + p3[0]) * 0.25
    cy = (p0[1] + p1[1] + p2[1] + p3[1]) * 0.25
    max_x, max_y = w - 1, h - 1

    # 1. 内部白纸核心: 5x5=25 点双线性网格采样 (收缩到 55%)
    i0x, i0y = cx + (p0[0] - cx) * 0.55, cy + (p0[1] - cy) * 0.55
    i1x, i1y = cx + (p1[0] - cx) * 0.55, cy + (p1[1] - cy) * 0.55
    i2x, i2y = cx + (p2[0] - cx) * 0.55, cy + (p2[1] - cy) * 0.55
    i3x, i3y = cx + (p3[0] - cx) * 0.55, cy + (p3[1] - cy) * 0.55
    in_vals = []
    for v in _SAMPLE_UV:
        iv = 1.0 - v
        for u in _SAMPLE_UV:
            iu = 1.0 - u
            px = iv * (iu * i0x + u * i1x) + v * (iu * i3x + u * i2x)
            py = iv * (iu * i0y + u * i1y) + v * (iu * i3y + u * i2y)
            xi = int(px + 0.5)
            yi = int(py + 0.5)
            if xi < 0: xi = 0
            elif xi > max_x: xi = max_x
            if yi < 0: yi = 0
            elif yi > max_y: yi = max_y
            in_vals.append(mv[yi * w + xi])

    interior_med = float(sorted(in_vals)[12])
    mean_v = sum(in_vals) * 0.04
    interior_std = math.sqrt(sum((v - mean_v) * (v - mean_v) for v in in_vals) * 0.04)

    # 2. 预计算 4 边中段 (18%~82%) 相对于中心 (cx, cy) 的偏移向量
    edge_offsets = []
    for i in range(4):
        ax, ay = pts_list[i]
        bx, by = pts_list[(i + 1) & 3]
        dx_ab, dy_ab = bx - ax, by - ay
        edge_offsets.append([(ax + dx_ab * t - cx, ay + dy_ab * t - cy) for t in _EDGE_TS])

    # 3. 比较 3 档缩放环带 (0.92 / 1.00 / 1.08)，选 median 最黑一档
    best_idx = 0
    best_border_med = 255.0
    best_rows = None
    for idx, s in enumerate(_RING_SCALES):
        rows = []
        all_36 = []
        for off in edge_offsets:
            row = []
            for ox, oy in off:
                xi = int(cx + ox * s + 0.5)
                yi = int(cy + oy * s + 0.5)
                if xi < 0: xi = 0
                elif xi > max_x: xi = max_x
                if yi < 0: yi = 0
                elif yi > max_y: yi = max_y
                val = mv[yi * w + xi]
                row.append(val)
                all_36.append(val)
            rows.append(row)
        med = float(sorted(all_36)[18])
        if best_rows is None or med < best_border_med:
            best_border_med = med
            best_rows = rows
            best_idx = idx

    # 4. 统计最黑档下至少有几条独立真黑边 (9 点/边取中位数 [4])
    dark_edges = 0
    for row in best_rows:
        e_med = float(sorted(row)[4])
        if e_med <= 105.0 and (interior_med - e_med) >= 40.0:
            dark_edges += 1

    return interior_med, interior_std, best_border_med, dark_edges, best_idx


def _extract_quad_from_contour(cnt, min_area=800, max_area=65000, try_hull=True):
    """
    纯 Python 几何筛选提取有序 4 顶点元组列表；遇到反光缺口未成 4 顶点且开启 try_hull 时用凸包补回。
    """
    raw_area = cv2.contourArea(cnt)
    if raw_area < min_area * 0.5 or raw_area > max_area:
        return None, 0.0
    peri = cv2.arcLength(cnt, True)
    if peri < 80:
        return None, 0.0

    approx = cv2.approxPolyDP(cnt, 0.025 * peri, True)
    if (len(approx) != 4 or not cv2.isContourConvex(approx)) and try_hull:
        hull = cv2.convexHull(cnt)
        hull_peri = cv2.arcLength(hull, True)
        if hull_peri >= 80:
            approx = cv2.approxPolyDP(hull, 0.025 * hull_peri, True)

    if len(approx) != 4 or not cv2.isContourConvex(approx):
        return None, 0.0

    pts = _order_points_list(approx)
    p0, p1, p2, p3 = pts
    # 鞋带公式算面积 (免去重复构造 np.array 调 cv2.contourArea)
    area = 0.5 * abs(
        (p0[0] * p1[1] - p1[0] * p0[1]) +
        (p1[0] * p2[1] - p2[0] * p1[1]) +
        (p2[0] * p3[1] - p3[0] * p2[1]) +
        (p3[0] * p0[1] - p0[0] * p3[1])
    )
    if area < min_area or area > max_area:
        return None, 0.0

    e0 = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    e1 = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
    e2 = math.hypot(p3[0] - p2[0], p3[1] - p2[1])
    e3 = math.hypot(p0[0] - p3[0], p0[1] - p3[1])
    min_edge = min(e0, e1, e2, e3)
    max_edge = max(e0, e1, e2, e3)
    if min_edge < 15.0 or not (1.05 <= max_edge / min_edge <= 2.15):
        return None, 0.0
    if max(e0, e2) / max(1.0, min(e0, e2)) > 1.6:
        return None, 0.0
    if max(e1, e3) / max(1.0, min(e1, e3)) > 1.6:
        return None, 0.0
    if _max_abs_cos(pts) >= 0.45:
        return None, 0.0

    return pts, area


def _select_best_quad(gray_cv, raw_candidates, last_center=None):
    """用 memoryview 零拷贝批量筛选并选出最高分靶框，仅对胜出框转回 float32 ndarray。"""
    if not raw_candidates:
        return None
    if not gray_cv.flags["C_CONTIGUOUS"]:
        gray_cv = np.ascontiguousarray(gray_cv)
    # [零调度开销字节直读 <0.2ms] 绕开 ARM64 小数组 NumPy C-API 约 50ms 调度瓶颈
    mv = memoryview(gray_cv).cast("B")
    h, w = gray_cv.shape[:2]

    best_score = -1e9
    best_result = None
    for pts, area, has_double_ring in raw_candidates:
        interior_med, interior_std, border_med, dark_edges, band_idx = _quad_ring_and_edge_stats(
            mv, w, h, pts
        )
        contrast = interior_med - border_med

        if border_med > 95.0:
            continue
        if contrast < 45.0 or interior_med / max(border_med, 1.0) < 1.65:
            continue
        if interior_std > 38.0 or dark_edges < 3:
            continue

        cx, cy = line_intersection(pts[0], pts[2], pts[1], pts[3])
        score = contrast * 2.0 + math.sqrt(area) - interior_std * 0.8
        if band_idx == 2:
            score += 35.0
        if has_double_ring:
            score += 45.0
        if last_center is not None and math.hypot(cx - last_center[0], cy - last_center[1]) < 25.0:
            score += 20.0

        if score > best_score:
            best_score = score
            best_result = (np.array(pts, dtype=np.float32), (int(round(cx)), int(round(cy))))
    return best_result


def detect_target_rect(img_mp, last_center=None, min_area=800, max_area=65000):
    """
    OpenCV ARM64 NEON + 纯 Python memoryview 联合识别 A4 黑框 (快慢双路 + 反阴影):
      1. 路 A (快速主通道): OpenCV NEON Canny+膨胀 + 轮廓去重 + 纯 Python memoryview 环带筛选
      2. 路 B (兜底回退): 仅路 A 丢锁时才跑自适应阈值闭运算 + RETR_TREE 同心双框
    """
    gray_cv = _to_gray_cv(img_mp)

    # --- 路 A (快速主通道) ---
    # [ARM64 NEON 加速 ~3.4~3.9ms] OpenCV SIMD 向量化滤波+边缘+膨胀+轮廓提取 (替代约 40~63ms 的 MaixPy 标量 gaussian/find_edges/find_rects)
    blur_cv = cv2.GaussianBlur(gray_cv, (5, 5), 0)                        # 5x5高斯降噪，减少假边缘
    edges_cv = cv2.Canny(blur_cv, 50, 150)                                  # 双阈值(50/150)提取强边缘
    edges_cv = cv2.dilate(edges_cv, _MORPH_KERNEL, iterations=1)            # 膨胀1像素，弥合轻微断边

    contours_a, _ = cv2.findContours(edges_cv, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)  # RETR_LIST 提取全部轮廓(不建层级更快)
    raw_a = []
    seen_a = []
    for cnt in contours_a:
        pts, area = _extract_quad_from_contour(cnt, min_area, max_area, try_hull=True)  # 提取有序凸四边形，反光缺口时用凸包补回
        if pts is None:
            continue
        mx = (pts[0][0] + pts[1][0] + pts[2][0] + pts[3][0]) * 0.25
        my = (pts[0][1] + pts[1][1] + pts[2][1] + pts[3][1]) * 0.25
        # 跳过同一条膨胀边线内外壁产生的重复 Twin 轮廓
        if any(abs(mx - sx) < 5.0 and abs(my - sy) < 5.0 and 0.88 <= area / sa <= 1.14 for sx, sy, sa in seen_a):  # 去重: 跳过同一膨胀边线内外壁产生的重复轮廓
            continue
        seen_a.append((mx, my, area))
        raw_a.append((pts, area, False))

    fast_hit = _select_best_quad(gray_cv, raw_a, last_center)               # 环带黑白对比度+4边独立校验，命中直接返回省去路B
    if fast_hit is not None:
        return fast_hit

    # --- 路 B (兜底回退): 复用 blur_cv ---
    # [ARM64 NEON 加速 ~9.8ms] 仅路 A 丢锁时启用局部自适应阈值与开闭运算兜底
    mask_b = cv2.adaptiveThreshold(                                         # 局部自适应阈值(块31/偏置10)，抗不均匀阴影与逆光
        blur_cv, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 10
    )
    mask_b = cv2.morphologyEx(mask_b, cv2.MORPH_CLOSE, _KERNEL_CLOSE)       # 闭运算(5x5椭圆核)缝合强反光导致的黑边断裂
    mask_b = cv2.morphologyEx(mask_b, cv2.MORPH_OPEN, _MORPH_KERNEL)        # 开运算(3x3)去除孤立毛刺噪点

    contours_b, hierarchy = cv2.findContours(mask_b, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)  # RETR_TREE 建立父子轮廓树，用于识别黑胶带内外同心双框
    raw_b = []
    if hierarchy is not None:
        hier = hierarchy[0]
        for idx, cnt in enumerate(contours_b):
            pts, area = _extract_quad_from_contour(cnt, min_area, max_area, try_hull=True)
            if pts is None:
                continue
            has_double_ring = False
            parent_idx = int(hier[idx][3])                                  # hier[idx][3] 为父轮廓索引(-1表示无父轮廓)
            if parent_idx >= 0:
                p_pts, p_area = _extract_quad_from_contour(
                    contours_b[parent_idx], min_area, max_area * 1.8, try_hull=True
                )
                if p_pts is not None:
                    px = (p_pts[0][0] + p_pts[1][0] + p_pts[2][0] + p_pts[3][0]) * 0.25
                    py = (p_pts[0][1] + p_pts[1][1] + p_pts[2][1] + p_pts[3][1]) * 0.25
                    cx_c = (pts[0][0] + pts[1][0] + pts[2][0] + pts[3][0]) * 0.25
                    cy_c = (pts[0][1] + pts[1][1] + pts[2][1] + pts[3][1]) * 0.25
                    dist = math.hypot(px - cx_c, py - cy_c)
                    min_edge_c = min(
                        math.hypot(pts[(k + 1) & 3][0] - pts[k][0], pts[(k + 1) & 3][1] - pts[k][1])
                        for k in range(4)
                    )
                    area_ratio = area / max(p_area, 1.0)                    # 内外双框共心且面积比在0.40~0.88之间，判定为真黑胶带双环
                    if dist < 0.12 * min_edge_c and 0.40 <= area_ratio <= 0.88:
                        has_double_ring = True
            raw_b.append((pts, area, has_double_ring))

    fallback_hit = _select_best_quad(gray_cv, raw_b, last_center)
    return fallback_hit if fallback_hit is not None else (None, None)


def detect_laser_spot(img_mp, rect_pts=None):
    """
    MaixPy 硬件/C++ 加速检测蓝色/蓝紫光激光高亮点:
      - 优先限定在靶纸外接 ROI 内执行 find_blobs，再用 pointPolygonTest 精确裁剪斜四边形内区域
      - 返回 (lx, ly) 或 None
    """
    w_img, h_img = img_mp.width(), img_mp.height()
    roi = []
    poly_pts = None
    if rect_pts is not None:
        poly_pts = np.asarray(rect_pts, dtype=np.float32).reshape(-1, 2) #  将矩形点(rect_pts)转换为NumPy数组，并指定数据类型为32位浮点数         然后将其重塑为N×2的二维数组，其中N是点的数量，2代表x和y坐标
        x0 = max(0, int(math.floor(float(poly_pts[:, 0].min()))) - 2)       # 计算靶框外接矩形 ROI 并外扩2px、钳位到图像边界
        y0 = max(0, int(math.floor(float(poly_pts[:, 1].min()))) - 2)
        x1 = min(w_img, int(math.ceil(float(poly_pts[:, 0].max()))) + 2)
        y1 = min(h_img, int(math.ceil(float(poly_pts[:, 1].max()))) + 2)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return None
        roi = [x0, y0, x1 - x0, y1 - y0]

    # [MaixPy C++ 查表+游程加速 ~2.0~3.1ms] 预编译 LAB LUT + RLE 连通域扫描，局部 ROI 免整图拷贝
    # x_stride/y_stride=1 + pixels_threshold=1 防止漏掉远距离小尺寸激光点
    blobs = img_mp.find_blobs(
        _LASER_LAB_THRESHOLDS,
        roi=roi,
        x_stride=1,
        y_stride=1,
        area_threshold=1,
        pixels_threshold=1,
        merge=True,                                                         # 合并间距<=3px的相邻色块(把白芯与外圈蓝晕融成一体)
        margin=3,
    )
    if not blobs:
        return None

    best_spot = None
    best_score = -1.0
    for b in blobs:
        pix = b.pixels()
        if pix < 1 or pix > 450:                                            # 上限450px: 剔除过曝大片反光或误连的白纸区域
            continue
        lx, ly = int(b.cx()), int(b.cy())
        if not (0 <= lx < w_img and 0 <= ly < h_img):
            continue
        if poly_pts is not None and cv2.pointPolygonTest(poly_pts, (float(lx), float(ly)), False) < 0:  # 精确判断质心是否在倾斜靶纸四边形内部(<0为框外)
            continue

        px = img_mp.get_pixel(lx, ly, rgbtuple=True)                        # 取中心点RGB值用于亮度与蓝度校验评分
        if len(px) < 3:
            continue
        r, g, b_val = int(px[0]), int(px[1]), int(px[2])
        peak = float(max(r, g, b_val))
        has_blue_halo = (b.code() & 0b110) != 0                             # bit1/bit2 命中说明色块带有冰蓝/深蓝光晕
        if not has_blue_halo:
            if pix > 36 or (r - b_val) > 8 or peak < 238:                   # 无蓝晕仅有白芯时，剔除偏暖或大片灯光反光
                continue

        score = (                                                           # 评分: 亮度峰值 + 含蓝晕加分 + 偏蓝净值 - 面积过大扣分
            peak
            + (80.0 if has_blue_halo else 0.0)
            + max(0, b_val - r) * 0.8
            + max(0, b_val - g) * 0.3
            - pix * 0.15
        )
        if score > best_score:
            best_score = score
            best_spot = (lx, ly)

    return best_spot


def detect_red_bullseye(img_bgr, rect_pts=None):
    """检测靶心红色标记，返回 (rx, ry) 或 None。"""
    # [ARM64 NEON 加速 ~4.3ms] OpenCV SIMD 色彩空间转换与双区间 HSV 阈值掩膜
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    mask1 = cv2.inRange(hsv, np.array([0, 90, 50]), np.array([14, 255, 255]))    # 红色在HSV色相环跨0°/180°两头，拆成[0,14]与[165,180]两段合并
    mask2 = cv2.inRange(hsv, np.array([165, 90, 50]), np.array([180, 255, 255])) #  使用HSV颜色空间创建二值掩码，用于检测特定颜色范围     cv2.inRange函数会创建一个二值图像，指定范围内的像素值为255，范围外的像素值为0
    mask = cv2.bitwise_or(mask1, mask2)

    if rect_pts is not None:
        roi_mask = np.zeros(mask.shape, dtype=np.uint8)
        center = rect_pts.mean(axis=0)
        inner = center + (rect_pts - center) * 0.75                         # 向靶心内缩到75%构造多边形掩膜，避开黑框与背景红物
        cv2.fillPoly(roi_mask, [inner.astype(np.int32)], 255)               # 把内缩靶纸区域填白(255)，按位与裁掉框外区域
        mask = cv2.bitwise_and(mask, roi_mask)

    # [ARM64 NEON 加速] SIMD 形态学开运算去噪 + 外部轮廓提取
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _MORPH_KERNEL)            # 开运算去小红噪点，再提取外部轮廓
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)                            # 取面积最大轮廓，排除噪点(<6)和巨片干扰(>8000)
    area = cv2.contourArea(largest)
    if area < 6 or area > 8000:
        return None

    M = cv2.moments(largest)                                                # 用一阶/零阶图像矩求轮廓质心: cx=m10/m00, cy=m01/m00
    if M["m00"] == 0:
        return None
    return int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])


def project_circle_points(rect_pts, theta_deg, radius_cm=CIRCLE_RADIUS_CM,
                          w_cm=TARGET_W_CM, h_cm=TARGET_H_CM, num_pts=36):
    """
    根据靶框四顶点构建透视矩阵，将靶面上半径 radius_cm 的圆投影到当前图像:
      返回 (circle_poly_pts, aim_xy)
    """
    pts = np.asarray(rect_pts, dtype=np.float32).reshape(4, 2)
    top_len = np.linalg.norm(pts[1] - pts[0])                               # 算黑框上边/左边像素长，用来判断靶纸是横放还是竖放
    left_len = np.linalg.norm(pts[3] - pts[0])

    # 根据当前画面宽高比自适应横/竖放靶纸
    long_side = max(w_cm, h_cm)
    short_side = min(w_cm, h_cm)
    if top_len >= left_len:
        plane_w, plane_h = long_side, short_side
    else:
        plane_w, plane_h = short_side, long_side

    src_quad = np.array([                                                   # 以靶心为原点的物理图纸四角(cm)，顺序同 pts: TL/TR/BR/BL
        [-plane_w / 2.0, -plane_h / 2.0],
        [ plane_w / 2.0, -plane_h / 2.0],
        [ plane_w / 2.0,  plane_h / 2.0],
        [-plane_w / 2.0,  plane_h / 2.0],
    ], dtype=np.float32)

    # [OpenCV C++ 矩阵加速 <0.2ms] 3x3 单应矩阵解算与圆轨迹批量透视映射
    H = cv2.getPerspectiveTransform(src_quad, pts)                          # 解出3x3透视矩阵: 把厘米图纸点映射到歪斜相机画面像素

    angles = np.linspace(0, 2 * np.pi, num_pts, endpoint=False)             # 0~2π 均分36份(不含终点防0°与360°重合)
    circle_plane = np.stack([
        radius_cm * np.cos(angles),
        radius_cm * np.sin(angles),
    ], axis=1).astype(np.float32).reshape(-1, 1, 2)                         # perspectiveTransform 硬性要求输入为 3 维 float32: (N, 1, 2)

    projected = cv2.perspectiveTransform(circle_plane, H).reshape(-1, 2)    # 投影整圈36点到像素坐标，再压回 (36, 2)

    rad = math.radians(theta_deg)
    aim_plane = np.array([[[radius_cm * math.cos(rad), radius_cm * math.sin(rad)]]], dtype=np.float32)  # 三层括号构造 (1, 1, 2) 单点数组，供透视接口使用
    aim_pt = cv2.perspectiveTransform(aim_plane, H).reshape(2)              # 将当前角度 theta_deg 映射到画面目标像素

    return projected.astype(np.int32), (int(round(aim_pt[0])), int(round(aim_pt[1])))


def smooth_point(state, x, y, window=3):
    """简单滑动窗口滤波，抑制帧间抖动。"""
    history = state.setdefault("pt_history", [])                            # 从跨帧字典 state 取出历史队列(首次自动新建并共享引用)
    history.append((x, y))
    if len(history) > window:
        history.pop(0)                                                      # 超出窗口长度就踢掉最老一帧，保持只存最近 window 帧
    sx = int(round(sum(p[0] for p in history) / len(history)))              # 对窗口内最近几帧 X/Y 分别取均值，抑制画面抖动
    sy = int(round(sum(p[1] for p in history) / len(history)))
    return sx, sy


def draw_rect_overlay(img_mp, rect_pts, center_xy):
    """[MaixPy C++ 原生绘制] 在 Maix Image 底层缓冲直接画矩形框线与靶心十字，免拷贝 (<0.1ms)。"""
    for i in range(4):
        p1 = rect_pts[i]
        p2 = rect_pts[(i + 1) % 4]
        img_mp.draw_line(
            int(round(p1[0])), int(round(p1[1])),
            int(round(p2[0])), int(round(p2[1])),
            image.COLOR_GREEN, thickness=2,
        )
    img_mp.draw_cross(int(center_xy[0]), int(center_xy[1]), image.COLOR_RED, size=6, thickness=2)


# ==================== 各模式任务处理 ====================
def task_idle(img_mp, state):
    """0x00: 空闲与准星校准模式，定时发送 0x00 待机心跳帧通知主控停机不搜靶。"""
    if led is not None:
        led.value(0)                                                        # 待机时关闭补光灯
    now_ms = time.ticks_ms()
    last_hb = state.get("last_hb_ms")
    if last_hb is None or (now_ms - last_hb) >= 100:
        state["last_hb_ms"] = now_ms
        send_error(0, 0, 0x00)
    return state


def task_aim_center(img_mp, state):
    """0x01: 基础部分 — A4 靶纸矩形黑框对角线靶心瞄准。"""
    rect_pts, center = detect_target_rect(img_mp, last_center=state.get("last_center"))  # 传入上一帧靶心做位置加分，防多框误跳
    if rect_pts is not None and center is not None:
        state["last_center"] = center                                       # 记录本帧靶心供下一帧防跳框
        cx, cy = smooth_point(state, center[0], center[1], window=3)        # 3帧滑动窗口平滑靶心，防云台高频抖动
        draw_rect_overlay(img_mp, rect_pts, (cx, cy))                       # 原生画绿框与红十字靶心

        err_x = SET_CENTER[0] - cx                                          # 误差 = 准星 - 目标(目标在右/下方时误差为负)
        err_y = SET_CENTER[1] - cy
        send_error(err_x, err_y, 0x01)                                      # 串口发误差帧给主控
    else:
        state.pop("last_center", None)                                      # 丢框时清除上一帧记忆与滤波历史，防止下次被旧坐标拉偏
        state.pop("pt_history", None)
    return state


def task_aim_laser_closed_loop(img_mp, state):
    """0x02: 闭环瞄准 — 识别矩形靶心并检测激光光斑，用光斑位置闭环控制。"""
    rect_pts, center = detect_target_rect(img_mp, last_center=state.get("last_center"))  # 传入上一帧靶心做位置加分，防多框误跳
    if rect_pts is not None and center is not None:
        state["last_center"] = center
        tx, ty = smooth_point(state, center[0], center[1], window=3)        # 3帧滑动平均平滑靶心坐标
        draw_rect_overlay(img_mp, rect_pts, (tx, ty))

        laser = detect_laser_spot(img_mp, rect_pts)                         # 仅在靶纸多边形内找激光光斑，避开环境灯干扰
        if laser is not None:
            lx, ly = laser
            img_mp.draw_cross(lx, ly, image.COLOR_PURPLE, size=6, thickness=2)
            err_x = lx - tx                                                 # 闭环误差 = 激光光斑 - 靶心(直接用真实光斑反馈)
            err_y = ly - ty
        else:
            err_x = SET_CENTER[0] - tx                                      # 未检测到激光时，降级用画面准星做开环瞄准
            err_y = SET_CENTER[1] - ty

        send_error(err_x, err_y, 0x02)
    else:
        state.pop("last_center", None)                                      # 丢框时清除上一帧记忆与滤波历史
        state.pop("pt_history", None)
    return state


def task_circle_track(img_mp, state):
    """0x03: 发挥部分 — 沿靶面半径 6cm 圆周透视轨迹跟踪 (蓝紫光斑闭环 + 在线偏置兜底 + 胡萝卜牵引)。"""
    theta = state.get("theta", 0.0)                                         # 从跨帧字典读取当前圆周角度(首次默认 0°)
    rect_pts, center = detect_target_rect(img_mp, last_center=state.get("last_center"))  # 传入上一帧靶心防跳框
    if rect_pts is not None and center is not None:
        state["last_center"] = center
        circle_pts, aim_xy = project_circle_points(rect_pts, theta)         # 透视投影6cm整圈点与当前角度目标点 aim_xy

        # 必须在任何画面绘制之前检测蓝紫光斑，防止叠加图形干扰 find_blobs
        laser = detect_laser_spot(img_mp, rect_pts)

        # 绘制靶框、6cm 投影参考圆(黄色细线)与当前牵引目标点(橙色十字)
        draw_rect_overlay(img_mp, rect_pts, center)
        n_c = len(circle_pts)
        for i in range(n_c):
            p1 = circle_pts[i]
            p2 = circle_pts[(i + 1) % n_c]
            img_mp.draw_line(int(p1[0]), int(p1[1]), int(p2[0]), int(p2[1]), image.COLOR_YELLOW, thickness=1)
        img_mp.draw_cross(aim_xy[0], aim_xy[1], image.COLOR_ORANGE, size=5, thickness=2)

        if laser is not None:
            lx, ly = laser
            img_mp.draw_cross(lx, ly, image.COLOR_PURPLE, size=6, thickness=2)

            # 在线学习/平滑更新「真实光斑 - 准星」偏置，供偶发丢光斑时无缝兜底
            dx = max(-CIRCLE_OFFSET_MAX_PX, min(CIRCLE_OFFSET_MAX_PX, float(lx - SET_CENTER[0]))) #  计算并限制鼠标位置与设定中心点之间的偏移量 dx: 水平方向偏移量，限制在-CIRCLE_OFFSET_MAX_PX到CIRCLE_OFFSET_MAX_PX之间
            dy = max(-CIRCLE_OFFSET_MAX_PX, min(CIRCLE_OFFSET_MAX_PX, float(ly - SET_CENTER[1]))) #  dy: 垂直方向偏移量，限制在-CIRCLE_OFFSET_MAX_PX到CIRCLE_OFFSET_MAX_PX之间
            if "laser_offset" not in state:
                state["laser_offset"] = (dx, dy)
            else:
                ox, oy = state["laser_offset"]
                a = CIRCLE_OFFSET_ALPHA
                state["laser_offset"] = (ox * (1.0 - a) + dx * a, oy * (1.0 - a) + dy * a)

            state["laser_seen"] = True
            state["laser_lost_cnt"] = 0
            err_x = lx - aim_xy[0]
            err_y = ly - aim_xy[1]
            can_advance = True
        else:
            # 未检测到光斑时，用「准星 + 在线偏置」无缝兜底防跳变
            ox, oy = state.get("laser_offset", (0.0, 0.0))
            ref_x = SET_CENTER[0] + ox
            ref_y = SET_CENTER[1] + oy
            err_x = ref_x - aim_xy[0]
            err_y = ref_y - aim_xy[1]

            lost_cnt = state.get("laser_lost_cnt", 0) + 1
            state["laser_lost_cnt"] = lost_cnt
            # 仅在已见过光斑且属于短暂闪烁丢检时允许继续平滑牵引；否则停在当前点等光斑归位
            can_advance = state.get("laser_seen", False) and (lost_cnt <= CIRCLE_FALLBACK_MAX_LOST)

        send_error(err_x, err_y, 0x03)

        # 胡萝卜牵引：光斑靠近当前圆弧目标点时才推进 theta，防止云台滞后导致画圆缩水
        if can_advance and math.hypot(err_x, err_y) <= CIRCLE_CARROT_TOL_PX:
            state["theta"] = (theta + CIRCLE_STEP_DEG) % 360.0
    else:
        state.pop("last_center", None)                                      # 丢框时清除靶心记忆 (保留 theta 与偏置供短时续接)
    return state


def task_red_bullseye(img_mp, state):
    """0x04: 红色靶心辅助识别 (优先在靶纸矩形框内部查找)。"""
    rect_pts, rect_center = detect_target_rect(img_mp, last_center=state.get("last_center"))  # 识别靶框，优先限定红点搜索范围
    if rect_pts is not None and rect_center is not None:
        state["last_center"] = rect_center
        draw_rect_overlay(img_mp, rect_pts, rect_center)
    else:
        state.pop("last_center", None)

    img_bgr = image.image2cv(img_mp, ensure_bgr=True, copy=True)            # 转标准BGR副本供 OpenCV HSV 掩膜使用
    bullseye = detect_red_bullseye(img_bgr, rect_pts)                       # 优先在黑框内缩75%区域内找红色圆点靶心
    if bullseye is not None:
        bx, by = smooth_point(state, bullseye[0], bullseye[1], window=3)    # 3帧滑动平均去抖
        img_mp.draw_cross(bx, by, image.COLOR_YELLOW, size=6, thickness=2)
        err_x = SET_CENTER[0] - bx
        err_y = SET_CENTER[1] - by
        send_error(err_x, err_y, 0x04)
    else:
        state.pop("pt_history", None)                                       # 丢失红点时清空滤波历史
    return state


# ==================== 任务调度与触摸 UI ====================
TASKS = {
    0x00: ("Idle", task_idle),
    0x01: ("AimRect", task_aim_center),
    0x02: ("LaserLoop", task_aim_laser_closed_loop),
    0x03: ("Circle6cm", task_circle_track),
    0x04: ("RedDot", task_red_bullseye),
}
TASK_KEYS = sorted(TASKS.keys())

BTN_W = 60
BTN_H = 30
BTN_Y = IMG_H - BTN_H - 5
BTNS = [
    {"x": 5,                    "y": BTN_Y, "w": BTN_W, "h": BTN_H, "label": "PREV", "action": "PREV", "color": image.COLOR_WHITE},
    {"x": (IMG_W - BTN_W) // 2, "y": BTN_Y, "w": BTN_W, "h": BTN_H, "label": "EXIT", "action": "EXIT", "color": image.COLOR_RED},
    {"x": IMG_W - BTN_W - 5,    "y": BTN_Y, "w": BTN_W, "h": BTN_H, "label": "NEXT", "action": "NEXT", "color": image.COLOR_WHITE},
]


def check_touch_button(tx, ty, current_flag):
    """判断触摸是否命中 PREV / EXIT / NEXT 按钮，返回 'EXIT' 或新的任务 flag。"""
    idx = TASK_KEYS.index(current_flag) if current_flag in TASK_KEYS else 0
    for btn in BTNS:
        if btn["x"] <= tx <= btn["x"] + btn["w"] and btn["y"] <= ty <= btn["y"] + btn["h"]:
            act = btn["action"]
            if act == "EXIT":
                return "EXIT"
            if act == "PREV":
                return TASK_KEYS[(idx - 1) % len(TASK_KEYS)]
            if act == "NEXT":
                return TASK_KEYS[(idx + 1) % len(TASK_KEYS)]
    return current_flag


def draw_ui_overlay(disp_img, current_flag, task_name, fps_val):
    """[MaixPy C++ 原生绘制] 叠加任务状态、FPS、准星与 PREV/EXIT/NEXT 触摸按钮。"""
    disp_img.draw_cross(SET_CENTER[0], SET_CENTER[1], image.COLOR_BLUE, size=5, thickness=1)
    uart_tag = "" if uart_ready else " [NO-UART]"
    disp_img.draw_string(5, 5, f"0x{current_flag:02X} {task_name}{uart_tag}", image.COLOR_GREEN)
    disp_img.draw_string(IMG_W - 76, 5, f"FPS:{fps_val:.1f}", image.COLOR_YELLOW)
    for btn in BTNS:
        disp_img.draw_rect(btn["x"], btn["y"], btn["w"], btn["h"], btn["color"], thickness=2)
        disp_img.draw_string(btn["x"] + 8, btn["y"] + 8, btn["label"], image.COLOR_WHITE)


# ==================== 主循环 ====================
def main():
    flag = 0x01  # 默认上电即开始基础矩形靶心识别 (若需默认待机可改为 0x00)
    task_state = {}
    last_pressed = False
    disp_w = max(1, disp.width())
    disp_h = max(1, disp.height())

    if UART_SELFTEST and uart_ready:
        send_error(0, 0, flag)
        print(f"UART2 selftest: sent err(0,0,0x{flag:02X}) frame")

    frame_count = 0
    t0_ms = time.ticks_ms()

    try:
        while not app.need_exit():
            # [硬件 ISP + DMA 取帧] 直接获取硬件缩放后的最新帧
            img = cam.read()

            # 1. 触摸屏边沿检测 (支持按下瞬间切换任务，点 EXIT 返回桌面)
            if ts.available():
                raw_x, raw_y, pressed = ts.read()
                if pressed and not last_pressed:
                    tx = raw_x * IMG_W // disp_w
                    ty = raw_y * IMG_H // disp_h
                    res = check_touch_button(tx, ty, flag)
                    if res == "EXIT":
                        app.set_exit_flag(True)
                        break
                    if res != flag:
                        flag = res
                        task_state = {}
                last_pressed = bool(pressed)

            # 2. 接收 UART2 主控指令 (仅任务号真正变化时才清空 task_state)
            cmd = receive_cmd()
            if cmd is not None and cmd in TASKS and cmd != flag:
                flag = cmd
                task_state = {}
                print(f"UART2 cmd -> 0x{flag:02X} ({TASKS[flag][0]})")

            # 3. 直接在 Maix Image 上执行识别与原生画框 (省去整图 BGR 深拷贝)
            task_name, task_func = TASKS.get(flag, ("Unknown", task_idle))
            task_func(img, task_state)

            # 4. 叠加任务状态、FPS、准星与触摸按钮并刷新屏幕
            # [MaixPy C++ 原生绘制 + 硬件 VO 直推屏幕] (注: 连 MaixVision 开图传时会额外做 JPEG 推流编码)
            fps_val = time.fps()
            draw_ui_overlay(img, flag, task_name, fps_val)
            disp.show(img)
            frame_count += 1
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print("Runtime error:", e)
    finally:
        if led is not None:
            try:
                led.value(0)
            except Exception:
                pass
        elapsed_s = (time.ticks_ms() - t0_ms) / 1000.0
        avg_fps = frame_count / elapsed_s if elapsed_s > 0 else 0.0
        print(f"平均 FPS: {avg_fps:.2f} ({frame_count} frames / {elapsed_s:.2f}s)")

if __name__ == "__main__":
    main()
