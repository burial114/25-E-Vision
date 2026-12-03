# ============================================================================
# 2025年全国大学生电子设计竞赛 E题《简易自行瞄准装置》MaixCAM 轻量高帧率版 (simple_main.py)
# ----------------------------------------------------------------------------
# 特点:
#   1. 矩形黑框识别使用 OpenCV ARM64 NEON 加速管线 (比 MaixPy find_rects/Canny 快约 5~9 倍)
#   2. 激光光斑与红色靶心使用 MaixPy 原生 ROI find_blobs 加速 (~2.7ms)，零整图深拷贝
#   3. 使用 MaixPy 原生 draw_line / draw_cross 绘制靶框与靶心，并在右上角显示实时 FPS
# ============================================================================

from maix import image, camera, display, uart, pinmap, time, touchscreen, gpio, app, err
import cv2
import numpy as np
import math


# ==================== 基础参数配置 ====================
IMG_W = 320
IMG_H = 240

# 准星偏置校准 (摄像头光轴与固定激光点不重合时，实测后修改此处)
OFFSET_X = 0
OFFSET_Y = 0
SET_CENTER = [IMG_W // 2 + OFFSET_X, IMG_H // 2 + OFFSET_Y]

# A4靶纸黑框内沿尺寸(cm): 标准A4为 29.7 x 21.0 cm, 扣除四周1.8cm黑胶带约 26.1 x 17.4 cm
# 若实测贴合黑框外沿，可改为 29.7 和 21.0
TARGET_W_CM = 26.1
TARGET_H_CM = 17.4
CIRCLE_RADIUS_CM = 6.0   # 发挥题要求沿半径 6cm 圆弧同步画圆
CIRCLE_STEP_DEG = 3.0    # 0x03 模式每帧目标角度步进(度)

# OpenCV 形态学核与纯 Python 5x5 内部采样步长 (避免小数组 NumPy 调度开销)
_MORPH_KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
_SAMPLE_UV = (0.10, 0.30, 0.50, 0.70, 0.90)

# 蓝色激光 LAB 阈值: [L_min, L_max, A_min, A_max, B_min, B_max] (去掉红光阈值以防靶面红靶心误检)
_LASER_LAB_THRESHOLDS = [
    [96, 100, -15,  15,  -25,  12],  # 过曝极亮白芯/冰白芯 (L>=96避开普通白纸 L≈85~93)
    [72, 100, -25,  45, -128, -22],  # 亮冰蓝/青蓝光晕
    [30, 100, -15, 127, -128, -32],  # 深蓝(450nm)/蓝紫(405nm)强光晕
]

# 红色靶心 LAB 阈值
_RED_BULLSEYE_LAB = [
    [20, 85, 25, 127, -15, 65],
]

# UART2 协议常量 (MaixCAM2: B0/B1 = UART2, 设备 /dev/ttyS2)
UART_DEVICE = "/dev/ttyS2"
UART_BAUD = 115200
FRAME_HEAD = 0xB3
FRAME_TAIL = 0x5B

# 上电自检: 启动时向主控发一帧误差(0,0)
UART_SELFTEST = True


# ==================== 硬件初始化 ====================
# [硬件 ISP 加速] 传感器硬件缩放裁剪并经 DMA 环形缓冲直出 320x240 图像，零 CPU 缩放开销
cam = camera.Camera(IMG_W, IMG_H, fps=60)
# [硬件 VO 显示层] 直连 MIPI/LCD 显示控制图层输出
disp = display.Display()
ts = touchscreen.TouchScreen()

err.check_raise(pinmap.set_pin_function("B0", "UART2_TX"), "set B0 -> UART2_TX failed")
err.check_raise(pinmap.set_pin_function("B1", "UART2_RX"), "set B1 -> UART2_RX failed")

serial = uart.UART(UART_DEVICE, UART_BAUD)
print("UART:", UART_DEVICE, "baud:", UART_BAUD, "open:", serial.is_open())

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
    try:
        data = serial.read()
        if data:
            rx_buf.extend(data)
    except Exception:
        return None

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

    if i > 0:
        del rx_buf[:i]

    return latest_cmd


def send_data(data):
    """通过 UART2 发送带帧头帧尾的数据帧。"""
    frame = bytes([FRAME_HEAD] + list(data) + [FRAME_TAIL])
    try:
        n = serial.write(frame)
    except Exception as e:
        print("UART2 write exception:", e)
        return
    if n != len(frame):
        print(f"UART2 write failed: {n}/{len(frame)}")


def send_error(task_flag, err_x, err_y):
    """发送 X/Y 像素误差与任务号 (7字节: 0xB3 ex_hi ex_lo ey_hi ey_lo task_flag 0x5B)。"""
    ex = max(-32768, min(32767, int(round(err_x))))
    ey = max(-32768, min(32767, int(round(err_y))))
    send_data([
        (ex >> 8) & 0xFF, ex & 0xFF,
        (ey >> 8) & 0xFF, ey & 0xFF,
        task_flag & 0xFF,
    ])


# ==================== 纯 MaixPy 核心视觉算法 ====================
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
    """将 4 个顶点排序为 [左上(TL), 右上(TR), 右下(BR), 左下(BL)]，返回 (4, 2) float32 数组。"""
    return np.array(_order_points_list(pts), dtype=np.float32)


def line_intersection(p1, p2, p3, p4):
    """计算两条对角线 p1-p2 与 p3-p4 的精确交点（透视不变中心）。"""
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


def _quad_interior_mean(mv, w, h, pts_list):
    """纯 Python 内存视图 5x5 双线性网格采样内缩 55% 白纸核心均值 (<0.05ms)。"""
    p0, p1, p2, p3 = pts_list
    cx = (p0[0] + p1[0] + p2[0] + p3[0]) * 0.25
    cy = (p0[1] + p1[1] + p2[1] + p3[1]) * 0.25
    i0x, i0y = cx + (p0[0] - cx) * 0.55, cy + (p0[1] - cy) * 0.55
    i1x, i1y = cx + (p1[0] - cx) * 0.55, cy + (p1[1] - cy) * 0.55
    i2x, i2y = cx + (p2[0] - cx) * 0.55, cy + (p2[1] - cy) * 0.55
    i3x, i3y = cx + (p3[0] - cx) * 0.55, cy + (p3[1] - cy) * 0.55

    max_x, max_y = w - 1, h - 1
    total = 0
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
            total += mv[yi * w + xi]
    return total * 0.04


def detect_target_rect(img_mp, min_area=800, max_area=65000):
    """
    OpenCV ARM64 NEON 边缘 + 纯 Python 快速筛选识别 A4 靶纸矩形黑框:
      返回: (ordered_pts, (cx, cy)) 或 (None, None)
    """
    gray = _to_gray_cv(img_mp)
    # [ARM64 NEON 加速 ~3.4~3.9ms] OpenCV SIMD 向量化滤波+Canny+膨胀+轮廓提取 (替代约 40~63ms 的 MaixPy 标量 gaussian/find_edges/find_rects)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)                            # 5x5高斯降噪，减少假边缘
    edges = cv2.Canny(blurred, 50, 150)                                     # 双阈值(50/150)提取强边缘
    edges = cv2.dilate(edges, _MORPH_KERNEL, iterations=1)                  # 膨胀1像素，弥合黑框轻微断边
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)  # RETR_LIST 提取全部轮廓(不建层级更快)

    if not gray.flags["C_CONTIGUOUS"]:                                      # 确保内存连续，memoryview 才能直接按1D字节索引
        gray = np.ascontiguousarray(gray)
    # [零调度开销字节直读 <0.05ms] 绕开 ARM64 小数组 NumPy C-API 调度瓶颈
    mv = memoryview(gray).cast("B") #type ignore
    h, w = gray.shape[:2]

    best_score = -1.0
    best_result = None
    seen = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue
        peri = cv2.arcLength(cnt, True)
        if peri < 80:
            continue
        approx = cv2.approxPolyDP(cnt, 0.025 * peri, True)                  # 多边形拟合(精度=周长2.5%)，把轮廓简化成折线
        if len(approx) != 4 or not cv2.isContourConvex(approx):             # 只留凸四边形，过滤三角形/凹形干扰
            continue

        pts = _order_points_list(approx)                                    # 四顶点排序为 [左上, 右上, 右下, 左下]
        p0, p1, p2, p3 = pts
        top_w = math.hypot(p1[0] - p0[0], p1[1] - p0[1])                    # 纯Python算四条边长，比 np.linalg.norm 快很多
        bot_w = math.hypot(p2[0] - p3[0], p2[1] - p3[1])
        left_h = math.hypot(p3[0] - p0[0], p3[1] - p0[1])
        right_h = math.hypot(p2[0] - p1[0], p2[1] - p1[1])

        min_edge = min(top_w, bot_w, left_h, right_h)
        max_edge = max(top_w, bot_w, left_h, right_h)
        if min_edge < 15.0 or max_edge / min_edge > 3.5:                    # 过滤过小或过于细长的扁框
            continue
        if max(top_w, bot_w) / max(1.0, min(top_w, bot_w)) > 1.6:           # 限制上下/左右对边长度比，容忍透视畸变但排除尖梯形
            continue
        if max(left_h, right_h) / max(1.0, min(left_h, right_h)) > 1.6:
            continue

        mx = (p0[0] + p1[0] + p2[0] + p3[0]) * 0.25
        my = (p0[1] + p1[1] + p2[1] + p3[1]) * 0.25
        if any(abs(mx - sx) < 5.0 and abs(my - sy) < 5.0 and 0.88 <= area / sa <= 1.14 for sx, sy, sa in seen):  # 去重: 膨胀后的粗边会同时产生内外两条几乎重合的轮廓
            continue
        seen.append((mx, my, area))

        interior_mean = _quad_interior_mean(mv, w, h, pts)                  # 采样内缩55%白纸核心亮度均值，过滤暗背景误检
        if interior_mean < 70.0:
            continue

        score = interior_mean * 2.0 + math.sqrt(area)                       # 综合打分: 越白、面积越大的候选框得分越高
        if score > best_score:
            best_score = score
            cx, cy = line_intersection(p0, p2, p1, p3)                      # 用两条对角线交点求透视不变的真实靶心
            best_result = (np.array(pts, dtype=np.float32), (int(round(cx)), int(round(cy))))

    return best_result if best_result is not None else (None, None)


def _quad_to_roi(pts, w_img, h_img, pad=2):
    """将四边形顶点转为钳位到图像边界的 [x, y, w, h] ROI；无效返回 (None, None)。"""
    poly = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    x0 = max(0, int(math.floor(float(poly[:, 0].min()))) - pad)
    y0 = max(0, int(math.floor(float(poly[:, 1].min()))) - pad)
    x1 = min(w_img, int(math.ceil(float(poly[:, 0].max()))) + pad)
    y1 = min(h_img, int(math.ceil(float(poly[:, 1].max()))) + pad)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None, None
    return [x0, y0, x1 - x0, y1 - y0], poly


def detect_laser_spot(img_mp, rect_pts=None):
    """
    MaixPy 原生 find_blobs 加速检测蓝色/蓝紫光激光高亮点:
      - 优先限定在靶纸区域内搜索，减少环境灯干扰
      - 返回 (lx, ly) 或 None
    """
    w_img, h_img = img_mp.width(), img_mp.height()
    roi = []
    poly_pts = None
    if rect_pts is not None:
        roi, poly_pts = _quad_to_roi(rect_pts, w_img, h_img, pad=2)         # 先用外接矩形 ROI 缩小搜索范围，pad=2 防边缘裁切
        if roi is None:
            return None

    # [MaixPy C++ 查表+游程加速 ~2.0~3.1ms] 预编译 LAB LUT + RLE 连通域扫描，局部 ROI 免整图拷贝
    blobs = img_mp.find_blobs(
        _LASER_LAB_THRESHOLDS,
        roi=roi,
        x_stride=1,                                                         # 步长1逐像素扫，防止漏掉远距离只有几像素的小光斑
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

        px = img_mp.get_pixel(lx, ly, rgbtuple=True)                        # 取中心点RGB值，用于后续亮度与蓝度校验评分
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


def detect_red_bullseye(img_mp, rect_pts=None):
    """使用 MaixPy find_blobs 检测靶心红色标记，返回 (rx, ry) 或 None。"""
    w_img, h_img = img_mp.width(), img_mp.height()
    roi = []
    poly_pts = None
    if rect_pts is not None:
        pts_arr = np.asarray(rect_pts, dtype=np.float32).reshape(4, 2)
        center = pts_arr.mean(axis=0)
        inner = center + (pts_arr - center) * 0.75                          # 靶框向中心内缩到75%，避开边缘黑胶带与外部红色杂物
        roi, poly_pts = _quad_to_roi(inner, w_img, h_img, pad=0)
        if roi is None:
            return None

    # [MaixPy C++ 查表+游程加速] 内缩靶纸 ROI 内直接跑 LAB 连通域，省去整图转 HSV 拷贝
    blobs = img_mp.find_blobs(
        _RED_BULLSEYE_LAB,
        roi=roi,
        x_stride=1,
        y_stride=1,
        area_threshold=6,
        pixels_threshold=6,
        merge=True,
        margin=3,
    )
    if not blobs:
        return None

    best_pt = None
    best_pix = 0
    for b in blobs:
        pix = b.pixels()
        if pix < 6 or pix > 8000:                                           # 过滤零星噪点(<6px)和大面积红背景(>8000px)
            continue
        bx, by = int(b.cx()), int(b.cy())
        if poly_pts is not None and cv2.pointPolygonTest(poly_pts, (float(bx), float(by)), False) < 0:  # 仅保留内缩四边形内部的红色靶心
            continue
        if pix > best_pix:                                                  # 靶纸内取像素面积最大的红块作为红靶心
            best_pix = pix
            best_pt = (bx, by)

    return best_pt


def project_circle_points(rect_pts, theta_deg, radius_cm=CIRCLE_RADIUS_CM,
                          w_cm=TARGET_W_CM, h_cm=TARGET_H_CM, num_pts=36):
    """根据靶框四顶点构建透视矩阵，将靶面上半径 radius_cm 的圆投影到当前图像。"""
    pts = np.asarray(rect_pts, dtype=np.float32).reshape(4, 2)
    top_len = np.linalg.norm(pts[1] - pts[0])                               # 算黑框上边/左边像素长，用来判断靶纸是横放还是竖放
    left_len = np.linalg.norm(pts[3] - pts[0])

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
    """[MaixPy C++ 原生绘制] 在 Maix Image 底层缓冲直接画矩形框线与靶心十字，免拷贝。"""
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
    """0x00: 空闲与准星校准模式，不向串口发控制误差。"""
    if led is not None:
        led.value(0)                                                        # 待机时关闭补光灯
    return state


def task_aim_center(img_mp, state):
    """0x01: 基础部分 — A4 靶纸矩形黑框对角线靶心瞄准。"""
    rect_pts, center = detect_target_rect(img_mp)                           # 识别A4黑框，返回四顶点与对角线交点(透视靶心)
    if rect_pts is not None and center is not None:
        cx, cy = smooth_point(state, center[0], center[1], window=3)        # 3帧滑动窗口平滑靶心，防云台高频抖动
        draw_rect_overlay(img_mp, rect_pts, (cx, cy))                       # 原生画绿框与红十字靶心

        err_x = SET_CENTER[0] - cx                                          # 误差 = 准星 - 目标(目标在右/下方时误差为负)
        err_y = SET_CENTER[1] - cy
        send_error(0x01,err_x, err_y)                                       # 串口发 0x01 模式误差帧给主控
    else:
        state.pop("pt_history", None)                                       # 丢目标时清空历史队列，防止下次识别被旧坐标拉偏
    return state


def task_aim_laser_closed_loop(img_mp, state):
    """0x02: 闭环瞄准 — 识别矩形靶心并检测激光光斑，用光斑位置闭环控制。"""
    rect_pts, center = detect_target_rect(img_mp)                           # 识别黑框并平滑靶心坐标 (tx, ty)
    if rect_pts is not None and center is not None:
        tx, ty = smooth_point(state, center[0], center[1], window=3)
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

        send_error(0x02,err_x, err_y)                                       # 串口发 0x02 闭环误差帧
    else:
        state.pop("pt_history", None)                                       # 丢框时清空滤波历史
    return state


def task_circle_track(img_mp, state):
    """0x03: 发挥部分 — 沿靶面半径 6cm 圆周透视轨迹跟踪。"""
    theta = state.get("theta", 0.0)                                         # 从跨帧字典读取当前圆周角度(首次默认 0°)
    rect_pts, center = detect_target_rect(img_mp)
    if rect_pts is not None and center is not None:
        draw_rect_overlay(img_mp, rect_pts, center)
        _, aim_xy = project_circle_points(rect_pts, theta)                  # 透视投影6cm圆，只取当前角度的目标像素点 aim_xy
        img_mp.draw_cross(aim_xy[0], aim_xy[1], image.COLOR_ORANGE, size=5, thickness=2)

        err_x = SET_CENTER[0] - aim_xy[0]
        err_y = SET_CENTER[1] - aim_xy[1]
        send_error(0x03,err_x, err_y)                                       # 发送当前圆周跟踪点误差

        state["theta"] = (theta + CIRCLE_STEP_DEG) % 360.0                  # 角度步进并存回 state，满360°自动循环
    return state


def task_red_bullseye(img_mp, state):
    """0x04: 红色靶心辅助识别 (优先在靶纸矩形框内部查找)。"""
    rect_pts, rect_center = detect_target_rect(img_mp)                      # 返回矩形框顶点坐标和中心坐标
    if rect_pts is not None and rect_center is not None:                    
        draw_rect_overlay(img_mp, rect_pts, rect_center)                    # 在图像上绘制矩形框

    bullseye = detect_red_bullseye(img_mp, rect_pts)                        # 优先在黑框内缩75%区域内找红色圆点靶心
    if bullseye is not None:
        bx, by = smooth_point(state, bullseye[0], bullseye[1], window=3)    # 3帧滑动平均去抖
        img_mp.draw_cross(bx, by, image.COLOR_YELLOW, size=6, thickness=2)
        err_x = SET_CENTER[0] - bx
        err_y = SET_CENTER[1] - by
        send_error(0x04,err_x, err_y)                                       # 串口发 0x04 红靶心误差帧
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
    {"x": 5,               "y": BTN_Y, "w": BTN_W, "h": BTN_H, "label": "PREV"},
    {"x": IMG_W - BTN_W - 5, "y": BTN_Y, "w": BTN_W, "h": BTN_H, "label": "NEXT"},
]


def check_touch_button(tx, ty, current_flag):
    """判断触摸是否命中 PREV / NEXT 按钮，返回新的任务 flag。"""
    idx = TASK_KEYS.index(current_flag) if current_flag in TASK_KEYS else 0
    b0, b1 = BTNS[0], BTNS[1]
    if b0["x"] <= tx <= b0["x"] + b0["w"] and b0["y"] <= ty <= b0["y"] + b0["h"]:
        return TASK_KEYS[(idx - 1) % len(TASK_KEYS)]
    if b1["x"] <= tx <= b1["x"] + b1["w"] and b1["y"] <= ty <= b1["y"] + b1["h"]:
        return TASK_KEYS[(idx + 1) % len(TASK_KEYS)]
    return current_flag


def draw_ui_overlay(disp_img, current_flag, task_name, fps_val):
    """在 Maix Image 上绘制任务状态、实时 FPS 与触摸按钮。"""
    disp_img.draw_string(5, 5, f"0x{current_flag:02X} {task_name}", image.COLOR_GREEN)
    disp_img.draw_string(IMG_W - 76, 5, f"FPS:{fps_val:.1f}", image.COLOR_YELLOW)
    for btn in BTNS:
        disp_img.draw_rect(btn["x"], btn["y"], btn["w"], btn["h"], image.COLOR_WHITE, thickness=2)
        disp_img.draw_string(btn["x"] + 8, btn["y"] + 8, btn["label"], image.COLOR_WHITE)


# ==================== 主循环 ====================
def main():
    flag = 0x01
    task_state = {}
    last_pressed = False
    disp_w = max(1, disp.width())
    disp_h = max(1, disp.height())

    if UART_SELFTEST:
        send_error(0x00 , 0, 0)
        print("UART2 selftest: sent err(0,0) frame")

    frame_count = 0
    t0_ms = time.ticks_ms()

    try:
        while not app.need_exit():
            # [硬件 ISP + DMA 取帧] 直接获取硬件缩放后的最新帧
            img = cam.read()

            # 1. 触摸屏边沿检测 (按下瞬间切换任务，防止长按连跳)
            if ts.available():
                raw_x, raw_y, pressed = ts.read()
                if pressed and not last_pressed:
                    tx = raw_x * IMG_W // disp_w
                    ty = raw_y * IMG_H // disp_h
                    new_flag = check_touch_button(tx, ty, flag)
                    if new_flag != flag:
                        flag = new_flag
                        task_state = {}
                last_pressed = bool(pressed)

            # 2. 接收 UART2 主控指令
            cmd = receive_cmd()
            if cmd is not None and cmd in TASKS and cmd != flag:
                flag = cmd
                task_state = {}
                print(f"UART2 cmd -> 0x{flag:02X} ({TASKS[flag][0]})")

            # 3. 纯 MaixPy 原生加速识别 + 原生画框
            task_name, task_func = TASKS.get(flag, ("Unknown", task_idle))
            task_func(img, task_state)

            # 4. 叠加任务状态、实时 FPS 与按钮并刷新屏幕
            fps_val = time.fps()
            # [MaixPy C++ 原生绘制 + 硬件 VO 直推屏幕] (注: 连 MaixVision 开图传时会额外做 JPEG 推流编码)
            draw_ui_overlay(img, flag, task_name, fps_val)
            disp.show(img)
            frame_count += 1
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print("Runtime error:", e)
    finally:
        elapsed_s = (time.ticks_ms() - t0_ms) / 1000.0
        avg_fps = frame_count / elapsed_s if elapsed_s > 0 else 0.0
        print(f"平均 FPS: {avg_fps:.2f} ({frame_count} frames / {elapsed_s:.2f}s)")


if __name__ == "__main__":
    main()
