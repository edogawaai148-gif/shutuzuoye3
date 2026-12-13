import cv2
import numpy as np
import os
import glob


def calculate_iou(pred_mask, gt_mask):
    pred = pred_mask > 0
    gt = gt_mask > 0
    intersection = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    return intersection / union if union > 0 else 0.0


def baseline_segment(gray):
    """基础版：高斯平滑滤波 + 全局固定阈值(65) + 最大连通分量 + 轮廓提取"""
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 65, 255, cv2.THRESH_BINARY_INV)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(thresh)
    if num_labels <= 1:
        return np.zeros_like(gray), []

    max_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    mask = np.zeros_like(gray)
    mask[labels == max_label] = 255

    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    return mask, contours


def improved_segment(gray):
    """
    改进版 V2（融合几何与位置先验）：
    1. 中心核心区自适应分位数阈值（兼顾光照不均与暗睫毛防过分割）
    2. 适度形态学闭运算（11x11 填补LED亮斑且不粘连睫毛）
    3. 基于位置+长宽比先验筛选最大连通分量 + 外轮廓椭圆拟合平滑
    """
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    h, w = blurred.shape

    # 【改进1】取更聚焦的中心核心区（中间 35% 宽高）统计灰度分位数，下限放宽至 55 防止睫毛过分割
    center_roi = blurred[int(h * 0.32):int(h * 0.68), int(w * 0.32):int(w * 0.68)]
    adaptive_thresh = np.clip(np.percentile(center_roi, 30), 55, 105)
    _, thresh = cv2.threshold(blurred, adaptive_thresh, 255, cv2.THRESH_BINARY_INV)

    # 【改进2】适度闭运算填补瞳孔内 LED 反光孔洞，避免把上方离散睫毛粘连成片
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    # 【改进3】提取最大连通分量时加入“中心位置 + 近圆形长宽比”先验过滤，剔除上睫毛长条干扰
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(closed)
    best_label = -1
    max_area = 0

    for label_id in range(1, num_labels):
        area = stats[label_id, cv2.CC_STAT_AREA]
        bw = stats[label_id, cv2.CC_STAT_WIDTH]
        bh = stats[label_id, cv2.CC_STAT_HEIGHT]
        cx, cy = centroids[label_id]

        if area < 200 or bh == 0:
            continue
        aspect_ratio = bw / float(bh)

        # 先验约束：质心在画面中央区域，且外接框接近正方形（排除细长睫毛阴影）
        in_center = (0.25 * w <= cx <= 0.75 * w) and (0.25 * h <= cy <= 0.75 * h)
        is_roundish = (0.65 <= aspect_ratio <= 1.50)

        if in_center and is_roundish and area > max_area:
            max_area = area
            best_label = label_id

    # 若严格筛选未找到（极端情况兜底），退回全局最大连通分量
    if best_label == -1 and num_labels > 1:
        best_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])

    if best_label == -1:
        return np.zeros_like(gray), None

    raw_mask = np.zeros_like(gray)
    raw_mask[labels == best_label] = 255

    # 【改进4】外轮廓椭圆拟合平滑
    contours, _ = cv2.findContours(raw_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    final_mask = np.zeros_like(gray)
    ellipse = None
    if contours and len(contours[0]) >= 5:
        ellipse = cv2.fitEllipse(contours[0])
        cv2.ellipse(final_mask, ellipse, 255, -1)

    return final_mask, ellipse


# ================= 批量对比运行 =================
img_dir = "dataset/images"
mask_dir = "dataset/masks"
out_dir = "dataset/improved_results_v2"
os.makedirs(out_dir, exist_ok=True)

img_paths = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
base_ious, imp_ious = [], []
IOU_THRESHOLD = 0.85

for path in img_paths:
    name = os.path.basename(path)
    gt_path = os.path.join(mask_dir, name.replace(".jpg", ".png"))

    img = cv2.imread(path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gt_mask = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)

    b_mask, b_contours = baseline_segment(gray)
    b_iou = calculate_iou(b_mask, gt_mask)
    base_ious.append(b_iou)

    i_mask, i_ellipse = improved_segment(gray)
    i_iou = calculate_iou(i_mask, gt_mask)
    imp_ious.append(i_iou)

    gt_contours, _ = cv2.findContours(gt_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    vis_base = img.copy()
    cv2.drawContours(vis_base, gt_contours, -1, (0, 255, 0), 2)
    cv2.drawContours(vis_base, b_contours, -1, (0, 0, 255), 2)
    cv2.putText(vis_base, f"Base IoU: {b_iou:.4f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)

    vis_imp = img.copy()
    cv2.drawContours(vis_imp, gt_contours, -1, (0, 255, 0), 2)
    if i_ellipse is not None:
        cv2.ellipse(vis_imp, i_ellipse, (0, 0, 255), 2)
    cv2.putText(vis_imp, f"Imp IoU: {i_iou:.4f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)

    combined = np.hstack([vis_base, vis_imp])
    cv2.imwrite(os.path.join(out_dir, "compare_" + name), combined)

base_acc = sum(x >= IOU_THRESHOLD for x in base_ious) / len(base_ious) * 100
imp_acc = sum(x >= IOU_THRESHOLD for x in imp_ious) / len(imp_ious) * 100

print("\n========== 最终改进前后量化对比 (V2) ==========")
print(
    f"【基础版】平均 IoU: {np.mean(base_ious):.4f} | 正确分割率 (IoU>=0.85): {base_acc:.1f}% ({sum(x >= IOU_THRESHOLD for x in base_ious)}/{len(base_ious)})")
print(
    f"【改进版】平均 IoU: {np.mean(imp_ious):.4f} | 正确分割率 (IoU>=0.85): {imp_acc:.1f}% ({sum(x >= IOU_THRESHOLD for x in imp_ious)}/{len(imp_ious)})")
