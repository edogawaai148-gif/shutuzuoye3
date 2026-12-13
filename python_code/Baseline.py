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
    """纯基础版：高斯平滑滤波 + 阈值分割 + 提取最大连通分量 + 寻找外轮廓"""
    # 1. 高斯平滑滤波
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # 2. 反向阈值分割（初步设定固定阈值 65）
    _, thresh = cv2.threshold(blurred, 65, 255, cv2.THRESH_BINARY_INV)

    # 3. 提取最大连通分量
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(thresh)
    if num_labels <= 1:
        return np.zeros_like(gray), []

    max_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    mask = np.zeros_like(gray)
    mask[labels == max_label] = 255

    # 4. 寻找轮廓（使用 RETR_LIST 完整呈现分割区域的所有边界，包括内部孔洞）
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    return mask, contours


img_dir = "dataset/images"
mask_dir = "dataset/masks"
out_dir = "dataset/baseline_results"
os.makedirs(out_dir, exist_ok=True)

img_paths = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
records = []

for path in img_paths:
    name = os.path.basename(path)
    gt_path = os.path.join(mask_dir, name.replace(".jpg", ".png"))

    img = cv2.imread(path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gt_mask = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)

    pred_mask, contours = baseline_segment(gray)
    iou = calculate_iou(pred_mask, gt_mask)
    records.append((name, iou))

    # 绘制对比图：绿色=人工标注，红色=基础版算法分割
    vis = img.copy()
    gt_contours, _ = cv2.findContours(gt_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, gt_contours, -1, (0, 255, 0), 2)
    cv2.drawContours(vis, contours, -1, (0, 0, 255), 2)
    cv2.putText(vis, f"IoU: {iou:.4f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.imwrite(os.path.join(out_dir, name), vis)

# 按 IoU 从低到高排序，方便一眼找出翻车案例
records.sort(key=lambda x: x[1])
ious = [r[1] for r in records]
acc = sum(x >= 0.85 for x in ious) / len(ious) * 100

print("\n========== 基础版 (Baseline) 实验结果 ==========")
print(
    f"平均 IoU: {np.mean(ious):.4f} | 正确分割率 (IoU>=0.85): {acc:.1f}% ({sum(x >= 0.85 for x in ious)}/{len(ious)})")
print("\n--- IoU 最低的 5 张（重点排查对象）---")
for name, iou in records[:5]:
    print(f"  {name}: IoU = {iou:.4f}")
