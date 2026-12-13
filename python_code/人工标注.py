import cv2
import numpy as np
import os
import glob

img_dir = "dataset/images"
mask_dir = "dataset/masks"
os.makedirs(mask_dir, exist_ok=True)

points = []


def mouse_callback(event, x, y, flags, param):
    global points
    if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
        points.append((x, y))
        cv2.circle(temp_img, (x, y), 2, (0, 255, 0), -1)
        if len(points) == 2:
            radius = int(np.linalg.norm(np.array(points[0]) - np.array(points[1])))
            cv2.circle(temp_img, points[0], radius, (0, 255, 0), 2)
        cv2.imshow("Label Tool (Click Center -> Edge | SPACE: Save | R: Reset)", temp_img)


img_paths = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
print(f"共找到 {len(img_paths)} 张图像，开始人工标注...")

for idx, path in enumerate(img_paths, 1):
    filename = os.path.basename(path)
    save_path = os.path.join(mask_dir, filename.replace(".jpg", ".png"))

    orig_img = cv2.imread(path)
    while True:
        points = []
        temp_img = orig_img.copy()
        cv2.imshow("Label Tool (Click Center -> Edge | SPACE: Save | R: Reset)", temp_img)
        cv2.setMouseCallback("Label Tool (Click Center -> Edge | SPACE: Save | R: Reset)", mouse_callback)

        key = cv2.waitKey(0) & 0xFF
        if key == ord(' ') and len(points) == 2:
            mask = np.zeros(orig_img.shape[:2], dtype=np.uint8)
            radius = int(np.linalg.norm(np.array(points[0]) - np.array(points[1])))
            cv2.circle(mask, points[0], radius, 255, -1)
            cv2.imwrite(save_path, mask)
            print(f"[{idx}/{len(img_paths)}] 已保存标注: {filename}")
            break
        elif key == ord('r'):
            continue
        elif key == 27:
            exit()

cv2.destroyAllWindows()
print("全部 25 张标注完成！")
