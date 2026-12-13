import os
import glob
import random
import shutil

raw_dataset_dir = r"D:\虹膜数据集\虹膜数据集"  # 例如 D:\CASIA-Iris-Lamp
target_dir = "dataset/images"
os.makedirs(target_dir, exist_ok=True)

# 1. 遍历所有受试者文件夹，只保留真正包含 jpg 图片的“有效组”
valid_groups = []
for folder in sorted(glob.glob(os.path.join(raw_dataset_dir, "*"))):
    if os.path.isdir(folder):
        # 递归查找该人文件夹下的所有 jpg（无论 L 还是 R，也不管有没有空文件夹）
        imgs = glob.glob(os.path.join(folder, "**", "*.jpg"), recursive=True)
        if len(imgs) > 0:
            valid_groups.append(imgs)

print(f"扫描完成：共有 {len(valid_groups)} 个包含有效图像的人员组")

# 2. 从有效组里等间隔抽取 25 组，每组随机拿 1 张
target_count = min(25, len(valid_groups))
step = max(1, len(valid_groups) // target_count)
selected_groups = valid_groups[::step][:target_count]

for idx, imgs in enumerate(selected_groups, 1):
    chosen = random.choice(imgs)
    shutil.copy(chosen, os.path.join(target_dir, os.path.basename(chosen)))

print(f"已成功抽取 {len(selected_groups)} 张不同受试者的虹膜图像到 {target_dir}")
