from pathlib import Path
from datasets import load_dataset

# Thư mục lưu ảnh
BASE_DIR = Path("data")
BASE_DIR.mkdir(exist_ok=True)

print("Đang tải bộ dữ liệu AI-Lab-Makerere/beans từ Hugging Face...")
dataset = load_dataset("AI-Lab-Makerere/beans")

# Lấy tên 3 lớp: ['angular_leaf_spot', 'bean_rust', 'healthy']
class_names = dataset["train"].features["labels"].names
print("Các lớp dữ liệu:", class_names)

# Ánh xạ tên split từ Hugging Face sang tên thư mục quen thuộc
split_map = {
    "train": "train",
    "validation": "val",
    "test": "test",
}

for hf_split, folder_split in split_map.items():
    ds_split = dataset[hf_split]
    print(f"\nĐang lưu tập {folder_split} ({len(ds_split)} ảnh)...")
    
    for idx, item in enumerate(ds_split):
        image = item["image"].convert("RGB")
        label_name = class_names[item["labels"]]
        
        save_dir = BASE_DIR / folder_split / label_name
        save_dir.mkdir(parents=True, exist_ok=True)
        
        image.save(save_dir / f"{folder_split}_{idx:04d}.jpg", quality=95)

print("\nHoàn tất! Kiểm tra thư mục data/train, data/val, data/test.")