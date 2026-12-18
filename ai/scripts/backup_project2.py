import shutil, pathlib, os
BASE = pathlib.Path(r"C:\asl_citizen_download")
# Use a backup location that we definitely have write permission to
backup_dir = pathlib.Path(r"C:\Users\saraa\backup_asl_citizen_20231130")
backup_dir.mkdir(parents=True, exist_ok=True)
# copy videos directory
shutil.copytree(BASE / "videos", backup_dir / "videos", dirs_exist_ok=True)
# copy landmarks directory
shutil.copytree(BASE / "landmarks", backup_dir / "landmarks", dirs_exist_ok=True)
# copy label map and model
shutil.copy2(BASE / "models" / "label_map.json", backup_dir / "label_map.json")
shutil.copy2(BASE / "models" / "best_model.pt", backup_dir / "best_model.pt")
# Count files and total size
def count_files_and_size(root):
    total_files = 0
    total_bytes = 0
    for p in root.rglob('*'):
        if p.is_file():
            total_files += 1
            total_bytes += p.stat().st_size
    return total_files, total_bytes

videos_cnt, videos_sz = count_files_and_size(backup_dir / "videos")
landmarks_cnt, landmarks_sz = count_files_and_size(backup_dir / "landmarks")
label_map_sz = (backup_dir / "label_map.json").stat().st_size
model_sz = (backup_dir / "best_model.pt").stat().st_size

print(f"Backup created at {backup_dir}")
print(f"Videos: {videos_cnt} files, {videos_sz/1024/1024:.2f} MiB")
print(f"Landmarks: {landmarks_cnt} files, {landmarks_sz/1024/1024:.2f} MiB")
print(f"label_map.json size: {label_map_sz/1024:.2f} KiB")
print(f"best_model.pt size: {model_sz/1024/1024:.2f} MiB")
