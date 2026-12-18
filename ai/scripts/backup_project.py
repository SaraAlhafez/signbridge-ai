import shutil, pathlib, os
BASE = pathlib.Path(r"C:\\asl_citizen_download")
backup_dir = BASE / "backup_20231130"
backup_dir.mkdir(exist_ok=True)
# copy videos directory
shutil.copytree(BASE / "videos", backup_dir / "videos", dirs_exist_ok=True)
# copy landmarks directory
shutil.copytree(BASE / "landmarks", backup_dir / "landmarks", dirs_exist_ok=True)
# copy label map and model
shutil.copy2(BASE / "label_map.json", backup_dir / "label_map.json")
shutil.copy2(BASE / "models" / "best_model.pt", backup_dir / "best_model.pt")
print(f"Backup created at {backup_dir}")