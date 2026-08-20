from huggingface_hub import hf_hub_download
import shutil
import os

print("Downloading Production Weapon AI Brain...")
weapon_path = hf_hub_download(repo_id="Hadi959/weapon-detection-yolov8", filename="best.pt")
shutil.copy(weapon_path, "weapons.pt")

print("Downloading Accident AI Brain (This is 130MB, please wait)...")
accident_path = hf_hub_download(repo_id="Enos-123/accident-evaluator-yolov8x", filename="weights/epoch90.pt")
shutil.copy(accident_path, "accidents.pt")

print("✅ Successfully downloaded all AI brains!")
