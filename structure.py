# create_structure.py

import os

folders = [
    "src",
    "data/raw",
    "data/processed",
    "data/external",
    "notebooks",
    "features",
    "pipelines/models",
    "pipelines/training",
    "pipelines/evaluation",
    "deployment",
    "monitoring",
    "utils",
    "config",
    "logs"
]

for folder in folders:
    os.makedirs(folder, exist_ok=True)

print("Project structure created successfully!")