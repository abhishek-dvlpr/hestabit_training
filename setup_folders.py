import os

folders = [
    "data/raw",
    "data/processed",
    "data/external",
    "notebooks",
    "features",
    "pipelines",
    "models",
    "training",
    "evaluation",
    "deployment",
    "monitoring",
    "utils",
    "config",
    "logs"
]

for f in folders:
    path = os.path.join("src",f)
    os.makedirs(path, exist_ok=True)
    open(os.path.join(path,".gitkeep"),"a").close()


print("Folder structure ready")