import subprocess, hashlib, pathlib, concurrent.futures
from torchvision import models

names = [
    "resnet50",
    "resnet101",
    "resnet152",
    "resnext101_32x8d",
    "resnext50_32x4d",
    "wide_resnet50_2",
    "wide_resnet101_2",
]


def get(w):
    url = w.url
    p = pathlib.Path("weights") / url.split("/")[-1]
    for i in range(5):
        if p.exists() and hashlib.file_digest(
            p.open("rb"), "sha256"
        ).hexdigest().startswith(p.stem.split("-")[1]):
            print(p, flush=True)
            return
        subprocess.run(["curl", "-fsSL", "-C", "-", url, "-o", str(p)])
    raise RuntimeError(url)


if __name__ == "__main__":
    list(
        concurrent.futures.ThreadPoolExecutor(10).map(
            get, [w for n in names for w in models.get_model_weights(n)]
        )
    )
