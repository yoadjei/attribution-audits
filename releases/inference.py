import numpy as np, torch, hashlib, time, json, gc
from pathlib import Path
from PIL import Image
from torchvision import transforms, models
from fetch import names

torch.set_num_threads(1)


def sample(split, k):
    return [
        f
        for d in sorted(Path("imagenette2-160", split).glob("n*"))
        for f in sorted(d.glob("*.JPEG"))[:k]
    ]


def load(fs, r=256):
    op = transforms.Compose(
        [
            transforms.Resize(r),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    return torch.stack([op(Image.open(f).convert("RGB")) for f in fs]).contiguous(
        memory_format=torch.channels_last
    )


@torch.inference_mode()
def run(n, w, x, targets=None):
    path = Path("weights") / w.url.split("/")[-1]
    digest = hashlib.file_digest(path.open("rb"), "sha256").hexdigest()
    assert digest.startswith(path.stem.split("-")[1])
    m = models.get_model(n)
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    m.eval().to(memory_format=torch.channels_last)
    trunk = torch.nn.Sequential(*list(m.children())[:-2])
    log = []
    maps = []
    err = 0
    for j, b in enumerate(x.split(8)):
        if j % 20 == 0:
            print(time.ctime(), n, path.name, j, flush=True)
        a = trunk(b)
        l = m.fc(a.mean((2, 3)))
        t = targets[j * 8 : j * 8 + len(b)] if targets is not None else l.argmax(1)
        if targets is None and 8 * j + len(b) > 407:
            idx = torch.arange(8 * j, 8 * j + len(b)) - 407
            t[idx >= 0] = torch.cat(log)[idx[idx >= 0]].argmax(1)
        z = (a * m.fc.weight[t, :, None, None]).sum(1) / 49
        err = max(
            err,
            (z.sum((1, 2)) + m.fc.bias[t] - l[torch.arange(len(b)), t])
            .abs()
            .max()
            .item(),
        )
        log.append(l)
        maps.append(z)
    return torch.cat(log), torch.cat(maps), err, digest


if __name__ == "__main__":
    f = sample("train", 10)
    v = sample("val", 20)
    h = sorted(Path("probes").glob("*"))
    assert (len(f), len(v), len(h)) == (100, 200, 7)
    assert (
        len(
            {
                hashlib.sha256(Image.open(p).convert("RGB").tobytes()).digest()
                for p in f + v
            }
        )
        == 300
    )
    labels = {v[0]: int(k) for k, v in json.load(open("classes.json")).items()}
    truth = np.array([labels[p.parent.name] for p in v])
    Path("files.txt").write_text("\n".join(map(str, f + f + h + v)))
    x = torch.cat([load(f), load(f, 232), load(h), load(v)])
    xx = torch.cat([x, x[:207].flip(3)])
    pending = [n for n in names if not Path(n + ".npz").exists()]
    while pending:
        for n in pending.copy():
            w = list(models.get_model_weights(n))
            paths = [Path("weights") / k.url.split("/")[-1] for k in w]
            if not all(
                p.exists()
                and p.stat().st_size > 90000000
                and hashlib.file_digest(p.open("rb"), "sha256")
                .hexdigest()
                .startswith(p.stem.split("-")[1])
                for p in paths
            ):
                continue
            old, a, e, d = run(n, w[0], xx)
            old = old[:407]
            new, b, g, r = run(n, w[1], x, old.argmax(1))
            np.savez(
                n + ".npz",
                maps=torch.stack([a[:207], a[407:].flip(2), b[:207]]).numpy(),
                old=old.numpy(),
                new=new.numpy(),
                truth=truth,
                err=max(e, g),
                hashes=[d, r],
            )
            pending.remove(n)
            print(n, "done", time.ctime(), flush=True)
            gc.collect()
        if pending:
            time.sleep(5)
