"""Reproducible reference experiment. Run from any directory with Python and NumPy."""
import csv
import gzip
import hashlib
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
HASHES = ["8d4fb7e6c68d591d4c3dfef9ec88bf0d","25c81989df183df01b3e8a0aad5dffbe",
          "bef4ecab320f06d8554ea6380940ec79","bb300cfdad3c16e7a12a480ee83cd310"]


def read_data(split, kind, checksum):
    image = kind == "images"
    path = ROOT / "dataset" / f"{split}-{kind}-idx{3 if image else 1}-ubyte.gz"
    raw = path.read_bytes()
    assert hashlib.md5(raw).hexdigest() == checksum, path
    array = np.frombuffer(gzip.decompress(raw), np.uint8, offset=16 if image else 8)
    return array.reshape(-1, 28, 28) if image else array


def patches(x):
    n, h, w, c = x.shape
    return x.reshape(n,h//2,2,w//2,2,c).transpose(0,1,3,2,4,5).reshape(n,h//2,w//2,4*c)


def unpatch(g, shape):
    n,h,w,c = shape
    return g.reshape(n,h//2,w//2,2,2,c).transpose(0,1,3,2,4,5).reshape(shape)


def forward(x, params, cnn):
    x = x.astype("float32")[...,None] / 255
    cache = []
    for i in range(3):
        shape = x.shape
        if cnn and i < 2:
            x = patches(x)
        else:
            x = x.reshape(len(x), -1)
        w,b = params[2*i:2*i+2]
        z = x @ w + b
        cache.append((x,z,shape))
        x = np.maximum(z,0) if i < 2 else z
    return x,cache


def gradients(logits, y, cache, params, cnn):
    prob = np.exp(logits-logits.max(1,keepdims=True))
    prob /= prob.sum(1,keepdims=True)
    prob[np.arange(len(y)),y] -= 1
    g = prob / len(y)
    grads = [None]*6
    for i in reversed(range(3)):
        x,z,shape = cache[i]
        if i < 2:
            g = g * (z>0)
        flat = g.reshape(-1,g.shape[-1])
        grads[2*i] = x.reshape(-1,x.shape[-1]).T @ flat
        grads[2*i+1] = flat.sum(0)
        if i:
            g = g @ params[2*i].T
            g = unpatch(g,shape) if cnn and i<2 else g.reshape(shape)
    return grads


def predict(x, params, cnn):
    return np.concatenate([forward(x[j:j+256],params,cnn)[0].argmax(1)
                           for j in range(0,len(x),256)])


def fit(cnn):
    rng = np.random.default_rng(42)
    dims = [(4,8),(32,16),(784,10)] if cnn else [(784,64),(64,32),(32,10)]
    params = []
    for a,b in dims:
        params.extend([(rng.normal(size=(a,b))*np.sqrt(2/a)).astype("float32"),
                       np.zeros(b,"float32")])
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    order = np.random.default_rng(7)
    best_acc, step = -1, 0
    name = "CNN" if cnn else "MLP"
    for epoch in range(1,7):
        ids = order.permutation(train)
        for j in range(0,len(ids),128):
            batch = ids[j:j+128]
            logits,cache = forward(images[batch],params,cnn)
            grads = gradients(logits,labels[batch],cache,params,cnn)
            step += 1
            for k,g in enumerate(grads):
                m[k] = .9*m[k]+.1*g
                v[k] = .999*v[k]+.001*g*g
                params[k] -= .001*(m[k]/(1-.9**step))/(np.sqrt(v[k]/(1-.999**step))+1e-8)
        score = (predict(images[val],params,cnn)==labels[val]).mean()
        history.append([name,epoch,score])
        print(name,epoch,score,flush=True)
        if score > best_acc:
            best_acc = score
            best = [p.copy() for p in params]
    predictions = []
    for dx in [0,-2,2]:
        shifted = np.roll(test,dx,axis=2)
        if dx < 0:
            shifted[:,:,dx:] = 0
        if dx > 0:
            shifted[:,:,:dx] = 0
        predictions.append(predict(shifted,best,cnn))
    return predictions


if __name__ == "__main__":
    images,labels,test,target = [read_data(s,k,h) for (s,k),h in zip(
        [(s,k) for s in ["train","t10k"] for k in ["images","labels"]],HASHES)]
    rng = np.random.default_rng(2026)
    val = np.concatenate([rng.permutation(np.flatnonzero(labels==c))[:600] for c in range(10)])
    train = np.setdiff1d(np.arange(len(labels)),val)
    history = []
    mlp,cnn = fit(False),fit(True)
    np.savetxt(OUT/"predictions.csv", np.column_stack([np.arange(len(test)),target,*mlp,*cnn]),
               delimiter=",",fmt="%d",header="index,true,mlp,mlp_left,mlp_right,cnn,cnn_left,cnn_right",comments="")
    with (OUT/"validation.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model","epoch","validation_accuracy"])
        writer.writerows(history)

