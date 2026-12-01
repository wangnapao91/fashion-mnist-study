"""Reproducible reference experiment. Run from any directory with Python and NumPy."""
import csv
import gzip
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from shutil import copyfileobj
from PIL import Image, ImageDraw

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "reproduction_results"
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


BASE = "https://fashion-mnist.s3.eu-central-1.amazonaws.com/"
FILES = ["train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
         "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"]


def prepare(directory):
    directory.mkdir(exist_ok=True)
    for name, expected in zip(FILES, HASHES, strict=True):
        path = directory / name
        if path.exists() and hashlib.md5(path.read_bytes()).hexdigest() == expected:
            print("Verified", name)
            continue
        with NamedTemporaryFile(dir=directory, delete=False) as tmp:
            partial = Path(tmp.name)
        try:
            with urlopen(BASE + name, timeout=120) as response, partial.open("wb") as output:
                copyfileobj(response, output)
            if hashlib.md5(partial.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Checksum mismatch: {name}")
            partial.replace(path)
            print("Downloaded and verified", name)
        finally:
            partial.unlink(missing_ok=True)



def analyze():
    names = ["T-shirt/top","Trouser","Pullover","Dress","Coat","Sandal","Shirt","Sneaker","Bag","Ankle boot"]
    rows = np.loadtxt(OUT/"predictions.csv",delimiter=",",skiprows=1,dtype=int)
    images = read_data("t10k","images",HASHES[2])
    y = rows[:,1]
    for name,col in [("MLP",2),("CNN",5)]:
        cm = np.bincount(10*y+rows[:,col],minlength=100).reshape(10,10)
        np.savetxt(OUT/f"{name}_confusion.csv",cm,fmt="%d",delimiter=",",header=",".join(names),comments="")
        print(name, "original/left/right", (rows[:,col:col+3]==y[:,None]).mean(0))
        print("recall", cm.diagonal()/cm.sum(1))
        np.fill_diagonal(cm,0)
        for idx in np.argsort(cm.ravel())[-3:][::-1]:
            a,b = divmod(idx,10)
            print(names[a], "->",names[b],cm[a,b])
    board = Image.new("RGB",(720,360),"white")
    draw = ImageDraw.Draw(board)
    for row, mask in enumerate([(rows[:,2]!=y)&(rows[:,5]==y),(rows[:,2]!=y)&(rows[:,5]!=y)]):
        for col,idx in enumerate(np.flatnonzero(mask)[:5]):
            x,t = 144*col,180*row
            board.paste(Image.fromarray(images[idx]).resize((100,100),Image.Resampling.NEAREST),(x+5,t))
            draw.multiline_text((x+5,t+102),f"#{idx} {names[y[idx]]}\nMLP {names[rows[idx,2]]}\nCNN {names[rows[idx,5]]}",fill="black")
    board.save(OUT/"cases.png")

    # Paired tests use the same test indices under all three conditions.
    mlp_ok = rows[:, 2] == y
    cnn_ok = rows[:, 5] == y
    print("Both correct / MLP only / CNN only / both wrong:",
          (mlp_ok & cnn_ok).sum(), (mlp_ok & ~cnn_ok).sum(),
          (~mlp_ok & cnn_ok).sum(), (~mlp_ok & ~cnn_ok).sum())
    for direction, offset, strip in [("left", 1, images[:, :, :2]),
                                     ("right", 2, images[:, :, -2:])]:
        empty = strip.max(axis=(1, 2)) == 0
        for mask, group in [(empty, "zero border"), (~empty, "nonzero border")]:
            columns = [2, 2 + offset, 5, 5 + offset]
            accuracy = (rows[mask][:, columns] == y[mask, None]).mean(axis=0)
            print(direction, group, mask.sum(), "MLP orig/shift, CNN orig/shift", accuracy)


if __name__ == "__main__":
    prepare(ROOT / "dataset")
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
    analyze()
    print("Results:", OUT)
