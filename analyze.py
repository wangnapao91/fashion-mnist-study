from experiment import OUT, HASHES, read_data
import numpy as np
from PIL import Image, ImageDraw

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
