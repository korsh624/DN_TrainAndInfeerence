from google.colab import drive
from pathlib import Path
import tempfile, subprocess, random, re, zipfile, yaml, torch

ARCHIVE = ""  # Если ZIP несколько, укажите имя с расширением
CLASSES = []  # Например ["cat", "dog"], если нет файла имён
PREFIX = "model"  # Для нового обучения задайте другое имя
drive.mount("/content/drive")
out = Path("/content/drive/MyDrive/myml")
assert out.is_dir(), out
assert re.fullmatch("[a-zA-Z0-9_-]+", PREFIX)
assert torch.cuda.is_available(), "Выберите GPU в настройках среды Colab"
work = Path(tempfile.mkdtemp(dir="/content"))
archives = [out/ARCHIVE] if ARCHIVE else list(out.glob("*.[zZ][iI][pP]"))
assert len(archives)==1, "Укажите ARCHIVE"
with zipfile.ZipFile(archives[0]) as z:
    z.extractall(work)
root = work/"dataset"
assert root.is_dir(), "В корне ZIP нужна папка dataset"
# %%
names = CLASSES.copy()
if not names:
    for filename in ["obj.names","classes.txt","data.yaml","data.yml"]:
        file = root/filename
        if file.exists():
            raw = file.read_text(encoding="utf-8-sig")
            if filename.startswith("data."):
                names = yaml.safe_load(raw)["names"]
                if isinstance(names, dict):
                    names = [names[i] for i in range(len(names))]
            else:
                names = raw.strip().splitlines()
            break
assert names and all(str(s).strip() for s in names), "Задайте CLASSES"
n = len(names)
pairs = work/"pairs"
pairs.mkdir(exist_ok=True)
train, valid, seen = [], [], set()
for i, p in enumerate(sorted(root.rglob("*"))):
    if p.suffix.lower() not in [".jpg",".jpeg",".png",".bmp"]:
        continue
    parts = p.relative_to(root).parts[:-1]
    dirs = set(map(str.lower, parts))
    if "test" in dirs:
        continue
    label = p.with_suffix(".txt")
    if not label.exists():
        label = root.joinpath(*["labels" if d=="images" else d for d in parts], label.name)
    assert label.is_file(), f"Нет разметки {p}"
    rows = []
    for line in label.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        c,x,y,w,h = line.split()
        c = int(c)
        assert 0<=c<n and all(0<=float(v)<=1 for v in (x,y,w,h)) and min(float(w),float(h))>0, (label,line)
        seen.add(c)
        rows.append(line)
    dest = pairs/f"{i}{p.suffix.lower()}"
    if not dest.exists():
        dest.hardlink_to(p)
    dest.with_suffix(".txt").write_text("\n".join(rows)+"\n")
    (valid if dirs & {"val","valid","validation"} else train).append(str(dest))
assert seen and train, "Проверьте изображения и разметку"
if not valid:
    random.Random(42).shuffle(train)
    k = max(1,len(train)//5)
    valid, train = train[:k], train[k:]
assert train, "Нужно хотя бы два изображения"
for key, items in [("train", train), ("valid", valid)]:
    (work/f"{key}.txt").write_text("\n".join(items)+"\n")
print(names, "train",len(train),"valid",len(valid))
# %%
def run(*args):
    subprocess.run(args,cwd=work,check=True)

repo = work/"darknet"
if not repo.exists():
    run("git","clone","--depth","1","https://github.com/AlexeyAB/darknet.git")
arch = "%d%d" % torch.cuda.get_device_capability()
run("make","-C",repo,"-j2","GPU=1","CUDNN=0","OPENCV=0",f"ARCH=-gencode arch=compute_{arch},code=sm_{arch}")
# %%
cfg = (repo/"cfg/yolov4-tiny-custom.cfg").read_text()
limit = max(6000,2000*n)
for key,value in dict(width=320,height=320,subdivisions=16,classes=n,max_batches=limit,
                      steps=f"{limit*8//10},{limit*9//10}").items():
    cfg,count = re.subn(rf"(?m)^{key} *=.*$",f"{key}={value}",cfg)
    assert count == (2 if key=="classes" else 1)
assert cfg.count("filters=255")==2
cfg = cfg.replace("filters=255",f"filters={3*(n+5)}")
config = out/f"{PREFIX}.cfg"
labels = out/("obj.names" if PREFIX=="model" else PREFIX+".names")
for path,content in [(config,cfg),(labels,"\n".join(map(str,names))+"\n")]:
    if path.exists():
        assert path.read_text()==content, f"{path} отличается. Измените PREFIX"
    else:
        path.write_text(content)
data = work/"obj.data"
data.write_text(f"classes={n}\ntrain={work}/train.txt\nvalid={work}/valid.txt\nnames={labels}\nbackup={out}\n")
# %%
weights = out/f"{PREFIX}_last.weights"
if not weights.exists():
    weights = work/"yolov4-tiny.conv.29"
    run("curl","-fL","--retry","3","-o",weights,"https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v4_pre/yolov4-tiny.conv.29")
print("Начальные веса", weights)
run(repo/"darknet","detector","train",data,config,weights,"-dont_show","-map")
