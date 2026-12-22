"""Convert LabelMe JSON files to a Darknet detection dataset for Darknet.ipynb."""
import argparse
import base64
import io
import json
import math
from pathlib import Path
import tempfile
import zipfile

from PIL import Image, ImageOps


def boxes(shapes, width, height):
    groups = {}
    for i, shape in enumerate(shapes):
        label = shape["label"].strip()
        if not label or len(label.splitlines()) != 1:
            raise ValueError(f"Некорректная метка фигуры {i+1}")
        kind = shape.get("shape_type") or "polygon"
        points = [(float(x), float(y)) for x, y in shape["points"]]
        if not all(math.isfinite(v) for p in points for v in p):
            raise ValueError("Некорректные координаты")
        if kind == "circle" and len(points) == 2:
            (x, y), edge = points
            r = math.dist((x, y), edge)
            points = [(x-r, y-r), (x+r, y+r)]
        elif not ((kind == "rectangle" and len(points) == 2) or
                  (kind in ("polygon", "rotation") and len(points) >= 3)):
            raise ValueError(f"Фигура {i+1}: неподдерживаемый тип или число точек ({kind})")
        group = shape.get("group_id")
        key = (label, ("single", i) if group is None else ("group", group))
        groups.setdefault(key, []).extend(points)
    for (label, _), points in groups.items():
        xs, ys = zip(*points)
        left, right = max(0, min(xs)), min(width, max(xs))
        top, bottom = max(0, min(ys)), min(height, max(ys))
        if left >= right or top >= bottom:
            raise ValueError(f"Пустая рамка или объект вне кадра ({label})")
        yield label, ((left+right)/(2*width), (top+bottom)/(2*height),
                      (right-left)/width, (bottom-top)/height)


def picture(path, data, root):
    if data.get("imageData"):
        return io.BytesIO(base64.b64decode(data["imageData"]))
    ref = Path(data["imagePath"].replace(chr(92), "/"))
    for candidate in (path.parent/ref, path.parent/ref.name):
        candidate = candidate.resolve()
        if candidate.is_relative_to(root) and candidate.is_file():
            return candidate
    raise ValueError(f"Изображение {ref.name} не найдено внутри исходной папки")


def convert(root, target, classes):
    root = root.resolve()
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() == ".json" and p.is_file())
    if not files:
        raise ValueError("Нет JSON-файлов LabelMe")
    names = None
    if classes:
        names = [s.strip() for s in classes.read_text(encoding="utf-8-sig").splitlines()]
        if not names or "" in names or len(set(names)) != len(names):
            raise ValueError("Проверьте список классов")
    if target.exists():
        raise ValueError(f"{target} уже существует. Выберите другое имя через -o")
    target.parent.mkdir(parents=True, exist_ok=True)
    records, found = [], set()
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        archive = Path(tmp)/"dataset.zip"
        with zipfile.ZipFile(archive, "w") as z:
            for i, path in enumerate(files):
                try:
                    data = json.loads(path.read_text(encoding="utf-8-sig"))
                    dirs = set(part.lower() for part in path.relative_to(root).parts[:-1])
                    split = next((s+"/" for s in ("test","valid","val","validation","train") if s in dirs), "")
                    stem = f"dataset/{split}{i:06d}"
                    with Image.open(picture(path, data, root)) as original:
                        im = ImageOps.exif_transpose(original)
                        if im.size != (data.get("imageWidth", im.width), data.get("imageHeight", im.height)):
                            raise ValueError("Размер фото отличается от указанного в JSON")
                        objects = list(boxes(data["shapes"], *im.size))
                        with z.open(stem+".png", "w") as stream:
                            im.convert("RGB").save(stream, format="PNG")
                    records.append((stem, objects))
                    found.update(label for label, _ in objects)
                except Exception as exc:
                    raise ValueError(f"{path}: {exc}") from exc
            if not found:
                raise ValueError("Нет размеченных объектов")
            if names is None:
                names = sorted(found)
            ids = {name: i for i, name in enumerate(names)}
            if found - ids.keys():
                raise ValueError(f"Неизвестные классы {sorted(found - ids.keys())}")
            z.writestr("dataset/classes.txt", "\n".join(names)+"\n")
            for stem, objects in records:
                rows = [str(ids[label])+" "+" ".join(f"{v:.12g}" for v in coords)+"\n"
                        for label, coords in objects]
                z.writestr(stem+".txt", "".join(rows))
        archive.rename(target)
    print(f"{target} — кадров {len(records)}, объектов {sum(len(o) for _,o in records)}")
    for name, index in ids.items():
        print(index, name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Папка с JSON и изображениями LabelMe")
    parser.add_argument("-o", "--output", type=Path, default=Path("ex/dataset.zip"))
    parser.add_argument("--classes", type=Path, help="Файл с фиксированным порядком классов")
    args = parser.parse_args()
    try:
        convert(args.folder, args.output, args.classes)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
