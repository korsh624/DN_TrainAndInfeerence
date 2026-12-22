import argparse
from pathlib import Path
import cv2


def main():
    parser = argparse.ArgumentParser(description="YOLOv4-tiny on CPU")
    parser.add_argument("weights")
    parser.add_argument("source", help="image, video or camera index")
    parser.add_argument("--cfg", default="model.cfg")
    parser.add_argument("--names", default="obj.names")
    parser.add_argument("--size", type=int, default=320)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--output", help="annotated image or MJPG AVI")
    args = parser.parse_args()
    if args.size <= 0 or args.size % 32:
        parser.error("--size must be a positive multiple of 32")
    names = Path(args.names).read_text(encoding="utf-8-sig").splitlines()
    cv2.setNumThreads(4)
    net = cv2.dnn.readNetFromDarknet(args.cfg, args.weights)
    model = cv2.dnn_DetectionModel(net)
    model.setInputParams(scale=1/255, size=(args.size, args.size), swapRB=True)

    def annotate(frame):
        ids, scores, boxes = model.detect(frame, args.conf, 0.45)
        for index, score, box in zip(ids, scores, boxes):
            x, y, w, h = map(int, box)
            label = f"{names[int(index)]} {float(score):.2f}"
            print(label, x, y, w, h, flush=True)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (40, 220, 60), 2)
            cv2.putText(frame, label, (max(x, 0), max(y-5, 18)),
                        cv2.FONT_HERSHEY_SIMPLEX, .55, (40, 220, 60), 2)

    src = args.source
    if Path(src).suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
        frame = cv2.imread(src)
        if frame is None:
            parser.error("Cannot read image")
        annotate(frame)
        if not cv2.imwrite(args.output or "result.jpg", frame):
            parser.error("Cannot write image")
        return

    cap = cv2.VideoCapture(int(src) if src.isdecimal() else src)
    writer = None
    try:
        ok, frame = cap.read()
        if not ok:
            parser.error("Cannot read video or camera")
        if args.output:
            writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"MJPG"),
                                     cap.get(cv2.CAP_PROP_FPS) or 10, frame.shape[1::-1])
            if not writer.isOpened():
                parser.error("Cannot open output AVI")
        while ok:
            annotate(frame)
            if writer is not None:
                writer.write(frame)
            else:
                cv2.imshow("Detection", frame)
                if cv2.waitKey(1) & 255 in (27, ord("q")):
                    break
            ok, frame = cap.read()
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        else:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
