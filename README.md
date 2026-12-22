# Darknet в Colab

Выберите GPU в Colab, откройте Darknet.ipynb и выполните все ячейки. train_colab.py содержит тот же код. На Google Диске ожидается Мой диск/myml/любой.zip. Если архивов несколько, задайте ARCHIVE.

Пример содержимого ZIP

    dataset/classes.txt
    dataset/images/train/001.jpg
    dataset/labels/train/001.txt
    dataset/images/val/002.jpg
    dataset/labels/val/002.txt

Можно хранить txt рядом с картинками. Каждая строка содержит номер класса от нуля, центр X, центр Y, ширину и высоту в долях изображения. Для пустого кадра нужен пустой txt. В classes.txt по одному имени на строку в порядке номеров. Также поддерживаются obj.names и data.yaml с names. Без папки val или valid скрипт автоматически выделяет около 20% для проверки. Папку test пропускает.

После обрыва снова выполните ячейки с тем же архивом. Скрипт ищет model_last.weights в myml. При смене данных задайте новый PREFIX и используйте соответствующие имена файлов с --cfg и --names.

## Raspberry Pi OS

Скопируйте infer.py, model.cfg, obj.names и model_best.weights из результатов обучения в одну папку на Pi. Если лучших весов нет, подставьте model_final.weights или model_last.weights. Выполните в этой папке

    sudo apt update
    sudo apt install -y python3-opencv
    python3 infer.py model_best.weights photo.jpg
    python3 infer.py model_best.weights video.mp4 --output result.avi
    python3 infer.py model_best.weights 0

Фото сохраняется в result.jpg. Для USB-камеры с индексом 0 выход по Q или Esc. Без рабочего стола добавьте --output camera.avi и остановите Ctrl+C. Для камеры CSI нужен доступ через OpenCV VideoCapture. Порог задаётся через --conf 0.35. Для снижения нагрузки попробуйте --size 256.
