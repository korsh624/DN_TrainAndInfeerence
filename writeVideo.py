
import cv2

# Подключение камеры
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

# Настройка разрешения камеры
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    print("Ошибка подключения камеры")
    exit()

# Получение параметров изображения
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 30

# Настройка кодека
fourcc = cv2.VideoWriter_fourcc(*'mp4v')

# Создание объекта записи видео
out = cv2.VideoWriter(
    'ex/video.mp4', fourcc, fps, (width, height)
)

if not out.isOpened():
    print("Ошибка создания видеофайла")
    cap.release()
    exit()

print("Запись началась. Для остановки нажмите Q")

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # Запись кадра в файл
    out.write(frame)

    # Отображение изображения
    cv2.imshow("Camera", frame)

    # Выход по нажатию Q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Освобождение ресурсов
cap.release()
out.release()
cv2.destroyAllWindows()

print("Видео сохранено")