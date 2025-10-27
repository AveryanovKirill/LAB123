import cv2
import numpy as np
import matplotlib.pyplot as plt

# === 1. Медианный фильтр (видеопоток с камеры) ===
def median_filter_camera(kernel_size=5):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Не удалось открыть камеру")
        return
    print("Нажмите 'q' для выхода")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        filtered = cv2.medianBlur(frame, kernel_size)
        cv2.imshow("Original", frame)
        cv2.imshow("Median Filtered", filtered)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# === 2–6. Обработка изображения ===
def process_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError("Изображение не найдено")

    # Гауссово размытие
    blurred = cv2.GaussianBlur(img, (5, 5), 0)

    # Повышение резкости — метод свертки
    kernel = np.array([[0, -1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]])
    sharpened = cv2.filter2D(img, -1, kernel)

    # Маска нерезкости
    blurred_for_mask = cv2.GaussianBlur(img, (5, 5), 0)
    sharpened_unsharp = cv2.addWeighted(img, 1.5, blurred_for_mask, -0.5, 0)

    # Оператор Собеля
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sobel = cv2.Sobel(gray, cv2.CV_64F, 1, 1, ksize=5)
    sobel = cv2.convertScaleAbs(sobel)
    sobel_color = cv2.cvtColor(sobel, cv2.COLOR_GRAY2BGR)

    # Собственный фильтр
    custom_kernel = np.array([[-1, -1, -1],
                              [2, 2, 2],
                              [-1, -1, -1]])
    custom_filtered = cv2.filter2D(img, -1, custom_kernel)

    # Комбинирование
    combined = cv2.addWeighted(blurred, 0.5, sobel_color, 0.5, 0)
    combined = cv2.addWeighted(combined, 0.5, sharpened_unsharp, 0.5, 0)

    # Отображение результатов
    show_images(img, blurred, sobel_color, sharpened_unsharp, combined,
                sharpened, custom_filtered)

def show_images(original, blurred, edges, sharpened, combined, sharpened_conv, custom):
    plt.figure(figsize=(14, 8))
    titles = ["Оригинал", "Гауссово размытие", "Собель (границы)",
              "Резкость (unsharp)", "Комбинация", "Резкость (kernel)", "Собственный фильтр"]
    images = [original, blurred, edges, sharpened, combined, sharpened_conv, custom]

    for i, (title, img) in enumerate(zip(titles, images)):
        plt.subplot(2, 4, i + 1)
        plt.title(title)
        plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        plt.axis('off')

    plt.tight_layout()
    plt.show()
