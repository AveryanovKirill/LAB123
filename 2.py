import cv2
import matplotlib.pyplot as plt

def canny_edges(image_path, low=100, high=200):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError("Изображение не найдено")

    edges = cv2.Canny(img, low, high)

    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.title("Оригинал")
    plt.imshow(img, cmap='gray')
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.title("Canny edges")
    plt.imshow(edges, cmap='gray')
    plt.axis('off')

    plt.show()

if __name__ == "__main__":
    canny_edges("I.jpg")
