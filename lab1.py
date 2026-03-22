import cv2
import numpy as np
import matplotlib.pyplot as plt


def read_img_rgb(path_to_img: str) -> np.ndarray:
    return cv2.cvtColor(cv2.imread(path_to_img), cv2.COLOR_BGR2RGB)


def read_watermark(path_to_watermark: str) -> np.ndarray:
    return cv2.imread(path_to_watermark, cv2.IMREAD_UNCHANGED)


def plot_for_task_1(C, W, Cp):
    fig, axs = plt.subplots(2, 3)
    fig.set_size_inches(15, 8)
    axs[0, 0].imshow(C)
    axs[0, 0].set_title("Исходное изображение")
    axs[0, 1].imshow(W, cmap='grey', vmin=0, vmax=255)
    axs[0, 1].set_title("Встраиваемый ЦВЗ")
    axs[0, 2].imshow(C[:, :, 0], cmap='Reds')
    axs[0, 2].set_title("Оригинальный Red канал")
    axs[1, 0].imshow(C[:, :, 2], cmap='Blues')
    axs[1, 0].set_title("Оригинальный Blue канал")
    axs[1, 1].imshow(Cp)
    axs[1, 1].set_title("Изображение с ЦВЗ")
    axs[1, 2].imshow(Cp[:, :, 0], cmap='Reds')
    axs[1, 2].set_title("Изменённый Red канал")
    fig.suptitle('СВИ-1: Blue-2 XOR Red-1 (вариант 16)')
    plt.show()


def plot_for_task_2(C, W, Cp, watermark_extracted):
    fig, axs = plt.subplots(1, 4)
    fig.set_size_inches(18, 5)
    axs[0].imshow(C)
    axs[0].set_title("Исходное изображение")
    axs[1].imshow(Cp)
    axs[1].set_title("Изображение с ЦВЗ")
    axs[2].imshow(W, cmap='grey', vmin=0, vmax=255)
    axs[2].set_title("Встраиваемый ЦВЗ")
    axs[3].imshow(watermark_extracted * 255, cmap='grey', vmin=0, vmax=255)
    axs[3].set_title("Извлечённый ЦВЗ")
    fig.suptitle('СВИ-1: извлечение (вариант 16)')
    plt.show()


def plot_for_task_3(C, W, Cp):
    fig, axs = plt.subplots(2, 3)
    fig.set_size_inches(15, 8)

    # Cyan-канал = среднее G и B для визуализации
    cyan_orig = ((C[:, :, 1].astype(int) + C[:, :, 2].astype(int)) // 2).astype(np.uint8)
    cyan_cp   = ((Cp[:, :, 1].astype(int) + Cp[:, :, 2].astype(int)) // 2).astype(np.uint8)

    axs[0, 0].imshow(C)
    axs[0, 0].set_title("Исходное изображение")
    axs[0, 1].imshow(W, cmap='grey', vmin=0, vmax=255)
    axs[0, 1].set_title("Встраиваемый ЦВЗ")
    axs[0, 2].imshow(cyan_orig, cmap='gray')
    axs[0, 2].set_title("Оригинальный Cyan канал")
    axs[1, 0].imshow(Cp)
    axs[1, 0].set_title("Изображение с ЦВЗ")
    axs[1, 1].imshow(cyan_cp, cmap='gray')
    axs[1, 1].set_title("Изменённый Cyan канал")
    fig.suptitle('СВИ-4: SimpleQIM Cyan (вариант 16)')
    plt.show()


def plot_for_task_4(W, watermark_extracted):
    fig, axs = plt.subplots(1, 2)
    fig.set_size_inches(10, 5)
    axs[0].imshow(W, cmap='grey', vmin=0, vmax=255)
    axs[0].set_title("Встраиваемый ЦВЗ")
    axs[1].imshow(watermark_extracted * 255, cmap='grey', vmin=0, vmax=255)
    axs[1].set_title("Извлечённый ЦВЗ")
    fig.suptitle('СВИ-4: SimpleQIM извлечение (вариант 16)')
    plt.show()


# ===================== АЛГОРИТМЫ =====================

VAR = 16
DELTA = 4 + 4 * (VAR % 3)  # = 8


def task_1(C: np.ndarray, W: np.ndarray) -> np.ndarray:
    """
    СВИ-1: встраивание в виртуальную плоскость Blue-2 XOR Red-1.
    Модифицируем Red-1, т.к. она менее значима (вес 2 против 4 у Blue-2).
    Метод (3.4) — побитовое сложение (XOR).
    """
    Cp = C.copy()

    # Разбиваем каналы Red и Blue на битовые плоскости
    bits_red  = np.unpackbits(Cp[:, :, 0], bitorder='little').reshape((512, 512, 8))
    bits_blue = np.unpackbits(Cp[:, :, 2], bitorder='little').reshape((512, 512, 8))

    # Нормализуем ЦВЗ: 255 → 1
    w = W.copy()
    w[w == 255] = 1

    # Виртуальная плоскость до встраивания: Blue-2 XOR Red-1
    virtual_before = bits_blue[:, :, 1] ^ bits_red[:, :, 0]

    # Встраиваем в виртуальную плоскость:
    # virtual_after = virtual_before XOR w
    # Так как мы меняем Red-1, а Blue-2 остаётся прежней:
    # virtual_after = Blue-2 XOR Red-1_new
    # => Red-1_new = Blue-2 XOR virtual_after = Blue-2 XOR virtual_before XOR w
    bits_red[:, :, 0] = bits_blue[:, :, 1] ^ virtual_before ^ w

    # Собираем Red канал обратно
    Cp[:, :, 0] = np.packbits(bits_red.reshape((512, 512 * 8)), bitorder='little').reshape((512, 512))

    plot_for_task_1(C, W, Cp)
    return Cp


def task_2(C: np.ndarray, Cp: np.ndarray, W: np.ndarray) -> np.ndarray:
    """
    СВИ-1: извлечение из виртуальной плоскости Blue-2 XOR Red-1.
    Виртуальная плоскость оригинала XOR виртуальная плоскость с ЦВЗ = ЦВЗ.
    """
    bits_red_orig  = np.unpackbits(C[:, :, 0],  bitorder='little').reshape((512, 512, 8))
    bits_blue_orig = np.unpackbits(C[:, :, 2],  bitorder='little').reshape((512, 512, 8))
    bits_red_cp    = np.unpackbits(Cp[:, :, 0], bitorder='little').reshape((512, 512, 8))
    bits_blue_cp   = np.unpackbits(Cp[:, :, 2], bitorder='little').reshape((512, 512, 8))

    # Виртуальные плоскости
    virtual_orig = bits_blue_orig[:, :, 1] ^ bits_red_orig[:, :, 0]
    virtual_cp   = bits_blue_cp[:, :, 1]  ^ bits_red_cp[:, :, 0]

    # ЦВЗ = разница виртуальных плоскостей
    watermark = virtual_orig ^ virtual_cp

    plot_for_task_2(C, W, Cp, watermark)
    return watermark


def task_3(C: np.ndarray, W: np.ndarray) -> np.ndarray:
    """
    СВИ-4: SimpleQIM в канал Cyan (= одновременно G и B каналы).
    Метод (3.13): θ = c mod δ
    Формула: c' = floor(c / 2δ) * 2δ + w*δ + θ
    """
    Cp = C.copy().astype(np.float64)

    w = W.copy().astype(np.float64)
    w[w == 255] = 1

    # Cyan = среднее Green и Blue
    cyan = (C[:, :, 1].astype(np.float64) + C[:, :, 2].astype(np.float64)) / 2.0

    # θ по формуле (3.13) — ИСПРАВЛЕННЫЙ баг: делим на delta, не на var
    theta = cyan % DELTA

    # Встраивание
    cyan_new = np.floor(cyan / (2 * DELTA)) * (2 * DELTA) + w * DELTA + theta

    # Клипуем чтобы не выйти за пределы [0, 255]
    cyan_new = np.clip(cyan_new, 0, 255).astype(np.uint8)

    # Записываем обратно в оба канала G и B
    Cp[:, :, 1] = cyan_new
    Cp[:, :, 2] = cyan_new
    Cp = Cp.astype(np.uint8)

    plot_for_task_3(C, W, Cp)
    return Cp


def task_4(C: np.ndarray, Cp: np.ndarray, W: np.ndarray) -> np.ndarray:
    """
    СВИ-4: извлечение из Cyan канала.
    Формула: w = (c' - θ - floor(c / 2δ) * 2δ) / δ
    """
    cyan_orig = (C[:, :, 1].astype(np.float64)  + C[:, :, 2].astype(np.float64))  / 2.0
    cyan_cp   = (Cp[:, :, 1].astype(np.float64) + Cp[:, :, 2].astype(np.float64)) / 2.0

    theta = cyan_orig % DELTA

    watermark = (cyan_cp - theta - np.floor(cyan_orig / (2 * DELTA)) * (2 * DELTA)) / DELTA
    watermark = np.clip(np.round(watermark), 0, 1).astype(np.uint8)

    plot_for_task_4(W, watermark)
    return watermark


# ===================== MAIN =====================

def main():
    path_to_img = 'Files/baboon.tif'
    path_to_watermark = 'Files/ornament.tif'

    C = read_img_rgb(path_to_img)
    W = read_watermark(path_to_watermark)

    print(f"Вариант {VAR}, delta = {DELTA}")

    # СВИ-1
    Cp1 = task_1(C, W)
    task_2(C, Cp1, W)

    # СВИ-4
    Cp2 = task_3(C, W)
    task_4(C, Cp2, W)


if __name__ == '__main__':
    main()