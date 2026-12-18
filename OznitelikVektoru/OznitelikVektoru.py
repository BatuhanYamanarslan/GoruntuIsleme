import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from skimage import data
from skimage.feature import hog

resim_yolu = None
roi1 = None
roi2 = None


def bolge_al(resim, koordinatlar):
    x, y, w, h = koordinatlar
    if min(x, y) < 0 or min(w, h) < 3 or x + w > resim.shape[1] or y + h > resim.shape[0]:
        raise ValueError("Bölge resmin içinde ve en az 3x3 piksel olmalı.")
    return resim[y:y + h, x:x + w]


def lbp_histogrami(gri):
    merkez = gri[1:-1, 1:-1]
    komsular = [
        gri[:-2, :-2], gri[:-2, 1:-1], gri[:-2, 2:], gri[1:-1, 2:],
        gri[2:, 2:], gri[2:, 1:-1], gri[2:, :-2], gri[1:-1, :-2]
    ]
    kod = np.zeros_like(merkez)
    for bit, komsu in enumerate(komsular):
        kod |= (komsu >= merkez).astype(np.uint8) << bit
    return np.bincount(kod.ravel(), minlength=256)


def normalize(vektor):
    vektor = np.asarray(vektor, dtype=np.float64).ravel()
    uzunluk = np.sqrt(np.sum(vektor ** 2))
    return vektor / uzunluk if uzunluk > 0 else vektor


def oznitelikler(roi):
    gri = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    renk = cv2.calcHist([roi], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3)
    boyutlu = cv2.resize(gri, (64, 64), interpolation=cv2.INTER_AREA)
    hog_vektoru = hog(boyutlu, orientations=9, pixels_per_cell=(8, 8),
                      cells_per_block=(2, 2), block_norm="L2-Hys", feature_vector=True)
    gx = cv2.Sobel(gri, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gri, cv2.CV_32F, 0, 1, ksize=3)
    buyukluk = cv2.magnitude(gx, gy)

    vektorler = {
        "RGB": normalize(renk),
        "LBP": normalize(lbp_histogrami(gri)),
        "HOG": normalize(hog_vektoru),
        "Gri": normalize(np.histogram(gri, bins=32, range=(0, 256))[0]),
        "Gradyan": normalize(np.histogram(buyukluk, bins=16, range=(0, 1020 * np.sqrt(2)))[0])
    }
    vektorler["Birlesik"] = np.concatenate(list(vektorler.values()))
    return vektorler


def oklid_uzakligi(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.size != b.size:
        raise ValueError("Vektörler aynı uzunlukta olmalı.")
    return float(np.sqrt(np.sum((a - b) ** 2)))


def main():
    if resim_yolu is None:
        resim = data.coffee()
    else:
        bgr = cv2.imread(resim_yolu, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Resim okunamadı. Dosya yolunu kontrol edin. {resim_yolu}")
        resim = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    h, w = resim.shape[:2]
    kenar = min(w // 2, max(3, 2 * h // 5))
    y = (h - kenar) // 2
    alan1 = roi1 if roi1 is not None else (w // 4 - kenar // 2, y, kenar, kenar)
    alan2 = roi2 if roi2 is not None else (3 * w // 4 - kenar // 2, y, kenar, kenar)
    bolge1 = bolge_al(resim, alan1)
    bolge2 = bolge_al(resim, alan2)
    v1 = oznitelikler(bolge1)
    v2 = oznitelikler(bolge2)

    print(f"{'Öznitelik':<14}{'Boyut':>7}{'Öklid uzaklığı':>18}")
    for ad in v1:
        print(f"{ad:<14}{v1[ad].size:>7}{oklid_uzakligi(v1[ad], v2[ad]):>18.6f}")

    kayit = {f"roi{i}_{ad}": v for i, grup in enumerate((v1, v2), 1) for ad, v in grup.items()}
    np.savez_compressed("oznitelik_vektorleri.npz", alan1=alan1, alan2=alan2, **kayit)

    fig, eksen = plt.subplots(1, 3, figsize=(11, 4), gridspec_kw={"width_ratios": [2, 1, 1]})
    eksen[0].imshow(resim)
    eksen[0].set_title("Seçilen bölgeler")
    for i, (alan, bolge, renk) in enumerate([(alan1, bolge1, "deepskyblue"), (alan2, bolge2, "limegreen")], 1):
        x, y, w, h = alan
        eksen[0].add_patch(Rectangle((x - 0.5, y - 0.5), w, h, fill=False, edgecolor=renk, linewidth=2))
        eksen[i].imshow(bolge)
        eksen[i].set_title(f"ROI {i}", color=renk)
    for ax in eksen:
        ax.axis("off")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()