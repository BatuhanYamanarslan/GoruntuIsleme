import cv2
import numpy as np
import matplotlib.pyplot as plt
import json
import csv
import zipfile
from pathlib import Path
from time import perf_counter
from collections import Counter

cv2.setNumThreads(2)

klasor = Path("template_matching_veri_seti")
zip_yolu = Path("template_matching_veri_seti.zip")
if not (klasor / "fikstur_A.png").exists():
    if not zip_yolu.exists():
        raise FileNotFoundError("template_matching_veri_seti.zip dosyasini yukleyin.")
    with zipfile.ZipFile(zip_yolu) as z:
        z.extractall(klasor)

cikti = Path("template_matching_sonuclari")
cikti.mkdir(exist_ok=True)

def oku(ad):
    resim = cv2.imread(str(klasor / ad), cv2.IMREAD_GRAYSCALE)
    if resim is None:
        raise ValueError(ad)
    return resim

def json_oku(ad):
    with open(klasor / ad, encoding="utf-8") as f:
        return json.load(f)

def tablo(ad, baslik, satirlar):
    with open(cikti / ad, "w", newline="", encoding="utf-8-sig") as f:
        yazar = csv.writer(f)
        yazar.writerow(baslik)
        yazar.writerows(satirlar)

def kaydet(fig, ad):
    fig.tight_layout()
    fig.savefig(cikti / ad, dpi=140)
    plt.show()
    plt.close(fig)

def en_iyi(skor, dusuk=False):
    mn, mx, mnxy, mxxy = cv2.minMaxLoc(skor)
    return (mnxy, mn) if dusuk else (mxxy, mx)

def kutular(skor, w, h, esik, dy=0):
    yerel = cv2.dilate(skor, np.ones((5, 5), np.uint8))
    ys, xs = np.where((skor >= esik) & (skor == yerel))
    boxes = [[int(x), int(y+dy), w, h] for x, y in zip(xs, ys)]
    scores = skor[ys, xs].tolist()
    if not boxes:
        return []
    ids = cv2.dnn.NMSBoxes(boxes, scores, float(esik)-1e-7, 0.3)
    return [(boxes[i], scores[i]) for i in np.asarray(ids).reshape(-1).astype(int)]

def korelasyon(g, t):
    h, w = t.shape
    boyut = (g.shape[0]+h-1, g.shape[1]+w-1)
    a = np.fft.rfft2(g, s=boyut, axes=(0, 1))
    b = np.fft.rfft2(t[::-1, ::-1], s=boyut, axes=(0, 1))
    return np.fft.irfft2(a*b, s=boyut, axes=(0, 1))[h-1:g.shape[0], w-1:g.shape[1]]

def pencere_toplam(g, h, w):
    s = np.pad(g, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return s[h:, w:] - s[:-h, w:] - s[h:, :-w] + s[:-h, :-w]

def my_ssd(g, t):
    g, t = g.astype(np.float64), t.astype(np.float64)
    h, w = t.shape
    return np.maximum(pencere_toplam(g*g, h, w) + np.sum(t*t) - 2*korelasyon(g, t), 0)

def my_ncc(g, t):
    g, t = g.astype(np.float64), t.astype(np.float64)
    h, w = t.shape
    n = h*w
    t = t-t.mean()
    s = pencere_toplam(g, h, w)
    varyans = np.maximum(pencere_toplam(g*g, h, w)-s*s/n, 0)
    payda = np.sqrt(varyans*np.sum(t*t))
    if np.sum(t*t) < 1e-12:
        return np.ones_like(s)
    r = np.divide(korelasyon(g, t), payda, out=np.zeros_like(s), where=payda>1e-12)
    return np.clip(r, -1, 1)

def sure(f, *args):
    sureler = []
    for _ in range(3):
        bas = perf_counter()
        sonuc = f(*args)
        sureler.append((perf_counter()-bas)*1000)
    return sonuc, float(np.median(sureler))

def merkez(k):
    x, y, w, h = k
    return x+w/2, y+h/2

def cepler():
    return [(r, s, 100+110*s, 100+110*r) for r in range(4) for s in range(6)]

def gercek_durum(p):
    if p["durum"] == "bos":
        return "bos"
    if p["durum"] == "kusurlu":
        return "kusurlu"
    return "ters/egik" if p.get("aci_derece", 0) else "dogru"

def cep_eslesmesi(k, x, y):
    cx, cy = merkez(k)
    return abs(cx-x)<=15 and abs(cy-y)<=15

a, b, t = oku("fikstur_A.png"), oku("fikstur_B.png"), oku("sablon_parca.png")
h, w = t.shape
yontemler = ["TM_SQDIFF", "TM_SQDIFF_NORMED", "TM_CCORR", "TM_CCORR_NORMED", "TM_CCOEFF", "TM_CCOEFF_NORMED"]
fig, ax = plt.subplots(2, 6, figsize=(23, 7))
tek_satirlar = []
dogru_a = json_oku("fikstur_A_dogru_cevap.json")["cepler"]
for i, ad in enumerate(yontemler):
    m = getattr(cv2, ad)
    skor = cv2.matchTemplate(a, t, m)
    (x, y), deger = en_iyi(skor, i<2)
    resim = cv2.cvtColor(a, cv2.COLOR_GRAY2RGB)
    cv2.rectangle(resim, (x, y), (x+w-1, y+h-1), (0, 255, 0), 3)
    dogru = any(gercek_durum(p)=="dogru" and cep_eslesmesi((x,y,w,h), *p["merkez_xy"]) for p in dogru_a)
    tek_satirlar.append([ad, x, y, deger, dogru])
    ax[0, i].imshow(skor, cmap="viridis_r" if i<2 else "viridis")
    ax[0, i].set_title(ad, fontsize=9)
    ax[1, i].imshow(resim)
    ax[1, i].set_title(f"({x}, {y})")
    for j in range(2):
        ax[j, i].axis("off")
kaydet(fig, "01_alti_yontem.png")
tablo("01_alti_yontem.csv", ["yontem","x","y","skor","dogru"], tek_satirlar)
print("Alti yontem:", tek_satirlar)

acilar = sorted(set(range(-180, 180, 5)) | set(range(-10, 11, 2)))
donukler = [cv2.warpAffine(t, cv2.getRotationMatrix2D((w/2,h/2), aci, 1), (w,h), borderMode=cv2.BORDER_REPLICATE) for aci in acilar]
yy, xx = np.indices(t.shape)
rad = np.hypot(xx-(w-1)/2, yy-(h-1)/2)
renkler = {"dogru": (0,200,0), "bos": (0,0,255), "ters/egik": (0,180,255), "kusurlu": (255,0,255)}
cep_ozet = []
for ad, g in [("A",a), ("B",b)]:
    skor = cv2.matchTemplate(g,t,cv2.TM_CCOEFF_NORMED)
    esikler = [0.6,0.8]
    tespitler = {e:kutular(skor,w,h,e) for e in esikler}
    truth = {(p["satir"],p["sutun"]):gercek_durum(p) for p in json_oku(f"fikstur_{ad}_dogru_cevap.json")["cepler"]}
    resim = cv2.cvtColor(g,cv2.COLOR_GRAY2BGR)
    satirlar = []
    for r, s, x, y in cepler():
        patch = g[y-h//2:y+h//2,x-w//2:x+w//2]
        roi = g[y-h//2-3:y+h//2+3,x-w//2-3:x+w//2+3]
        puanlar = [cv2.minMaxLoc(cv2.matchTemplate(roi,rt,cv2.TM_CCOEFF_NORMED))[1] for rt in donukler]
        idx = int(np.argmax(puanlar))
        aci, en = acilar[idx], puanlar[idx]
        merkez_bolge = patch[rad<5].mean()
        govde = patch[(rad>12)&(rad<20)].mean()
        d06 = any(cep_eslesmesi(k,x,y) for k,p in tespitler[0.6])
        d08 = any(cep_eslesmesi(k,x,y) for k,p in tespitler[0.8])
        if en < 0.35:
            durum = "bos"
        elif govde-merkez_bolge < 15:
            durum = "kusurlu"
        elif abs(aci)>3:
            durum = "ters/egik"
        elif d06 or en>=0.6:
            durum = "dogru"
        else:
            durum = "kusurlu"
        satirlar.append([r,s,x,y,d06,d08,puanlar[acilar.index(0)],aci,en,durum,truth[r,s],durum==truth[r,s]])
        cv2.rectangle(resim,(x-w//2,y-h//2),(x+w//2,y+h//2),renkler[durum],2)
        cv2.putText(resim,durum,(x-w//2,y+h//2+15),cv2.FONT_HERSHEY_SIMPLEX,0.42,renkler[durum],1,cv2.LINE_AA)
    tablo(f"02_fikstur_{ad}_cepler.csv",["satir","sutun","x","y","esik_06","esik_08","duz_skor","aci","donuk_skor","tahmin","gercek","dogru"],satirlar)
    cv2.imwrite(str(cikti / f"02_fikstur_{ad}_durum.png"),resim)
    for e in esikler:
        img = cv2.cvtColor(g,cv2.COLOR_GRAY2BGR)
        for (x,y,kw,kh),p in tespitler[e]:
            cv2.rectangle(img,(x,y),(x+kw-1,y+kh-1),(0,255,0),2)
        cv2.imwrite(str(cikti / f"02_fikstur_{ad}_esik_{e}.png"),img)
    cep_ozet.append([ad, len(tespitler[0.6]),len(tespitler[0.8]),sum(r[-1] for r in satirlar),dict(Counter(r[9] for r in satirlar))])
print("Cep ozeti:",cep_ozet)

satirlar = []
fig, ax = plt.subplots(2, 4, figsize=(16, 8))
for i,(ad,g) in enumerate([("A",a),("B",b)]):
    for j,(isim,fonk,metot) in enumerate([("SSD",my_ssd,cv2.TM_SQDIFF),("NCC",my_ncc,cv2.TM_CCOEFF_NORMED)]):
        kendi, ms1 = sure(fonk,g,t)
        orj, ms2 = sure(cv2.matchTemplate,g,t,metot)
        fark = np.abs(kendi-orj.astype(np.float64))
        (x,y), deger = en_iyi(kendi.astype(np.float32),j==0)
        (ox,oy), _ = en_iyi(orj,j==0)
        satirlar.append([ad,isim,ms1,ms2,float(fark.mean()),float(fark.max()),float(fark.mean()/max(np.ptp(orj),1e-9)),x,y,ox,oy])
        ax[i,2*j].imshow(kendi,cmap="viridis_r" if j==0 else "viridis")
        ax[i,2*j].set_title(f"{ad} - my_{isim.lower()}")
        ax[i,2*j+1].imshow(fark,cmap="magma")
        ax[i,2*j+1].set_title(f"{ad} - mutlak fark")
        ax[i,2*j].axis("off")
        ax[i,2*j+1].axis("off")
kaydet(fig,"03_ssd_ncc.png")
tablo("03_ssd_ncc.csv",["fikstur","yontem","numpy_ms","opencv_ms","ortalama_mutlak_fark","maksimum_mutlak_fark","bagil_ortalama_fark","x","y","opencv_x","opencv_y"],satirlar)
print("SSD/NCC:",satirlar)

class Takip:
    def __init__(self):
        self.izler = {}
        self.son_id = 0
        self.gecisler = []

    def guncelle(self, tespitler, kare):
        noktalar = [merkez(k) for k,p in tespitler]
        adaylar = []
        for id, iz in self.izler.items():
            dt = kare-iz["kare"]
            for j,(x,y) in enumerate(noktalar):
                dx = abs(x-(iz["x"]+6*dt))
                dy = abs(y-iz["y"])
                if dx<=18 and dy<=16:
                    adaylar.append((dx+dy, id, j))
        secilen_id, secilen_j = set(), set()
        ids = {}
        for _,id,j in sorted(adaylar):
            if id in secilen_id or j in secilen_j:
                continue
            iz = self.izler[id]
            x,y = noktalar[j]
            if iz["x"] < 480 <= x and not iz["sayildi"] and iz["adet"]>=1:
                iz["sayildi"] = True
                self.gecisler.append((kare,x,y))
            iz.update(x=x,y=y,kare=kare,adet=iz["adet"]+1)
            secilen_id.add(id)
            secilen_j.add(j)
            ids[j] = id
        for j,(x,y) in enumerate(noktalar):
            if j not in secilen_j:
                self.son_id += 1
                id = self.son_id
                self.izler[id] = dict(x=x,y=y,kare=kare,adet=1,sayildi=False)
                ids[j] = id
        self.izler = {id:iz for id,iz in self.izler.items() if kare-iz["kare"]<=12}
        return ids

def gecis_karsilastir(gecisler, gercek):
    kullanilan = set()
    turler = Counter()
    for kare,x,y in gecisler:
        adaylar = [(abs(kare-r["kare"]),i,r["tur"]) for i,r in enumerate(gercek) if i not in kullanilan and abs(kare-r["kare"])<=6]
        if adaylar:
            _,i,tur = min(adaylar)
            kullanilan.add(i)
            turler[tur]+=1
        else:
            turler["belirsiz"]+=1
    return turler

def video_isle(ad, sablon, esikler, video_esigi=None, ek=""):
    cap = cv2.VideoCapture(str(klasor / (ad+".mp4")))
    if not cap.isOpened():
        raise ValueError(ad)
    fps = cap.get(cv2.CAP_PROP_FPS)
    gen = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    yuk = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    h,w = sablon.shape
    takipler = {e:Takip() for e in esikler}
    writer = None
    if video_esigi is not None:
        writer = cv2.VideoWriter(str(cikti / (ad+"_sayim"+ek+".mp4")),cv2.VideoWriter_fourcc(*"mp4v"),fps,(gen,yuk))
        if not writer.isOpened():
            raise RuntimeError("Video yazilamadi")
    kare = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gri = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        skor = cv2.matchTemplate(gri[160:380],sablon,cv2.TM_CCOEFF_NORMED)
        adaylar = kutular(skor,w,h,min(esikler),160)
        for esik, takip in takipler.items():
            tespitler = [(k,p) for k,p in adaylar if p>=esik]
            ids = takip.guncelle(tespitler,kare)
            if esik==video_esigi and writer is not None:
                for j,((x,y,kw,kh),p) in enumerate(tespitler):
                    cv2.rectangle(frame,(x,y),(x+kw-1,y+kh-1),(0,255,0),2)
                    cv2.putText(frame,f"{ids[j]}: {p:.2f}",(x,y-5),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,255,0),1)
                cv2.line(frame,(480,0),(480,yuk-1),(0,0,255),2)
                cv2.putText(frame,f"Sayac: {len(takip.gecisler)}",(25,55),cv2.FONT_HERSHEY_SIMPLEX,1.3,(0,255,255),3)
                writer.write(frame)
        kare += 1
    cap.release()
    if writer:
        writer.release()
    gercek = json_oku(ad+"_dogru_cevap.json")
    sonuc = []
    for e,t in takipler.items():
        turler = gecis_karsilastir(t.gecisler,gercek["gecisler"])
        hedef = gercek["cizgiyi_gecen_hedef_parca"]
        sonuc.append([ad,ek or "konveyor",e,kare,len(t.gecisler),hedef,turler["hedef"],hedef-turler["hedef"],turler["square"],turler["hex"],turler["belirsiz"]])
        tablo(f"{ad}{ek}_gecis_{e:.2f}.csv",["kare","x","y"],t.gecisler)
    return sonuc

vk = oku("sablon_konveyor.png")
video_sonuclari = video_isle("konveyor_kolay",vk,[0.7],0.7)
video_sonuclari += video_isle("konveyor_zor",vk,[0.5,0.55,0.6,0.65,0.7,0.75,0.8,0.85,0.9],0.8)
video_sonuclari += video_isle("konveyor_zor",t,[0.5,0.7,0.9],ek="_fikstur_sablonu")
tablo("04_05_video_sayim.csv",["video","sablon","esik","kare_sayisi","sayim","gercek_hedef","dogru_hedef","kacan_hedef","yanlis_kare","yanlis_somun","belirsiz"],video_sonuclari)
for row in video_sonuclari:
    print(row)
print("Sonuclar:",cikti)

with zipfile.ZipFile("template_matching_sonuclari.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for dosya in sorted(cikti.iterdir()):
        if dosya.is_file():
            z.write(dosya, dosya.name)