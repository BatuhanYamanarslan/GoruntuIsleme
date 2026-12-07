# Görüntü Özniteliklerinin Karşılaştırılması

Öznitelik çıkarma, görüntünün tamamını doğrudan işlemek yerine renk, doku, kenar veya belirgin noktalar gibi ayırt edici bilgilerin temsil edilmesini sağlar. Kullanılacak yöntem, çözülmek istenen probleme ve görüntüler arasındaki değişimlere göre seçilir.

| Yöntem | Avantajları | Dezavantajları | Kullanım alanları |
|---|---|---|---|
| FAST | Köşeleri hızlı tespit eder. Hesaplama maliyeti düşüktür. | Tek başına öznitelik tanımlayıcısı üretmez. Ölçek ve gürültü değişimlerinden etkilenebilir. | Gerçek zamanlı köşe tespiti, video takibi |
| BRIEF | İkili tanımlayıcı üretir. Az bellek kullanır ve Hamming uzaklığıyla hızlı eşleştirilir. | Temel biçimi dönme ve ölçek değişimlerine duyarlıdır. Ayrı bir nokta tespit yöntemi gerektirir. | Hızlı yerel görüntü eşleştirme |
| ORB | FAST tabanlı nokta tespitini yönlendirilmiş BRIEF ile birleştirir. Dönmeye dayanıklıdır ve görüntü piramidiyle ölçek değişimlerini kısmen karşılar. | Büyük ölçek, bakış açısı ve aydınlatma değişimlerinde eşleştirme başarısı düşebilir. | Gerçek zamanlı eşleştirme, görsel odometri, SLAM |
| HOG | Gradyan yönlerini kullanarak nesnelerin şekil ve kenar bilgilerini temsil eder. Blok normalizasyonu kontrast değişimlerinin etkisini azaltır. | Standart biçimi büyük dönme ve ölçek değişimlerine duyarlıdır. Yoğun hesaplandığında uzun öznitelik vektörleri oluşabilir. | Yaya ve nesne tespiti, şekil sınıflandırma |
| SIFT | Ölçek ve dönme değişimlerine dayanıklıdır. Yerel gradyan dağılımını ayrıntılı tanımlar. | Hesaplama ve bellek maliyeti ikili tanımlayıcılardan genellikle daha yüksektir. Dokusu zayıf bölgelerde az nokta bulabilir. | Görüntü birleştirme, nesne tanıma, görüntü eşleştirme |
| LBP | Yerel dokuyu basit piksel karşılaştırmalarıyla temsil eder. Hesaplama maliyeti düşüktür ve monoton parlaklık değişimlerine dayanıklıdır. | Gürültüye duyarlıdır. Temel LBP dönmeye karşı değişmez değildir ve renk bilgisi taşımaz. | Doku sınıflandırma, yüz analizi, yüzey inceleme |
| Color Histogram | Renk dağılımını basit ve hızlı biçimde temsil eder. Genel histogram piksel konumlarından bağımsızdır. | Mekânsal bilgiyi kaybeder. Benzer renk dağılımına sahip farklı görüntüleri ayıramayabilir ve ışık koşullarından etkilenebilir. | Renk tabanlı görüntü arama, nesne sınıflandırma |

## Uygulanan yöntemler

Yerel parlaklık histogramında 0–255 aralığı sekiz eşit seleye ayrılır. Her pikselin 5×5 komşuluğunda en çok tekrar eden sele bulunur. Eşitlik durumunda küçük sele numarası seçilir. Sele numarası 32 ile çarpılarak çıktı oluşturulur. Bu nedenle çıktı yalnızca 0, 32, 64, 96, 128, 160, 192 ve 224 değerlerini alabilir. Bu işlem en yaygın yerel parlaklığı gösterir ve ortalama veya medyan filtresiyle aynı değildir.

LBP işleminde merkez piksel sekiz komşusuyla karşılaştırılır. Merkeze eşit veya merkezden büyük her komşu için ilgili bit 1 yapılır. Sekiz bitlik değer doğrudan öznitelik görüntüsüne yazılır. Düz bölgeler benzer kodlar üretirken doku ve kenar bölgelerinde kodlar değişir.

HOG için 8×8 hücrelerde 0–180 derece arasındaki gradyanlar dokuz yön selesine dağıtılır. Gradyan büyüklükleri oy ağırlığı olarak kullanılır. 2×2 hücrelik bloklar L2-Hys ile normalize edilir. HOG görselinde çizgiler baskın kenar yönlerini ve yerel gradyan gücünü gösterir. Uygulama yön selesi interpolasyonu kullanır ve mekânsal hücreler arasında oy dağıtmaz.

SIFT ve ORB öznitelikleri OpenCV ile çıkarılır. Görsellerde bulunan noktalar, ölçekleri ve yönleri daire ve çizgilerle gösterilir. SIFT standart olarak 128 bileşenli tanımlayıcılar üretir. ORB varsayılan ayarlarda 32 baytlık ikili tanımlayıcılar üretir. Bulunan nokta sayısı tek başına doğruluk ölçüsü değildir.

## Sonuç

Hız ve düşük bellek tüketimi öncelikli olduğunda ORB, FAST ve BRIEF uygun seçeneklerdir. Ölçek ve dönme değişiminin önemli olduğu eşleştirmelerde SIFT tercih edilebilir. Şekil ve kenar dağılımı için HOG, yerel doku için LBP, genel renk dağılımı için renk histogramı daha uygundur. Bir yöntemin her görüntüde diğerlerinden daha başarılı olması beklenmez.
