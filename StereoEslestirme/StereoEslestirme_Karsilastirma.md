# Stereo Eşleştirme

## Fark haritası ve derinlik

Stereo eşleştirmede aynı nesne noktasının iki görüntüdeki yatay konum farkı hesaplanır. Bu fark piksel cinsinden disparity olarak ifade edilir. Tsukuba veri setindeki birinci ve üçüncü görüntüler kullanılır. Üçüncü görüntü referans alınır ve fark d = x_sol - x_sağ olarak hesaplanır.

Fark haritalarında ortak bir 0–31 piksel renk ölçeği kullanılır. Mavi düşük, yeşil orta, kırmızı yüksek fark değerlerini gösterir. Siyah pikseller geçersiz veya eşleştirilmemiş bölgeleri ifade eder. Daha yüksek fark genellikle kameraya daha yakın bir nesneye karşılık gelir.

Fark haritası doğrudan metre cinsinden derinlik ölçümü değildir. Kameraların odak uzaklığı f ve aralarındaki mesafe B biliniyorsa Z = f × B / d bağıntısı ile derinlik hesaplanabilir. Kalibrasyon hataları, örtülmeler, düşük dokulu bölgeler ve hatalı eşleştirmeler derinlik hesabını etkiler. Bu çalışmada fiziksel kalibrasyon kullanılmadığı için metrik derinlik iddiası yoktur.

## Blok benzerliği yöntemleri

| Yöntem | Avantajı | Dezavantajı |
|---|---|---|
| SAD | Mutlak farkların toplamını kullanır. Basit ve hızlıdır. Büyük piksel hatalarına SSD kadar ağırlık vermez. | Aydınlatma farklarından etkilenir. Tekrarlayan dokularda yanlış eşleşme yapabilir. |
| SSD | Kare farkları kullanarak büyük hataları daha güçlü cezalandırır. Hesaplaması basittir. | Gürültüye, aykırı piksel değerlerine ve aydınlatma değişimlerine duyarlıdır. |
| ZNCC | Blok ortalamalarını çıkarıp standart sapmalarla normalleştirir. Pozitif doğrusal parlaklık ve kontrast değişimlerine karşı daha dayanıklıdır. | Diğer yöntemlere göre hesaplama maliyeti genellikle yüksektir. Sabit yoğunluklu bloklarda tanımsızdır. |

Manuel blok eşleştirmede 9 × 9 komşuluk ve 0–31 piksel arama aralığı kullanılır. SAD ve SSD değerleri blok alanına bölünerek ortalama maliyet olarak hesaplanır. Bu işlem en iyi eşleşmenin seçimini değiştirmez. ZNCC için maliyet 1 − ZNCC olarak alınır. Varyansı sıfıra yakın bloklar geçersiz kabul edilir. Üç maliyet fonksiyonu aynı parametre tiplerine sahiptir ve C++ fonksiyon pointerları ile çağrılır.

## SGM ve smoothness parametresi

OpenCV StereoSGBM dışında sekiz yönde maliyet birleştiren manuel bir SGM uygulaması geliştirilmiştir. Her piksel için tüm disparity adaylarının SAD maliyetleri hesaplanır. Sonra yatay, dikey ve çapraz yönlerde dinamik programlama ile komşu piksellerin disparity değişimleri cezalandırılır. Yönlerden gelen maliyetler toplanır ve toplam maliyeti en düşük olan disparity seçilir.

P1, komşu pikseller arasında bir piksel disparity değişiminin cezasıdır. P2 ise bir pikselden büyük değişimlerin cezasıdır. P2, P1 değerinden daha büyük seçilir.

| Smoothness | P1 | P2 | Beklenen etki |
|---|---:|---:|---|
| Düşük | 2 | 10 | Ani değişimleri daha kolay korur ancak gürültülü eşleşmeler artabilir. |
| Orta | 5 | 30 | Süreklilik ile kenarların korunması arasında denge sağlar. |
| Yüksek | 12 | 80 | Düzgün bölgeler elde edilmesine yardımcı olur ancak gerçek derinlik sınırlarını da yumuşatabilir. |

Bu değerler manuel yöntemde ortalama SAD maliyetinin ölçeğine göre seçilmiştir. OpenCV'nin kendi maliyet ölçeği ve ek işlemleri farklıdır. Bu nedenle iki uygulamanın piksel bazında tamamen aynı sonuç vermesi beklenmez. En uygun smoothness değeri deney sonuçlarına göre belirlenir.

## Yoğun ve seyrek stereo karşılaştırması

Yoğun stereo eşleştirme bütün uygun görüntü pikselleri için disparity arar. Seyrek stereo eşleştirme Canny ile tespit edilen kenar pikselleri üzerinde çalışır. Karşı görüntüdeki adaylar bir piksel genişletilmiş kenar maskesi ile sınırlandırılır. Bu tolerans küçük konum hatalarının etkisini azaltmayı amaçlar. Kenar dışındaki referans pikselleri için değer hesaplanmaz.

| Özellik | Yoğun stereo | Seyrek stereo |
|---|---|---|
| İşlem kapsamı | Uygun piksellerin tamamı | Kenar pikselleri |
| Hesaplama maliyeti | Daha fazla eşleştirme adayı | Daha az eşleştirme adayı, ek kenar tespiti maliyeti |
| Harita kapsamı | Daha geniş | Sınırlı |
| Dokusu az bölgeler | Belirsiz eşleşmeler oluşabilir | Genellikle bu bölgelerde değer üretilmez |
| Derinlik süreksizlikleri | Blok sınırlarında hata oluşabilir | Kenarlar yararlı olabilir ancak her kenar güvenilir eşleşmez |

Program süreleri üç çalıştırmanın medyanı olarak milisaniye cinsinden verir. Seyrek SAD süresine Canny ve kenar maskesi hazırlama süresi de eklenir. Yoğun SAD ve seyrek SAD aynı blok maliyeti fonksiyonunu kullanır. Bu iki yöntem arasındaki hız karşılaştırması aday sayısının etkisini incelemeye uygundur. OpenCV uygulamaları farklı optimizasyonlar içerdiğinden süreleri ayrıca değerlendirilir.

Doğruluk için referans haritasıyla ortalama mutlak hata (MAE), RMSE ve bir pikselden büyük hata oranı hesaplanır. Geçerli sonuçların oranı ayrıca gösterilir. Geçersiz sonuçları hata kabul eden bir oran da verilir. Yoğun ve seyrek yöntemlerin aynı kenar piksellerindeki hatalarını karşılaştırmak için ortak geçerli kenar kümesi ayrıca kullanılır. Seyrek yöntemin kenar dışındaki piksellerde değer üretmemesi bir derinlik hatası olarak yorumlanmamalıdır.

Deney sonuçları `karsilastirma.csv` ve `sureler.csv` dosyalarında yer alır. `all` ortak iç bölgedeki referans pikselleri, `edges` referans kenarları, `common_edges` ise bütün yöntemlerin geçerli sonuç ürettiği ortak kenarları ifade eder. Bu deney arşivdeki gerçek görüntü çiftinin sonuçlarına göre yorumlanmalıdır. Seyrek yöntemin mutlaka daha doğru veya daha hızlı olduğu varsayılmaz.

Veri seti: Middlebury Tsukuba stereo görüntüleri. Arşivdeki üçüncü görüntüye ait `truedisp.row3.col3.pgm` haritası, geniş tabanlı 1–3 çifti için 8 ölçek faktörü ile piksel cinsine çevrilir. Sıfır ve arama aralığı dışındaki referans değerleri değerlendirmeye alınmaz. Örtülme için ayrı maske bulunmadığından sonuçlar resmî Middlebury değerlendirme skorları olarak sunulmaz.
