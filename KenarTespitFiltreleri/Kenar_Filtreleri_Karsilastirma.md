# Laplacian, LoG, Sobel, Prewitt ve Canny karşılaştırması

## Yöntemler

3×3 Laplacian için merkezde −4, dört doğrudan komşuda +1 bulunan çekirdek kullanılır. Bu ikinci türev operatörü yönsel gradyan yerine parlaklık eğriliğine tepki verir. Gürültüye duyarlılığı nedeniyle 5×5 Gauss ön işlemiyle ve ön işlem olmadan ayrı ayrı denenir. İşaretli yanıtın mutlak büyüklüğü görselleştirilir. Kenar haritasında işaret değişimleri (zero crossing) ve en yüksek mutlak yanıtın %20'si kadar asgari fark aranır.

7×7 LoG çekirdeği, sigma=1,2 seçilerek Gauss fonksiyonunun Laplacian'ından hesaplanır. Sonlu çekirdeğin katsayı ortalaması çıkarılarak toplamı yaklaşık sıfır yapılır. Böylece sabit parlaklık bölgelerine verilen yanıt azaltılır. LoG kendi içinde yumuşatma ve ikinci türevi birleştirdiğinden doğrudan uygulandığı sonuç ana LoG deneyidir. Ek Gauss ön işlemli LoG sonucu da kaydedilir, bu ek yumuşatma daha fazla ayrıntı kaybına neden olabilir.

Sobel ve Prewitt, birinci türevin iki bileşeninden gradyan büyüklüğü çıkarır, ikili haritalarda göreli %20 eşik kullanılır. Bu haritalar inceltme uygulanmadığında kalın kenarlar içerebilir. Laplacian ve LoG ise işaret değişimine dayalı farklı bir kenar tanımı kullanır. Dolayısıyla aynı görüntüde yanıt biçimleri aynı olmak zorunda değildir.

OpenCV Canny ve elle yazılan Canny aynı 5×5 Gauss ön işlemine, 50/100 eşiklerine ve L2 gradyan büyüklüğüne dayanır. Canny'nin non-maximum suppression ve hysteresis adımları daha ince, bağlantılı kenar haritaları elde etmeyi amaçlar. Düşük kontrastlı kenarlar eşikler nedeniyle kaybolabilir. Manuel ve OpenCV sürümleri sınır koşulları, yön yuvarlaması ve eşitlik kararları nedeniyle birebir aynı olmak zorunda değildir.

## Karşılaştırma yöntemi

Süreler, tüm algoritmik ön işlemler dahil beş tekrarın medyanıdır. OpenCV tek thread ile sınırlandırılmıştır, uygulama CPU üzerinde çalışır. Ölçümler derleme ve dosya işlemlerini kapsamaz. Algoritmaların farklı ikili kenar üretim kuralları olduğu için precision/recall/F1 değerleri seçilen eşiklerle birlikte yorumlanır. F1 için bir piksel kare komşuluk toleransı kullanılır. Exact accuracy piksel bazında tam eşleşmeyi ölçer, arka plan piksel sayısı yüksek olduğundan tek başına yeterli değildir.

Gerçek görüntü için kullanıcı gerçek kenar maskesi verirse bu maske kullanılır. Aksi halde OpenCV Canny ile uyum raporlanır, bu değer gerçek doğruluk olarak sunulmaz. Canny'nin kendisiyle karşılaştırılması doğal olarak tam uyum verir. Ayrıca sınırları bilinen dikdörtgen ve disk içeren sentetik görüntü, algoritmaları bağımsız olarak karşılaştırır. Sentetik sonuçlar gerçek görüntülere genellenemez. Sayısal sonuçlar çalıştırıldığında tabloya eklenir.

