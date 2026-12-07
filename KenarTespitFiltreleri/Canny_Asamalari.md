# Canny algoritmasının aşamaları ve gereklilikleri

## 1\. Gürültü bastırma — gaussian5

Görüntüdeki rastgele piksel değişimleri türev operatörlerinde gerçek kenar gibi yanıt verebilir. İlk adımda 5×5 Gauss yaklaşımı kullanılır. \[1,4,6,4,1] vektörünün dış çarpımı 256'ya bölünerek toplamı 1 olan bir çekirdek oluşturulur. Her piksel komşularının ağırlıklı ortalamasına dönüştürülür, sınırda yansıtma uygulanır. Bu işlem gürültüye bağlı sahte gradyanları azaltır. Fazla yumuşatma ince detayları silebildiğinden çekirdek boyutu sınırlıdır.

## 2\. Sobel ile gradyan — sobelGradient

Yumuşatılmış görüntü iki 3×3 Sobel çekirdeği ile işlenir. Gx ve Gy bileşenlerinden M = sqrt(Gx² + Gy²) gradyan büyüklüğü ve θ = atan2(Gy,Gx) yönü hesaplanır. Büyüklük kenar adayının şiddetini, yön ise parlaklığın en hızlı değiştiği doğrultuyu belirtir. Bu adım olmadan kenarların konumu ve yönü belirlenemez.

## 3\. Non-maximum suppression — nonMaximumSuppression

Gauss ve Sobel işlemleri, tek bir gerçek kenarın çevresinde birden fazla yüksek gradyan değeri oluşturabilir. Gradyan yönü 0°, 45°, 90° veya 135° doğrultularından birine atanır. Her adayın büyüklüğü, o doğrultudaki iki komşusuyla karşılaştırılır. Yerel maksimum olmayan yanıtlar sıfırlanır. Eşitlikte kullanılan asimetrik karar, düz tepelerde çift kenarı azaltmaya yardımcı olur. Görüntü dış sınırında karşılaştırma yapılmaz. Amaç geniş gradyan bantlarını mümkün olduğunca ince kenarlara dönüştürmektir.

## 4\. Hysteresis thresholding — hysteresisThresholding

Yüksek eşik (100) üzerindeki veya eşit olan yanıtlar güçlü kenar, düşük eşik (50) ile yüksek eşik arasındaki yanıtlar zayıf kenar adayıdır. Güçlü kenarlardan başlayan kuyruk tabanlı 8-komşuluk araması, kendilerine bağlanan zayıf kenarları da korur. Güçlü kenara ulaşamayan zayıf adaylar ve düşük eşikten küçük değerler elenir. Tek eşik kullanılması, zayıf ancak gerçek kenarların kopmasına veya gürültünün kenar olarak kabul edilmesine neden olabilir. Hysteresis, bu iki durum arasında denge kurar.

## Sonuç

Manuel Canny dört ayrı alt fonksiyondan oluşur. Hazır OpenCV Canny, Sobel, Gauss veya non-maximum suppression fonksiyonları manuel sürümde kullanılmaz. OpenCV Canny yalnızca ayrı karşılaştırma yöntemi olarak çalıştırılır. Ara adımların görüntüleri (Gauss, gradyan büyüklüğü, inceltilmiş yanıt ve eşik sınıfları) kaydedilir, son kenar haritası 0 ve 255 değerlerinden oluşur. Eşiklerin görüntüye bağlı olduğu ve manuel sürümün OpenCV ile piksel düzeyinde eşleşmesinin zorunlu olmadığı göz önünde bulundurulmalıdır.

