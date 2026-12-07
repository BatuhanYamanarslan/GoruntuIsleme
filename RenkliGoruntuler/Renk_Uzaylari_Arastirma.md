# Renk Uzayları

Renk uzayları, bir görüntüdeki renk ve parlaklık bilgilerinin farklı biçimlerde temsil edilmesini sağlar. Kullanılacak renk uzayı, çözülmek istenen probleme göre seçilir.

| Renk uzayı | Avantajları | Dezavantajları | Kullanım alanları |
|---|---|---|---|
| RGB | Renkleri kırmızı, yeşil ve mavi bileşenlerle doğrudan temsil eder. | Aydınlatma değişimleri kanalları etkiler. | Görüntü gösterme, kamera görüntüleri ve kanal işlemleri. |
| HSV | Renk tonu ve doygunluğu parlaklıktan ayırır. | Düşük doygunlukta renk tonu kararsızdır. | Renk tabanlı nesne, trafik levhası ve ten tespiti. |
| HSI | Renk tonu, doygunluk ve yoğunluğu ayrı ayrı incelemeyi sağlar. | Dönüşümü daha fazla hesaplama gerektirir. Gri piksellerde renk tonu tanımsızdır. | Renk ve yoğunluk bilgilerinin ayrı işlenmesi. |
| YUV | Parlaklık ve renk farkı bilgilerini ayırır. | Dönüşüm katsayıları ve değer aralıkları kullanılan standarda göre değişebilir. | Video işleme ve sıkıştırma. |
| YCbCr | Parlaklık ve renk farkı kanallarını ayrı tutar. | Sabit renk eşikleri her aydınlatma koşulunda başarılı olmayabilir. | Ten tespiti, JPEG ve video sıkıştırma. |
| CIE Lab | İnsan algısına yakın renk farkı ölçümleri sağlar. | Dönüşümü daha karmaşıktır. | Renk karşılaştırması, kalite kontrol ve bölütleme. |
| Gray scale | Tek kanal kullanır. Bellek ve işlem maliyetini azaltır. | Renk bilgisi kaybolur. | Kenar tespiti, histogram ve şekil analizi. |

Ten tespitinde HSV ve YCbCr, parlaklık ile renk bilgisini ayırdıkları için RGB'ye göre daha uygun olabilir. Kırmızı çemberli trafik levhalarının tespitinde HSV ile kırmızı renk maskesi oluşturulabilir. Lab ve YCbCr kanalları ek renk kontrolü için kullanılabilir. Renk bilgisinin gerekli olmadığı kenar tespiti gibi işlemlerde ise gri tonlama tercih edilir.
