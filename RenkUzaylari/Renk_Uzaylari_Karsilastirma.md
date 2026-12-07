# Renk uzayları karşılaştırması

OpenCV görüntüleri BGR sırasıyla okuduğu için giriş RGB sırasına çevrilmiştir. Manuel CPU dönüşümleri C++ fonksiyon pointerlarıyla seçilir. CUDA dönüşümleri her pikseli ayrı iş parçacığında hesaplar. Histogramda RGB kanallarının 256 kutusu ayrı tutulur ve GPU üzerinde blok histogramları atomik işlemlerle birleştirilir.

Gri dönüşümde 0,299 R + 0,587 G + 0,114 B ağırlıkları kullanılır. HSV renk tonu, doygunluk ve değeri temsil eder. YCrCb ile YUV parlaklık ve renk bileşenlerini, XYZ ise üç renk uyaranını temsil eder. OpenCV ile aynı 8-bit ölçekleme, doyurma ve sabit noktalı yuvarlama kullanılmıştır. HSV ton aralığı 0–179 olup diğer bileşenler 0–255 aralığındadır. BGR dönüşümü kanal sırasını değiştirir.

Hata, karşılıklı kanal/piksel değerlerinin mutlak farkları toplamıdır (SAD). Histogramda kutu sayıları karşılaştırılmıştır. CUDA süreleri bellek ayırma ve CPU–GPU veri transferlerini de içerir. Beş ölçümün medyanı alınmıştır.

|İşlem|CPU–OpenCV SAD|CUDA–OpenCV SAD|CPU–CUDA SAD|CPU (ms)|CUDA (ms)|OpenCV (ms)|
|-|-:|-:|-:|-:|-:|-:|
|Histogram|0|0|0|0.4731|0.4460|0.7834|
|GRAY|0|0|0|3.2172|0.4606|0.1054|
|HSV|0|0|0|10.0444|0.6560|0.6480|
|YCrCb|0|0|0|5.3766|0.6259|0.2564|
|YUV|0|0|0|5.3651|0.6294|0.2422|
|XYZ|0|0|0|5.3020|0.6420|0.5767|
|BGR|0|0|0|2.9344|0.6464|0.0687|

Bu deneyde bütün histogram ve renk dönüşümü hata toplamları sıfırdır.

