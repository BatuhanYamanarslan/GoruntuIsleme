# X-ray görüntülerinin renklendirilmesi

ThreatsRGB (ödev metninde ThreadsRGB). Yüklenen beş dosya kullanılmıştır. Tek tek yüklemede klasörün kaynağı kullanıcı tarafından doğrulanmalıdır.

Gri görüntüye koyu lacivert, mavi, turkuaz ve sarı arasında doğrusal geçişli bir palet uygulanmıştır. Paletin parlaklığı gri değer arttıkça genel olarak yükselir. Bu sayede yoğunluk farkları hem renk hem parlaklık üzerinden ayırt edilebilir. Amaç görsel incelemeyi kolaylaştırmaktır. Güvenlik operatörleri üzerinde ölçülmüş bir performans iddiası yoktur.

Tek kanallı gri görüntüden orijinal RGB bilgisi geri kazanılamaz. Bu yalancı renklendirme yoğunluk temellidir. Gerçek malzeme sınıfı, kimyasal içerik veya tehdit tespiti sağlamaz. Orijinal tarayıcının renkleri farklı bilgilere dayanıyor olabilir. Orijinal renkli görüntüyle renklendirilmiş görüntü arasındaki fark bu nedenle beklenir. SAD ve kanal başına ortalama mutlak fark (MAE), renk farkını sayısallaştırır. Operatör başarısı ölçümü değildir.

|Görüntü|Gri CPU–OpenCV SAD|Gri CUDA–OpenCV SAD|Palet CPU–CUDA SAD|Orijinal–palet SAD|MAE|Gri CPU (ms)|Gri CUDA (ms)|Palet CPU (ms)|Palet CUDA (ms)|
|-|-:|-:|-:|-:|-:|-:|-:|-:|-:|
|xray\_1|0|0|0|34861370|41.8426|3.3730|0.5056|3.4824|0.5058|
|xray\_2|0|0|0|5870122|49.3694|0.4753|0.1977|0.4425|0.1808|
|xray\_3|0|0|0|2236578|46.4705|0.1867|0.1556|0.1784|0.1503|
|xray\_4|0|0|0|9209387|47.3887|0.7927|0.2282|0.7531|0.2219|
|xray\_5|0|0|0|55483156|49.0383|4.4144|0.5792|4.7222|0.6150|

## Kullanılan görüntüler

* xray\_1: `image\_0\_1072.jpg`
* xray\_2: `image\_0\_1071.jpg`
* xray\_3: `image\_0\_1062.jpg`
* xray\_4: `image\_0\_1054.jpg`
* xray\_5: `image\_0\_1000.jpg`

