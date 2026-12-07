# Şablon Eşleştirme

## 1. Altı farklı yöntemle tek parça bulma

Fikstur_A görüntüsü ve sablon_parca şablonu gri seviyede okundu. Altı farklı OpenCV eşleştirme yöntemi kullanıldı. Skor haritaları yan yana gösterildi ve her yöntemin en iyi noktası minMaxLoc ile bulundu. SQDIFF yöntemlerinde minimum, diğer dört yöntemde maksimum skor seçildi.

| Yöntem | Sol üst koordinat | En iyi skor | Sonuç |
|---|---:|---:|---|
| TM_SQDIFF | (66, 396) | 19140 | Doğru |
| TM_SQDIFF_NORMED | (66, 396) | 0.000227528 | Doğru |
| TM_CCORR | (396, 176) | 84191776 | Doğru |
| TM_CCORR_NORMED | (66, 286) | 0.999888 | Doğru |
| TM_CCOEFF | (176, 176) | 9637302 | Doğru |
| TM_CCOEFF_NORMED | (66, 396) | 0.999098 | Doğru |

Altı yöntem de doğru yönde duran bir parçayı buldu. Koordinatların farklı olması hata değildir çünkü fikstürde aynı parçadan çok sayıda bulunmaktadır. Temiz ve dengeli ışık nedeniyle bu deneyde hiçbir yöntem yanlış sonuç vermedi. SQDIFF doğrudan piksel farkına bağlıdır ve ışık değişiminden etkilenir. CCORR yüksek parlaklığa sahip bölgelerde yüksek skor verebilir. CCOEFF_NORMED ise ortalamayı çıkarıp normalize ettiği için parlaklık ve kontrast farklılıklarına karşı daha dayanıklıdır.

## 2. Fikstür doluluk kontrolü

TM_CCOEFF_NORMED skor haritasından eşik üstündeki yerel maksimumlar alındı. NMSBoxes ile üst üste gelen kutular bastırıldı. Fikstürün düzenli 4 x 6 cep geometrisi kullanılarak her cep ayrı incelendi. Boş ceplerin düşük benzerliği, eksik merkez deliğinin parlaklık farkı ve döndürülmüş şablonların benzerliği ile dört durum birbirinden ayrıldı.

| Fikstür | Doğru | Boş | Ters veya eğik | Kusurlu | Doğru sınıflandırma |
|---|---:|---:|---:|---:|---:|
| A | 20 | 3 | 1 | 0 | 24/24 |
| B | 17 | 4 | 2 | 1 | 24/24 |

Her cebin tahmini ilgili doğru cevap dosyasıyla karşılaştırıldı. Toplam 48 cebin 48'i doğru sınıflandırıldı. Cep bazındaki sonuçlar CSV dosyalarında yer almaktadır.

| Fikstür B | 0,60 eşiği | 0,80 eşiği |
|---|---:|---:|
| Doğru yönlü parça | 17 | 17 |
| Eğik parça | 1 | 1 |
| Kusurlu parça | 1 | 0 |
| Toplam ham eşleşme | 19 | 18 |

6 derece eğik parça yaklaşık 0,879 skorla her iki eşikte bulundu. 35 derece eğik parça yaklaşık 0,492 skor aldığı için iki eşikte de düz şablonla bulunamadı. Merkez deliği olmayan parça 0,683 skor aldı. Bu nedenle 0,60 eşiğinde eşleşirken 0,80 eşiğinde eşleşmedi. Döndürülmüş şablon ve merkez kontrolü kullanılarak bu durumlar ayrıca sınıflandırıldı. A fikstüründeki 90 derece döndürülmüş parça da düz şablonla eşleşmedi ancak açı kontrolüyle bulundu.

## 3. Kendi SSD ve NCC fonksiyonlarım

my_ssd fonksiyonu penceredeki piksel farklarının kareleri toplamını hesaplar. İşlemi hızlandırmak için pencere toplamları kümülatif toplamlarla, çapraz korelasyon ise NumPy FFT ile hesaplandı. my_ncc fonksiyonu pencere ve şablon ortalamalarını çıkararak normalize edilmiş çapraz korelasyon hesaplar. İki fonksiyonda da OpenCV eşleştirme fonksiyonu kullanılmadı.

| Fikstür | Yöntem | NumPy (ms) | OpenCV (ms) | Ortalama mutlak fark | Maksimum mutlak fark |
|---|---|---:|---:|---:|---:|
| A | SSD | 63.75 | 18.21 | 0.068359 | 1.000000 |
| A | NCC | 73.50 | 12.31 | 0.000001842 | 0.000046310 |
| B | SSD | 61.06 | 19.35 | 0.189660 | 2.000000 |
| B | NCC | 73.82 | 12.45 | 0.000001529 | 0.000019033 |

Süreler Google Colab ortamında yapılan üç çalıştırmanın ortanca değeridir ve donanıma göre değişebilir. Farklar çıktı skor haritalarındaki karşılıklı pikseller üzerinden hesaplandı. SSD skorlarının büyüklüğü milyonlara ulaşabildiği için birkaç birimlik yuvarlama farkı küçüktür. NCC skorları -1 ile 1 arasındadır ve farklar çok düşüktür. Kendi fonksiyonlarım ile OpenCV her iki görüntüde de aynı en iyi koordinatı buldu. OpenCV optimize edilmiş uygulaması sayesinde daha hızlı çalıştı.

Fikstur_B üzerinde SSD ve NCC'nin ikisi de en iyi konumu (506, 286) olarak buldu. Ancak aydınlatma eşit olmadığı için doğru yönlü parçaların merkezlerindeki SSD değerleri yaklaşık 1,24 milyon ile 21,12 milyon arasında değişti. NCC değerleri ise yaklaşık 0,931 ile 0,960 arasında kaldı. NCC yerel ortalamayı ve kontrastı normalize ettiğinden eğimli ışık altında SSD'den daha tutarlı sonuç verdi. Çok kuvvetli gölge ve bölgesel ışık değişimleri yine de NCC'yi etkileyebilir.

## 4. Videoda parça sayımı

Her karede konveyör bölgesinde TM_CCOEFF_NORMED ile şablon eşleştirme yapıldı. Eşik üstündeki kutular NMS ile tekilleştirildi. Parça merkezlerinin önceki karelerdeki konumları ve bant hızı kullanılarak parçalara takip numarası verildi. Merkezi x = 480 çizgisini soldan sağa geçen ve önceden sayılmamış parça sayaca eklendi. Çıkış videolarında takip numarası, benzerlik değeri, çizgi ve sayaç gösterildi.

| Video | Eşik | Sayılan hedef | Gerçek hedef | Yanlış sayım |
|---|---:|---:|---:|---:|
| Kolay | 0,70 | 19 | 19 | 0 |
| Zor | 0,80 | 14 | 14 | 0 |

Her iki çıktı videosu 600 kare ve 30 fps olarak kaydedildi. Tespit edilen geçişler, doğru cevap dosyasındaki geçiş kareleriyle karşılaştırıldı. Merkez konumundaki küçük farklar nedeniyle birkaç karelik zaman farkı olabileceğinden en fazla 6 kare tolerans kullanıldı. Her gerçek geçiş en fazla bir tahminle eşleştirildi.

## 5. Eşik ve şablon analizi

Zor video aynı konveyör şablonu kullanılarak farklı eşiklerle test edildi.

| Eşik | Toplam sayım | Doğru hedef | Kaçan hedef | Yanlış kare pul | Yanlış somun |
|---|---:|---:|---:|---:|---:|
| 0,50 | 21 | 14 | 0 | 4 | 3 |
| 0,55 | 21 | 14 | 0 | 4 | 3 |
| 0,60 | 18 | 14 | 0 | 4 | 0 |
| 0,65 | 18 | 14 | 0 | 4 | 0 |
| 0,70 | 18 | 14 | 0 | 4 | 0 |
| 0,75 | 14 | 14 | 0 | 0 | 0 |
| 0,80 | 14 | 14 | 0 | 0 | 0 |
| 0,85 | 14 | 14 | 0 | 0 | 0 |
| 0,90 | 10 | 10 | 4 | 0 | 0 |

Test edilen eşiklerden 0,75 ile 0,85 arasında hatasız sonuç alındı. Eşik 0,70'e düşürüldüğünde kare pullar, 0,55'e düşürüldüğünde ise somunlar yanlışlıkla sayılmaya başladı. Eşik 0,90'a yükseltildiğinde dört hedef parça kaçırıldı. Zor videodaki dönme, gürültü ve ışık değişimi eşleşme skorunu düşürdüğü için çok yüksek eşik kullanılması doğru değildir. Çıktı videosu için 0,80 seçildi.

### Fikstür şablonunun zor videoda denenmesi

| Eşik | Konveyör şablonu ile sayım | Fikstür şablonu ile sayım |
|---|---:|---:|
| 0,50 | 21 | 14 |
| 0,70 | 18 | 8 |
| 0,90 | 10 | 0 |

Fikstür şablonu 0,50 eşiğinde bu videoda doğru sayıyı vermiş olsa da daha yüksek eşiklerde hedefleri kaçırdı. Fikstürdeki yuva çevresi ve arka plan ile konveyördeki arka plan birbirinden farklıdır. Ayrıca iki şablonun boyutları ve görüntüdeki parça ölçekleri aynı değildir. Şablon eşleştirme piksel düzenine bağlı olduğundan, şablonu arandığı sahneden kırpmak arka plan, ölçek ve çekim koşullarının benzer olmasını sağlar.
