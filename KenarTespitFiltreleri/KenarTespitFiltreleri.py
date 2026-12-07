import os
import tempfile
import subprocess
import shlex
import shutil
import csv
from pathlib import Path
from google.colab import files
import matplotlib.pyplot as plt
import numpy as np

base = Path(tempfile.mkdtemp(prefix="kenar_", dir="/content"))
output = base / "output"
output.mkdir()
old = Path.cwd()
os.chdir(base)
try:
    uploaded = files.upload()
finally:
    os.chdir(old)

mask_name = next((n for n in uploaded if Path(n).stem.lower() == "ground_truth"), None)
image_name = next((n for n in uploaded if n != mask_name), None)
if image_name is None:
    raise ValueError("Bir goruntu yukleyiniz.")

image_path = base / ("input" + Path(image_name).suffix)
image_path.write_bytes(uploaded[image_name])
mask_path = "-"
if mask_name:
    mask_path = str(base / ("mask" + Path(mask_name).suffix))
    Path(mask_path).write_bytes(uploaded[mask_name])

code = r"""
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <queue>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;

struct Image {
    int w, h;
    vector<float> p;
    Image(int width, int height): w(width), h(height), p(size_t(w)*h, 0) {}
    float& at(int x, int y) { return p[size_t(y)*w+x]; }
    float at(int x, int y) const { return p[size_t(y)*w+x]; }
};

int reflect(int x, int n) {
    if (n <= 1) return 0;
    while (x < 0 || x >= n) x = x < 0 ? -x : 2*n-2-x;
    return x;
}

Image filter(const Image& src, const vector<float>& k, int size) {
    Image dst(src.w, src.h);
    int r = size/2;
    for (int y=0; y<src.h; ++y)
        for (int x=0; x<src.w; ++x) {
            float sum=0;
            for (int j=-r; j<=r; ++j)
                for (int i=-r; i<=r; ++i)
                    sum += k[(j+r)*size+i+r] * src.at(reflect(x+i,src.w),reflect(y+j,src.h));
            dst.at(x,y)=sum;
        }
    return dst;
}

Image gaussian5(const Image& src) {
    vector<float> k(25);
    int a[5]={1,4,6,4,1};
    for(int y=0;y<5;++y)
        for(int x=0;x<5;++x) k[y*5+x]=a[y]*a[x]/256.0f;
    Image out=filter(src,k,5);
    for(float& v:out.p) v=round(v);
    return out;
}

struct Gradient { Image x,y,mag,angle; Gradient(int w,int h):x(w,h),y(w,h),mag(w,h),angle(w,h){} };

Gradient gradient(const Image& src, bool sobel) {
    vector<float> kx={-1,0,1,-1,0,1,-1,0,1};
    vector<float> ky={-1,-1,-1,0,0,0,1,1,1};
    if(sobel) { kx[3]=-2; kx[5]=2; ky[1]=-2; ky[7]=2; }
    Gradient g(src.w,src.h);
    g.x=filter(src,kx,3); g.y=filter(src,ky,3);
    for(size_t i=0;i<src.p.size();++i) {
        g.mag.p[i]=hypot(g.x.p[i],g.y.p[i]);
        g.angle.p[i]=atan2(g.y.p[i],g.x.p[i]);
    }
    return g;
}

Gradient sobelGradient(const Image& src) { return gradient(src,true); }

Image nonMaximumSuppression(const Gradient& g) {
    Image dst(g.mag.w,g.mag.h);
    for(int y=1;y<dst.h-1;++y)
        for(int x=1;x<dst.w-1;++x) {
            float a=g.angle.at(x,y)*180.0f/3.14159265358979323846f;
            if(a<0) a+=180;
            float p=g.mag.at(x,y), u,v;
            if(a<22.5f || a>=157.5f) { u=g.mag.at(x-1,y); v=g.mag.at(x+1,y); }
            else if(a<67.5f) { u=g.mag.at(x-1,y-1); v=g.mag.at(x+1,y+1); }
            else if(a<112.5f) { u=g.mag.at(x,y-1); v=g.mag.at(x,y+1); }
            else { u=g.mag.at(x+1,y-1); v=g.mag.at(x-1,y+1); }
            if(p>u && p>=v) dst.at(x,y)=p;
        }
    return dst;
}

Image hysteresisThresholding(const Image& src,float low,float high) {
    Image dst(src.w,src.h);
    queue<int> q;
    for(size_t i=0;i<src.p.size();++i)
        if(src.p[i]>=high) {dst.p[i]=255; q.push(int(i));}
    while(!q.empty()) {
        int i=q.front();q.pop(); int x=i%src.w,y=i/src.w;
        for(int dy=-1;dy<=1;++dy)
            for(int dx=-1;dx<=1;++dx) {
                int xx=x+dx,yy=y+dy;
                if(xx>=0 && xx<src.w && yy>=0 && yy<src.h && dst.at(xx,yy)==0 && src.at(xx,yy)>=low) {
                    dst.at(xx,yy)=255; q.push(yy*src.w+xx);
                }
            }
    }
    return dst;
}

Image manualCanny(const Image& src,float low,float high) {
    Image smooth=gaussian5(src);
    Gradient g=sobelGradient(smooth);
    Image nms=nonMaximumSuppression(g);
    return hysteresisThresholding(nms,low,high);
}

vector<float> logKernel() {
    vector<float> k(49);
    const double sigma=1.2, s2=sigma*sigma;
    double sum=0;
    for(int y=-3;y<=3;++y)
        for(int x=-3;x<=3;++x) {
            double r2=x*x+y*y;
            float v=float((r2-2*s2)/(s2*s2)*exp(-r2/(2*s2)));
            k[(y+3)*7+x+3]=v; sum+=v;
        }
    for(float& v:k) v-=float(sum/49.0);
    return k;
}

Image absolute(const Image& src) {
    Image dst=src;
    for(float& v:dst.p) v=abs(v);
    return dst;
}

Image binaryMagnitude(const Image& src) {
    Image dst(src.w,src.h);
    float peak=*max_element(src.p.begin(),src.p.end());
    if(peak<=1e-6f) return dst;
    for(size_t i=0;i<src.p.size();++i) if(src.p[i]>=0.2f*peak) dst.p[i]=255;
    return dst;
}

Image zeroCrossings(const Image& src) {
    Image dst(src.w,src.h);
    float peak=0;
    for(float v:src.p) peak=max(peak,abs(v));
    if(peak<=1e-4f) return dst;
    int dx[4]={1,0,1,-1},dy[4]={0,1,1,1};
    for(int y=0;y<src.h;++y)
        for(int x=0;x<src.w;++x)
            for(int d=0;d<4;++d) {
                int xx=x+dx[d],yy=y+dy[d];
                if(xx<0||xx>=src.w||yy<0||yy>=src.h) continue;
                float a=src.at(x,y),b=src.at(xx,yy);
                if(((a<0&&b>0)||(a>0&&b<0)) && abs(a-b)>=0.2f*peak) {
                    if(abs(a)<=abs(b)) dst.at(x,y)=255; else dst.at(xx,yy)=255;
                }
                if(abs(a)<=1e-5f) {
                    int px=x-dx[d],py=y-dy[d];
                    if(px<0||px>=src.w||py<0||py>=src.h) continue;
                    float c=src.at(px,py);
                    if(((c<0&&b>0)||(c>0&&b<0)) && abs(c-b)>=0.2f*peak) dst.at(x,y)=255;
                }
            }
    return dst;
}

bool nearEdge(const Image& img,int x,int y,int radius) {
    for(int j=max(0,y-radius);j<=min(img.h-1,y+radius);++j)
        for(int i=max(0,x-radius);i<=min(img.w-1,x+radius);++i)
            if(img.at(i,j)>0) return true;
    return false;
}

struct Scores { double precision,recall,f1,accuracy; size_t edges; };
Scores scores(const Image& pred,const Image& truth,int radius) {
    size_t n=0,m=0,pm=0,tm=0,correct=0;
    for(int y=0;y<pred.h;++y)
        for(int x=0;x<pred.w;++x) {
            bool p=pred.at(x,y)>0,t=truth.at(x,y)>0;
            if(p){++n;if(nearEdge(truth,x,y,radius))++pm;}
            if(t){++m;if(nearEdge(pred,x,y,radius))++tm;}
            if(p==t)++correct;
        }
    double precision=n?double(pm)/n:0, recall=m?double(tm)/m:0;
    return {precision,recall,precision+recall?2*precision*recall/(precision+recall):0,double(correct)/pred.p.size(),n};
}

cv::Mat toMat(const Image& img,bool normalize=false) {
    cv::Mat m(img.h,img.w,CV_8UC1);
    float peak=0;
    if(normalize) for(float v:img.p) peak=max(peak,abs(v));
    for(int y=0;y<img.h;++y)
        for(int x=0;x<img.w;++x) {
            float v=img.at(x,y);
            if(normalize) v=peak>1e-6f?255*abs(v)/peak:0;
            m.at<unsigned char>(y,x)=static_cast<unsigned char>(clamp(lround(v),0L,255L));
        }
    return m;
}

Image fromMat(const cv::Mat& m) {
    Image img(m.cols,m.rows);
    for(int y=0;y<img.h;++y)
        for(int x=0;x<img.w;++x) img.at(x,y)=m.at<unsigned char>(y,x);
    return img;
}

void save(const string& path,const Image& img,bool normalize=false) {
    if(!cv::imwrite(path,toMat(img,normalize))) throw runtime_error("Dosya kaydedilemedi: "+path);
}

Image openCanny(const Image& src,float low,float high) {
    cv::Mat out;
    cv::Canny(toMat(gaussian5(src)),out,low,high,3,true);
    return fromMat(out);
}

Image runMethod(const Image& src,int method,bool smooth,float low,float high) {
    if(method==4) return openCanny(src,low,high);
    if(method==5) return manualCanny(src,low,high);
    Image img=smooth?gaussian5(src):src;
    if(method==0 || method==1) return binaryMagnitude(gradient(img,method==1).mag);
    if(method==2) return zeroCrossings(filter(img,{0,1,0,1,-4,1,0,1,0},3));
    return zeroCrossings(filter(img,logKernel(),7));
}

template<class F> double measure(F fn,Image& result) {
    vector<double> times;
    result=fn();
    for(int i=0;i<5;++i) {
        auto start=chrono::steady_clock::now();
        result=fn();
        auto stop=chrono::steady_clock::now();
        times.push_back(chrono::duration<double,milli>(stop-start).count());
    }
    sort(times.begin(),times.end());return times[2];
}

void compare(const Image& src,const Image& truth,const string& tag,const string& ref,const string& out,ofstream& csv,float low,float high) {
    vector<string> names={"prewitt","sobel","laplacian","log","canny_opencv","canny_manual"};
    for(int method=0;method<6;++method) {
        for(int smooth=0;smooth<2;++smooth) {
            if(method>=4 && !smooth) continue;
            string name=names[method]+(method>=4?"":(smooth?"_gauss":"_raw"));
            Image result(src.w,src.h);
            double ms=measure([&](){return runMethod(src,method,smooth,low,high);},result);
            Scores s=scores(result,truth,1);
            csv<<tag<<','<<ref<<','<<name<<','<<ms<<','<<s.precision<<','<<s.recall<<','<<s.f1<<','<<s.accuracy<<','<<s.edges<<'\n';
            save(out+tag+"_"+name+"_edges.png",result);
        }
    }
}

int main(int argc,char** argv) {
    try {
        if(argc!=4) return 1;
        string out=string(argv[2])+"/";
        cv::Mat m=cv::imread(argv[1],cv::IMREAD_GRAYSCALE);
        if(m.empty()||m.cols<7||m.rows<7) throw runtime_error("Goruntu en az 7x7 olmali.");
        cv::setNumThreads(1);
        Image src=fromMat(m), smooth=gaussian5(src);
        save(out+"original.png",src);save(out+"gaussian.png",smooth);
        for(int blur=0;blur<2;++blur) {
            const Image& img=blur?smooth:src;
            string suffix=blur?"_gauss":"_raw";
            for(int s=0;s<2;++s) {
                string name=s?"sobel":"prewitt";
                Gradient g=gradient(img,s);
                save(out+name+suffix+"_x.png",g.x,true);
                save(out+name+suffix+"_y.png",g.y,true);
                save(out+name+suffix+"_magnitude.png",g.mag,true);
            }
            save(out+"laplacian"+suffix+"_response.png",filter(img,{0,1,0,1,-4,1,0,1,0},3),true);
            save(out+"log"+suffix+"_response.png",filter(img,logKernel(),7),true);
        }
        ofstream kernel(out+"log_kernel.csv");
        auto k=logKernel();
        for(int y=0;y<7;++y){for(int x=0;x<7;++x){if(x)kernel<<',';kernel<<setprecision(9)<<k[y*7+x];}kernel<<'\n';}
        const float low=50,high=100;
        Gradient g=sobelGradient(smooth);
        save(out+"canny_gradient.png",g.mag,true);
        Image nms=nonMaximumSuppression(g);
        save(out+"canny_nms.png",nms,true);
        Image threshold(src.w,src.h);
        for(size_t i=0;i<nms.p.size();++i) threshold.p[i]=nms.p[i]>=high?255:(nms.p[i]>=low?128:0);
        save(out+"canny_threshold.png",threshold);
        Image ref=openCanny(src,low,high);
        string refName="opencv_canny_agreement";
        if(string(argv[3])!="-") {
            cv::Mat gt=cv::imread(argv[3],cv::IMREAD_GRAYSCALE);
            if(gt.empty()||gt.size()!=m.size()) throw runtime_error("Referans maskesi boyutu farkli veya okunamadi.");
            ref=fromMat(gt);for(float& v:ref.p)v=v>=128?255:0;
            refName="provided_ground_truth";
        }
        save(out+"reference.png",ref);
        ofstream csv(out+"metrics.csv");
        csv<<"dataset,reference,method,ms,precision_tol1,recall_tol1,f1_tol1,accuracy_exact,edge_pixels\n"<<setprecision(9);
        compare(src,ref,"input",refName,out,csv,low,high);
        Image synthetic(256,256), truth(256,256);
        for(int y=0;y<256;++y)
            for(int x=0;x<256;++x) {
                bool rect=x>=35&&x<=105&&y>=40&&y<=185;
                bool disk=(x-180)*(x-180)+(y-130)*(y-130)<=42*42;
                synthetic.at(x,y)=rect?210:(disk?160:35);
            }
        for(int y=1;y<255;++y)
            for(int x=1;x<255;++x) if(synthetic.at(x,y)>35 && (synthetic.at(x-1,y)==35||synthetic.at(x+1,y)==35||synthetic.at(x,y-1)==35||synthetic.at(x,y+1)==35)) truth.at(x,y)=255;
        save(out+"synthetic.png",synthetic);save(out+"synthetic_truth.png",truth);
        compare(synthetic,truth,"synthetic","known_shape_boundary",out,csv,low,high);
        cout<<"Goruntu: "<<src.w<<"x"<<src.h<<"\nOpenCV: "<<CV_VERSION<<"\nCanny: 50/100\nReferans: "<<refName<<'\n';
        return 0;
    } catch(const exception& e) { cerr<<e.what()<<'\n'; return 1; }
}
"""

cpp = output / "KenarTespitFiltreleri.cpp"
cpp.write_text(code, encoding="utf-8")
exe = base / "main"
flags = subprocess.check_output(
    ["pkg-config", "--cflags", "--libs", "/usr/local/lib/pkgconfig/opencv4.pc"],
    text=True
)
subprocess.run(["g++", "-std=c++17", "-O2", str(cpp), "-o", str(exe)] + shlex.split(flags), check=True)
result = subprocess.run([str(exe), str(image_path), str(output), mask_path], capture_output=True, text=True)
print(result.stdout)
if result.returncode:
    raise RuntimeError(result.stderr)
(output / "results.txt").write_text(result.stdout, encoding="utf-8")

with (output / "metrics.csv").open() as f:
    rows = list(csv.DictReader(f))

reports = {'Sobel_Prewitt.md': "# Sobel ve Prewitt operatörlerinin karşılaştırılması\n\nPrewitt ve Sobel, gri seviye görüntülerde birinci türeve dayalı kenar bulma yöntemleridir. İki operatör de 3×3 çekirdeklerle yatay ve dikey yönlerdeki parlaklık değişimini ölçer. Gx, x yönündeki değişimi ve ağırlıklı olarak dikey kenarları, Gy ise y yönündeki değişimi ve yatay kenarları gösterir. İki yanıtın kareleri toplamının karekökü alınarak yön bağımsız gradyan büyüklüğü elde edilir.\n\nPrewitt çekirdeklerinde türev yönüne dik olan üç piksel eşit ağırlıktadır. Sobel çekirdeklerinde orta satır veya sütunun ağırlığı 2, diğerlerinin ağırlığı 1'dir. Bu nedenle Sobel, yerel ağırlıklı ortalama ile türev hesabını birleştirir. Aynı ideal parlaklık basamağında Sobel yanıtının sayısal büyüklüğü Prewitt'ten farklıdır. Bu fark tek başına daha doğru kenar bulunduğunu göstermez.\n\nDeneyde her iki operatör aynı gri görüntüye hem doğrudan hem de 5×5 Gauss yumuşatmasından sonra uygulanmıştır. Yumuşatma rastgele yüksek frekanslı değişimlerin etkisini azaltır, ancak küçük ayrıntıları ve birbirine yakın kenarları da zayıflatabilir. Yönsel yanıtlar ve gradyan büyüklükleri ayrı kaydedilir. Görselleştirme için büyüklükler ayrı ayrı 0–255 aralığına ölçeklenir, ikili kenar haritalarında her operatörün en yüksek büyüklüğünün %20'si eşik olarak kullanılır. Bu ortak göreli eşik, farklı çekirdek kazançları nedeniyle aynı mutlak eşikten daha uygun bir karşılaştırma sağlar, yine de eşik seçimine duyarlıdır.\n\nSüre ölçümünde her yöntemin beş çalıştırmasının medyanı alınır ve Gauss ön işlemi kullanılan durumlarda süreye dahil edilir. Dosya okuma, kaydetme ve grafik çizimi ölçüm dışında bırakılır. Doğruluk değerlendirmesi, gerçek kenar maskesi varsa bu maske ile yapılır. Maskesiz gerçek görüntüde OpenCV Canny yalnızca bir benzerlik referansıdır. Ayrıca geometrik sınırları bilinen sentetik görüntü üzerinde bağımsız değerlendirme yapılır. Bir piksel komşuluk toleranslı precision, recall ve F1, kenar konumundaki küçük farklılıklara izin verir.\n\nSonuçta Prewitt basit ve yorumlanabilir bir başlangıç yöntemidir. Sobel'in ağırlıklandırması farklı yerel yanıtlar üretir, fakat hangi yöntemin daha iyi olduğu görüntü, gürültü, eşik ve seçilen ölçüte bağlıdır. Karşılaştırma tablosundaki ölçümler ve kaydedilen yönsel görüntüler birlikte değerlendirilmelidir. Kenarların kalınlığı, süre ve F1 ayrı özelliklerdir, birinin iyi olması diğerlerinin de iyi olduğunu garanti etmez.\n", 'Kenar_Filtreleri_Karsilastirma.md': "# Laplacian, LoG, Sobel, Prewitt ve Canny karşılaştırması\n\n## Yöntemler\n\n3×3 Laplacian için merkezde −4, dört doğrudan komşuda +1 bulunan çekirdek kullanılır. Bu ikinci türev operatörü yönsel gradyan yerine parlaklık eğriliğine tepki verir. Gürültüye duyarlılığı nedeniyle 5×5 Gauss ön işlemiyle ve ön işlem olmadan ayrı ayrı denenir. İşaretli yanıtın mutlak büyüklüğü görselleştirilir. Kenar haritasında işaret değişimleri (zero crossing) ve en yüksek mutlak yanıtın %20'si kadar asgari fark aranır.\n\n7×7 LoG çekirdeği, sigma=1,2 seçilerek Gauss fonksiyonunun Laplacian'ından hesaplanır. Sonlu çekirdeğin katsayı ortalaması çıkarılarak toplamı yaklaşık sıfır yapılır. Böylece sabit parlaklık bölgelerine verilen yanıt azaltılır. LoG kendi içinde yumuşatma ve ikinci türevi birleştirdiğinden doğrudan uygulandığı sonuç ana LoG deneyidir. Ek Gauss ön işlemli LoG sonucu da kaydedilir, bu ek yumuşatma daha fazla ayrıntı kaybına neden olabilir.\n\nSobel ve Prewitt, birinci türevin iki bileşeninden gradyan büyüklüğü çıkarır, ikili haritalarda göreli %20 eşik kullanılır. Bu haritalar inceltme uygulanmadığında kalın kenarlar içerebilir. Laplacian ve LoG ise işaret değişimine dayalı farklı bir kenar tanımı kullanır. Dolayısıyla aynı görüntüde yanıt biçimleri aynı olmak zorunda değildir.\n\nOpenCV Canny ve elle yazılan Canny aynı 5×5 Gauss ön işlemine, 50/100 eşiklerine ve L2 gradyan büyüklüğüne dayanır. Canny'nin non-maximum suppression ve hysteresis adımları daha ince, bağlantılı kenar haritaları elde etmeyi amaçlar. Düşük kontrastlı kenarlar eşikler nedeniyle kaybolabilir. Manuel ve OpenCV sürümleri sınır koşulları, yön yuvarlaması ve eşitlik kararları nedeniyle birebir aynı olmak zorunda değildir.\n\n## Karşılaştırma yöntemi\n\nSüreler, tüm algoritmik ön işlemler dahil beş tekrarın medyanıdır. OpenCV tek thread ile sınırlandırılmıştır, uygulama CPU üzerinde çalışır. Ölçümler derleme ve dosya işlemlerini kapsamaz. Algoritmaların farklı ikili kenar üretim kuralları olduğu için precision/recall/F1 değerleri seçilen eşiklerle birlikte yorumlanır. F1 için bir piksel kare komşuluk toleransı kullanılır. Exact accuracy piksel bazında tam eşleşmeyi ölçer, arka plan piksel sayısı yüksek olduğundan tek başına yeterli değildir.\n\nGerçek görüntü için kullanıcı gerçek kenar maskesi verirse bu maske kullanılır. Aksi halde OpenCV Canny ile uyum raporlanır, bu değer gerçek doğruluk olarak sunulmaz. Canny'nin kendisiyle karşılaştırılması doğal olarak tam uyum verir. Ayrıca sınırları bilinen dikdörtgen ve disk içeren sentetik görüntü, algoritmaları bağımsız olarak karşılaştırır. Sentetik sonuçlar gerçek görüntülere genellenemez. Sayısal sonuçlar çalıştırıldığında tabloya eklenir.\n", 'Canny_Asamalari.md': "# Canny algoritmasının aşamaları ve gereklilikleri\n\n## 1. Gürültü bastırma — gaussian5\n\nGörüntüdeki rastgele piksel değişimleri türev operatörlerinde gerçek kenar gibi yanıt verebilir. İlk adımda 5×5 Gauss yaklaşımı kullanılır. [1,4,6,4,1] vektörünün dış çarpımı 256'ya bölünerek toplamı 1 olan bir çekirdek oluşturulur. Her piksel komşularının ağırlıklı ortalamasına dönüştürülür, sınırda yansıtma uygulanır. Bu işlem gürültüye bağlı sahte gradyanları azaltır. Fazla yumuşatma ince detayları silebildiğinden çekirdek boyutu sınırlıdır.\n\n## 2. Sobel ile gradyan — sobelGradient\n\nYumuşatılmış görüntü iki 3×3 Sobel çekirdeği ile işlenir. Gx ve Gy bileşenlerinden M = sqrt(Gx² + Gy²) gradyan büyüklüğü ve θ = atan2(Gy,Gx) yönü hesaplanır. Büyüklük kenar adayının şiddetini, yön ise parlaklığın en hızlı değiştiği doğrultuyu belirtir. Bu adım olmadan kenarların konumu ve yönü belirlenemez.\n\n## 3. Non-maximum suppression — nonMaximumSuppression\n\nGauss ve Sobel işlemleri, tek bir gerçek kenarın çevresinde birden fazla yüksek gradyan değeri oluşturabilir. Gradyan yönü 0°, 45°, 90° veya 135° doğrultularından birine atanır. Her adayın büyüklüğü, o doğrultudaki iki komşusuyla karşılaştırılır. Yerel maksimum olmayan yanıtlar sıfırlanır. Eşitlikte kullanılan asimetrik karar, düz tepelerde çift kenarı azaltmaya yardımcı olur. Görüntü dış sınırında karşılaştırma yapılmaz. Amaç geniş gradyan bantlarını mümkün olduğunca ince kenarlara dönüştürmektir.\n\n## 4. Hysteresis thresholding — hysteresisThresholding\n\nYüksek eşik (100) üzerindeki veya eşit olan yanıtlar güçlü kenar, düşük eşik (50) ile yüksek eşik arasındaki yanıtlar zayıf kenar adayıdır. Güçlü kenarlardan başlayan kuyruk tabanlı 8-komşuluk araması, kendilerine bağlanan zayıf kenarları da korur. Güçlü kenara ulaşamayan zayıf adaylar ve düşük eşikten küçük değerler elenir. Tek eşik kullanılması, zayıf ancak gerçek kenarların kopmasına veya gürültünün kenar olarak kabul edilmesine neden olabilir. Hysteresis, bu iki durum arasında denge kurar.\n\n## Sonuç\n\nManuel Canny dört ayrı alt fonksiyondan oluşur. Hazır OpenCV Canny, Sobel, Gauss veya non-maximum suppression fonksiyonları manuel sürümde kullanılmaz. OpenCV Canny yalnızca ayrı karşılaştırma yöntemi olarak çalıştırılır. Ara adımların görüntüleri (Gauss, gradyan büyüklüğü, inceltilmiş yanıt ve eşik sınıfları) kaydedilir, son kenar haritası 0 ve 255 değerlerinden oluşur. Eşiklerin görüntüye bağlı olduğu ve manuel sürümün OpenCV ile piksel düzeyinde eşleşmesinin zorunlu olmadığı göz önünde bulundurulmalıdır.\n"}

def table(data):
    lines = ["| Yöntem | Süre (ms) | Precision | Recall | F1 | Exact accuracy | Kenar pikseli |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for r in data:
        lines.append(f"| {r['method']} | {float(r['ms']):.4f} | {float(r['precision_tol1']):.4f} | {float(r['recall_tol1']):.4f} | {float(r['f1_tol1']):.4f} | {float(r['accuracy_exact']):.4f} | {r['edge_pixels']} |")
    return "\n".join(lines)

for name, content in reports.items():
    if name != "Canny_Asamalari.md":
        for dataset in ("input", "synthetic"):
            subset = [r for r in rows if r["dataset"] == dataset]
            if name == "Sobel_Prewitt.md":
                subset = [r for r in subset if r["method"].startswith(("sobel", "prewitt"))]
            reference = subset[0]["reference"]
            label = "Yüklenen görüntü" if dataset == "input" else "Sentetik test"
            content += f"\n## {label} — ölçülen sonuçlar\n\nReferans: `{reference}`.\n\n" + table(subset) + "\n"
            fastest = min(subset, key=lambda r: float(r["ms"]))
            best = max(subset, key=lambda r: float(r["f1_tol1"]))
            content += f"\nEn kısa süre: {fastest['method']} ({float(fastest['ms']):.4f} ms). En yüksek toleranslı F1: {best['method']} ({float(best['f1_tol1']):.4f}). Bu sıralama yalnızca mevcut test ve eşikler için geçerlidir.\n"
            if reference == "opencv_canny_agreement":
                content += "\nBu tablo gerçek doğruluğu değil, OpenCV Canny ile uyumu gösterir.\n"
    else:
        content += "\n## Deney çıktıları\n\n"
        for dataset in ("input", "synthetic"):
            subset = [r for r in rows if r["dataset"] == dataset and r["method"].startswith("canny_")]
            content += f"\nReferans: `{subset[0]['reference']}`.\n\n" + table(subset) + "\n"
    (output / name).write_text(content, encoding="utf-8")

def gallery(names, titles, columns, filename):
    n = (len(names) + columns - 1) // columns
    fig, axes = plt.subplots(n, columns, figsize=(4*columns, 3.5*n), squeeze=False)
    for ax, name, title in zip(axes.flat, names, titles):
        ax.imshow(plt.imread(output / name), cmap="gray", vmin=0, vmax=1)
        ax.set_title(title)
    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output / filename, dpi=140)
    plt.show()
    plt.close(fig)

gallery(["original.png", "gaussian.png", "prewitt_gauss_x.png", "prewitt_gauss_y.png", "sobel_gauss_x.png", "sobel_gauss_y.png"],
        ["Orijinal", "5x5 Gauss", "Prewitt Gx", "Prewitt Gy", "Sobel Gx", "Sobel Gy"], 3, "yonlu_filtreler.png")

methods = [r["method"] for r in rows if r["dataset"] == "input"]
gallery(["input_" + m + "_edges.png" for m in methods], methods, 3, "kenar_karsilastirma.png")
gallery(["gaussian.png", "canny_gradient.png", "canny_nms.png", "canny_threshold.png", "input_canny_manual_edges.png", "input_canny_opencv_edges.png"],
        ["Gauss", "Sobel gradyan", "NMS", "Esik siniflari", "Manuel Canny", "OpenCV Canny"], 3, "canny_asamalari.png")
gallery(["synthetic.png", "synthetic_truth.png"] + ["synthetic_" + m + "_edges.png" for m in methods],
        ["Sentetik goruntu", "Gercek kenar maskesi"] + methods, 3, "sentetik_test.png")

for dataset in ("input", "synthetic"):
    data = [r for r in rows if r["dataset"] == dataset]
    labels = [r["method"] for r in data]
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(y, [float(r["ms"]) for r in data])
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Medyan sure (ms)")
    fig.tight_layout()
    fig.savefig(output / (dataset + "_timing.png"), dpi=140)
    plt.show()
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(y, [float(r["f1_tol1"]) for r in data])
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("F1 (1 piksel tolerans)")
    ax.set_title(data[0]["reference"])
    fig.tight_layout()
    fig.savefig(output / (dataset + "_f1.png"), dpi=140)
    plt.show()
    plt.close(fig)
    print(dataset + " | " + data[0]["reference"])
    print(table(data))

archive = shutil.make_archive(str(base / "kenar_tespit_sonuclari"), "zip", output)
files.download(archive)