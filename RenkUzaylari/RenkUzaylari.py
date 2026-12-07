import os
import tempfile
import subprocess
import shlex
import shutil
import zipfile
import csv
from pathlib import Path, PurePosixPath
import numpy as np
import matplotlib.pyplot as plt
from google.colab import files

base = Path(tempfile.mkdtemp(dir='/content'))
output = base / 'output'
output.mkdir()
inputs = base / 'input'
inputs.mkdir()

print('Kaggle HUMS-X-ray-Dataset icindeki ThreatsRGB (veya ThreadsRGB) klasorunden 5 goruntu yukleyin.')
print('Isterseniz bu klasoru iceren ZIP de yukleyebilirsiniz.')
print('Diger renk islemleri icin ayri bir goruntu kullanacaksaniz adini color.jpg yapip birlikte yukleyin.')
os.chdir(inputs)
uploaded = files.upload()
allowed = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp', '.ppm'}
xrays = []
color = None
source_names = []
for name, data in uploaded.items():
    p = Path(name)
    if p.suffix.lower() == '.zip':
        with zipfile.ZipFile(p) as z:
            names = sorted(n for n in z.namelist() if not n.endswith('/') and PurePosixPath(n).suffix.lower() in allowed and any(part.lower() in {'threatsrgb', 'threadsrgb'} for part in PurePosixPath(n).parts[:-1]))
            for n in names[:max(0,5-len(xrays))]:
                target = inputs / ('selected_' + str(len(xrays)+1) + PurePosixPath(n).suffix.lower())
                target.write_bytes(z.read(n))
                xrays.append(target)
                source_names.append(n)
    elif p.suffix.lower() in allowed:
        if p.stem.lower() == 'color':
            color = p.resolve()
        elif len(xrays) < 5:
            xrays.append(p.resolve())
            source_names.append(p.name)
if len(xrays) != 5:
    raise ValueError('ThreatsRGB klasorunden tam 5 goruntu veya klasoru iceren ZIP gerekli.')
if color is None:
    color = xrays[0]

code = r"""
#include <opencv2/opencv.hpp>
#include <cuda_runtime.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <array>
#include <stdexcept>
#include <cmath>
#include <string>
#include <iomanip>
#include <chrono>
#include <algorithm>

using namespace cv;
using namespace std;
using Clock = chrono::steady_clock;

struct Pixel { int x, y, z; };
__host__ __device__ int clamp8(int v) { return v < 0 ? 0 : (v > 255 ? 255 : v); }
__host__ __device__ int descale(int v, int n) { return (v + (1 << (n-1))) >> n; }
__host__ __device__ int roundRatio(int a, int b) {
    if (!b) return 0;
    int q = a/b, r = a%b;
    return q + (2*r > b || (2*r == b && q%2));
}
__host__ __device__ Pixel gray(Pixel p) {
    int y = descale(9798*p.x+19235*p.y+3735*p.z,15);
    return {y,y,y};
}
__host__ __device__ Pixel hsv(Pixel p) {
    int r=p.x,g=p.y,b=p.z;
    int v = r>g?r:g; v=v>b?v:b;
    int m = r<g?r:g; m=m<b?m:b;
    int d=v-m;
    int s=descale(d*roundRatio(255<<12,v),12);
    int h=v==r?g-b:(v==g?b-r+2*d:r-g+4*d);
    h=descale(h*roundRatio(180<<12,6*d),12);
    if(h<0) h+=180;
    return {h,s,v};
}
__host__ __device__ Pixel ycrcb(Pixel p) {
    int y=descale(4899*p.x+9617*p.y+1868*p.z,14);
    return {y,clamp8(descale((p.x-y)*11682+(128<<14),14)),clamp8(descale((p.z-y)*9241+(128<<14),14))};
}
__host__ __device__ Pixel yuv(Pixel p) {
    int y=descale(4899*p.x+9617*p.y+1868*p.z,14);
    return {y,clamp8(descale((p.z-y)*8061+(128<<14),14)),clamp8(descale((p.x-y)*14369+(128<<14),14))};
}
__host__ __device__ Pixel xyz(Pixel p) {
    return {clamp8(descale(1689*p.x+1465*p.y+739*p.z,12)),clamp8(descale(871*p.x+2929*p.y+296*p.z,12)),clamp8(descale(79*p.x+488*p.y+3892*p.z,12))};
}
__host__ __device__ Pixel rgbToBgr(Pixel p) { return {p.z,p.y,p.x}; }
__host__ __device__ Pixel palette(Pixel p) {
    int t=p.x;
    Pixel a,b; int k,d;
    if(t<=85) { a={15,20,70}; b={45,105,150}; k=t; d=85; }
    else if(t<=170) { a={45,105,150}; b={65,185,155}; k=t-85; d=85; }
    else { a={65,185,155}; b={250,240,100}; k=t-170; d=85; }
    return {(a.x*(d-k)+b.x*k+d/2)/d,(a.y*(d-k)+b.y*k+d/2)/d,(a.z*(d-k)+b.z*k+d/2)/d};
}
using Transform=Pixel (*)(Pixel);
struct Conversion { const char* name; Transform fn; int code; int id; int channels; };
const Conversion conversions[] = {
    {"GRAY",gray,COLOR_RGB2GRAY,0,1}, {"HSV",hsv,COLOR_RGB2HSV,1,3},
    {"YCrCb",ycrcb,COLOR_RGB2YCrCb,2,3}, {"YUV",yuv,COLOR_RGB2YUV,3,3},
    {"XYZ",xyz,COLOR_RGB2XYZ,4,3}, {"BGR",rgbToBgr,COLOR_RGB2BGR,5,3}
};
void check(cudaError_t e) { if(e!=cudaSuccess) throw runtime_error(cudaGetErrorString(e)); }
struct DeviceBuffer {
    unsigned char* p=nullptr;
    explicit DeviceBuffer(size_t bytes) { check(cudaMalloc(reinterpret_cast<void**>(&p),bytes)); }
    ~DeviceBuffer(){ if(p) cudaFree(p); }
    DeviceBuffer(const DeviceBuffer&)=delete;
    DeviceBuffer& operator=(const DeviceBuffer&)=delete;
};
Mat convertCPU(const Mat& src,Transform fn,int channels) {
    Mat dst(src.size(),CV_MAKETYPE(CV_8U,channels));
    for(int y=0;y<src.rows;y++) {
        const uchar* s=src.ptr<uchar>(y); uchar* d=dst.ptr<uchar>(y);
        for(int x=0;x<src.cols;x++) {
            Pixel p=src.channels()==1?fn({s[x],s[x],s[x]}):fn({s[3*x],s[3*x+1],s[3*x+2]});
            d[x*channels]=p.x;
            if(channels==3){d[x*3+1]=p.y;d[x*3+2]=p.z;}
        }
    }
    return dst;
}
__global__ void convertKernel(const unsigned char* src,unsigned char* dst,int n,int mode,int channels) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    Pixel p=mode==6?Pixel{src[i],src[i],src[i]}:Pixel{src[3*i],src[3*i+1],src[3*i+2]},q;
    switch(mode){
        case 0:q=gray(p);break; case 1:q=hsv(p);break;
        case 2:q=ycrcb(p);break; case 3:q=yuv(p);break;
        case 4:q=xyz(p);break; case 5:q=rgbToBgr(p);break;
        default:q=palette(p);break;
    }
    dst[i*channels]=q.x;
    if(channels==3){dst[3*i+1]=q.y;dst[3*i+2]=q.z;}
}
Mat convertGPU(const Mat& input,int mode,int channels) {
    Mat src=input.isContinuous()?input:input.clone();
    Mat dst(src.size(),CV_MAKETYPE(CV_8U,channels));
    int n=static_cast<int>(src.total());
    size_t inputBytes=src.total()*src.elemSize();
    DeviceBuffer a(inputBytes),b(static_cast<size_t>(channels)*n);
    check(cudaMemcpy(a.p,src.data,inputBytes,cudaMemcpyHostToDevice));
    convertKernel<<<(n+255)/256,256>>>(a.p,b.p,n,mode,channels);
    check(cudaGetLastError());
    check(cudaMemcpy(dst.data,b.p,static_cast<size_t>(channels)*n,cudaMemcpyDeviceToHost));
    return dst;
}
using Hist=array<array<unsigned int,256>,3>;
Hist calcHistManual(const Mat& src) {
    Hist h{};
    for(int y=0;y<src.rows;y++){
        const Vec3b* p=src.ptr<Vec3b>(y);
        for(int x=0;x<src.cols;x++) for(int c=0;c<3;c++) h[c][p[x][c]]++;
    }
    return h;
}
__global__ void histogramKernel(const unsigned char* src,unsigned int* hist,int n) {
    __shared__ unsigned int local[768];
    for(int j=threadIdx.x;j<768;j+=blockDim.x) local[j]=0;
    __syncthreads();
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x)
        for(int c=0;c<3;c++) atomicAdd(&local[c*256+src[3*i+c]],1u);
    __syncthreads();
    for(int j=threadIdx.x;j<768;j+=blockDim.x) atomicAdd(hist+j,local[j]);
}
Hist calcHistGPU(const Mat& input){
    Mat src=input.isContinuous()?input:input.clone();
    int n=static_cast<int>(src.total()); Hist h{};
    DeviceBuffer a(3ull*n),b(768*sizeof(unsigned int));
    check(cudaMemcpy(a.p,src.data,3ull*n,cudaMemcpyHostToDevice));
    check(cudaMemset(b.p,0,768*sizeof(unsigned int)));
    histogramKernel<<<min(256,(n+255)/256),256>>>(a.p,reinterpret_cast<unsigned int*>(b.p),n);
    check(cudaGetLastError());
    check(cudaMemcpy(h.data(),b.p,768*sizeof(unsigned int),cudaMemcpyDeviceToHost));
    return h;
}
Hist calcHistReference(const Mat& rgb){
    Hist h{}; int bins=256; float range[]={0,256}; const float* ranges[]={range};
    for(int c=0;c<3;c++){
        Mat hist; cv::calcHist(&rgb,1,&c,Mat(),hist,1,&bins,ranges,true,false);
        for(int k=0;k<256;k++) h[c][k]=static_cast<unsigned int>(hist.at<float>(k));
    }
    return h;
}
unsigned long long histError(const Hist& a,const Hist& b){
    unsigned long long e=0;
    for(int c=0;c<3;c++) for(int k=0;k<256;k++) e+=a[c][k]>b[c][k]?a[c][k]-b[c][k]:b[c][k]-a[c][k];
    return e;
}
unsigned long long error(const Mat& a,const Mat& b){
    if(a.size()!=b.size()||a.type()!=b.type()) throw runtime_error("Boyut veya tip farki");
    unsigned long long e=0;
    for(int y=0;y<a.rows;y++){
        const uchar* p=a.ptr<uchar>(y);const uchar* q=b.ptr<uchar>(y);
        for(int x=0;x<a.cols*a.channels();x++) e+=abs(int(p[x])-int(q[x]));
    }
    return e;
}
template<class F> double measure(F f){
    vector<double> t; f();
    for(int i=0;i<5;i++){ auto start=Clock::now(); f(); t.push_back(chrono::duration<double,milli>(Clock::now()-start).count()); }
    sort(t.begin(),t.end()); return t[2];
}
Mat loadRGB(const string& filename){
    Mat bgr=imread(filename,IMREAD_COLOR),rgb;
    if(bgr.empty()) throw runtime_error("Goruntu okunamadi: "+filename);
    cvtColor(bgr,rgb,COLOR_BGR2RGB); return rgb;
}
void saveRGB(const string& path,const Mat& img){ Mat bgr; cvtColor(img,bgr,COLOR_RGB2BGR); if(!imwrite(path,bgr)) throw runtime_error("Kaydedilemedi"); }
void saveChannels(const string& path,const Mat& img){
    if(img.channels()==1){imwrite(path+".png",img);return;}
    vector<Mat> v;split(img,v); for(int c=0;c<3;c++) imwrite(path+"_"+to_string(c+1)+".png",v[c]);
}
int main(int argc,char** argv){
    try{
        if(argc!=8) throw runtime_error("Bir renkli goruntu ve bes X-ray goruntusu gerekli");
        check(cudaSetDevice(0)); check(cudaFree(nullptr));
        string out=string(argv[1])+"/";
        Mat rgb=loadRGB(argv[2]); saveRGB(out+"original.png",rgb);
        Hist hc,hg,hr;
        double tc=measure([&](){hc=calcHistManual(rgb);});
        double tg=measure([&](){hg=calcHistGPU(rgb);});
        double tr=measure([&](){hr=calcHistReference(rgb);});
        ofstream hist(out+"histogram.csv"); hist<<"Value,R_CPU,G_CPU,B_CPU,R_CUDA,G_CUDA,B_CUDA,R_OpenCV,G_OpenCV,B_OpenCV\n";
        for(int k=0;k<256;k++){hist<<k;for(const Hist* h:{&hc,&hg,&hr}) for(int c=0;c<3;c++) hist<<","<<(*h)[c][k];hist<<"\n";}
        ofstream metrics(out+"metrics.csv"); metrics<<"Operation,CPU_OpenCV_SAD,CUDA_OpenCV_SAD,CPU_CUDA_SAD,CPU_ms,CUDA_ms,OpenCV_ms\n"<<setprecision(9);
        metrics<<"Histogram,"<<histError(hc,hr)<<","<<histError(hg,hr)<<","<<histError(hc,hg)<<","<<tc<<","<<tg<<","<<tr<<"\n";
        cout<<"Histogram hata CPU/OpenCV: "<<histError(hc,hr)<<" CUDA/OpenCV: "<<histError(hg,hr)<<"\n";
        for(const auto& c:conversions){
            Mat cpu,gpu,ref;
            tc=measure([&](){cpu=convertCPU(rgb,c.fn,c.channels);});
            tg=measure([&](){gpu=convertGPU(rgb,c.id,c.channels);});
            tr=measure([&](){cvtColor(rgb,ref,c.code);});
            auto ec=error(cpu,ref),eg=error(gpu,ref),ep=error(cpu,gpu);
            metrics<<c.name<<","<<ec<<","<<eg<<","<<ep<<","<<tc<<","<<tg<<","<<tr<<"\n";
            cout<<c.name<<" hata CPU/OpenCV: "<<ec<<" CUDA/OpenCV: "<<eg<<" CPU/CUDA: "<<ep<<"\n";
            saveChannels(out+c.name+"_CPU",cpu);saveChannels(out+c.name+"_CUDA",gpu);saveChannels(out+c.name+"_OpenCV",ref);
        }
        ofstream xr(out+"xray.csv");xr<<"Image,Gray_CPU_OpenCV_SAD,Gray_CUDA_OpenCV_SAD,Palette_CPU_CUDA_SAD,Original_Palette_SAD,Original_Palette_MAE,Gray_CPU_ms,Gray_CUDA_ms,Palette_CPU_ms,Palette_CUDA_ms\n"<<setprecision(9);
        for(int i=0;i<5;i++){
            Mat x=loadRGB(argv[i+3]),gc,gg,ref,pc,pg;
            double a=measure([&](){gc=convertCPU(x,gray,1);});
            double b=measure([&](){gg=convertGPU(x,0,1);});
            cvtColor(x,ref,COLOR_RGB2GRAY);
            double d=measure([&](){pc=convertCPU(gc,palette,3);});
            double e=measure([&](){pg=convertGPU(gg,6,3);});
            string name="xray_"+to_string(i+1);
            auto diff=error(x,pc);
            xr<<name<<","<<error(gc,ref)<<","<<error(gg,ref)<<","<<error(pc,pg)<<","<<diff<<","<<double(diff)/(3*x.total())<<","<<a<<","<<b<<","<<d<<","<<e<<"\n";
            saveRGB(out+name+"_original.png",x);imwrite(out+name+"_gray_CPU.png",gc);imwrite(out+name+"_gray_CUDA.png",gg);imwrite(out+name+"_gray_OpenCV.png",ref);
            saveRGB(out+name+"_palette_CPU.png",pc);saveRGB(out+name+"_palette_CUDA.png",pg);
        }
        return 0;
    }catch(const exception& e){cerr<<e.what()<<endl;return 1;}
}
"""

source = output / 'RenkUzaylari.cu'
source.write_text(code, encoding='utf-8')
exe = base / 'main'
pc = '/usr/local/lib/pkgconfig/opencv4.pc'
flags = subprocess.check_output(['pkg-config','--cflags','--libs',pc],text=True)
subprocess.run(['nvcc','-std=c++17','-O2','-arch=sm_75',str(source),'-o',str(exe)] + shlex.split(flags),check=True)
result = subprocess.run([str(exe),str(output),str(color)] + [str(p) for p in xrays],text=True,capture_output=True)
print(result.stdout)
if result.returncode:
    raise RuntimeError(result.stderr)
(output/'results.txt').write_text(result.stdout,encoding='utf-8')

with (output/'metrics.csv').open() as f:
    metrics = list(csv.DictReader(f))
with (output/'xray.csv').open() as f:
    xmetrics = list(csv.DictReader(f))

h = np.loadtxt(output/'histogram.csv',delimiter=',',skiprows=1)
fig, axes = plt.subplots(3,1,figsize=(10,9))
for i,(ax,label,clr) in enumerate(zip(axes,['R','G','B'],['red','green','blue'])):
    ax.plot(h[:,0],h[:,i+1],color=clr,label='CPU')
    ax.plot(h[:,0],h[:,i+4],':',color='black',label='CUDA')
    ax.plot(h[:,0],h[:,i+7],'--',color='gray',label='OpenCV')
    ax.set_title(label)
    ax.set_xlim(0,255)
    ax.set_ylabel('Piksel sayisi')
    ax.legend()
plt.tight_layout()
plt.savefig(output/'histograms.png',dpi=130)
plt.show()

def read_image(name):
    return plt.imread(output/name)

fig,axes=plt.subplots(1,3,figsize=(13,5))
for ax,name,title in zip(axes,['original.png','GRAY_CPU.png','GRAY_OpenCV.png'],['RGB','Manuel gri','OpenCV gri']):
    ax.imshow(read_image(name),cmap='gray',vmin=0,vmax=1)
    ax.set_title(title)
    ax.axis('off')
plt.tight_layout()
plt.savefig(output/'gray_comparison.png',dpi=130)
plt.show()

spaces={'HSV':['H','S','V'],'YCrCb':['Y','Cr','Cb'],'YUV':['Y','U','V'],'XYZ':['X','Y','Z']}
fig,axes=plt.subplots(len(spaces),3,figsize=(12,14))
for row,(space,labels) in zip(axes,spaces.items()):
    for i,(ax,label) in enumerate(zip(row,labels),1):
        ax.imshow(read_image(f'{space}_CPU_{i}.png'),cmap='gray',vmin=0,vmax=1)
        ax.set_title(space+' - '+label)
        ax.axis('off')
plt.tight_layout()
plt.savefig(output/'color_spaces.png',dpi=130)
plt.show()

fig,axes=plt.subplots(5,4,figsize=(13,15))
for i,row in enumerate(axes,1):
    for ax,suffix,title in zip(row,['original','gray_CPU','palette_CPU','palette_CUDA'],['Orijinal','Gri','CPU renk','CUDA renk']):
        ax.imshow(read_image(f'xray_{i}_{suffix}.png'),cmap='gray',vmin=0,vmax=1)
        ax.set_title(f'{i} - {title}')
        ax.axis('off')
plt.tight_layout()
plt.savefig(output/'xray_comparison.png',dpi=130)
plt.show()

fig,ax=plt.subplots(figsize=(11,5))
x=np.arange(len(metrics))
for i,(key,label) in enumerate([('CPU_ms','CPU'),('CUDA_ms','CUDA'),('OpenCV_ms','OpenCV')]):
    ax.bar(x+(i-1)*0.25,[float(m[key]) for m in metrics],0.25,label=label)
ax.set_xticks(x,[m['Operation'] for m in metrics])
ax.set_ylabel('Sure (ms)')
ax.legend()
plt.tight_layout()
plt.savefig(output/'timing.png',dpi=130)
plt.show()

lines = ['# Renk uzayları karşılaştırması','', 'OpenCV görüntüleri BGR sırasıyla okuduğu için giriş RGB sırasına çevrilmiştir. Manuel CPU dönüşümleri C++ fonksiyon pointerlarıyla seçilir. CUDA dönüşümleri her pikseli ayrı iş parçacığında hesaplar. Histogramda RGB kanallarının 256 kutusu ayrı tutulur ve GPU üzerinde blok histogramları atomik işlemlerle birleştirilir.','', 'Gri dönüşümde 0,299 R + 0,587 G + 0,114 B ağırlıkları kullanılır. HSV renk tonu, doygunluk ve değeri, YCrCb ile YUV parlaklık ve renk bileşenlerini, XYZ üç renk uyaranını temsil eder. OpenCV ile aynı 8-bit ölçekleme, doyurma ve sabit noktalı yuvarlama kullanılmıştır. HSV ton aralığı 0–179 olup diğer bileşenler 0–255 aralığındadır. BGR dönüşümü kanal sırasını değiştirir.','', 'Hata, karşılıklı kanal/piksel değerlerinin mutlak farkları toplamıdır (SAD). Histogramda kutu sayıları karşılaştırılmıştır. CUDA süreleri bellek ayırma ve CPU–GPU veri transferlerini de içerir, beş ölçümün medyanı alınmıştır.','', '| İşlem | CPU–OpenCV SAD | CUDA–OpenCV SAD | CPU–CUDA SAD | CPU (ms) | CUDA (ms) | OpenCV (ms) |','|---|---:|---:|---:|---:|---:|---:|']
for m in metrics:
    lines.append('| '+ ' | '.join([m['Operation'],m['CPU_OpenCV_SAD'],m['CUDA_OpenCV_SAD'],m['CPU_CUDA_SAD']]+[f'{float(m[k]):.4f}' for k in ['CPU_ms','CUDA_ms','OpenCV_ms']])+' |')
if any(int(m[k]) for m in metrics for k in ['CPU_OpenCV_SAD','CUDA_OpenCV_SAD','CPU_CUDA_SAD']):
    lines += ['', 'Bazı sonuçlarda sıfırdan farklı hata ölçülmüştür. Tablo gerçek ölçümleri göstermektedir, OpenCV sürümü, aritmetik ve yuvarlama farklılıkları ayrıca incelenmelidir.']
else:
    lines += ['', 'Bu deneyde bütün histogram ve renk dönüşümü hata toplamları sıfırdır.']
lines += ['', 'Kaynak: [OpenCV renk dönüşümleri](https://docs.opencv.org/4.x/de/d25/imgproc_color_conversions.html).']
(output/'Renk_Uzaylari_Karsilastirma.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

lines=['# X-ray görüntülerinin renklendirilmesi','', 'ThreatsRGB (ödev metninde ThreadsRGB). Yüklenen beş dosya kullanılmıştır, tek tek yüklemede klasörün kaynağı kullanıcı tarafından doğrulanmalıdır.','', 'Gri görüntüye koyu lacivert, mavi, turkuaz ve sarı arasında doğrusal geçişli bir palet uygulanmıştır. Paletin parlaklığı gri değer arttıkça genel olarak yükselir. Bu sayede yoğunluk farkları hem renk hem parlaklık üzerinden ayırt edilebilir. Amaç görsel incelemeyi kolaylaştırmaktır, güvenlik operatörleri üzerinde ölçülmüş bir performans iddiası yoktur.','', 'Tek kanallı gri görüntüden orijinal RGB bilgisi geri kazanılamaz. Bu yalancı renklendirme yoğunluk temellidir, gerçek malzeme sınıfı, kimyasal içerik veya tehdit tespiti sağlamaz. Orijinal tarayıcının renkleri farklı bilgilere dayanıyor olabilir. Orijinal renkli görüntüyle renklendirilmiş görüntü arasındaki fark bu nedenle beklenir. SAD ve kanal başına ortalama mutlak fark (MAE), renk farkını sayısallaştırır, operatör başarısı ölçümü değildir.','', '| Görüntü | Gri CPU–OpenCV SAD | Gri CUDA–OpenCV SAD | Palet CPU–CUDA SAD | Orijinal–palet SAD | MAE | Gri CPU (ms) | Gri CUDA (ms) | Palet CPU (ms) | Palet CUDA (ms) |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for m in xmetrics:
    lines.append('| '+' | '.join([m['Image'],m['Gray_CPU_OpenCV_SAD'],m['Gray_CUDA_OpenCV_SAD'],m['Palette_CPU_CUDA_SAD'],m['Original_Palette_SAD']]+[f'{float(m[k]):.4f}' for k in ['Original_Palette_MAE','Gray_CPU_ms','Gray_CUDA_ms','Palette_CPU_ms','Palette_CUDA_ms']])+' |')
lines += ['', '## Kullanılan görüntüler','']
for i,name in enumerate(source_names,1):
    lines.append(f'- xray_{i}: `{name.replace(chr(96), "")}`')
(output/'Xray_Renklendirme.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
archive=shutil.make_archive(str(base/'renk_uzaylari_sonuclari'),'zip',output)
files.download(archive)