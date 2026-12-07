import os
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from google.colab import files

pc = '/usr/local/lib/pkgconfig/opencv4.pc'
if not Path(pc).is_file():
    raise RuntimeError('Once OpenCV kurulum hucrelerini calistirin.')

if shutil.which('nvcc') is None:
    raise RuntimeError('CUDA Toolkit bulunamadi.')

arch = subprocess.check_output(
    ['nvidia-smi', '--query-gpu=compute_cap', '--format=csv,noheader'], text=True
).splitlines()[0].strip().replace('.', '')

base = Path(tempfile.mkdtemp(prefix='uzamsal_', dir='/content'))
output = base / 'output'
output.mkdir()

print('Bir goruntu veya low, noisy, salt adli uc goruntu yukleyin.')
cwd = os.getcwd()
try:
    os.chdir(base)
    uploaded = files.upload()
finally:
    os.chdir(cwd)

if len(uploaded) not in (1, 3):
    raise ValueError('Bir veya uc goruntu secin.')

inputs = {}
for name, data in uploaded.items():
    p = base / Path(name).name
    p.write_bytes(data)
    inputs[p.stem.lower()] = str(p)

if len(uploaded) == 1:
    args = [next(iter(inputs.values())), '-', '-']
else:
    if set(inputs) != {'low', 'noisy', 'salt'}:
        raise ValueError('Uc dosyanin adlari low, noisy, salt olmali.')
    args = [inputs[k] for k in ('low', 'noisy', 'salt')]

code = r"""
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace std;
using namespace cv;
using byte_t = unsigned char;
using Hist = array<int,256>;

__host__ __device__ int bound(int x, int hi) {
    return x < 0 ? 0 : (x > hi ? hi : x);
}

__host__ __device__ int reflect(int x, int n) {
    if (n == 1) return 0;
    while (x < 0 || x >= n)
        x = x < 0 ? -x : 2*n-2-x;
    return x;
}

__host__ __device__ byte_t pixel(float x) {
    return (byte_t)bound((int)(x+0.5f),255);
}

template<class F> void parallel(int n, int threads, F f) {
    if (threads == 1) { f(0,n,0); return; }
    vector<thread> workers;
    for (int t=0; t<threads; ++t)
        workers.emplace_back([&,t]{ f(n*t/threads,n*(t+1)/threads,t); });
    for (auto& t:workers) t.join();
}

Hist histogram(const Mat& a, int threads) {
    vector<Hist> parts(threads, Hist{});
    Hist h{};
    parallel(a.rows,threads,[&](int start,int end,int t){
        for (int y=start;y<end;++y)
            for (int x=0;x<a.cols;++x) ++parts[t][a.ptr<byte_t>(y)[x]];
    });
    for (const auto& p:parts)
        for (int i=0;i<256;++i) h[i]+=p[i];
    return h;
}

__host__ __device__ void globalLut(const int* h, byte_t* lut, int n, bool equalize) {
    int lo=0, hi=255;
    while (lo<255 && h[lo]==0) ++lo;
    while (hi>0 && h[hi]==0) --hi;
    int cdf=0;
    for (int i=0;i<256;++i) {
        cdf+=h[i];
        if (lo==hi) lut[i]=(byte_t)i;
        else if (equalize) lut[i]=pixel(255.0f*(cdf-h[lo])/(n-h[lo]));
        else lut[i]=pixel(255.0f*(i-lo)/(hi-lo));
    }
}

Mat transformGlobal(const Mat& a,int threads,bool equalize) {
    Hist h=histogram(a,threads);
    byte_t lut[256];
    globalLut(h.data(),lut,(int)a.total(),equalize);
    Mat b(a.size(),CV_8UC1);
    parallel(a.rows,threads,[&](int s,int e,int){
        for (int y=s;y<e;++y)
            for (int x=0;x<a.cols;++x) b.ptr<byte_t>(y)[x]=lut[a.ptr<byte_t>(y)[x]];
    });
    return b;
}

__host__ __device__ void tileLut(int* h,byte_t* lut,int area) {
    int cap=area*2/256;
    if (cap<1) cap=1;
    int excess=0;
    for(int i=0;i<256;++i) if(h[i]>cap){excess+=h[i]-cap;h[i]=cap;}
    for(int i=0;i<256;++i) h[i]+=excess/256;
    int rem=excess%256;
    int step=rem ? 256/rem : 1;
    for(int i=0;rem>0 && i<256;i+=step,--rem) ++h[i];
    int sum=0;
    for(int i=0;i<256;++i){sum+=h[i];lut[i]=pixel(255.0f*sum/area);}
}

__host__ __device__ byte_t interpolate(const byte_t* lut,int x,int y,int p,int tw,int th) {
    float gx=(float)x/tw-0.5f, gy=(float)y/th-0.5f;
    int ix=(int)floorf(gx), iy=(int)floorf(gy);
    float fx=gx-ix, fy=gy-iy;
    int x0=bound(ix,7),x1=bound(ix+1,7),y0=bound(iy,7),y1=bound(iy+1,7);
    float top=lut[(y0*8+x0)*256+p]*(1-fx)+lut[(y0*8+x1)*256+p]*fx;
    float bot=lut[(y1*8+x0)*256+p]*(1-fx)+lut[(y1*8+x1)*256+p]*fx;
    return pixel(top*(1-fy)+bot*fy);
}

void tileSize(const Mat& a,int& tw,int& th) {
    bool exact=a.cols%8==0 && a.rows%8==0;
    tw=(a.cols+(exact?0:8-a.cols%8))/8;
    th=(a.rows+(exact?0:8-a.rows%8))/8;
}

Mat manualClahe(const Mat& a,int threads) {
    int tw,th; tileSize(a,tw,th);
    vector<byte_t> lut(64*256);
    parallel(64,threads,[&](int s,int e,int){
        for(int tile=s;tile<e;++tile){
            int h[256]={};
            for(int y=0;y<th;++y)
                for(int x=0;x<tw;++x){
                    int yy=reflect(tile/8*th+y,a.rows),xx=reflect(tile%8*tw+x,a.cols);
                    ++h[a.ptr<byte_t>(yy)[xx]];
                }
            tileLut(h,lut.data()+tile*256,tw*th);
        }
    });
    Mat b(a.size(),CV_8UC1);
    parallel(a.rows,threads,[&](int s,int e,int){
        for(int y=s;y<e;++y)
            for(int x=0;x<a.cols;++x) b.ptr<byte_t>(y)[x]=interpolate(lut.data(),x,y,a.ptr<byte_t>(y)[x],tw,th);
    });
    return b;
}

__host__ __device__ byte_t filterAt(const byte_t* a,int w,int h,int x,int y,bool median) {
    if(!median){
        int sum=0;
        for(int j=-1;j<=1;++j)
            for(int i=-1;i<=1;++i) sum+=a[reflect(y+j,h)*w+reflect(x+i,w)];
        return (byte_t)((sum+4)/9);
    }
    byte_t v[25]; int k=0;
    for(int j=-2;j<=2;++j)
        for(int i=-2;i<=2;++i) v[k++]=a[bound(y+j,h-1)*w+bound(x+i,w-1)];
    for(int i=1;i<25;++i){
        byte_t z=v[i]; int j=i-1;
        while(j>=0 && v[j]>z){v[j+1]=v[j];--j;}
        v[j+1]=z;
    }
    return v[12];
}

Mat manualFilter(const Mat& a,int threads,bool median) {
    Mat b(a.size(),CV_8UC1);
    parallel(a.rows,threads,[&](int s,int e,int){
        for(int y=s;y<e;++y)
            for(int x=0;x<a.cols;++x) b.ptr<byte_t>(y)[x]=filterAt(a.ptr<byte_t>(),a.cols,a.rows,x,y,median);
    });
    return b;
}

void cudaCheck(cudaError_t status) {
    if(status!=cudaSuccess) throw runtime_error(cudaGetErrorString(status));
}

template<class T> struct Device {
    T* p=nullptr;
    explicit Device(size_t n){cudaCheck(cudaMalloc((void**)&p,n*sizeof(T)));}
    ~Device(){cudaFree(p);}
    Device(const Device&)=delete;
    Device& operator=(const Device&)=delete;
};

__global__ void histogramKernel(const byte_t* a,int n,int* hist) {
    __shared__ int local[256];
    int t=threadIdx.x;local[t]=0;__syncthreads();
    for(int i=blockIdx.x*blockDim.x+t;i<n;i+=blockDim.x*gridDim.x) atomicAdd(&local[a[i]],1);
    __syncthreads();atomicAdd(&hist[t],local[t]);
}

__global__ void globalLutKernel(const int* h,byte_t* lut,int n,bool equalize) {
    globalLut(h,lut,n,equalize);
}

__global__ void applyKernel(const byte_t* a,byte_t* b,const byte_t* lut,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) b[i]=lut[a[i]];
}

__global__ void tileKernel(const byte_t* a,int w,int h,int tw,int th,byte_t* lut) {
    __shared__ int hist[256];
    int t=threadIdx.x,tile=blockIdx.x;
    hist[t]=0;__syncthreads();
    for(int i=t;i<tw*th;i+=blockDim.x){
        int x=reflect(tile%8*tw+i%tw,w),y=reflect(tile/8*th+i/tw,h);
        atomicAdd(&hist[a[y*w+x]],1);
    }
    __syncthreads();
    if(t==0) tileLut(hist,lut+tile*256,tw*th);
}

__global__ void claheKernel(const byte_t* a,byte_t* b,const byte_t* lut,int w,int h,int tw,int th) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<w*h) b[i]=interpolate(lut,i%w,i/w,a[i],tw,th);
}

__global__ void filterKernel(const byte_t* a,byte_t* b,int w,int h,bool median) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<w*h) b[i]=filterAt(a,w,h,i%w,i/w,median);
}

Mat gpuProcess(const Mat& a,int operation) {
    int n=(int)a.total(), blocks=(n+255)/256;
    Device<byte_t> src(n),dst(n),lut(64*256);
    cudaCheck(cudaMemcpy(src.p,a.data,n,cudaMemcpyHostToDevice));
    if(operation<2){
        Device<int> h(256);
        cudaCheck(cudaMemset(h.p,0,256*sizeof(int)));
        histogramKernel<<<std::min(blocks,256),256>>>(src.p,n,h.p);
        globalLutKernel<<<1,1>>>(h.p,lut.p,n,operation==1);
        applyKernel<<<blocks,256>>>(src.p,dst.p,lut.p,n);
        cudaCheck(cudaGetLastError());cudaCheck(cudaDeviceSynchronize());
    }else if(operation==2){
        int tw,th;tileSize(a,tw,th);
        tileKernel<<<64,256>>>(src.p,a.cols,a.rows,tw,th,lut.p);
        claheKernel<<<blocks,256>>>(src.p,dst.p,lut.p,a.cols,a.rows,tw,th);
    }else filterKernel<<<blocks,256>>>(src.p,dst.p,a.cols,a.rows,operation==4);
    cudaCheck(cudaGetLastError());cudaCheck(cudaDeviceSynchronize());
    Mat b(a.size(),CV_8UC1);
    cudaCheck(cudaMemcpy(b.data,dst.p,n,cudaMemcpyDeviceToHost));
    return b;
}

void save(const string& path,const Mat& a){if(!imwrite(path,a))throw runtime_error("Dosya yazilamadi: "+path);}

template<class F> double measure(F f,Mat& result){
    f();vector<double> times;
    for(int i=0;i<5;++i){
        auto start=chrono::steady_clock::now();result=f();
        times.push_back(chrono::duration<double,milli>(chrono::steady_clock::now()-start).count());
    }
    sort(times.begin(),times.end());return times[2];
}

int main(int argc,char** argv){
    try{
        if(argc!=5) return 1;
        Mat low=imread(argv[1],IMREAD_GRAYSCALE);
        Mat noisy,salt;
        string path=string(argv[4])+"/";
        if(low.empty())throw runtime_error("Goruntu okunamadi");
        if(string(argv[2])=="-" && string(argv[3])=="-"){
            Mat original=low.clone();
            Hist initial=histogram(original,1);
            int l=0,r=255;
            while(l<255&&!initial[l])++l;
            while(r>0&&!initial[r])--r;
            if(r-l>100){
                for(int i=0;i<(int)low.total();++i)low.data[i]=pixel(80.0f+0.35f*original.data[i]);
                cout<<"Dusuk kontrastli test goruntusu uretildi.\n";
            }
            noisy=original.clone();salt=original.clone();
            mt19937 rng(42);
            normal_distribution<float> gaussian(0.0f,20.0f);
            uniform_int_distribution<int> chance(0,99);
            for(int i=0;i<(int)original.total();++i){
                noisy.data[i]=pixel(original.data[i]+gaussian(rng));
                int k=chance(rng);
                if(k<5)salt.data[i]=0;
                else if(k<10)salt.data[i]=255;
            }
            cout<<"Gauss ve salt-and-pepper gurultusu yapay olarak eklendi.\n";
            save(path+"original.png",original);
        }else{
            noisy=imread(argv[2],IMREAD_GRAYSCALE);
            salt=imread(argv[3],IMREAD_GRAYSCALE);
        }
        if(noisy.empty()||salt.empty())throw runtime_error("Goruntu okunamadi");
        setNumThreads(1);
        cudaCheck(cudaSetDevice(0));cudaCheck(cudaFree(nullptr));
        Hist h=histogram(low,1);int lo=0,hi=255;
        while(lo<255 && !h[lo])++lo;
        while(hi>0 && !h[hi])--hi;
        cout<<"Minimum: "<<lo<<" Maksimum: "<<hi<<"\n";
        if(lo==hi)cout<<"Sabit goruntu: dogrusal germe uygulanamadi.\n";
        ofstream histFile(path+"histogram_cdf.csv");
        histFile<<"pixel,count,cdf,cdf_normalized\n";
        long long sum=0;
        for(int i=0;i<256;++i){sum+=h[i];histFile<<i<<','<<h[i]<<','<<sum<<','<<double(sum)/low.total()<<'\n';}
        save(path+"low.png",low);save(path+"noisy.png",noisy);save(path+"salt_pepper.png",salt);
        Mat claheRef,medianRef;
        createCLAHE(2.0,Size(8,8))->apply(low,claheRef);
        medianBlur(salt,medianRef,5);
        save(path+"clahe_opencv.png",claheRef);save(path+"median_opencv.png",medianRef);
        ofstream times(path+"timing.csv");times<<"operation,cpu1_ms,cpu4_ms,cuda_ms,cpu_difference,cuda_difference\n";
        const string names[]={"stretch","equalize","clahe","average","median"};
        for(int i=0;i<5;++i){
            const Mat& a=i<3?low:(i==3?noisy:salt);
            auto cpu=[&](int t){
                if(i<2)return transformGlobal(a,t,i==1);
                if(i==2)return manualClahe(a,t);
                return manualFilter(a,t,i==4);
            };
            Mat one,four,gpu;
            double t1=measure([&]{return cpu(1);},one);
            double t4=measure([&]{return cpu(4);},four);
            double tg=measure([&]{return gpuProcess(a,i);},gpu);
            double dc=norm(one,four,NORM_INF),dg=norm(one,gpu,NORM_INF);
            cout<<names[i]<<": "<<t1<<" / "<<t4<<" / "<<tg<<" ms; fark: "<<dc<<" / "<<dg<<'\n';
            times<<names[i]<<','<<t1<<','<<t4<<','<<tg<<','<<dc<<','<<dg<<'\n';
            save(path+names[i]+"_cpu1.png",one);save(path+names[i]+"_cpu4.png",four);save(path+names[i]+"_cuda.png",gpu);
            if(i==2)cout<<"CLAHE OpenCV max fark: "<<norm(one,claheRef,NORM_INF)<<"; ortalama mutlak fark: "<<norm(one,claheRef,NORM_L1)/one.total()<<'\n';
            if(i==4)cout<<"Medyan OpenCV max fark: "<<norm(one,medianRef,NORM_INF)<<'\n';
            if(i==0){Hist out=histogram(one,1);int l=0,r=255;while(l<255&&!out[l])++l;while(r>0&&!out[r])--r;cout<<"Germe sonrasi min/max: "<<l<<" / "<<r<<'\n';}
        }
        return 0;
    }catch(const exception& e){cerr<<e.what()<<'\n';return 1;}
}
"""

source = output / 'UzamsalFiltreler.cu'
source.write_text(code, encoding='utf-8')
exe = base / 'main'
flags = shlex.split(subprocess.check_output(
    ['pkg-config', '--cflags', '--libs', pc], text=True
))

subprocess.run(
    ['nvcc', '-std=c++17', '-O2', '-arch=sm_' + arch,
     '-Xcompiler=-pthread', str(source), '-o', str(exe)] + flags,
    check=True
)

result = subprocess.run(
    [str(exe), *args, str(output)], text=True, capture_output=True
)
print(result.stdout)
if result.returncode:
    print(result.stderr)
    result.check_returncode()
(output / 'results.txt').write_text(result.stdout, encoding='utf-8')

rows = [
    ('low.png', 'stretch', None, 'Dogrusal olcekleme'),
    ('low.png', 'equalize', None, 'Histogram esitleme'),
    ('low.png', 'clahe', 'clahe_opencv.png', 'CLAHE'),
    ('noisy.png', 'average', None, 'Ortalama 3x3'),
    ('salt_pepper.png', 'median', 'median_opencv.png', 'Medyan 5x5')
]

fig, axes = plt.subplots(5, 5, figsize=(16, 16))
for axrow, (original, operation, reference, title) in zip(axes, rows):
    names = [original, operation+'_cpu1.png', operation+'_cpu4.png',
             operation+'_cuda.png', reference]
    titles = [title+' - Girdi', 'CPU 1 thread', 'CPU 4 thread', 'CUDA', 'OpenCV']
    for ax, name, label in zip(axrow, names, titles):
        ax.axis('off')
        if name is not None:
            ax.imshow(plt.imread(output / name), cmap='gray', vmin=0, vmax=1)
            ax.set_title(label)
fig.tight_layout()
fig.savefig(output / 'comparison.png', dpi=150)
plt.show()

h = np.loadtxt(output / 'histogram_cdf.csv', delimiter=',', skiprows=1)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].bar(h[:, 0], h[:, 1], width=1)
axes[0].set(title='Histogram', xlabel='Piksel', ylabel='Adet', xlim=(0,255))
axes[1].plot(h[:, 0], h[:, 3])
axes[1].set(title='CDF', xlabel='Piksel', ylabel='Kumulatif olasilik', xlim=(0,255))
fig.tight_layout()
fig.savefig(output / 'histogram_cdf.png', dpi=150)
plt.show()

t = np.loadtxt(output / 'timing.csv', delimiter=',', skiprows=1, usecols=(1,2,3))
x = np.arange(5)
fig, ax = plt.subplots(figsize=(11, 5))
for i, label in enumerate(['CPU 1 thread', 'CPU 4 thread', 'CUDA']):
    ax.bar(x+(i-1)*0.25, t[:,i], width=0.25, label=label)
ax.set_xticks(x, ['Olcekleme', 'Esitleme', 'CLAHE', 'Ortalama', 'Medyan'])
ax.set_ylabel('Medyan sure (ms)')
ax.legend()
fig.tight_layout()
fig.savefig(output / 'timing.png', dpi=150)
plt.show()

archive = shutil.make_archive(str(base / 'uzamsal_sonuclar'), 'zip', output)
files.download(archive)