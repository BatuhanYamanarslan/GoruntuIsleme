import io
import csv
import shutil
import time
import tempfile
import subprocess
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

URL = 'https://vision.middlebury.edu/stereo/data/scenes2001/data/tsukuba/tsukuba.zip'
CPP = r'''#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
using Pixel = uint8_t;
using Cost = float (*)(const Pixel*, const Pixel*, int, int);
const float INF = 1e6f;
float sad(const Pixel* a,const Pixel* b,int w,int k){
    int sum=0;
    for(int y=0;y<k;y++) for(int x=0;x<k;x++) sum+=abs(int(a[y*w+x])-int(b[y*w+x]));
    return float(sum)/(k*k);
}
float ssd(const Pixel* a,const Pixel* b,int w,int k){
    int sum=0;
    for(int y=0;y<k;y++) for(int x=0;x<k;x++){int t=int(a[y*w+x])-int(b[y*w+x]);sum+=t*t;}
    return float(sum)/(k*k);
}
float zncc(const Pixel* a,const Pixel* b,int w,int k){
    double sa=0,sb=0,aa=0,bb=0,ab=0,n=k*k;
    for(int y=0;y<k;y++) for(int x=0;x<k;x++){
        double u=a[y*w+x],v=b[y*w+x];sa+=u;sb+=v;aa+=u*u;bb+=v*v;ab+=u*v;
    }
    double va=aa-sa*sa/n,vb=bb-sb*sb/n;
    if(va<1e-9 || vb<1e-9) return INF;
    return float(1.0-clamp((ab-sa*sb/n)/sqrt(va*vb),-1.0,1.0));
}
vector<Pixel> load(const string& path,int n){
    vector<Pixel> a(n);ifstream f(path,ios::binary);f.read(reinterpret_cast<char*>(a.data()),n);
    if(!f) throw runtime_error("Girdi okunamadi: "+path);return a;
}
void save(const string& path,const vector<float>& a){
    ofstream f(path,ios::binary);f.write(reinterpret_cast<const char*>(a.data()),a.size()*sizeof(float));
    if(!f) throw runtime_error("Cikti yazilamadi: "+path);
}
vector<float> blockMatch(const vector<Pixel>& ref,const vector<Pixel>& target,int w,int h,int k,int D,Cost cost,const vector<Pixel>* edges=nullptr,const vector<Pixel>* other=nullptr){
    vector<float> result(w*h,-1);int r=k/2;
    for(int y=r;y<h-r;y++) for(int x=r;x<w-r;x++){
        int p=y*w+x;
        if(edges && !(*edges)[p]) continue;
        float best=INF;int winner=-1;
        const Pixel* a=ref.data()+(y-r)*w+x-r;
        for(int d=0;d<D && x+d<w-r;d++){
            if(other && !(*other)[p+d]) continue;
            float c=cost(a,target.data()+(y-r)*w+x+d-r,w,k);
            if(c<best){best=c;winner=d;}
        }
        result[p]=float(winner);
    }
    return result;
}
vector<float> costVolume(const vector<Pixel>& ref,const vector<Pixel>& target,int w,int h,int k,int D,Cost cost){
    vector<float> C(size_t(w)*h*D,INF);int r=k/2;
    for(int y=r;y<h-r;y++) for(int x=r;x<w-r;x++){
        const Pixel* a=ref.data()+(y-r)*w+x-r;
        for(int d=0;d<D && x+d<w-r;d++) C[(size_t(y)*w+x)*D+d]=cost(a,target.data()+(y-r)*w+x+d-r,w,k);
    }
    return C;
}
vector<float> semiGlobal(const vector<float>& C,int w,int h,int D,float P1,float P2){
    vector<float> total(C.size(),0),prev(D),cur(D);
    const int dirs[8][2]={{1,0},{-1,0},{0,1},{0,-1},{1,1},{-1,-1},{1,-1},{-1,1}};
    auto inside=[&](int x,int y){return x>=0 && x<w && y>=0 && y<h;};
    for(auto& dir:dirs){
        int dx=dir[0],dy=dir[1];
        for(int y=0;y<h;y++) for(int x=0;x<w;x++){
            if(inside(x-dx,y-dy)) continue;
            bool first=true;
            for(int xx=x,yy=y;inside(xx,yy);xx+=dx,yy+=dy){
                size_t p=(size_t(yy)*w+xx)*D;
                if(first){copy_n(C.data()+p,D,cur.data());first=false;}
                else{
                    float m=*min_element(prev.begin(),prev.end());
                    for(int d=0;d<D;d++){
                        float v=min(prev[d],m+P2);
                        if(d>0) v=min(v,prev[d-1]+P1);
                        if(d+1<D) v=min(v,prev[d+1]+P1);
                        cur[d]=C[p+d]+v-m;
                    }
                }
                for(int d=0;d<D;d++) total[p+d]+=cur[d];
                swap(cur,prev);
            }
        }
    }
    vector<float> result(w*h,-1);
    for(int p=0;p<w*h;p++){
        size_t offset=size_t(p)*D;
        auto it=min_element(total.begin()+offset,total.begin()+offset+D);
        int d=int(it-(total.begin()+offset));
        if(C[offset+d]<INF) result[p]=float(d);
    }
    return result;
}
template<class F> vector<float> measure(const string& name,const string& folder,F func){
    vector<double> times;vector<float> result;
    for(int i=0;i<3;i++){
        auto t=chrono::steady_clock::now();result=func();
        times.push_back(chrono::duration<double,milli>(chrono::steady_clock::now()-t).count());
    }
    sort(times.begin(),times.end());
    cout<<name<<","<<times[1]<<endl;save(folder+"/"+name+".bin",result);return result;
}
int main(int argc,char** argv){
    if(argc!=7) return 1;
    string input=argv[1],out=argv[2];int w=stoi(argv[3]),h=stoi(argv[4]),k=stoi(argv[5]),D=stoi(argv[6]);
    if(k<3 || k%2==0 || D<1 || w<k || h<k) return 2;
    auto ref=load(input+"/ref.bin",w*h),target=load(input+"/target.bin",w*h);
    auto edges=load(input+"/edges.bin",w*h),other=load(input+"/other_edges.bin",w*h);
    Cost methods[]={sad,ssd,zncc};string names[]={"SAD","SSD","ZNCC"};
    for(int i=0;i<3;i++) measure(names[i],out,[&]{return blockMatch(ref,target,w,h,k,D,methods[i]);});
    measure("Sparse_SAD",out,[&]{return blockMatch(ref,target,w,h,k,D,sad,&edges,&other);});
    float p1[]={2,5,12},p2[]={10,30,80};string sn[]={"SGM_low","SGM_medium","SGM_high"};
    for(int i=0;i<3;i++) measure(sn[i],out,[&]{auto c=costVolume(ref,target,w,h,k,D,sad);return semiGlobal(c,w,h,D,p1[i],p2[i]);});
    return 0;
}
'''


def decode_archive(data):
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = {Path(n).name.lower(): n for n in z.namelist()}
        def read(name, mode):
            if name not in names:
                raise ValueError('Arsivde bulunamadi: ' + name)
            image = cv2.imdecode(np.frombuffer(z.read(names[name]), np.uint8), mode)
            if image is None:
                raise ValueError('Goruntu okunamadi: ' + name)
            return image
        left = read('scene1.row3.col1.ppm', cv2.IMREAD_COLOR)
        right = read('scene1.row3.col3.ppm', cv2.IMREAD_COLOR)
        truth = read('truedisp.row3.col3.pgm', cv2.IMREAD_UNCHANGED)
    if left.shape != right.shape or truth.shape != left.shape[:2]:
        raise ValueError('Goruntu boyutlari uyusmuyor')
    return left, right, truth.astype(np.float32) / 8.0


def load_dataset():
    try:
        with urllib.request.urlopen(URL, timeout=25) as response:
            return decode_archive(response.read())
    except Exception as exc:
        print('Otomatik indirme basarisiz:', exc)
        print('Middlebury adresinden tsukuba.zip dosyasini indirip yukleyin.')
        from google.colab import files
        uploaded = files.upload()
        for name, data in uploaded.items():
            if name.lower().endswith('.zip'):
                return decode_archive(data)
        raise ValueError('tsukuba.zip yuklenmedi')


def timed(func, repeat=3):
    times = []
    for _ in range(repeat):
        start = time.perf_counter_ns()
        result = func()
        times.append((time.perf_counter_ns()-start)/1e6)
    return result, float(np.median(times))


def edge_maps(ref, target):
    edges = cv2.Canny(ref, 50, 120)
    other = cv2.Canny(target, 50, 120)
    return edges, cv2.dilate(other, np.ones((3, 3), np.uint8))


def opencv_match(ref, target, method, D, k):
    a = cv2.flip(ref, 1)
    b = cv2.flip(target, 1)
    if method == 'StereoBM':
        matcher = cv2.StereoBM_create(numDisparities=D, blockSize=k)
        matcher.setTextureThreshold(10)
        matcher.setUniquenessRatio(10)
    else:
        matcher = cv2.StereoSGBM_create(minDisparity=0, numDisparities=D, blockSize=k,
            P1=8*k*k, P2=32*k*k, disp12MaxDiff=1, uniquenessRatio=10,
            speckleWindowSize=0, mode=cv2.STEREO_SGBM_MODE_HH)
    return cv2.flip(matcher.compute(a, b), 1).astype(np.float32)/16.0


def metrics(pred, truth, region):
    valid = region & np.isfinite(pred) & (pred >= 0)
    n = int(region.sum())
    m = int(valid.sum())
    if not n:
        return (n, m, float('nan'), float('nan'), float('nan'), float('nan'), float('nan'))
    error = np.abs(pred[valid]-truth[valid])
    bad = int((error > 1).sum())
    return (n, m, 100*m/n, float(error.mean()) if m else float('nan'),
        float(np.sqrt(np.mean(error**2))) if m else float('nan'),
        100*bad/m if m else float('nan'), 100*(bad+n-m)/n)


def save_disparity(out, name, pred, D):
    valid = np.isfinite(pred) & (pred >= 0)
    gray = np.rint(np.clip(np.where(valid, pred, 0), 0, D-1)*255/(D-1)).astype(np.uint8)
    rgb = cv2.applyColorMap(gray, cv2.COLORMAP_JET)
    rgb[~valid] = 0
    cv2.imwrite(str(out / (name+'_gray.png')), gray)
    cv2.imwrite(str(out / (name+'_color.png')), rgb)
    np.save(out / (name+'.npy'), pred)


def experiment(left, right, truth, base):
    inp = base / 'input'
    out = base / 'output'
    inp.mkdir()
    out.mkdir()
    cv2.setNumThreads(1)
    ref = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
    target = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    h,w = ref.shape
    D,k = 32,9
    (edges, other), edge_ms = timed(lambda: edge_maps(ref, target))
    for name, image in [('ref',ref),('target',target),('edges',edges),('other_edges',other)]:
        np.ascontiguousarray(image).tofile(inp/(name+'.bin'))
    cpp = base/'main.cpp'
    cpp.write_text(CPP, encoding='utf-8')
    exe = base/'stereo'
    subprocess.run(['g++','-std=c++17','-O2',str(cpp),'-o',str(exe)],check=True)
    run = subprocess.run([str(exe),str(inp),str(out),str(w),str(h),str(k),str(D)],capture_output=True,text=True,check=True)
    timings = {}
    maps = {}
    for line in run.stdout.splitlines():
        name, duration = line.split(',')
        timings[name] = float(duration)
        path = out/(name+'.bin')
        maps[name] = np.fromfile(path, dtype=np.float32).reshape(h,w)
        path.unlink()
    timings['Sparse_SAD'] += edge_ms
    for name in ['StereoBM','StereoSGBM']:
        maps[name], timings[name] = timed(lambda: opencv_match(ref,target,name,D,k))
    cv2.imwrite(str(out/'sol.png'),left)
    cv2.imwrite(str(out/'sag.png'),right)
    cv2.imwrite(str(out/'kenarlar.png'),edges)
    cv2.imwrite(str(out/'sol_kenar_toleransi.png'),other)
    truth = np.where((truth > 0) & (truth < D),truth,-1).astype(np.float32)
    save_disparity(out,'ground_truth',truth,D)
    r=k//2
    roi=np.zeros((h,w),bool)
    roi[r:h-r,r:w-r-D]=True
    valid_truth = roi & (truth >= 0)
    edge_truth = valid_truth & (edges > 0)
    common = edge_truth.copy()
    for pred in maps.values():
        common &= np.isfinite(pred) & (pred >= 0)
    fields=['method','region','time_ms','reference_pixels','valid_pixels','coverage_pct','MAE_px','RMSE_px','bad1_valid_pct','bad1_with_missing_pct']
    rows=[]
    for name,pred in maps.items():
        save_disparity(out,name,pred,D)
        for label,mask in [('all',valid_truth),('edges',edge_truth),('common_edges',common)]:
            rows.append((name,label,timings[name],*metrics(pred,truth,mask)))
    with open(out/'karsilastirma.csv','w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)
    with open(out/'sureler.csv','w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f)
        writer.writerow(['method','median_ms'])
        writer.writerows(timings.items())
        writer.writerow(['edge_preprocessing_only',edge_ms])
    print('Sag goruntu referans alindi (3. goruntu). Disparity = x_sol - x_sag.')
    print('Ortak kenar sayisi:',int(common.sum()))
    print('Yontem                 ms    Kenar MAE   Kenar kapsam %   Ortak kenar MAE')
    for name in maps:
        e=metrics(maps[name],truth,edge_truth)
        c=metrics(maps[name],truth,common)
        print(f'{name:17s} {timings[name]:9.3f} {e[3]:10.3f} {e[2]:15.2f} {c[3]:16.3f}')
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,img,title in zip(axes,[cv2.cvtColor(left,cv2.COLOR_BGR2RGB),cv2.cvtColor(right,cv2.COLOR_BGR2RGB),edges],['1. goruntu','3. goruntu','Referans kenarlar']):
        ax.imshow(img,cmap='gray' if img.ndim==2 else None)
        ax.set_title(title)
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(out/'girdiler.png',dpi=130)
    plt.show()
    plt.close(fig)
    items=[('Ground truth',truth)]+list(maps.items())
    fig,axes=plt.subplots(4,3,figsize=(13,13))
    cmap=plt.get_cmap('jet').copy()
    cmap.set_bad('black')
    for ax in axes.flat:
        ax.axis('off')
    for ax,(name,pred) in zip(axes.flat,items):
        m=ax.imshow(np.ma.masked_where(pred<0,pred),cmap=cmap,vmin=0,vmax=D-1)
        ax.set_title(name)
    fig.colorbar(m,ax=axes.ravel().tolist(),label='Disparity (piksel)',shrink=.75)
    fig.savefig(out/'disparity_karsilastirma.png',dpi=130,bbox_inches='tight')
    plt.show()
    plt.close(fig)
    return out,maps,rows


def main():
    from google.colab import files
    base=Path(tempfile.mkdtemp(dir='/content'))
    left,right,truth=load_dataset()
    out,_,_=experiment(left,right,truth,base)
    archive=shutil.make_archive(str(base/'stereo_sonuclari'),'zip',out)
    files.download(archive)


if __name__=='__main__':
    main()