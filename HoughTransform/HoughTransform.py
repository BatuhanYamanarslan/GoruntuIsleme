import os
import tempfile
import subprocess
import shlex
import shutil
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from google.colab import files

base = Path(tempfile.mkdtemp(dir="/content"))
output = base / "output"
output.mkdir()
inputs = base / "input"
inputs.mkdir()
os.chdir(inputs)
print("Dogru ve cember iceren bir veya iki goruntu yukleyin.")
uploaded = files.upload()
allowed = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
paths = []
for name, data in uploaded.items():
    ext = Path(name).suffix.lower()
    if ext in allowed:
        target = inputs / ("input_" + str(len(paths)+1) + ext)
        target.write_bytes(data)
        paths.append(target)
if not paths:
    raise ValueError("En az bir goruntu yukleyin.")

code = r"""
#include <vector>
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
using namespace std;
constexpr int ANGLES=180;
constexpr double PI=3.14159265358979323846;
struct Pixel { int x,y; };
struct Line { int rho,theta,votes; };
struct Circle { int x,y,r,votes; };
struct Trig {
    vector<double> c,s;
    Trig():c(ANGLES),s(ANGLES) {
        for(int t=0;t<ANGLES;t++) { double a=t*PI/180.0; c[t]=cos(a); s[t]=sin(a); }
    }
};
struct LineSpace {
    int d;
    vector<int> a;
    LineSpace(int w,int h):d(int(ceil(hypot(w-1,h-1)))),a(size_t(2*d+1)*ANGLES,0) {}
};
LineSpace lineVote(const vector<Pixel>& e,int w,int h,const Trig& tr) {
    LineSpace v(w,h);
    for(const auto& p:e) for(int t=0;t<ANGLES;t++) {
        int r=int(floor(p.x*tr.c[t]+p.y*tr.s[t]+0.5))+v.d;
        if(r>=0 && r<=2*v.d) v.a[size_t(r)*ANGLES+t]++;
    }
    return v;
}
vector<Line> linePeaks(const LineSpace& v,int threshold) {
    vector<Line> candidates,out;
    for(int r=0;r<=2*v.d;r++) for(int t=0;t<ANGLES;t++) {
        int n=v.a[size_t(r)*ANGLES+t];
        if(n>=threshold) candidates.push_back({r-v.d,t,n});
    }
    sort(candidates.begin(),candidates.end(),[](auto a,auto b){return a.votes>b.votes;});
    for(auto a:candidates) {
        bool near=false;
        for(auto b:out) {
            int dt=abs(a.theta-b.theta);
            int dr=abs(a.rho-b.rho);
            if(dt>90) {dt=180-dt;dr=abs(a.rho+b.rho);}
            if(dt<=4 && dr<=8) {near=true;break;}
        }
        if(!near) out.push_back(a);
        if(out.size()>=20) break;
    }
    return out;
}
struct CircleSpace {
    int w,h,rmin,rmax;
    size_t plane;
    vector<int> a;
    CircleSpace(int w_,int h_,int lo,int hi):w(w_),h(h_),rmin(lo),rmax(hi),plane(size_t(w)*h),a(plane*(hi-lo+1),0) {}
    size_t index(int x,int y,int r) const {return size_t(r-rmin)*plane+size_t(y)*w+x;}
};
struct Offsets {
    int lo,hi;
    vector<Pixel> p;
    Offsets(int l,int h,const Trig& tr):lo(l),hi(h),p(size_t(2*ANGLES)*(hi-lo+1)) {
        for(int t=0;t<2*ANGLES;t++) for(int r=lo;r<=hi;r++) {
            int sign=t<ANGLES?1:-1;
            p[size_t(t)*(hi-lo+1)+r-lo]={int(lround(sign*r*tr.c[t%ANGLES])),int(lround(sign*r*tr.s[t%ANGLES]))};
        }
    }
    Pixel get(int t,int r) const {return p[size_t(t)*(hi-lo+1)+r-lo];}
};
CircleSpace circleVote(const vector<Pixel>& edges,int w,int h,const Offsets& off) {
    CircleSpace v(w,h,off.lo,off.hi);
    for(int t=0;t<2*ANGLES;t++) for(int r=off.lo;r<=off.hi;r++) {
        Pixel o=off.get(t,r);
        for(auto p:edges) {
            int x=p.x-o.x,y=p.y-o.y;
            if(x>=0 && x<w && y>=0 && y<h) v.a[v.index(x,y,r)]++;
        }
    }
    return v;
}
CircleSpace concentricVote(const vector<Pixel>& edges,int w,int h,const Offsets& off,int separation) {
    CircleSpace v(w,h,off.lo,off.hi);
    vector<int> low(v.plane),high(v.plane);
    for(int t=0;t<2*ANGLES;t++) {
        fill(low.begin(),low.end(),off.hi+1);
        fill(high.begin(),high.end(),off.lo-1);
        for(int r=off.lo;r<=off.hi;r++) {
            Pixel o=off.get(t,r);
            for(auto p:edges) {
                int x=p.x-o.x,y=p.y-o.y;
                if(x<0 || x>=w || y<0 || y>=h) continue;
                size_t i=size_t(y)*w+x;
                low[i]=min(low[i],r);
                high[i]=max(high[i],r);
            }
        }
        for(int r=off.lo;r<=off.hi;r++) {
            Pixel o=off.get(t,r);
            for(auto p:edges) {
                int x=p.x-o.x,y=p.y-o.y;
                if(x<0 || x>=w || y<0 || y>=h) continue;
                size_t i=size_t(y)*w+x;
                if(low[i]<=r-separation || high[i]>=r+separation) v.a[v.index(x,y,r)]++;
            }
        }
    }
    return v;
}
vector<Circle> circlePeaks(const CircleSpace& v,int threshold) {
    vector<Circle> candidates,out;
    for(int r=v.rmin;r<=v.rmax;r++) for(int y=0;y<v.h;y++) for(int x=0;x<v.w;x++) {
        int n=v.a[v.index(x,y,r)];
        if(n>=threshold) candidates.push_back({x,y,r,n});
    }
    sort(candidates.begin(),candidates.end(),[](auto a,auto b){return a.votes>b.votes;});
    for(auto a:candidates) {
        bool near=false;
        for(auto b:out) if(abs(a.r-b.r)<=5 && (a.x-b.x)*(a.x-b.x)+(a.y-b.y)*(a.y-b.y)<=49) {near=true;break;}
        if(!near) out.push_back(a);
        if(out.size()>=25) break;
    }
    return out;
}

#include <opencv2/opencv.hpp>
#include <cuda_runtime.h>
#include <iostream>
#include <fstream>
#include <chrono>
#include <iomanip>
#include <string>
using namespace cv;
using Clock=chrono::steady_clock;
void cudaCheck(cudaError_t e) { if(e!=cudaSuccess) throw runtime_error(cudaGetErrorString(e)); }
template<class T> struct Device {
    T* p=nullptr;
    explicit Device(size_t n) {cudaCheck(cudaMalloc((void**)&p,max(size_t(1),n)*sizeof(T)));}
    ~Device(){if(p) cudaFree(p);}
    Device(const Device&)=delete;
    Device& operator=(const Device&)=delete;
};
__global__ void lineKernel(const Pixel* e,int n,const double* c,const double* s,int d,int* a) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=n*180) return;
    int t=k%180;
    Pixel p=e[k/180];
    int r=int(floor(p.x*c[t]+p.y*s[t]+0.5))+d;
    if(r>=0 && r<=2*d) atomicAdd(a+r*180+t,1);
}
LineSpace lineVoteCUDA(const vector<Pixel>& e,int w,int h,const Trig& tr) {
    LineSpace v(w,h);
    if(e.empty()) return v;
    Device<Pixel> de(e.size()); Device<double> dc(ANGLES),ds(ANGLES); Device<int> da(v.a.size());
    cudaCheck(cudaMemcpy(de.p,e.data(),e.size()*sizeof(Pixel),cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(dc.p,tr.c.data(),ANGLES*sizeof(double),cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(ds.p,tr.s.data(),ANGLES*sizeof(double),cudaMemcpyHostToDevice));
    cudaCheck(cudaMemset(da.p,0,v.a.size()*sizeof(int)));
    int n=int(e.size())*ANGLES;
    lineKernel<<<(n+255)/256,256>>>(de.p,int(e.size()),dc.p,ds.p,v.d,da.p);
    cudaCheck(cudaGetLastError());
    cudaCheck(cudaDeviceSynchronize());
    cudaCheck(cudaMemcpy(v.a.data(),da.p,v.a.size()*sizeof(int),cudaMemcpyDeviceToHost));
    return v;
}
template<class F> auto timed(F f,double& ms) {
    auto start=Clock::now();auto result=f();
    ms=chrono::duration<double,milli>(Clock::now()-start).count();return result;
}
vector<Pixel> pixels(const Mat& m) {
    vector<Pixel> e;
    for(int y=0;y<m.rows;y++) for(int x=0;x<m.cols;x++) if(m.at<uchar>(y,x)) e.push_back({x,y});
    return e;
}
Point mapped(double x,double y,const Mat& src,const Mat& work) {
    return Point(cvRound(x*src.cols/work.cols),cvRound(y*src.rows/work.rows));
}
void drawLine(Mat& dst,const Mat& work,double rho,double theta,Scalar color) {
    double a=cos(theta),b=sin(theta),x=a*rho,y=b*rho;
    double span=2*hypot(work.cols,work.rows);
    Point p=mapped(x-span*b,y+span*a,dst,work),q=mapped(x+span*b,y-span*a,dst,work);
    cv::line(dst,p,q,color,max(1,cvRound(double(dst.cols)/work.cols)),LINE_AA);
}
void drawCircle(Mat& dst,const Mat& work,double x,double y,double r,Scalar color) {
    Point p=mapped(x,y,dst,work);
    Size axes(max(1,cvRound(r*dst.cols/work.cols)),max(1,cvRound(r*dst.rows/work.rows)));
    ellipse(dst,p,axes,0,0,360,color,max(1,cvRound(double(dst.cols)/work.cols)),LINE_AA);
    cv::circle(dst,p,2,color,FILLED);
}
Mat visual(const vector<int>& a,int rows,int cols) {
    int mx=*max_element(a.begin(),a.end());
    Mat m(rows,cols,CV_8U,Scalar(0));
    if(mx) for(int y=0;y<rows;y++) for(int x=0;x<cols;x++) m.at<uchar>(y,x)=saturate_cast<uchar>(255.0*a[size_t(y)*cols+x]/mx);
    return m;
}
void saveCircleSpace(const CircleSpace& v,const string& path) {
    vector<int> proj(v.plane,0),radius(v.plane,0);
    ofstream peaks(path+"_radius_peaks.csv");peaks<<"radius,max_votes\n";
    for(int r=v.rmin;r<=v.rmax;r++) {
        int mx=0;
        for(size_t i=0;i<v.plane;i++) {
            int n=v.a[size_t(r-v.rmin)*v.plane+i];mx=max(mx,n);
            if(n>proj[i]) {proj[i]=n;radius[i]=r;}
        }
        peaks<<r<<","<<mx<<"\n";
    }
    imwrite(path+"_accumulator_max.png",visual(proj,v.h,v.w));
    imwrite(path+"_best_radius.png",visual(radius,v.h,v.w));
}
void process(const Mat& original,const string& path,ofstream& summary) {
    Mat work;
    double scale=min(1.0,320.0/max(original.cols,original.rows));
    resize(original,work,Size(max(1,cvRound(original.cols*scale)),max(1,cvRound(original.rows*scale))),0,0,INTER_AREA);
    if(min(work.cols,work.rows)<20) throw runtime_error("Goruntu boyutu cok kucuk");
    Mat gray,edges,med;
    cvtColor(work,gray,COLOR_BGR2GRAY);
    Canny(gray,edges,50,150,3,true);
    medianBlur(edges,med,3);
    imwrite(path+"_original.png",original);imwrite(path+"_working.png",work);
    imwrite(path+"_gray.png",gray);imwrite(path+"_canny.png",edges);imwrite(path+"_canny_median.png",med);
    auto raw=pixels(edges),filtered=pixels(med);
    cout<<path.substr(path.find_last_of('/')+1)<<" | "<<work.cols<<"x"<<work.rows<<" | Canny: "<<raw.size()<<" | Median: "<<filtered.size()<<endl;
    Trig tr;
    int rmax=min(110,min(work.cols,work.rows)/2),rmin=8;
    Offsets offsets(rmin,rmax,tr);
    ofstream linecsv(path+"_lines.csv");linecsv<<"method,rho,theta_deg,votes,x1,y1,x2,y2\n";
    ofstream circlecsv(path+"_circles.csv");circlecsv<<"method,x,y,r,votes\n";
    for(int pass=0;pass<2;pass++) {
        string tag=pass==0?"median":"raw";
        const Mat& input=pass==0?med:edges;
        const auto& e=pass==0?filtered:raw;
        int lineThreshold=max(12,cvRound(min(work.cols,work.rows)*0.18));
        vector<Vec2f> standard;vector<Vec4i> probabilistic;
        HoughLines(input,standard,1,CV_PI/180,lineThreshold);
        HoughLinesP(input,probabilistic,1,CV_PI/180,lineThreshold,max(10,min(work.cols,work.rows)/9),8);
        Mat a=original.clone(),b=original.clone();
        for(size_t i=0;i<min(size_t(20),standard.size());i++) {
            auto v=standard[i];drawLine(a,work,v[0],v[1],Scalar(0,0,255));
            linecsv<<"OpenCV_HoughLines_"<<tag<<","<<v[0]<<","<<v[1]*180/PI<<",,,,,\n";
        }
        for(size_t i=0;i<min(size_t(30),probabilistic.size());i++) {
            auto v=probabilistic[i];cv::line(b,mapped(v[0],v[1],b,work),mapped(v[2],v[3],b,work),Scalar(0,190,0),2,LINE_AA);
            linecsv<<"OpenCV_HoughLinesP_"<<tag<<",,,,"<<v[0]<<","<<v[1]<<","<<v[2]<<","<<v[3]<<"\n";
        }
        imwrite(path+"_houghlines_"+tag+".png",a);imwrite(path+"_houghlinesp_"+tag+".png",b);
        double cpuMs,gpuMs;
        auto cpu=timed([&](){return lineVote(e,work.cols,work.rows,tr);},cpuMs);
        auto gpu=timed([&](){return lineVoteCUDA(e,work.cols,work.rows,tr);},gpuMs);
        long long diff=0,total=0;
        for(size_t i=0;i<cpu.a.size();i++) {diff+=abs(cpu.a[i]-gpu.a[i]);total+=cpu.a[i];}
        if(total!=static_cast<long long>(e.size())*ANGLES) throw runtime_error("Line vote total mismatch");
        int peak=*max_element(cpu.a.begin(),cpu.a.end());
        int threshold=max(8,cvRound(peak*.45));
        auto lp=linePeaks(cpu,threshold),lg=linePeaks(gpu,threshold);
        Mat lc=original.clone(),ld=original.clone();
        for(auto l:lp){drawLine(lc,work,l.rho,l.theta*PI/180,Scalar(255,0,255));linecsv<<"Manual_CPU_"<<tag<<","<<l.rho<<","<<l.theta<<","<<l.votes<<",,,,\n";}
        for(auto l:lg){drawLine(ld,work,l.rho,l.theta*PI/180,Scalar(255,180,0));linecsv<<"Manual_CUDA_"<<tag<<","<<l.rho<<","<<l.theta<<","<<l.votes<<",,,,\n";}
        imwrite(path+"_manual_line_"+tag+".png",lc);imwrite(path+"_cuda_line_"+tag+".png",ld);
        imwrite(path+"_line_accumulator_"+tag+".png",visual(cpu.a,2*cpu.d+1,ANGLES));
        ofstream votes(path+"_line_accumulator_"+tag+".csv");
        votes<<"rho";for(int t=0;t<ANGLES;t++) votes<<","<<t;votes<<"\n";
        for(int r=0;r<=2*cpu.d;r++){votes<<r-cpu.d;for(int t=0;t<ANGLES;t++) votes<<","<<cpu.a[size_t(r)*ANGLES+t];votes<<"\n";}
        vector<Vec3f> oc;
        HoughCircles(input,oc,HOUGH_GRADIENT,1,max(12,min(work.cols,work.rows)/10),100,15,rmin,rmax);
        Mat co=original.clone();
        for(size_t i=0;i<min(size_t(25),oc.size());i++){auto c=oc[i];drawCircle(co,work,c[0],c[1],c[2],Scalar(0,0,255));circlecsv<<"OpenCV_"<<tag<<","<<c[0]<<","<<c[1]<<","<<c[2]<<",\n";}
        imwrite(path+"_opencv_circles_"+tag+".png",co);
        double cm,zm;int cpeak,zpeak,ct,zt;size_t cn,zn;
        {
            auto cvote=timed([&](){return circleVote(e,work.cols,work.rows,offsets);},cm);
            cpeak=*max_element(cvote.a.begin(),cvote.a.end());ct=max(65,cvRound(cpeak*.50));
            auto cp=circlePeaks(cvote,ct);cn=cp.size();Mat ci=original.clone();
            for(auto c:cp){drawCircle(ci,work,c.x,c.y,c.r,Scalar(255,0,255));circlecsv<<"Manual_"<<tag<<","<<c.x<<","<<c.y<<","<<c.r<<","<<c.votes<<"\n";}
            imwrite(path+"_manual_circles_"+tag+".png",ci);saveCircleSpace(cvote,path+"_circle_"+tag);
        }
        {
            auto z=timed([&](){return concentricVote(e,work.cols,work.rows,offsets,10);},zm);
            zpeak=*max_element(z.a.begin(),z.a.end());zt=max(55,cvRound(zpeak*.55));
            auto zp=circlePeaks(z,zt);zn=zp.size();Mat zi=original.clone();
            for(auto c:zp){drawCircle(zi,work,c.x,c.y,c.r,Scalar(255,180,0));circlecsv<<"Concentric_"<<tag<<","<<c.x<<","<<c.y<<","<<c.r<<","<<c.votes<<"\n";}
            imwrite(path+"_concentric_"+tag+".png",zi);saveCircleSpace(z,path+"_concentric_"+tag);
        }
        summary<<path.substr(path.find_last_of('/')+1)<<","<<tag<<","<<work.cols<<","<<work.rows<<","<<e.size()<<","<<standard.size()<<","<<probabilistic.size()<<","<<threshold<<","<<lp.size()<<","<<lg.size()<<","<<total<<","<<diff<<","<<cpuMs<<","<<gpuMs<<","<<oc.size()<<","<<ct<<","<<cn<<","<<cm<<","<<zt<<","<<zn<<","<<zm<<"\n";summary.flush();
        cout<<tag<<" | Line CPU/CUDA: "<<cpuMs<<" / "<<gpuMs<<" ms | SAD: "<<diff<<" | Circles: "<<cn<<" | Concentric: "<<zn<<endl;
    }
}
int main(int argc,char** argv) {
    try {
        if(argc<2) throw runtime_error("output path required");
        cudaCheck(cudaFree(nullptr));
        string out=argv[1];
        ofstream summary(out+"/metrics.csv");
        summary<<"image,input,width,height,edge_pixels,opencv_lines,opencv_linesp,line_threshold,cpu_lines,cuda_lines,line_vote_total,cpu_cuda_sad,cpu_ms,cuda_ms,opencv_circles,circle_threshold,manual_circles,circle_ms,concentric_threshold,concentric_circles,concentric_ms\n";
        for(int i=2;i<argc;i++) {
            Mat m=imread(argv[i],IMREAD_COLOR);
            if(m.empty()) throw runtime_error("Goruntu okunamadi");
            process(m,out+"/image_"+to_string(i-1),summary);
        }
        Mat test(240,320,CV_8UC3,Scalar(245,245,245));
        cv::line(test,Point(15,20),Point(15,215),Scalar(10,10,10),3);
        cv::line(test,Point(35,220),Point(105,20),Scalar(10,10,10),3);
        cv::line(test,Point(10,230),Point(125,230),Scalar(10,10,10),3);
        for(int r:{22,48,78}) cv::circle(test,Point(225,120),r,Scalar(10,10,10),2,LINE_8);
        process(test,out+"/synthetic",summary);
        return 0;
    } catch(const exception& e) {cerr<<e.what()<<endl;return 1;}
}

"""

cu = output / "HoughTransform.cu"
cu.write_text(code, encoding="utf-8")
exe = base / "hough"
flags = subprocess.check_output(["pkg-config", "--cflags", "--libs", "/usr/local/lib/pkgconfig/opencv4.pc"], text=True)
subprocess.run(["nvcc", "-std=c++17", "-O3", "-arch=sm_75", "--fmad=false", str(cu), "-o", str(exe)] + shlex.split(flags), check=True)
subprocess.run([str(exe), str(output)] + [str(p) for p in paths], check=True)

with open(output / "metrics.csv", newline="") as f:
    rows = list(csv.DictReader(f))
for r in rows:
    print(r["image"], r["input"], "CPU:", r["cpu_ms"], "ms", "CUDA:", r["cuda_ms"], "ms", "SAD:", r["cpu_cuda_sad"])

names = ["image_"+str(i+1) for i in range(len(paths))]+["synthetic"]
for name in names:
    for tag in ["median", "raw"]:
        views = [("original", "Orijinal"), ("canny" if tag=="raw" else "canny_median", "Kenar goruntusu"),
                 ("houghlines_"+tag,"OpenCV HoughLines"), ("houghlinesp_"+tag,"OpenCV HoughLinesP"),
                 ("manual_line_"+tag,"Manuel Hough Line"), ("cuda_line_"+tag,"CUDA Hough Line"),
                 ("line_accumulator_"+tag,"Oylama matrisi"), ("opencv_circles_"+tag,"OpenCV Hough Circles"),
                 ("manual_circles_"+tag,"Manuel cember"), ("concentric_"+tag,"Es merkezli cember"),
                 ("circle_"+tag+"_accumulator_max","Cember oylari"), ("concentric_"+tag+"_accumulator_max","Es merkezli oylar")]
        fig, axes = plt.subplots(3,4,figsize=(16,11))
        for ax,(suffix,title) in zip(axes.flat,views):
            im = plt.imread(output / (name+"_"+suffix+".png"))
            if suffix.startswith("line_accumulator"):
                ax.imshow(im,cmap="gray",aspect="auto",origin="lower")
                ax.set_xlabel("Theta (derece)")
                ax.set_ylabel("Rho kutusu")
            else:
                ax.imshow(im,cmap="gray",vmin=0,vmax=1)
                ax.axis("off")
            ax.set_title(title)
        fig.suptitle(name + " / " + tag)
        plt.tight_layout()
        plt.savefig(output / (name+"_comparison_"+tag+".png"),dpi=120)
        plt.show()
        plt.close(fig)

x = np.arange(len(rows))
fig,ax = plt.subplots(figsize=(max(8,len(rows)*1.6),4))
ax.bar(x-.18,[float(r["cpu_ms"]) for r in rows],.36,label="CPU")
ax.bar(x+.18,[float(r["cuda_ms"]) for r in rows],.36,label="CUDA")
ax.set_xticks(x,[r["image"]+" / "+r["input"] for r in rows],rotation=25,ha="right")
ax.set_ylabel("Sure (ms)")
ax.legend()
plt.tight_layout()
plt.savefig(output / "line_timing.png",dpi=120)
plt.show()
plt.close(fig)

lines = ["Hough Transform deney sonuclari", "", "Canny esikleri 50 ve 150. Median filtre 3x3.", "Median filtre ince Canny kenarlarini silebildigi icin ham Canny ile ek deney yapildi.", "Hesaplama icin en uzun kenar 320 piksele sinirlandi. Cizimler orijinal boyuta tasindi.", "Dogrular icin theta 0-179 derece ve rho 1 piksel adimla hesaplandi.", "Cemberler icin 360 aci, 8-110 piksel arasinda goruntuye bagli yaricap araligi kullanildi.", "Es merkezli oylamada ayni merkez ve aci icin en az 10 piksel farkli iki yaricap desteklenmedikce oy verilmedi.", "CUDA sureleri bellek ayirma ve veri aktarimini icerir. Sureler tek olcumdur.", "HoughCircles verilen kenar goruntusu uzerinde calistirildi. Bu fonksiyon normalde gri goruntuyle kullanilir.", "Sentetik goruntu merkez (225,120), yaricaplar 22,48,78 ve uc cizgi icerir.", ""]
for r in rows:
    lines.append(r["image"]+" / "+r["input"]+": "+", ".join(k+"="+r[k] for k in ["edge_pixels","cpu_cuda_sad","line_threshold","cpu_lines","cuda_lines","cpu_ms","cuda_ms","circle_threshold","manual_circles","concentric_threshold","concentric_circles"]))
(output / "results.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
archive = shutil.make_archive(str(base / "hough_sonuclari"), "zip", output)
files.download(archive)