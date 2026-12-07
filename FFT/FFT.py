import os
import subprocess
import shutil
import tempfile
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import cv2
from google.colab import files

base = Path(tempfile.mkdtemp(dir="/content"))
output = base / "output"
output.mkdir()

uploaded = files.upload()
if not uploaded:
    raise ValueError("Bir goruntu yukleyiniz")

img = None
for name, data in uploaded.items():
    candidate = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if candidate is not None:
        img = candidate
        input_name = Path(name).name
        break
if img is None:
    raise ValueError("Goruntu okunamadi")

original_shape = img.shape
h, w = img.shape
if max(h, w) > 512:
    scale = 512 / max(h, w)
    img = cv2.resize(img, (max(2, round(w*scale)), max(2, round(h*scale))),
                     interpolation=cv2.INTER_AREA)
h, w = img.shape
if min(h, w) < 2:
    raise ValueError("Goruntunun iki boyutu da en az 2 piksel olmali")

img.tofile(base / "input.raw")

code = r"""

#include <iostream>
#include <fstream>
#include <vector>
#include <complex>
#include <cmath>
#include <algorithm>
#include <random>
#include <string>
#include <iomanip>
#include <stdexcept>
#include <limits>
#include <numeric>

using namespace std;
using Complex = complex<double>;
using Signal = vector<double>;
using Spectrum = vector<Complex>;
const double PI = acos(-1.0);

void sineWave(Signal& v, double phase, double amplitude, double frequency, double fs)
{
    for (size_t i = 0; i < v.size(); ++i)
        v[i] = amplitude * sin(2 * PI * frequency * i / fs + phase);
}

Signal addNoise(const Signal& v, double ratio, mt19937& rng)
{
    if (ratio < 0 || ratio > 1) throw invalid_argument("noise ratio");
    double a = 0;
    for (double x : v) a = max(a, abs(x));
    uniform_real_distribution<double> dist(-a * ratio, a * ratio);
    Signal out = v;
    for (double& x : out) x += dist(rng);
    return out;
}

Signal gaussianFilter(const Signal& v, double sigma)
{
    Signal out(v.size());
    double k[5], sum = 0;
    for (int i = -2; i <= 2; ++i) {
        k[i+2] = exp(-i*i/(2*sigma*sigma));
        sum += k[i+2];
    }
    for (int i = 0; i < (int)v.size(); ++i)
        for (int j = -2; j <= 2; ++j)
            out[i] += k[j+2] / sum * v[clamp(i+j, 0, (int)v.size()-1)];
    return out;
}

Signal medianFilter(const Signal& v)
{
    Signal out(v.size());
    for (int i = 0; i < (int)v.size(); ++i) {
        double w[5];
        for (int j = -2; j <= 2; ++j)
            w[j+2] = v[clamp(i+j, 0, (int)v.size()-1)];
        sort(w, w+5);
        out[i] = w[2];
    }
    return out;
}

Spectrum dft(const Signal& v)
{
    int n = v.size();
    Spectrum out(n);
    for (int k = 0; k < n; ++k)
        for (int i = 0; i < n; ++i) {
            double a = -2 * PI * k * i / n;
            out[k] += v[i] * Complex(cos(a), sin(a));
        }
    return out;
}

Signal idft(const Spectrum& v)
{
    int n = v.size();
    Signal out(n);
    for (int i = 0; i < n; ++i) {
        Complex sum(0, 0);
        for (int k = 0; k < n; ++k) {
            double a = 2 * PI * k * i / n;
            sum += v[k] * Complex(cos(a), sin(a));
        }
        out[i] = sum.real() / n;
    }
    return out;
}

Spectrum frequencyFilter(const Spectrum& v, double threshold)
{
    Spectrum out = v;
    size_t n = v.size();
    for (size_t k = 0; k < n; ++k) {
        double amplitude = abs(v[k]) / n;
        if (k != 0 && k != n/2) amplitude *= 2;
        if (amplitude < threshold) out[k] = 0;
    }
    return out;
}

void fft(Spectrum& a, bool inverse)
{
    size_t n = a.size();
    if (!n || (n & (n-1))) throw invalid_argument("FFT length");
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) swap(a[i], a[j]);
    }
    for (size_t len = 2; len <= n; len <<= 1) {
        double angle = (inverse ? 2 : -2) * PI / len;
        Complex root(cos(angle), sin(angle));
        for (size_t i = 0; i < n; i += len) {
            Complex w(1, 0);
            for (size_t j = 0; j < len/2; ++j) {
                Complex u = a[i+j], v = a[i+j+len/2] * w;
                a[i+j] = u+v;
                a[i+j+len/2] = u-v;
                w *= root;
            }
        }
    }
    if (inverse)
        for (Complex& x : a) x /= n;
}

void transform2D(Spectrum& a, int w, int h, bool inverse)
{
    Spectrum row(w), col(h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) row[x] = a[y*w+x];
        fft(row, inverse);
        for (int x = 0; x < w; ++x) a[y*w+x] = row[x];
    }
    for (int x = 0; x < w; ++x) {
        for (int y = 0; y < h; ++y) col[y] = a[y*w+x];
        fft(col, inverse);
        for (int y = 0; y < h; ++y) a[y*w+x] = col[y];
    }
}

Spectrum dft2D(const Signal& img, int w, int h)
{
    Spectrum a(img.begin(), img.end());
    transform2D(a, w, h, false);
    return a;
}

Signal idft2D(const Spectrum& f, int w, int h)
{
    Spectrum a = f;
    transform2D(a, w, h, true);
    Signal out(a.size());
    for (size_t i = 0; i < a.size(); ++i) out[i] = a[i].real();
    return out;
}

int nextPowerOfTwo(int n)
{
    int p = 1;
    while (p < n) p *= 2;
    return p;
}

int reflect(int x, int n)
{
    if (n == 1) return 0;
    while (x >= n) {
        x = 2*n-2-x;
        if (x < 0) x = -x;
    }
    return x;
}

Signal padImage(const Signal& a, int w, int h, int pw, int ph)
{
    Signal out(pw*ph);
    for (int y = 0; y < ph; ++y)
        for (int x = 0; x < pw; ++x)
            out[y*pw+x] = a[reflect(y,h)*w+reflect(x,w)];
    return out;
}

Signal cropImage(const Signal& a, int w, int h, int pw)
{
    Signal out(w*h);
    for (int y = 0; y < h; ++y)
        copy_n(a.begin()+y*pw, w, out.begin()+y*w);
    return out;
}

Signal gaussianNoise(const Signal& img, double sigma, mt19937& rng)
{
    normal_distribution<double> dist(0, sigma);
    Signal out = img;
    for (double& x : out) x = clamp(round(x+dist(rng)), 0.0, 255.0);
    return out;
}

Signal saltAndPepperNoise(const Signal& img, double ratio, mt19937& rng)
{
    if (ratio < 0 || ratio > 1) throw invalid_argument("noise ratio");
    uniform_real_distribution<double> dist(0, 1);
    Signal out = img;
    for (double& x : out) {
        double p = dist(rng);
        if (p < ratio/2) x = 0;
        else if (p < ratio) x = 255;
    }
    return out;
}

Spectrum imageFrequencyFilter(const Spectrum& a, int w, int h, int type,
                              double low, double high)
{
    Spectrum out = a;
    for (int y = 0; y < h; ++y) {
        double fy = double(min(y,h-y))/h;
        for (int x = 0; x < w; ++x) {
            double fx = double(min(x,w-x))/w;
            double d = hypot(fx, fy);
            bool keep = false;
            if (type == 0) keep = d <= low;
            if (type == 1) keep = d > low;
            if (type == 2) keep = d > low && d <= high;
            if (type == 3) keep = d <= low || d > high;
            if (!keep) out[y*w+x] = 0;
        }
    }
    return out;
}

double meanValue(const Signal& a)
{
    return accumulate(a.begin(), a.end(), 0.0) / a.size();
}

double zncc(const Signal& a, const Signal& b)
{
    double ma = meanValue(a), mb = meanValue(b), ab = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        double x = a[i]-ma, y = b[i]-mb;
        ab += x*y;
        aa += x*x;
        bb += y*y;
    }
    if (aa == 0 || bb == 0) return numeric_limits<double>::quiet_NaN();
    return ab / sqrt(aa*bb);
}

double mse(const Signal& a, const Signal& b)
{
    double s = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = a[i]-b[i];
        s += d*d;
    }
    return s/a.size();
}

double mae(const Signal& a, const Signal& b)
{
    double s = 0;
    for (size_t i = 0; i < a.size(); ++i) s += abs(a[i]-b[i]);
    return s/a.size();
}

double edgeStrength(const Signal& a, int w, int h)
{
    double s = 0;
    long long n = 0;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            if (x+1 < w) { s += abs(a[y*w+x+1]-a[y*w+x]); ++n; }
            if (y+1 < h) { s += abs(a[(y+1)*w+x]-a[y*w+x]); ++n; }
        }
    return n ? s/n : 0;
}

void writePGM(const string& path, const Signal& a, int w, int h, double offset=0)
{
    ofstream f(path, ios::binary);
    f << "P5\n" << w << " " << h << "\n255\n";
    for (double x : a) {
        unsigned char p = (unsigned char)clamp(round(x+offset), 0.0, 255.0);
        f.write(reinterpret_cast<const char*>(&p), 1);
    }
}

void writeSpectrum(const string& path, const Spectrum& a)
{
    ofstream f(path, ios::binary);
    for (Complex x : a) {
        double re=x.real(), im=x.imag();
        f.write(reinterpret_cast<const char*>(&re), sizeof(re));
        f.write(reinterpret_cast<const char*>(&im), sizeof(im));
    }
}

void writeSpectrumImage(const string& path, const Spectrum& a, int w, int h,
                        double maxLog)
{
    Signal out(w*h);
    for (int y=0; y<h; ++y)
        for (int x=0; x<w; ++x) {
            int yy=(y+h/2)%h, xx=(x+w/2)%w;
            out[yy*w+xx] = maxLog ? 255*log1p(abs(a[y*w+x]))/maxLog : 0;
        }
    writePGM(path, out, w, h);
}

void imageMetrics(ofstream& f, const string& name, const Signal& original,
                  const Signal& a, int w, int h)
{
    double e = mse(original,a);
    double psnr = e < 1e-20 ? numeric_limits<double>::infinity()
                            : 10*log10(255.0*255.0/e);
    f << name << "," << zncc(original,a) << "," << mae(original,a)
      << "," << e << "," << psnr << "," << meanValue(a)
      << "," << edgeStrength(a,w,h) << "\n";
}

void signalMetrics(ofstream& f, const string& name, const Signal& ref,
                   const Signal& a)
{
    f << name << "," << sqrt(mse(ref,a)) << "," << mae(ref,a) << "\n";
}

int main(int argc, char** argv)
{
    if (argc != 5) return 1;
    string dir = string(argv[2]) + "/";
    int w = stoi(argv[3]), h = stoi(argv[4]);
    if (w < 2 || h < 2) return 2;
    ifstream in(argv[1], ios::binary);
    vector<unsigned char> raw(w*h);
    if (!in.read(reinterpret_cast<char*>(raw.data()), raw.size())) return 3;
    Signal original(raw.begin(), raw.end());

    mt19937 rng(42);
    int n = 1024;
    double fs = 1024, threshold = 1.0;
    Signal clean(n), a(n), b(n);
    sineWave(clean, PI/6, 10, 8, fs);
    sineWave(a, 0, 12, 50, fs);
    sineWave(b, 0, 5, 30, fs);
    Signal noisy = addNoise(clean, 0.35, rng);
    Signal g = gaussianFilter(noisy, 1.0);
    Signal m = medianFilter(noisy);
    Signal an = addNoise(a, 0.35, rng), bn = addNoise(b, 0.35, rng);
    Signal mix(n), mixClean(n);
    for (int i=0; i<n; ++i) {
        mix[i]=an[i]+bn[i];
        mixClean[i]=a[i]+b[i];
    }
    Spectrum fc=dft(clean), fn=dft(noisy), fa=dft(an), fb=dft(bn), fm=dft(mix);
    Spectrum ffa=frequencyFilter(fa,threshold), ffb=frequencyFilter(fb,threshold),
             ffm=frequencyFilter(fm,threshold);
    Signal ar=idft(ffa), br=idft(ffb), mr=idft(ffm);
    ofstream sf(dir+"signals.csv");
    sf << setprecision(15);
    sf << "time,clean,noisy,gaussian,median,a_clean,a_noisy,b_clean,b_noisy,mix_clean,mix_noisy,a_reconstructed,b_reconstructed,mix_reconstructed\n";
    for (int i=0; i<n; ++i)
        sf << i/fs << "," << clean[i] << "," << noisy[i] << "," << g[i]
           << "," << m[i] << "," << a[i] << "," << an[i] << "," << b[i]
           << "," << bn[i] << "," << mixClean[i] << "," << mix[i] << ","
           << ar[i] << "," << br[i] << "," << mr[i] << "\n";
    ofstream sp(dir+"signal_spectra.csv");
    sp << setprecision(15);
    sp << "frequency,clean,noisy,a,b,mix,a_filtered,b_filtered,mix_filtered\n";
    vector<Spectrum> spectra={fc,fn,fa,fb,fm,ffa,ffb,ffm};
    for (int k=0; k<=n/2; ++k) {
        sp << k*fs/n;
        for (const auto& f : spectra)
            sp << "," << abs(f[k])/n*((k==0 || k==n/2) ? 1 : 2);
        sp << "\n";
    }
    vector<string> sn={"clean","noisy","a","b","mix","a_filtered","b_filtered","mix_filtered"};
    for (size_t i=0; i<sn.size(); ++i)
        writeSpectrum(dir+"signal_"+sn[i]+".bin",spectra[i]);
    ofstream sm(dir+"signal_metrics.csv");
    sm << setprecision(12) << "name,rmse,mae\n";
    signalMetrics(sm,"noise",clean,noisy);
    signalMetrics(sm,"gaussian",clean,g);
    signalMetrics(sm,"median",clean,m);
    signalMetrics(sm,"a_noise",a,an);
    signalMetrics(sm,"a_filtered",a,ar);
    signalMetrics(sm,"b_noise",b,bn);
    signalMetrics(sm,"b_filtered",b,br);
    signalMetrics(sm,"mix_noise",mixClean,mix);
    signalMetrics(sm,"mix_filtered",mixClean,mr);

    int pw=nextPowerOfTwo(w), ph=nextPowerOfTwo(h);
    vector<Signal> images={original,gaussianNoise(original,20,rng),
                          saltAndPepperNoise(original,0.05,rng)};
    vector<string> names={"original","gaussian_noise","salt_pepper"};
    vector<Spectrum> fs2;
    double maxLog=0;
    for (const auto& img : images) {
        fs2.push_back(dft2D(padImage(img,w,h,pw,ph),pw,ph));
        for (Complex z : fs2.back()) maxLog=max(maxLog,log1p(abs(z)));
    }
    ofstream info(dir+"dimensions.txt");
    info << w << " " << h << " " << pw << " " << ph << "\n";
    ofstream metrics(dir+"image_metrics.csv");
    metrics << setprecision(12)
            << "name,zncc,mae,mse,psnr,mean,edge_strength\n";
    vector<string> filters={"low_pass","high_pass","band_pass","band_reject"};
    for (int i=0; i<3; ++i) {
        string name=names[i];
        writePGM(dir+name+".pgm",images[i],w,h);
        writeSpectrum(dir+name+"_harmonics.bin",fs2[i]);
        writeSpectrumImage(dir+name+"_spectrum.pgm",fs2[i],pw,ph,maxLog);
        imageMetrics(metrics,name,original,images[i],w,h);
        Signal inv=cropImage(idft2D(fs2[i],pw,ph),w,h,pw);
        writePGM(dir+name+"_inverse.pgm",inv,w,h);
        imageMetrics(metrics,name+"_inverse",original,inv,w,h);
        for (int j=0; j<4; ++j) {
            Spectrum filtered=imageFrequencyFilter(fs2[i],pw,ph,j,0.08,0.22);
            Signal result=cropImage(idft2D(filtered,pw,ph),w,h,pw);
            string label=name+"_"+filters[j];
            writePGM(dir+label+".pgm",result,w,h,(j==1 || j==2)?128:0);
            imageMetrics(metrics,label,original,result,w,h);
            writeSpectrumImage(dir+label+"_spectrum.pgm",filtered,pw,ph,maxLog);
        }
    }
    Spectrum check(fc.size());
    for (size_t i=0;i<clean.size();++i) check[i]=clean[i];
    fft(check,false);
    double err=0;
    for (size_t i=0;i<fc.size();++i) err=max(err,abs(fc[i]-check[i]));
    cout << setprecision(12) << "DFT-FFT maksimum fark: " << err << "\n";
    cout << "Goruntu: " << w << "x" << h << " FFT: " << pw << "x" << ph << "\n";
    cout << "Tüm islemler tamamlandi\n";
}
"""

cpp = output / "FFT.cpp"
cpp.write_text(code, encoding="utf-8")
exe = base / "fft"

subprocess.run(["g++", "-std=c++17", "-O2", str(cpp), "-o", str(exe)], check=True)
result = subprocess.run([str(exe), str(base / "input.raw"), str(output),
                         str(w), str(h)], capture_output=True, text=True, check=True)
print(result.stdout)

for path in output.glob("*.pgm"):
    picture = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if picture is None or not cv2.imwrite(str(path.with_suffix(".png")), picture):
        raise RuntimeError("Goruntu kaydedilemedi")
    path.unlink()

w, h, pw, ph = map(int, (output / "dimensions.txt").read_text().split())

harmonics = {}
for path in output.glob("*_harmonics.bin"):
    harmonics[path.stem] = np.fromfile(path, dtype=np.complex128).reshape(ph, pw)
    path.unlink()
np.savez_compressed(output / "image_harmonics.npz", **harmonics)

harmonics = {}
for path in output.glob("signal_*.bin"):
    harmonics[path.stem] = np.fromfile(path, dtype=np.complex128)
    path.unlink()
np.savez_compressed(output / "signal_harmonics.npz", **harmonics)

s = np.genfromtxt(output / "signals.csv", delimiter=",", names=True)
f = np.genfromtxt(output / "signal_spectra.csv", delimiter=",", names=True)
sm = np.genfromtxt(output / "signal_metrics.csv", delimiter=",", names=True,
                   dtype=None, encoding="utf-8")
im = np.genfromtxt(output / "image_metrics.csv", delimiter=",", names=True,
                   dtype=None, encoding="utf-8")
signal_metrics = {row["name"]: row for row in sm}
image_metrics = {row["name"]: row for row in im}

def save_figure(fig, name):
    fig.tight_layout()
    fig.savefig(output / name, dpi=150)
    plt.show()
    plt.close(fig)

fig, axes = plt.subplots(2, 2, figsize=(13, 8))
for ax, field, title in zip(axes.flat, ["clean", "noisy", "gaussian", "median"],
                            ["Orijinal sinus", "Gurultulu sinus", "Gauss filtresi", "Medyan filtresi"]):
    ax.plot(s["time"], s["clean"], color="gray", alpha=0.45, label="Orijinal")
    ax.plot(s["time"], s[field], label=title)
    ax.set_xlabel("Zaman (s)")
    ax.set_ylabel("Genlik")
    ax.legend()
save_figure(fig, "sinus_ve_gurultu.png")

fig, axes = plt.subplots(2, 1, figsize=(12, 7))
for ax, field, title in zip(axes, ["clean", "noisy"], ["Gurultusuz DFT", "Gurultulu DFT"]):
    ax.plot(f["frequency"], f[field])
    ax.set_title(title)
    ax.set_xlabel("Frekans (Hz)")
    ax.set_ylabel("Genlik")
save_figure(fig, "sinus_dft.png")

fig, axes = plt.subplots(3, 2, figsize=(14, 10))
for i, (prefix, title) in enumerate([("a", "50 Hz, A=12"), ("b", "30 Hz, A=5"),
                                      ("mix", "50 Hz + 30 Hz")]):
    axes[i, 0].plot(s["time"], s[prefix+"_noisy"], alpha=0.6, label="Gurultulu")
    axes[i, 0].plot(s["time"], s[prefix+"_clean"], label="Orijinal")
    axes[i, 0].plot(s["time"], s[prefix+"_reconstructed"], linestyle="--", label="Yeniden uretilen")
    axes[i, 0].set_xlim(0, 0.3)
    axes[i, 0].set_title(title)
    axes[i, 0].set_xlabel("Zaman (s)")
    axes[i, 0].set_ylabel("Genlik")
    axes[i, 0].legend()
    axes[i, 1].plot(f["frequency"], f[prefix], label="DFT")
    axes[i, 1].plot(f["frequency"], f[prefix+"_filtered"], linestyle="--", label="Filtreli")
    axes[i, 1].axhline(1.0, linestyle=":", color="gray", label="Esik")
    axes[i, 1].set_xlabel("Frekans (Hz)")
    axes[i, 1].set_ylabel("Genlik")
    axes[i, 1].legend()
save_figure(fig, "sinyal_dft_ve_frekans_filtresi.png")

names = ["original", "gaussian_noise", "salt_pepper"]
titles = ["Orijinal", "Gauss gurultusu", "Salt and Pepper"]

def show_image(ax, file, title):
    picture = cv2.imread(str(output / (file+".png")), cv2.IMREAD_GRAYSCALE)
    ax.imshow(picture, cmap="gray", vmin=0, vmax=255)
    ax.set_title(title)
    ax.axis("off")

fig, axes = plt.subplots(3, 3, figsize=(12, 12))
for i, (name, title) in enumerate(zip(names, titles)):
    show_image(axes[i, 0], name, title)
    show_image(axes[i, 1], name+"_spectrum", "Harmonik matris")
    show_image(axes[i, 2], name+"_inverse", "Ters DFT")
save_figure(fig, "goruntu_dft_karsilastirma.png")

filters = ["low_pass", "high_pass", "band_pass", "band_reject"]
filter_titles = ["Low-pass", "High-pass", "Band-pass", "Band-reject"]
fig, axes = plt.subplots(3, 5, figsize=(18, 10))
for i, (name, title) in enumerate(zip(names, titles)):
    show_image(axes[i, 0], name, title)
    for j, (fil, ft) in enumerate(zip(filters, filter_titles)):
        show_image(axes[i, j+1], name+"_"+fil, ft)
save_figure(fig, "frekans_filtreleri.png")

fig, axes = plt.subplots(3, 5, figsize=(18, 10))
for i, (name, title) in enumerate(zip(names, titles)):
    show_image(axes[i, 0], name+"_spectrum", title)
    for j, (fil, ft) in enumerate(zip(filters, filter_titles)):
        show_image(axes[i, j+1], name+"_"+fil+"_spectrum", ft)
save_figure(fig, "filtreli_harmonik_matrisler.png")

def num(x, digits=4):
    if np.isnan(x):
        return "Tanimsiz"
    if np.isinf(x):
        return "Sonsuz"
    return f"{x:.{digits}f}"

def relation(a, b):
    if np.isclose(a, b):
        return "değişmedi"
    return "azaldı" if a < b else "arttı"

report = [
    "# FFT ve DFT Deney Raporu",
    "",
    "## 1. Sinüs, gürültü ve uzamsal filtreler",
    "",
    "1024 örnek ve 1024 Hz örnekleme frekansı kullanıldı. İlk sinüs 8 Hz frekanslı, 10 genlikli ve π/6 fazlıdır. Gürültü oranı 0,35 olarak seçildi. Her örneğe sinyalin en büyük mutlak değeri ile oranın çarpımının pozitif ve negatif sınırları arasında düzgün dağılımlı rastgele gürültü eklendi. Rastgele sayı üreteci tekrarlanabilirlik için 42 ile başlatıldı.",
    "",
    "| Sinyal | RMSE | MAE |",
    "|---|---:|---:|",
]
for key, label in [("noise","Gürültülü"), ("gaussian","Gauss"), ("median","Medyan")]:
    row = signal_metrics[key]
    report.append(f"| {label} | {num(row['rmse'])} | {num(row['mae'])} |")
best = min(["gaussian", "median"], key=lambda k: signal_metrics[k]["rmse"])
report += [
    "",
    f"Bu deneyde {'Gauss' if best == 'gaussian' else 'medyan'} filtresi daha düşük RMSE verdi. Gauss filtresi yerel ağırlıklı ortalama ile dalgalanmaları azaltır. Medyan filtresi ani uç değerleri bastırır. Her iki filtre de sinyalin bazı gerçek ayrıntılarını değiştirebilir.",
    "",
    "## 2. DFT ve harmonik eşikleme",
    "",
    f"Gürültüsüz sinyalin en büyük tek taraflı harmonik genliği {f['frequency'][np.argmax(f['clean'])]:.0f} Hz frekansta {num(np.max(f['clean']))} olarak bulundu. Gürültü eklenince spektrum başka frekanslara da yayıldı.",
    "",
    "50 Hz ve 12 genlikli sinyal ile 30 Hz ve 5 genlikli sinyal ayrı ayrı üretildi. İkisine de bağımsız gürültü eklendi ve örnekleri toplanarak birleşik sinyal oluşturuldu. DFT doğrudan C++ ile hesaplandı. Tek taraflı genliği 1 değerinden küçük olan harmonikler silindi. Eşlenik frekanslar da aynı kuralla filtrelendi. Ters DFT ile sinyaller yeniden üretildi.",
    "",
    "| Sinyal | Gürültülü RMSE | Filtreli RMSE |",
    "|---|---:|---:|",
]
for key, label in [("a","50 Hz"), ("b","30 Hz"), ("mix","Birleşik")]:
    report.append(f"| {label} | {num(signal_metrics[key+'_noise']['rmse'])} | {num(signal_metrics[key+'_filtered']['rmse'])} |")
report += [
    "",
    f"Birleşik sinyalin 30 Hz harmonik genliği {num(f['mix'][30])}, 50 Hz harmonik genliği {num(f['mix'][50])} olarak ölçüldü. Frekans filtresi düşük genlikli bileşenleri azaltırken gerçek sinyalin temel harmoniklerini korumayı amaçlar. Eşik çok yüksek olursa gerçek harmonikler de kaybolabilir.",
    "",
    "## 3. İki boyutlu DFT ve gürültü",
    "",
    f"Yüklenen görüntünün boyutu {original_shape[1]}×{original_shape[0]} pikseldir. Deneyde {w}×{h} piksel kullanıldı. Görüntü {pw}×{ph} boyutuna yansımalı dolduruldu. Satır ve sütunlara elle yazılan radix-2 FFT uygulanarak iki boyutlu DFT hesaplandı. FFT farklı bir dönüşüm değil, DFT'nin daha hızlı hesaplanmasını sağlayan bir algoritmadır. Ters dönüşümden sonra dolgu kırpıldı.",
    "",
    "Gauss gürültüsü için standart sapma 20, Salt and Pepper için değiştirme olasılığı yüzde 5 olarak seçildi. Harmonik matrisleri logaritmik genlik ve ortak ölçekle gösterildi. Orijinal spektrumda düşük frekanslar genel parlaklığı ve yavaş değişimleri temsil eder. Gürültü geniş bir frekans aralığına yayılabilir. Salt and Pepper gürültüsü ani piksel değişimleri oluşturduğu için yüksek frekanslarda da bileşenler üretir.",
    "",
    "## 4. Ters DFT ve benzerlik metrikleri",
    "",
    "| Görüntü | ZNCC | MAE | MSE | PSNR (dB) |",
    "|---|---:|---:|---:|---:|",
]
for key, label in [("original_inverse","Orijinal ters DFT"),
                   ("gaussian_noise","Gauss gürültülü"), ("gaussian_noise_inverse","Gauss ters DFT"),
                   ("gaussian_noise_low_pass","Gauss low-pass"),
                   ("salt_pepper","Salt and Pepper"), ("salt_pepper_inverse","Salt and Pepper ters DFT"),
                   ("salt_pepper_low_pass","Salt and Pepper low-pass")]:
    row = image_metrics[key]
    report.append(f"| {label} | {num(row['zncc'])} | {num(row['mae'])} | {num(row['mse'])} | {num(row['psnr'])} |")
report += [
    "",
    "Ters DFT tek başına gürültüyü temizlemez. Frekans bileşenleri değiştirilmezse gürültülü görüntüyü yeniden üretir. Gürültü azaltmak için ters dönüşüm öncesinde harmonik matrisine filtre uygulanmalıdır.",
    "",
    "| Metrik | Avantajı | Dezavantajı |",
    "|---|---|---|",
    "| ZNCC | Ortalama parlaklık farkına ve pozitif doğrusal kontrast değişimine karşı dayanıklıdır | Sabit görüntüde tanımsızdır ve mutlak parlaklık hatasını gizleyebilir |",
    "| MAE | Piksel başına ortalama mutlak hatayı doğrudan gösterir | Yapısal benzerliği dikkate almaz |",
    "| MSE | Büyük piksel hatalarını daha fazla cezalandırır | Uç değerlere duyarlıdır ve birimi piksel değerinin karesidir |",
    "| RMSE | MSE ile aynı hata sıralamasını verir ve piksel değeri birimindedir | Büyük hatalardan fazla etkilenir |",
    "| PSNR | 8-bit görüntülerde hata düzeyini desibel cinsinden özetler | Görsel kaliteyi her zaman doğru yansıtmaz |",
    "| SSIM | Yerel parlaklık, kontrast ve yapısal benzerliği birlikte değerlendirir | Pencere boyutuna ve parametrelere bağlıdır |",
    "",
    "ZNCC ve SSIM tek bir piksel yerine piksel kümeleri üzerinde anlamlıdır. Tek piksel için mutlak fark veya karesel fark kullanılabilir.",
    "",
    "## 5. Görüntü frekans filtreleri",
    "",
    "Kesme frekansları piksel başına 0,08 ve 0,22 çevrim olarak seçildi. Low-pass 0,08 ve altını korur. High-pass 0,08 üzerini korur. Band-pass 0,08 ile 0,22 arasındaki bileşenleri korur. Band-reject aynı bandı siler.",
    "",
    "| Görüntü ve filtre | ZNCC | MAE | Ortalama parlaklık | Ortalama komşu piksel farkı |",
    "|---|---:|---:|---:|---:|",
]
for name, title in zip(names, ["Orijinal", "Gauss gürültülü", "Salt and Pepper"]):
    for fil, ft in [("", "Filtresiz")]+list(zip(filters, filter_titles)):
        key = name + ("_"+fil if fil else "")
        row = image_metrics[key]
        report.append(f"| {title} - {ft} | {num(row['zncc'])} | {num(row['mae'])} | {num(row['mean'],2)} | {num(row['edge_strength'],2)} |")
report += [
    "",
    "Low-pass yüksek frekansları azaltır. Gürültüyü bastırabilir fakat kenarları da yumuşatır. High-pass düşük frekansları ve DC bileşenini kaldırarak kenarları ve gürültüyü birlikte öne çıkarır. Band-pass yalnızca seçilen frekans aralığını tutar. Band-reject seçilen aralığı bastırır ve DC bileşenini korur. İdeal keskin frekans maskeleri kenar çevresinde dalgalanmaya neden olabilir.",
    "",
    "High-pass ve band-pass görüntülerinde negatif değerler de bulunduğundan görselleştirme için 128 eklendi. Hesaplanan metrikler bu ekleme ve 8-bit kırpma öncesindeki gerçek sonuçlara aittir. Diğer filtrelerde de metrikler kırpma öncesi hesaplandı. Ortalama komşu piksel farkı hem kenarlardan hem gürültüden etkilenir.",
    "",
]
for name, title in zip(names, ["Orijinal", "Gauss gürültülü", "Salt and Pepper"]):
    baseline = image_metrics[name]
    low = image_metrics[name+"_low_pass"]
    report.append(f"{title} görüntüsünde low-pass sonrasında ortalama komşu piksel farkı {relation(low['edge_strength'], baseline['edge_strength'])}. Orijinal görüntüye göre MAE {relation(low['mae'], baseline['mae'])}. Bu nedenle yumuşamanın tek başına daha doğru bir görüntü anlamına gelmediği görülür.")
    report.append("")
report += [
    "## Sonuç",
    "",
    "DFT ile sinyallerin frekans bileşenleri incelendi ve eşikleme ile yeniden üretim yapıldı. İki boyutlu DFT ve ters DFT elle yazılan FFT ile hesaplandı. Filtrelerin etkileri hem görüntüler üzerinden hem sayısal metrikler ile karşılaştırıldı."
]

report_text = "\n".join(report) + "\n"
assert ";" not in report_text
(output / "FFT_Raporu.md").write_text(report_text, encoding="utf-8")

print("\nSinyal metrikleri")
for row in sm:
    print(row["name"], "RMSE:", num(row["rmse"]), "MAE:", num(row["mae"]))

print("\nGoruntu metrikleri")
for row in im:
    print(row["name"], "ZNCC:", num(row["zncc"]), "MAE:", num(row["mae"]))

(output / "results.txt").write_text(result.stdout, encoding="utf-8")
archive = shutil.make_archive(str(base / "fft_sonuclari"), "zip", str(output))
files.download(archive)