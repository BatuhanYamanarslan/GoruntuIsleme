import os
import subprocess
import shutil
import tempfile
import shlex
import numpy as np
import matplotlib.pyplot as plt
from google.colab import files

base = tempfile.mkdtemp(dir="/content")
output = base + "/output"
os.makedirs(output)

uploaded = files.upload()
filename = next(iter(uploaded))
input_path = base + "/" + os.path.basename(filename)

with open(input_path, "wb") as f:
    f.write(uploaded[filename])

code = r"""
#include <iostream>
#include <fstream>
#include <array>
#include <thread>
#include <chrono>
#include <algorithm>
#include <vector>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;
using namespace chrono;

using Histogram = array<long long, 256>;

int values[4] = {-60, -30, 30, 60};

Rect region(const Mat& img, int i)
{
    int w = img.cols / 2;
    int h = img.rows / 2;

    if (i == 0) return Rect(0, 0, w, h);
    if (i == 1) return Rect(w, 0, img.cols-w, h);
    if (i == 2) return Rect(0, h, w, img.rows-h);

    return Rect(w, h, img.cols-w, img.rows-h);
}

void brightness(const Mat& img, Mat& dst, int i)
{
    Rect r = region(img, i);

    for (int y = r.y; y < r.y + r.height; y++)
        for (int x = r.x; x < r.x + r.width; x++)
            dst.at<uchar>(y,x) = saturate_cast<uchar>(
                img.at<uchar>(y,x) + values[i]
            );
}

void histogram(const Mat& img, Histogram& hist, Rect r)
{
    hist.fill(0);

    for (int y = r.y; y < r.y + r.height; y++)
        for (int x = r.x; x < r.x + r.width; x++)
            hist[img.at<uchar>(y,x)]++;
}

template<typename F>
double measure(F f)
{
    vector<double> times;

    f();

    for (int i = 0; i < 30; i++)
    {
        auto start = steady_clock::now();
        f();
        auto end = steady_clock::now();

        times.push_back(
            duration<double, milli>(end-start).count()
        );
    }

    sort(times.begin(), times.end());

    return (times[14] + times[15]) / 2;
}

int main(int argc, char** argv)
{
    Mat img = imread(argv[1], IMREAD_GRAYSCALE);
    string path = string(argv[2]) + "/";

    if (img.empty() || img.rows < 2 || img.cols < 2)
        return 1;

    setNumThreads(1);

    Mat q(img.size(), CV_8UC1);
    Mat qDisplay(img.size(), CV_8UC1);
    Mat b1(img.size(), CV_8UC1);
    Mat b4(img.size(), CV_8UC1);
    Mat m1(img.size(), CV_8UC1);
    Mat m2(img.size(), CV_8UC1);

    for (int y = 0; y < img.rows; y++)
    {
        for (int x = 0; x < img.cols; x++)
        {
            uchar p = img.at<uchar>(y,x);

            q.at<uchar>(y,x) = p / 4;
            qDisplay.at<uchar>(y,x) = (p / 4) * 4;

            m1.at<uchar>(y,x) =
                saturate_cast<uchar>(p * 0.75);

            m2.at<uchar>(y,x) =
                saturate_cast<uchar>(p * 0.75 + 20);
        }
    }

    double bt1 = measure([&]()
    {
        for (int i = 0; i < 4; i++)
            brightness(img, b1, i);
    });

    double bt4 = measure([&]()
    {
        thread t[4];

        for (int i = 0; i < 4; i++)
            t[i] = thread([&, i]()
            {
                brightness(img, b4, i);
            });

        for (int i = 0; i < 4; i++)
            t[i].join();
    });

    Histogram h1{}, h4{}, parts[4]{};

    double ht1 = measure([&]()
    {
        histogram(img, h1, Rect(0, 0, img.cols, img.rows));
    });

    double ht4 = measure([&]()
    {
        thread t[4];

        for (int i = 0; i < 4; i++)
            t[i] = thread([&, i]()
            {
                histogram(img, parts[i], region(img, i));
            });

        for (int i = 0; i < 4; i++)
            t[i].join();

        h4.fill(0);

        for (int i = 0; i < 256; i++)
            for (int j = 0; j < 4; j++)
                h4[i] += parts[j][i];
    });

    imwrite(path + "original.png", img);
    imwrite(path + "quantization_raw.png", q);
    imwrite(path + "quantization.png", qDisplay);
    imwrite(path + "brightness1.png", b1);
    imwrite(path + "brightness4.png", b4);
    imwrite(path + "multiply.png", m1);
    imwrite(path + "multiply_add.png", m2);

    ofstream histFile(path + "histogram.csv");

    for (int i = 0; i < 256; i++)
    {
        histFile << i << "," << h1[i] << "," << h4[i];

        for (int j = 0; j < 4; j++)
            histFile << "," << parts[j][i];

        histFile << endl;
    }

    ofstream timeFile(path + "timing.csv");

    timeFile << bt1 << "," << bt4 << endl;
    timeFile << ht1 << "," << ht4 << endl;

    cout << "Goruntu: " << img.cols << "x" << img.rows << endl;

    cout << "\nParlaklik degistirme" << endl;
    cout << "1 thread: " << bt1 << " ms" << endl;
    cout << "4 thread: " << bt4 << " ms" << endl;
    cout << "Hizlanma: " << bt1 / bt4 << "x" << endl;

    cout << "\nHistogram hesaplama" << endl;
    cout << "1 thread: " << ht1 << " ms" << endl;
    cout << "4 thread: " << ht4 << " ms" << endl;
    cout << "Hizlanma: " << ht1 / ht4 << "x" << endl;

    cout << "\nParlaklik sonuclari esit: "
         << (norm(b1, b4, NORM_INF) == 0) << endl;

    cout << "Histogramlar esit: " << (h1 == h4) << endl;

    cout << "\nOrtalama piksel degerleri" << endl;
    cout << "Orijinal: " << mean(img)[0] << endl;
    cout << "0.75 * p: " << mean(m1)[0] << endl;
    cout << "0.75 * p + 20: " << mean(m2)[0] << endl;
    cout << "Fark: " << mean(m2)[0] - mean(m1)[0] << endl;

    return 0;
}
"""

cpp = output + "/main.cpp"
exe = base + "/main"

with open(cpp, "w") as f:
    f.write(code)

flags = subprocess.check_output(
    ["pkg-config", "--cflags", "--libs",
     "/usr/local/lib/pkgconfig/opencv4.pc"],
    text=True
)

subprocess.run(
    ["g++", "-std=c++17", "-O2", "-pthread",
     cpp, "-o", exe] + shlex.split(flags),
    check=True
)

result = subprocess.run(
    [exe, input_path, output],
    capture_output=True,
    text=True,
    check=True
)

print(result.stdout)

with open(output + "/results.txt", "w") as f:
    f.write(result.stdout)

images = [
    ("original.png", "Orijinal"),
    ("quantization.png", "6-bit"),
    ("brightness1.png", "Parlaklik - 1 thread"),
    ("brightness4.png", "Parlaklik - 4 thread"),
    ("multiply.png", "0.75 x p"),
    ("multiply_add.png", "0.75 x p + 20")
]

fig, axes = plt.subplots(2, 3, figsize=(15, 9))

for ax, (name, title) in zip(axes.flat, images):
    ax.imshow(
        plt.imread(output + "/" + name),
        cmap="gray", vmin=0, vmax=1
    )
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()
plt.savefig(output + "/comparison.png")
plt.show()

h = np.loadtxt(output + "/histogram.csv", delimiter=",")

fig, axes = plt.subplots(2, 2, figsize=(12, 7))

titles = ["Sol ust", "Sag ust", "Sol alt", "Sag alt"]

for i, ax in enumerate(axes.flat):
    ax.bar(h[:, 0], h[:, i+3], width=1)
    ax.set_title(titles[i])
    ax.set_xlim(0, 255)

plt.tight_layout()
plt.savefig(output + "/histogram_parts.png")
plt.show()

plt.figure(figsize=(12, 4))
plt.plot(h[:, 0], h[:, 1], label="1 Thread")
plt.plot(h[:, 0], h[:, 2], "--", label="4 Thread")
plt.title("Ana histogram")
plt.xlabel("Piksel degeri")
plt.ylabel("Piksel sayisi")
plt.legend()
plt.savefig(output + "/histogram.png")
plt.show()

t = np.loadtxt(output + "/timing.csv", delimiter=",")

x = np.arange(2)

plt.figure(figsize=(8, 5))
plt.bar(x-0.2, t[:, 0], 0.4, label="1 Thread")
plt.bar(x+0.2, t[:, 1], 0.4, label="4 Thread")
plt.xticks(x, ["Parlaklik", "Histogram"])
plt.ylabel("Sure (ms)")
plt.legend()
plt.tight_layout()
plt.savefig(output + "/timing.png")
plt.show()

archive = shutil.make_archive(
    base + "/odev_sonuclari", "zip", output
)

files.download(archive)