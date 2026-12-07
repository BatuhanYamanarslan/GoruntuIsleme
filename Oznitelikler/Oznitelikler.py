import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

N = 5


def local_histogram(gray, n=5):
    if n < 1 or n % 2 == 0:
        raise ValueError('n pozitif ve tek olmalidir')
    bins = gray // 32
    counts = np.stack([
        cv2.boxFilter((bins == i).astype(np.float64), -1, (n, n),
                      normalize=False, borderType=cv2.BORDER_REPLICATE)
        for i in range(8)
    ], axis=-1)
    ids = np.argmax(counts, axis=-1).astype(np.uint8)
    return ids, ids * 32


def lbp(gray):
    h, w = gray.shape
    p = np.pad(gray, 1, mode='edge')
    result = np.zeros_like(gray)
    offsets = [(-1,-1), (-1,0), (-1,1), (0,1),
               (1,1), (1,0), (1,-1), (0,-1)]
    for bit, (dy, dx) in enumerate(offsets):
        neighbor = p[1+dy:1+dy+h, 1+dx:1+dx+w]
        result |= (neighbor >= gray).astype(np.uint8) << bit
    return result


def hog(gray, cell=8, bins=9):
    h, w = gray.shape
    ph = max(2*cell, ((h+cell-1)//cell)*cell)
    pw = max(2*cell, ((w+cell-1)//cell)*cell)
    padded = np.pad(gray.astype(np.float32), ((0,ph-h),(0,pw-w)), mode='edge')
    gx = cv2.Sobel(padded, cv2.CV_32F, 1, 0, ksize=1, borderType=cv2.BORDER_REPLICATE)
    gy = cv2.Sobel(padded, cv2.CV_32F, 0, 1, ksize=1, borderType=cv2.BORDER_REPLICATE)
    magnitude = np.hypot(gx, gy)
    angle = np.mod(np.degrees(np.arctan2(gy, gx)), 180.0)
    position = angle * bins / 180.0
    first = np.floor(position).astype(np.int32)
    fraction = position - first
    cy, cx = ph//cell, pw//cell
    hist = np.zeros((cy,cx,bins), dtype=np.float32)
    for k in range(bins):
        weights = magnitude * (((first % bins) == k)*(1-fraction) + (((first+1) % bins) == k)*fraction)
        hist[:,:,k] = weights.reshape(cy,cell,cx,cell).sum(axis=(1,3))
    blocks = np.empty((cy-1,cx-1,4*bins), dtype=np.float32)
    for y in range(cy-1):
        for x in range(cx-1):
            v = hist[y:y+2,x:x+2].reshape(-1).copy()
            v /= np.sqrt(np.dot(v,v)+1e-10)
            v = np.minimum(v, 0.2)
            v /= np.sqrt(np.dot(v,v)+1e-10)
            blocks[y,x] = v
    visual = np.zeros((ph,pw), np.float32)
    length = cell*0.4
    for y in range(cy):
        for x in range(cx):
            center_x = x*cell + (cell-1)/2
            center_y = y*cell + (cell-1)/2
            for k in range(bins):
                a = np.pi*k/bins + np.pi/2
                dx,dy = length*np.cos(a),length*np.sin(a)
                p1 = (round(center_x-dx),round(center_y-dy))
                p2 = (round(center_x+dx),round(center_y+dy))
                patch = visual[y*cell:(y+1)*cell,x*cell:(x+1)*cell]
                stroke = np.zeros((cell,cell),np.float32)
                cv2.line(stroke,(p1[0]-x*cell,p1[1]-y*cell),
                         (p2[0]-x*cell,p2[1]-y*cell),float(hist[y,x,k]),1)
                patch += stroke
    visual = visual[:h,:w]
    peak = float(np.max(visual))
    if peak > 0:
        visual = np.rint(255*visual/peak)
    return hist, blocks, visual.astype(np.uint8)


def keypoint_features(gray, image, detector):
    points, descriptors = detector.detectAndCompute(gray, None)
    if descriptors is None:
        descriptors = np.empty((0,detector.descriptorSize()),
                               dtype=np.uint8 if detector.descriptorType()==cv2.CV_8U else np.float32)
    values = np.array([[p.pt[0],p.pt[1],p.size,p.angle,p.response,p.octave]
                       for p in points], dtype=np.float32).reshape(-1,6)
    visual = cv2.drawKeypoints(image, points, None, color=(0,255,0),
                              flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    return values, descriptors, visual


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise RuntimeError('Goruntu kaydedilemedi: '+str(path))


def process(image, output, n=N, show=True):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ids, histogram_image = local_histogram(gray,n)
    lbp_image = lbp(gray)
    hist, blocks, hog_image = hog(gray)
    sift_points, sift_descriptors, sift_image = keypoint_features(gray,image,cv2.SIFT_create())
    orb_points, orb_descriptors, orb_image = keypoint_features(gray,image,cv2.ORB_create(nfeatures=1000))
    images = [image, gray, histogram_image, lbp_image, hog_image, sift_image, orb_image]
    names = ['orijinal','gri','yerel_histogram','LBP','HOG','SIFT','ORB']
    for name, img in zip(names, images):
        save_image(output/(name+'.png'),img)
    save_image(output/'yerel_histogram_id.png',ids)
    np.save(output/'HOG_hucre_histogramlari.npy',hist)
    np.save(output/'HOG_descriptor.npy',blocks.ravel())
    np.savez(output/'SIFT_oznitelikleri.npz', keypoints=sift_points, descriptors=sift_descriptors)
    np.savez(output/'ORB_oznitelikleri.npz', keypoints=orb_points, descriptors=orb_descriptors)
    np.save(output/'LBP_histogram.npy',np.bincount(lbp_image.ravel(),minlength=256))
    print('Goruntu:',gray.shape[1],'x',gray.shape[0])
    print('Yerel histogram:',n,'x',n,', 8 sele')
    print('HOG hucre histogramlari:',hist.shape)
    print('HOG descriptor uzunlugu:',blocks.size)
    print('SIFT nokta sayisi:',len(sift_points),'Descriptor:',sift_descriptors.shape)
    print('ORB nokta sayisi:',len(orb_points),'Descriptor:',orb_descriptors.shape)
    fig, axes = plt.subplots(2,4,figsize=(16,9))
    titles = ['Orijinal','Gri','Yerel histogram (ID x 32)','LBP','HOG','SIFT','ORB']
    for ax in axes.flat:
        ax.axis('off')
    for ax, img, title in zip(axes.flat,images,titles):
        if img.ndim == 2:
            ax.imshow(img,cmap='gray',vmin=0,vmax=255)
        else:
            ax.imshow(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
        ax.set_title(title)
    plt.tight_layout()
    fig.savefig(output/'karsilastirma.png',dpi=150)
    if show:
        plt.show()
    plt.close(fig)
    return ids,lbp_image,hist,blocks,sift_descriptors,orb_descriptors


def main():
    from google.colab import files
    base = Path(tempfile.mkdtemp(dir='/content'))
    print('Bir JPG, PNG veya BMP goruntu yukleyin.')
    uploaded = files.upload()
    image = None
    for name, data in uploaded.items():
        image = cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
        if image is not None:
            break
    if image is None:
        raise ValueError('Gecerli bir goruntu bulunamadi')
    output = base/'output'
    process(image,output,N)
    archive = shutil.make_archive(str(base/'oznitelik_sonuclari'),'zip',output)
    files.download(archive)


if __name__ == '__main__':
    main()