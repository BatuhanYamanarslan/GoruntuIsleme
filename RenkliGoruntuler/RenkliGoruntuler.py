import os
import csv
import time
import base64
import random
import shutil
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".ppm", ".pgm", ".webp", ".tif", ".tiff"}
DATASET = "tabishalam0/traffic-signs-dataset-germany-uk-usa"


def save(path, image):
    if not cv2.imwrite(str(path), image):
        raise RuntimeError("Dosya yazilamadi: " + str(path))


def read_image(data):
    return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)


def rgb_to_hsi(image):
    b, g, r = np.moveaxis(image.astype(np.float32) / 255.0, -1, 0)
    total = r + g + b
    intensity = total / 3.0
    saturation = np.zeros_like(total)
    np.divide(3.0 * np.minimum(np.minimum(r, g), b), total,
              out=saturation, where=total > 1e-8)
    saturation = np.where(total > 1e-8, 1.0 - saturation, 0.0)
    numerator = 0.5 * ((r - g) + (r - b))
    denominator = np.sqrt(np.maximum((r - g)**2 + (r - b)*(g - b), 0))
    cosine = np.ones_like(total)
    np.divide(numerator, denominator, out=cosine, where=denominator > 1e-8)
    theta = np.arccos(np.clip(cosine, -1, 1))
    hue = np.where(b <= g, theta, 2*np.pi-theta)
    hue = np.where(saturation > 1e-6, hue, 0)
    hsi = np.stack((hue * 255/(2*np.pi), saturation * 255, intensity * 255), axis=-1)
    return np.rint(np.clip(hsi, 0, 255)).astype(np.uint8)


def skin_mask(image, mode):
    if mode == "RGB":
        b, g, r = np.moveaxis(image.astype(np.int16), -1, 0)
        spread = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
        mask = (r > 95) & (g > 40) & (b > 20) & (spread > 15)
        mask &= (np.abs(r-g) > 15) & (r > g) & (r > b)
        return mask.astype(np.uint8)*255
    if mode == "HSV":
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        return cv2.bitwise_or(cv2.inRange(hsv, (0, 35, 35), (25, 200, 255)),
                              cv2.inRange(hsv, (170, 35, 35), (179, 200, 255)))
    ycc = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    return cv2.inRange(ycc, (0, 133, 77), (255, 173, 127))


def red_background(image, mask):
    result = image.copy()
    result[mask == 0] = (0, 0, 255)
    return result


def motion_skin(previous, current, diff_threshold=20, minimum_fraction=0.005):
    h, w = current.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(current, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    if previous is None:
        return gray, np.zeros((h,w),np.uint8), np.zeros((h,w),np.uint8), current.copy(), [], 0
    diff = cv2.absdiff(previous, gray)
    moving = cv2.threshold(diff, diff_threshold, 255, cv2.THRESH_BINARY)[1]
    kernel = np.ones((3,3), np.uint8)
    moving = cv2.morphologyEx(moving, cv2.MORPH_OPEN, kernel)
    count = cv2.countNonZero(moving)
    roi = np.zeros_like(moving)
    skin = np.zeros_like(moving)
    result = current.copy()
    boxes = []
    if count >= max(1, int(minimum_fraction*h*w)):
        expanded = cv2.dilate(moving, np.ones((9,9),np.uint8), iterations=2)
        contours, _ = cv2.findContours(expanded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            if cv2.contourArea(contour) < max(30, 0.0003*h*w):
                continue
            x,y,bw,bh = cv2.boundingRect(contour)
            x0,y0 = max(0,x-12),max(0,y-12)
            x1,y1 = min(w,x+bw+12),min(h,y+bh+12)
            roi[y0:y1,x0:x1] = 255
            patch = current[y0:y1,x0:x1]
            patch_mask = skin_mask(patch,"YCbCr")
            skin[y0:y1,x0:x1] |= patch_mask
            boxes.append((x0,y0,x1,y1))
    result[skin > 0] = (0,255,0)
    for x0,y0,x1,y1 in boxes:
        cv2.rectangle(result,(x0,y0),(x1-1,y1-1),(255,180,0),1)
    return gray, roi, skin, result, boxes, count


def process_frames(frames, folder, preview=None):
    folder.mkdir(parents=True, exist_ok=True)
    previous = None
    rows = []
    for i, frame in enumerate(frames):
        previous, roi, skin, result, boxes, count = motion_skin(previous,frame)
        rows.append((i+1,count,len(boxes),cv2.countNonZero(roi),cv2.countNonZero(skin)))
        if i < 3 or i % 5 == 0:
            save(folder/f"frame_{i+1:03d}.png",result)
            save(folder/f"roi_{i+1:03d}.png",roi)
            save(folder/f"skin_{i+1:03d}.png",skin)
        if preview is not None:
            preview(result)
    with open(folder/"kamera.csv","w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f)
        writer.writerow(["frame","moving_pixels","roi_count","roi_pixels","skin_pixels"])
        writer.writerows(rows)
    return rows


def browser_frames(count=30):
    from google.colab.output import eval_js
    from IPython.display import Javascript, display
    display(Javascript("""
    window.rgStartCamera = async function() {
      const stream = await navigator.mediaDevices.getUserMedia({video:{width:640,height:480},audio:false})
      const video = document.createElement('video')
      video.srcObject = stream
      video.muted = true
      video.playsInline = true
      document.body.appendChild(video)
      window.rgCamera = {stream,video}
      await video.play()
      return true
    }
    window.rgReadCamera = async function() {
      const video = window.rgCamera.video
      const canvas = document.createElement('canvas')
      canvas.width = video.videoWidth
      canvas.height = video.videoHeight
      canvas.getContext('2d').drawImage(video,0,0)
      return canvas.toDataURL('image/jpeg',0.85)
    }
    window.rgStopCamera = function() {
      if (window.rgCamera) {
        window.rgCamera.stream.getTracks().forEach(t => t.stop())
        window.rgCamera.video.remove()
        delete window.rgCamera
      }
      return true
    }
    """))
    try:
        eval_js("rgStartCamera()")
        for i in range(count):
            data = eval_js("rgReadCamera()")
            frame = read_image(base64.b64decode(data.split(",",1)[1]))
            if frame is not None:
                yield frame
            time.sleep(0.12)
    finally:
        eval_js("rgStopCamera()")


def local_camera_frames(count=30):
    camera = cv2.VideoCapture(0)
    try:
        if not camera.isOpened():
            raise RuntimeError("Web kamerasi acilamadi")
        for i in range(count):
            ok,frame = camera.read()
            if not ok:
                break
            yield frame
            time.sleep(0.12)
    finally:
        camera.release()


def red_masks(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2Lab)
    ycc = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    m1 = cv2.bitwise_or(cv2.inRange(hsv,(0,75,45),(12,255,255)),
                       cv2.inRange(hsv,(165,75,45),(179,255,255)))
    m2 = cv2.inRange(lab,(15,145,0),(255,255,255))
    m3 = cv2.inRange(ycc,(15,148,0),(255,255,255))
    combined = cv2.bitwise_and(m1,cv2.bitwise_or(m2,m3))
    combined = cv2.morphologyEx(combined,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    return m1,m2,m3,combined


def ring_score(mask,x,y,r):
    angles = np.linspace(0,2*np.pi,120,endpoint=False)
    hits=np.zeros(angles.shape,bool)
    valid=np.zeros(angles.shape,bool)
    for scale in (0.82,0.90,0.97,1.0,1.04,1.10,1.18):
        xx=np.rint(x+scale*r*np.cos(angles)).astype(int)
        yy=np.rint(y+scale*r*np.sin(angles)).astype(int)
        inside=(xx>=0)&(xx<mask.shape[1])&(yy>=0)&(yy<mask.shape[0])
        valid |= inside
        hits[inside] |= mask[yy[inside],xx[inside]]>0
    return float(hits.sum()/len(angles)) if valid.any() else 0.0


def traffic_signs(image):
    h,w=image.shape[:2]
    scale=min(800/max(h,w),max(1.0,160/min(h,w)))
    working=cv2.resize(image,(max(1,round(w*scale)),max(1,round(h*scale))),
                       interpolation=cv2.INTER_LINEAR if scale>=1 else cv2.INTER_AREA)
    m1,m2,m3,mask=red_masks(working)
    blurred=cv2.GaussianBlur(mask,(5,5),1.2)
    short=min(mask.shape)
    candidates=cv2.HoughCircles(blurred,cv2.HOUGH_GRADIENT,dp=1.0,
                                minDist=max(8,short//8),param1=80,param2=15,
                                minRadius=max(4,short//15),maxRadius=max(5,int(short*0.60)))
    found=[]
    if candidates is not None:
        for x,y,r in candidates[0]:
            score=ring_score(mask,float(x),float(y),float(r))
            if score < 0.60:
                continue
            sx=w/working.shape[1]
            sy=h/working.shape[0]
            found.append((round(x*sx),round(y*sy),max(1,round(r*(sx+sy)/2)),score))
    found.sort(key=lambda item:item[3],reverse=True)
    result=image.copy()
    for x,y,r,score in found:
        cv2.circle(result,(x,y),r,(0,255,0),max(1,round(min(h,w)/140)))
        cv2.circle(result,(x,y),1,(0,255,0),-1)
    return result,found,(m1,m2,m3,mask)


def dataset_sources(path):
    path=Path(path)
    if path.is_file() and path.suffix.lower()==".zip":
        with zipfile.ZipFile(path) as z:
            names=[n for n in z.namelist() if Path(n).suffix.lower() in EXTENSIONS]
        return [(str(path),n) for n in sorted(names)]
    if path.is_file() and path.suffix.lower() in EXTENSIONS:
        return [(str(path),None)]
    if path.is_dir():
        sources=[]
        for f in sorted(path.rglob("*")):
            if f.is_file() and f.suffix.lower() in EXTENSIONS:
                sources.append((str(f),None))
            elif f.is_file() and f.suffix.lower()==".zip":
                sources.extend(dataset_sources(f))
        return sources
    return []


def source_image(item):
    path,name=item
    if name is None:
        return cv2.imread(path,cv2.IMREAD_COLOR)
    with zipfile.ZipFile(path) as z:
        return read_image(z.read(name))


def traffic_experiment(sources,folder,limit=200):
    folder.mkdir(parents=True,exist_ok=True)
    if limit>0 and len(sources)>limit:
        selected=random.Random(42).sample(sources,limit)
    else:
        selected=sources
    rows=[]
    examples=[]
    for index,item in enumerate(selected):
        image=source_image(item)
        if image is None:
            rows.append((item[1] or Path(item[0]).name,"okunamadi",0,""))
            continue
        result,found,masks=traffic_signs(image)
        name=item[1] or Path(item[0]).name
        rows.append((name,"tespit" if found else "tespit_yok",len(found),
                     " | ".join(f"{x},{y},{r},{score:.3f}" for x,y,r,score in found)))
        if found or index<10:
            prefix=f"{index+1:04d}"
            save(folder/f"{prefix}_sonuc.png",result)
            save(folder/f"{prefix}_kirmizi_maske.png",masks[3])
            if len(examples)<6 and found:
                examples.append(result)
            if index<3:
                for label,mask in zip(("HSV","Lab","YCbCr"),masks[:3]):
                    save(folder/f"{prefix}_{label}.png",mask)
    with open(folder/"trafik_sonuclari.csv","w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f)
        writer.writerow(["file","status","circle_count","x_y_radius_score"])
        writer.writerows(rows)
    return rows,examples


def bitmap_experiment(image,folder):
    folder.mkdir(parents=True,exist_ok=True)
    color=cv2.resize(image,(1000,1000),interpolation=cv2.INTER_LINEAR)
    color_path=folder/"renkli_1000.bmp"
    gray_path=folder/"gri_1000.bmp"
    save(color_path,color)
    color=cv2.imread(str(color_path),cv2.IMREAD_COLOR)
    gray=cv2.cvtColor(color,cv2.COLOR_BGR2GRAY)
    save(gray_path,gray)
    loaded_gray=cv2.imread(str(gray_path),cv2.IMREAD_UNCHANGED)
    assert loaded_gray.ndim==2
    variants={
        "HSV":cv2.cvtColor(color,cv2.COLOR_BGR2HSV),
        "HSI":rgb_to_hsi(color),
        "YUV":cv2.cvtColor(color,cv2.COLOR_BGR2YUV),
        "Lab":cv2.cvtColor(color,cv2.COLOR_BGR2Lab)
    }
    for name,arr in variants.items():
        filename=folder/f"{name}.bmp"
        save(filename,arr)
        restored=cv2.imread(str(filename),cv2.IMREAD_UNCHANGED)
        assert np.array_equal(restored,arr)
    big_path=folder/"renkli_8K.bmp"
    half_path=folder/"yarim_8K.bmp"
    big=cv2.resize(color,(7680,4320),interpolation=cv2.INTER_LINEAR)
    save(big_path,big)
    del big
    big=cv2.imread(str(big_path),cv2.IMREAD_COLOR)
    assert big.shape==(4320,7680,3)
    half=np.empty_like(big)
    np.floor_divide(big,2,out=half)
    times=[]
    for i in range(7):
        start=time.perf_counter_ns()
        np.floor_divide(big,2,out=half)
        times.append((time.perf_counter_ns()-start)/1e6)
    save(half_path,half)
    stats={"color_size":color_path.stat().st_size,"gray_size":gray_path.stat().st_size,
           "big_size":big_path.stat().st_size,"half_size":half_path.stat().st_size,
           "median_ms":float(np.median(times)),"times":times}
    del big,half
    with open(folder/"8K_sure.csv","w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f)
        writer.writerow(["run","ms"])
        writer.writerows(enumerate(times,1))
    return color,gray,variants,stats


def show_grid(images,titles):
    import matplotlib.pyplot as plt
    n=len(images)
    if not n:
        return
    fig,axes=plt.subplots((n+2)//3,3,figsize=(13,4*((n+2)//3)),squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax,img,title in zip(axes.flat,images,titles):
        if img.ndim==2:
            ax.imshow(img,cmap="gray",vmin=0,vmax=255)
        else:
            ax.imshow(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
        ax.set_title(title)
    plt.tight_layout()
    plt.show()
    plt.close(fig)


def main():
    from google.colab import files
    from IPython.display import display, Image
    base=Path(tempfile.mkdtemp(dir="/content"))
    output=base/"output"
    output.mkdir()
    print("Ten iceren bir renkli fotograf yukleyin. JPG, PNG veya BMP olabilir.")
    uploaded=files.upload()
    image=None
    for name,data in uploaded.items():
        if Path(name).suffix.lower() in EXTENSIONS:
            image=read_image(data)
            if image is not None:
                break
    if image is None:
        raise RuntimeError("Gecerli bir goruntu yuklenmedi")
    del uploaded
    color,gray,variants,stats=bitmap_experiment(image,output/"bmp")
    show_grid([color,gray,*variants.values()],["RGB","Gray","HSV kanallari","HSI kanallari","YUV kanallari","Lab kanallari"])
    print("Renkli BMP:",stats["color_size"],"bayt")
    print("Gri BMP:",stats["gray_size"],"bayt")
    print("Renkli/gri boyut orani:",stats["color_size"]/stats["gray_size"])
    print("8K BMP:",stats["big_size"],"bayt")
    print("8K yarim parlak BMP:",stats["half_size"],"bayt")
    print("8K piksel bolme medyan:",stats["median_ms"],"ms")
    skin_dir=output/"ten"
    skin_dir.mkdir()
    skin_images=[]
    for name in ("RGB","HSV","YCbCr"):
        mask=skin_mask(color,name)
        result=red_background(color,mask)
        save(skin_dir/f"{name}_mask.png",mask)
        save(skin_dir/f"{name}_sonuc.bmp",result)
        count=cv2.countNonZero(mask)
        print(f"{name} ten adayi: {count} piksel (%{100*count/mask.size:.2f})")
        skin_images.append(result)
    show_grid(skin_images,["RGB ten","HSV ten","YCbCr ten"])
    camera_rows=[]
    camera_status="Atlandi"
    if input("Kamera testini yap? (e/h): ").strip().lower()=="e":
        handle=display(Image(data=cv2.imencode(".jpg",cv2.resize(color,(320,320)))[1].tobytes()),display_id=True)
        def preview(frame):
            ok,jpg=cv2.imencode(".jpg",frame)
            if ok:
                handle.update(Image(data=jpg.tobytes()))
        frames=browser_frames(30)
        try:
            print("Kamera izni verin ve elinizi hareket ettirin.")
            camera_rows=process_frames(frames,output/"kamera",preview)
            camera_status="Tamamlandi" if camera_rows else "Kare alinamadi"
        except Exception as e:
            camera_status="Basarisiz: "+type(e).__name__
            print(camera_status,str(e))
        finally:
            frames.close()
    print("Kamera durumu:",camera_status)
    print("Islenen kamera karesi:",len(camera_rows))
    print("Hareketli ROI bulunan kare:",sum(r[2]>0 for r in camera_rows))
    print("Trafik verisi: 1 = Kaggle veri setini indir, 2 = ZIP veya resimleri yukle, 3 = atla")
    choice=input("Secim: ").strip()
    sources=[]
    if choice=="1":
        try:
            import kagglehub
            path=kagglehub.dataset_download(DATASET)
            sources=dataset_sources(path)
        except Exception as e:
            print("Kaggle indirme basarisiz:",type(e).__name__,str(e))
            choice="2"
    if choice=="2":
        traffic_input=base/"traffic_input"
        traffic_input.mkdir()
        for idx,(name,data) in enumerate(files.upload().items()):
            target=traffic_input/f"{idx:04d}_{Path(name).name}"
            target.write_bytes(data)
            sources.extend(dataset_sources(target))
    traffic_rows=[]
    if sources:
        limit=int(input(f"{len(sources)} goruntu bulundu. Kac tanesi test edilsin? (bos=200, 0=tumu): ").strip() or "200")
        traffic_rows,examples=traffic_experiment(sources,output/"trafik",max(0,limit))
        show_grid(examples,["Trafik levhasi adayi"]*len(examples))
        print("Islenen trafik goruntusu:",len(traffic_rows))
        print("Aday cember:",sum(row[2] for row in traffic_rows))
    else:
        print("Trafik verisi bulunamadi veya test atlandi.")
    archive=shutil.make_archive(str(base/"renkli_goruntuler_sonuclari"),"zip",output)
    print("Sonuclar:",archive)
    files.download(archive)