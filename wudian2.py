import os
import cv2
import numpy as np
import time
from paddleocr import PaddleOCR

# ---------- OCR 初始化 ----------
ocr = PaddleOCR(
    use_angle_cls=True,
    lang='ch',
    det_model_dir='ppocrv3/ch_PP-OCRv3_det_infer',
    rec_model_dir='ppocrv3/ch_PP-OCRv3_rec_infer',
    cls_model_dir='ppocrv3/ch_ppocr_mobile_v2.0_cls_infer'
)

# ---------- 参数配置 ----------
params = {
    "min_area": 200,     # 最小面积，过滤噪点
    "min_length": 1,    # 发丝最小长度
    "max_width": 100,     # 发丝最大宽度
    "thresh_val": 52     # 二值化阈值
}

# ---------- 工具函数 ----------
def resize_to_screen(image, max_width=1200, max_height=800):
    h, w = image.shape[:2]
    scale = min(max_width / w, max_height / h)
    return cv2.resize(image, (int(w * scale), int(h * scale)))

def align_image(img, ref_img):
    gray1 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(1000)
    kp1, des1 = orb.detectAndCompute(gray1, None)
    kp2, des2 = orb.detectAndCompute(gray2, None)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = matcher.match(des1, des2)
    if len(matches) < 4:
        return img
    matches = sorted(matches, key=lambda x: x.distance)[:50]
    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])
    H, _ = cv2.findHomography(pts1, pts2, cv2.RANSAC, 5.0)
    if H is None:
        return img
    aligned = cv2.warpPerspective(img, H, (ref_img.shape[1], ref_img.shape[0]))
    return aligned

def detect_differences(ref_roi, test_roi, full_img, roi_xywh,
                       min_area=200, min_length=25, max_width=12, thresh_val=50):
    """
    发丝检测函数
    min_area   : 最小面积
    min_length : 发丝最小长度（像素）
    max_width  : 发丝最大宽度（像素）
    thresh_val : 差异二值化阈值
    """
    x_offset, y_offset, _, _ = roi_xywh
    diff = cv2.absdiff(ref_roi, test_roi)
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, thresh_val, 255, cv2.THRESH_BINARY)

    kernel = np.ones((5, 5), np.uint8)
    thresh = cv2.dilate(thresh, kernel, iterations=2)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(gray)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        length = max(w, h)
        width = min(w, h)

        # ---- 发丝长宽限制 ----
        if length < min_length:   # 太短
            continue
        if width > max_width:     # 太粗
            continue

        # 红色框标注发丝
        cv2.rectangle(full_img, (x + x_offset, y + y_offset),
                      (x + w + x_offset, y + h + y_offset), (0, 0, 255), 2)
        cv2.rectangle(mask, (x, y), (x + w, y + h), 255, -1)

    return full_img, mask

def get_next_exp_dir(base_dir):
    i = 1
    while os.path.exists(os.path.join(base_dir, str(i))):
        i += 1
    exp_dir = os.path.join(base_dir, str(i))
    os.makedirs(os.path.join(exp_dir, 'A'), exist_ok=True)
    os.makedirs(os.path.join(exp_dir, 'B'), exist_ok=True)
    return exp_dir

def process_images(standard_img_path, sample_dir, output_base_dir):
    std_img = cv2.imread(standard_img_path)
    std_img = resize_to_screen(std_img)

    # 选择检测 ROI
    roi = cv2.selectROI("选择检测ROI区域", std_img, False)
    cv2.destroyAllWindows()
    x, y, w, h = roi
    ref_roi = std_img[y:y+h, x:x+w].copy()

    masked_std_roi = ref_roi.copy()  # 不做任何手动文字掩盖

    # 创建输出目录
    exp_dir = get_next_exp_dir(output_base_dir)
    dir_A = os.path.join(exp_dir, 'A')
    dir_B = os.path.join(exp_dir, 'B')

    total_time = 0
    count = 0

    for fname in os.listdir(sample_dir):
        if not fname.lower().endswith(('.jpg', '.png', '.jpeg')):
            continue

        count += 1
        start = time.time()

        sample_path = os.path.join(sample_dir, fname)
        sample_img = cv2.imread(sample_path)
        sample_img = resize_to_screen(sample_img)

        aligned_sample = align_image(sample_img, std_img)
        aligned_roi = aligned_sample[y:y+h, x:x+w]

        detect_img, mask = detect_differences(
            masked_std_roi, aligned_roi, aligned_sample, (x, y, w, h),
            min_area=params["min_area"],
            min_length=params["min_length"],
            max_width=params["max_width"],
            thresh_val=params["thresh_val"]
        )

        basename = os.path.splitext(fname)[0]
        cv2.imwrite(os.path.join(dir_A, f"{basename}_mask.png"), mask)
        cv2.imwrite(os.path.join(dir_B, f"{basename}_detect.png"), detect_img)

        elapsed = time.time() - start
        total_time += elapsed
        print(f"处理完成: {fname} 用时: {elapsed:.2f} 秒")

    print(f"\n共处理 {count} 张图片")
    print(f"总检测时间: {total_time:.2f} 秒")
    print(f"平均每张检测时间: {(total_time / count):.2f} 秒" if count > 0 else "平均时间不可计算")
    print(f"\n所有图片处理完毕，结果保存在: {exp_dir}")

# ---------- 主程序 ----------
if __name__ == '__main__':
    duibi_path = "dataset/kk/wusun/100B.jpg"       # 标准图
    yangben_dir = "dataset/kk/wusun/yangben4"      # 样本图文件夹
    output_dir = "dataset/kk/wusun/data"           # 输出结果文件夹
    process_images(duibi_path, yangben_dir, output_dir)
