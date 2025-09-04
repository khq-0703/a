import os
import cv2
import numpy as np
import time
from paddleocr import PaddleOCR

ocr = PaddleOCR(
    use_angle_cls=True,
    lang='ch',
    det_model_dir='ppocrv3/ch_PP-OCRv3_det_infer',
    rec_model_dir='ppocrv3/ch_PP-OCRv3_rec_infer',
    cls_model_dir='ppocrv3/ch_ppocr_mobile_v2.0_cls_infer'
)

manual_boxes = []  # 手动掩盖区域


# -----------------------------
# 鼠标框选（手动掩盖区域）
# -----------------------------
def draw_rectangle(event, x, y, flags, param):
    global manual_boxes, ix, iy, drawing
    if event == cv2.EVENT_LBUTTONDOWN:
        ix, iy = x, y
        drawing = True
    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        img_copy = param.copy()
        cv2.rectangle(img_copy, (ix, iy), (x, y), (0, 255, 0), 2)
        cv2.imshow("手动框选区域", img_copy)
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        manual_boxes.append((ix, iy, x, y))
        cv2.rectangle(param, (ix, iy), (x, y), (0, 255, 0), 2)
        cv2.imshow("手动框选区域", param)


def resize_to_screen(image, max_width=1200, max_height=800):
    h, w = image.shape[:2]
    scale = min(max_width / w, max_height / h)
    return cv2.resize(image, (int(w * scale), int(h * scale)))


# -----------------------------
# OCR 掩盖
# -----------------------------
def mask_ocr_regions(img, ocr_result):
    for line in ocr_result:
        box_points = line[0]
        if isinstance(box_points, list) and all(isinstance(pt, (list, tuple)) and len(pt) == 2 for pt in box_points):
            box = np.array(box_points).astype(np.int32)
            cv2.fillPoly(img, [box], (255, 255, 255))
    return img


# -----------------------------
# 图像配准
# -----------------------------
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


# -----------------------------
# 差异检测（手动区域 + 非手动区域）
# -----------------------------
def detect_differences(ref_roi, test_roi, full_img, roi_xywh, manual_boxes=None):
    x_offset, y_offset, _, _ = roi_xywh
    kernel = np.ones((3,3), np.uint8)

    gray_diff = cv2.absdiff(ref_roi, test_roi)
    gray_diff_gray = cv2.cvtColor(gray_diff, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray_diff_gray, 70, 255, cv2.THRESH_BINARY)
    thresh = cv2.dilate(thresh, kernel, iterations=2)

    # 全局红框（非手动区域差异）
    mask_global = np.zeros_like(gray_diff_gray)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 10:  # 过滤噪点
            x, y, w, h = cv2.boundingRect(cnt)
            # 检查是否在手动框内
            inside_manual = False
            if manual_boxes:
                for (mx1, my1, mx2, my2) in manual_boxes:
                    if (x + x_offset >= min(mx1, mx2) and x + w + x_offset <= max(mx1, mx2) and
                        y + y_offset >= min(my1, my2) and y + h + y_offset <= max(my1, my2)):
                        inside_manual = True
                        break
            if not inside_manual:
                cv2.rectangle(full_img, (x + x_offset, y + y_offset),
                              (x + x_offset + w, y + y_offset + h), (0, 0, 255), 2)
                cv2.rectangle(mask_global, (x, y), (x + w, y + h), 255, -1)

    # 手动框选区域黄色框
    mask_manual = np.zeros_like(gray_diff_gray)
    if manual_boxes:
        for (x1, y1, x2, y2) in manual_boxes:
            x1, x2 = sorted([x1, x2])
            y1, y2 = sorted([y1, y2])
            roi_x1 = max(0, x1 - x_offset)
            roi_y1 = max(0, y1 - y_offset)
            roi_x2 = min(test_roi.shape[1], x2 - x_offset)
            roi_y2 = min(test_roi.shape[0], y2 - y_offset)

            if roi_x2 > roi_x1 and roi_y2 > roi_y1:
                ref_sub = ref_roi[roi_y1:roi_y2, roi_x1:roi_x2]
                test_sub = test_roi[roi_y1:roi_y2, roi_x1:roi_x2]
                sub_diff = cv2.absdiff(ref_sub, test_sub)
                sub_gray = cv2.cvtColor(sub_diff, cv2.COLOR_BGR2GRAY)
                _, sub_thresh = cv2.threshold(sub_gray, 155, 255, cv2.THRESH_BINARY)
                sub_thresh = cv2.dilate(sub_thresh, kernel, iterations=1)

                contours, _ = cv2.findContours(sub_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for cnt in contours:
                    area = cv2.contourArea(cnt)
                    if area >2:
                        sx, sy, sw, sh = cv2.boundingRect(cnt)
                        cv2.rectangle(full_img, (x_offset + roi_x1 + sx, y_offset + roi_y1 + sy),
                                      (x_offset + roi_x1 + sx + sw, y_offset + roi_y1 + sy + sh), (0, 255, 255), 2)
                        cv2.rectangle(mask_manual, (roi_x1 + sx, roi_y1 + sy),
                                      (roi_x1 + sx + sw, roi_y1 + sy + sh), 255, -1)

    mask_total = cv2.bitwise_or(mask_global, mask_manual)
    return full_img, mask_total


# -----------------------------
# 自动创建输出目录
# -----------------------------
def get_next_exp_dir(base_dir):
    i = 1
    while os.path.exists(os.path.join(base_dir, str(i))):
        i += 1
    exp_dir = os.path.join(base_dir, str(i))
    os.makedirs(os.path.join(exp_dir, 'A'), exist_ok=True)
    os.makedirs(os.path.join(exp_dir, 'B'), exist_ok=True)
    return exp_dir


# -----------------------------
# 主流程
# -----------------------------
def process_images(standard_img_path, sample_dir, output_base_dir):
    global manual_boxes, drawing, ix, iy
    std_img = cv2.imread(standard_img_path)
    std_img = resize_to_screen(std_img)

    roi = cv2.selectROI("选择检测ROI区域", std_img, False)
    cv2.destroyAllWindows()
    x, y, w, h = roi
    ref_roi = std_img[y:y+h, x:x+w].copy()

    ocr_result_std = ocr.ocr(std_img, cls=True)

    manual_boxes = []
    drawing = False
    ix, iy = -1, -1
    cv2.imshow("手动框选区域", std_img.copy())
    cv2.setMouseCallback("手动框选区域", draw_rectangle, std_img.copy())
    print("请用鼠标框选区域，按 'q' 完成")
    while True:
        key = cv2.waitKey(1)
        if key & 0xFF == ord('q'):
            break
    cv2.destroyAllWindows()

    masked_std = mask_ocr_regions(std_img.copy(), ocr_result_std)
    masked_std_roi = masked_std[y:y+h, x:x+w]

    exp_dir = get_next_exp_dir(output_base_dir)
    dir_A = os.path.join(exp_dir, 'A')
    dir_B = os.path.join(exp_dir, 'B')

    total_time = 0
    count = 0

    for fname in os.listdir(sample_dir):
        if not fname.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp')):
            continue
        sample_path = os.path.join(sample_dir, fname)
        sample_img = cv2.imread(sample_path)
        sample_img = resize_to_screen(sample_img)

        start_time = time.time()

        ocr_result_sample = ocr.ocr(sample_img, cls=True)
        aligned_sample = align_image(sample_img, std_img)
        masked_sample = mask_ocr_regions(aligned_sample.copy(), ocr_result_sample)
        aligned_roi = masked_sample[y:y+h, x:x+w]

        detect_img, mask = detect_differences(masked_std_roi, aligned_roi, aligned_sample, (x, y, w, h), manual_boxes)

        end_time = time.time()
        elapsed = end_time - start_time
        total_time += elapsed
        count += 1

        basename = os.path.splitext(fname)[0]
        cv2.imwrite(os.path.join(dir_A, f"{basename}_mask.png"), mask)
        cv2.imwrite(os.path.join(dir_B, f"{basename}_detect.png"), detect_img)

        print(f"处理完成: {fname}，耗时: {elapsed:.2f} 秒")

    print(f"\n所有图片处理完毕，结果保存在: {exp_dir}")
    print(f"总耗时: {total_time:.2f} 秒，平均每张图片耗时: {total_time/count:.2f} 秒")


if __name__ == '__main__':
    duibi_path = "dataset/kk/wusun/100.bmp"
    yangben_dir = "dataset/kk/wusun/yangben3"
    output_dir = "dataset/kk/wusun/data"
    process_images(duibi_path, yangben_dir, output_dir)