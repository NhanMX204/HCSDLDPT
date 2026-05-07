import os
import cv2
import numpy as np
from tqdm import tqdm

# =========================
# CONFIG
# =========================
INPUT_FOLDER = "all_images"
OUTPUT_FOLDER = "processed_pictures"
IMAGE_SIZE = 224

def resize_keep_ratio_and_center(image, size, background_color=(0, 0, 0)):
    """Resize giữ tỷ lệ, đặt vào khung vuông màu đen"""
    h, w = image.shape[:2]
    scale = size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    resized_img = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
    square_img = np.full((size, size, 3), background_color, dtype=np.uint8)
    y_offset = (size - new_h) // 2
    x_offset = (size - new_w) // 2
    square_img[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized_img
    return square_img

def remove_bg_and_crop_advanced(img):
    """
    Tách nền nâng cao với nhiều phương pháp kết hợp
    """
    original = img.copy()
    h, w = img.shape[:2]
    
    # === PHƯƠNG PHÁP 1: GrabCut (tốt nhất nhưng chậm hơn) ===  
    mask = np.zeros(img.shape[:2], np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    
    # Xác định vùng chứa vật thể (giả định vật thể nằm ở trung tâm)
    rect = (int(w*0.1), int(h*0.1), int(w*0.8), int(h*0.8))
    
    # Áp dụng GrabCut
    cv2.grabCut(img, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
    
    # Tạo mask nhị phân (0=chắc chắn nền, 2=có thể nền -> chuyển thành nền)
    mask2 = np.where((mask == cv2.GC_BGD) | (mask == cv2.GC_PR_BGD), 0, 1).astype('uint8')
    
    # === HẬU XỬ LÝ MASK ===
    # 1. Làm mượt viền
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask2 = cv2.morphologyEx(mask2, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask2 = cv2.morphologyEx(mask2, cv2.MORPH_OPEN, kernel, iterations=1)
    
    # 2. Chỉ giữ contour lớn nhất (loại bỏ nhiễu)
    contours, _ = cv2.findContours(mask2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        mask2 = np.zeros_like(mask2)
        cv2.drawContours(mask2, [largest_contour], -1, 1, thickness=cv2.FILLED)
    
    # Áp dụng mask
    result = cv2.bitwise_and(img, img, mask=mask2)
    
    # Tìm bounding box của vật thể (mở rộng thêm 5% để tránh cắt mất viền)
    coords = np.argwhere(mask2 == 1)
    if len(coords) > 0:
        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)
        
        # Mở rộng bounding box thêm 5%
        pad_y = int((y_max - y_min) * 0.05)
        pad_x = int((x_max - x_min) * 0.05)
        
        y_min = max(0, y_min - pad_y)
        y_max = min(h, y_max + pad_y)
        x_min = max(0, x_min - pad_x)
        x_max = min(w, x_max + pad_x)
        
        result = result[y_min:y_max, x_min:x_max]
    
    return result

def process_folder(input_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)
    
    image_files = [f for f in os.listdir(input_folder)
                   if f.lower().endswith((".jpg", ".png", ".jpeg", ".webp"))]
    
    print(f"Bắt đầu tiền xử lý {len(image_files)} ảnh (GrabCut nâng cao)...")
    
    for file in tqdm(image_files):
        input_path = os.path.join(input_folder, file)
        output_filename = os.path.splitext(file)[0] + "_processed.jpg"
        output_path = os.path.join(output_folder, output_filename)
        
        img = cv2.imread(input_path)
        if img is None:
            print(f"Lỗi: Không thể đọc file {input_path}")
            continue
        
        # Resize về kích thước vừa phải để tăng tốc GrabCut
        scale_factor = 800 / max(img.shape[:2])
        if scale_factor < 1:
            new_w = int(img.shape[1] * scale_factor)
            new_h = int(img.shape[0] * scale_factor)
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        
        # Xóa nền và cắt
        cropped_img = remove_bg_and_crop_advanced(img)
        
        # Resize chuẩn
        final_img = resize_keep_ratio_and_center(cropped_img, IMAGE_SIZE)
        
        cv2.imwrite(output_path, final_img)

if __name__ == "__main__":
    process_folder(INPUT_FOLDER, OUTPUT_FOLDER)
    print("Hoàn tất!")