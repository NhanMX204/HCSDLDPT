# feature_extraction.py - thêm vào đầu file
import cv2
import numpy as np
from skimage.feature import local_binary_pattern
import warnings
warnings.filterwarnings('ignore')

def extract_feature_vector_simple(image):
    """
    Phiên bản SIMPLE với debug
    """
    try:
        # Debug: in kích thước ảnh đầu vào
        print(f"[DEBUG] Input image shape: {image.shape}")
        
        # Đảm bảo ảnh đã được resize
        if image.shape[0] != 224 or image.shape[1] != 224:
            image = cv2.resize(image, (224, 224))
        
        # Tạo mask loại bỏ nền đen (với threshold = 5 để lọc đen mờ)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 5, 255, cv2.THRESH_BINARY)
        
        # Erode mask nhẹ để loại bỏ viền nhiễu (fringe noise) còn sót lại do GrabCut
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.erode(mask, kernel, iterations=1)
        
        # 1. Màu sắc: HSV histogram (512 features) - CHỈ TÍNH TRÊN VÙNG HOA (mask)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], mask, [8, 8, 8], [0, 180, 0, 256, 0, 256])
        cv2.normalize(hist, hist, norm_type=cv2.NORM_L2)
        color_feat = hist.flatten()  # 512
        
        # 2. Kết cấu: LBP (26 features) - CHỈ TÍNH TRÊN VÙNG HOA
        lbp = local_binary_pattern(gray, 24, 3, method='uniform')
        valid_lbp = lbp[mask == 255] # Lọc lấy vùng hoa
        texture_feat, _ = np.histogram(valid_lbp, bins=np.arange(0, 27))
        texture_feat = texture_feat.astype('float32')
        # Chuẩn hóa L2 thay vì L1 để đồng nhất với công thức Cosine Similarity
        cv2.normalize(texture_feat, texture_feat, norm_type=cv2.NORM_L2)
        texture_feat = texture_feat.flatten()
        
        # 3. Hình dạng cơ bản (5 features) - TỐI ƯU HÓA TOÁN HỌC BẤT BIẾN
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            cnt = max(contours, key=cv2.contourArea)
            area = float(cv2.contourArea(cnt))
            perimeter = float(cv2.arcLength(cnt, True))
            x, y, w, h = cv2.boundingRect(cnt)
            
            # Tính toán 5 đặc trưng hình học TỐI ƯU (Bất biến với phép xoay & co giãn)
            circularity = (4 * np.pi * area) / (perimeter * perimeter) if perimeter > 0 else 0
            extent = area / float(w * h) if (w * h) > 0 else 0
            aspect_ratio = min(w, h) / float(max(w, h)) if max(w, h) > 0 else 0
            
            hull = cv2.convexHull(cnt)
            hull_area = float(cv2.contourArea(hull))
            solidity = area / hull_area if hull_area > 0 else 0
            
            hull_perimeter = float(cv2.arcLength(hull, True))
            convexity = hull_perimeter / perimeter if perimeter > 0 else 0
            
            shape_feat = np.array([circularity, extent, aspect_ratio, solidity, convexity], dtype=np.float32)
        else:
            shape_feat = np.zeros(5, dtype=np.float32)
        
        # Ghép tất cả
        feature_vector = np.concatenate([color_feat, texture_feat, shape_feat])
        
        # Chuẩn hóa về unit vector (để cosine similarity có ý nghĩa)
        norm = np.linalg.norm(feature_vector)
        if norm > 0:
            feature_vector = feature_vector / norm
        
        # Debug: in ra một vài giá trị
        print(f"[DEBUG] Feature vector shape: {feature_vector.shape}")
        print(f"[DEBUG] First 5 values: {feature_vector[:5]}")
        print(f"[DEBUG] Norm: {np.linalg.norm(feature_vector)}")
        
        return feature_vector.astype(np.float32)
    
    except Exception as e:
        print(f"[ERROR] extract_feature_vector_simple: {e}")
        import traceback
        traceback.print_exc()
        # Trả về vector ngẫu nhiên để tránh lỗi (thay vì zero)
        return np.random.randn(543).astype(np.float32)