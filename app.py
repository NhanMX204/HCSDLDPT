import os
import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from pathlib import Path
import time
from mysql_manager import SimpleMySQLManager
from feature_extraction import extract_feature_vector_simple
from segment import remove_bg_and_crop_advanced, resize_keep_ratio_and_center

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg', 'gif', 'webp'}

# Tạo thư mục upload nếu chưa có
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('static/uploads', exist_ok=True)

# Kết nối MySQL
db = SimpleMySQLManager(
    host='localhost',
    user='root',
    password='0504',
    database='features'
)

def allowed_file(filename):
    """Kiểm tra định dạng file cho phép"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def cosine_similarity(vec1, vec2, color_w=1.0, shape_w=1.0, texture_w=1.0):
    """
    Tính cosine similarity giữa hai vector 543 chiều,
    có phân quyền cho từng nhóm đặc trưng.
    Cấu trúc: 512 (màu) + 26 (kết cấu) + 5 (hình dạng)
    """
    try:
        # Đảm bảo độ dài bằng nhau (cắt nếu cần)
        if len(vec1) != len(vec2):
            min_len = min(len(vec1), len(vec2))
            vec1 = vec1[:min_len]
            vec2 = vec2[:min_len]

        # Áp dụng trọng số nếu vector đủ dài (>=543)
        if len(vec1) >= 543:
            # Tách các thành phần
            c1 = vec1[:512] * color_w
            t1 = vec1[512:538] * texture_w
            s1 = vec1[538:543] * shape_w

            c2 = vec2[:512] * color_w
            t2 = vec2[512:538] * texture_w
            s2 = vec2[538:543] * shape_w

            # Ghép lại
            v1 = np.concatenate([c1, t1, s1])
            v2 = np.concatenate([c2, t2, s2])
        else:
            # Fallback: nhân toàn bộ với trung bình trọng số
            avg_w = (color_w + shape_w + texture_w) / 3.0
            v1 = vec1 * avg_w
            v2 = vec2 * avg_w

        # Tính cosine similarity
        dot = np.dot(v1, v2)
        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        similarity = dot / (norm1 * norm2)
        # Giới hạn trong [0,1] (do đã chuẩn hóa vector nên không âm)
        return float(np.clip(similarity, 0.0, 1.0))

    except Exception as e:
        print(f"[ERROR] cosine_similarity: {e}")
        return 0.0

def search_similar_images(query_features, top_k=5, color_w=1.0, shape_w=1.0, texture_w=1.0):
    """Tìm top_k ảnh giống nhất từ database"""
    all_features = db.get_all_features()
    if not all_features:
        return []

    results = []
    for item in all_features:
        sim = cosine_similarity(query_features, item['feature_vector'],
                                color_w, shape_w, texture_w)
        results.append({
            'filename': item['filename'],
            'similarity': sim,
            'similarity_percent': round(sim * 100, 2)
        })

    # Sắp xếp giảm dần theo độ tương tự
    results.sort(key=lambda x: x['similarity'], reverse=True)
    return results[:top_k]

# ------------------ ROUTES ------------------

@app.route('/')
def index():
    """Trang chủ"""
    total = db.count_images()
    # Lấy một mẫu để biết số chiều (cho hiển thị)
    sample = db.get_all_features(limit=1)
    feature_dim = len(sample[0]['feature_vector']) if sample else 543
    return render_template('index.html', total_images=total, feature_dim=feature_dim)

@app.route('/search', methods=['POST'])
def search():
    """Xử lý upload ảnh và tìm kiếm"""
    if 'file' not in request.files:
        return jsonify({'error': 'Không có file nào được upload'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Chưa chọn file'}), 400

    if not allowed_file(file.filename):
        return jsonify({'error': 'Định dạng file không được hỗ trợ'}), 400

    try:
        # Lấy trọng số từ form (mặc định 1.0)
        color_w = float(request.form.get('color_weight', 1.0))
        shape_w = float(request.form.get('shape_weight', 1.0))
        texture_w = float(request.form.get('texture_weight', 1.0))

        # Lưu file tạm
        filename = secure_filename(file.filename)
        temp_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(temp_path)

        # Đọc và xử lý ảnh
        img = cv2.imread(temp_path)
        if img is None:
            return jsonify({'error': 'Không thể đọc file ảnh'}), 400

        # Tiền xử lý ảnh giống như lúc nạp vào CSDL
        # 1. Resize vừa phải để tăng tốc GrabCut
        scale_factor = 800 / max(img.shape[:2])
        if scale_factor < 1:
            new_w = int(img.shape[1] * scale_factor)
            new_h = int(img.shape[0] * scale_factor)
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        
        # 2. Cắt nền
        cropped_img = remove_bg_and_crop_advanced(img)
        
        # 3. Resize chuẩn 224x224 có đệm đen
        img_processed = resize_keep_ratio_and_center(cropped_img, 224)
        
        # Trích xuất đặc trưng
        query_features = extract_feature_vector_simple(img_processed)

        # Tìm kiếm
        start_time = time.time()
        results = search_similar_images(query_features, top_k=5,
                                        color_w=color_w, shape_w=shape_w, texture_w=texture_w)
        search_time_ms = round((time.time() - start_time) * 1000, 2)

        # Trả về kết quả
        return jsonify({
            'success': True,
            'query_url': f'/static/uploads/{filename}',
            'results': results,
            'search_time': search_time_ms,
            'total_images': db.count_images(),
            'weights_used': {
                'color': color_w,
                'shape': shape_w,
                'texture': texture_w
            }
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Lỗi xử lý: {str(e)}'}), 500

@app.route('/images/<filename>')
def get_image(filename):
    """
    Phục vụ ảnh từ thư mục 'all_images' (ảnh gốc).
    Tự động loại bỏ hậu tố '_processed' nếu có trong tên file.
    """
    # Nếu tên file có dạng ..._processed thì cắt bỏ phần này
    base_name = filename
    if '_processed' in filename:
        # Ví dụ: img_01_processed.jpg -> img_01.jpg
        base_name = filename.replace('_processed', '')
    
    # Thư mục chứa ảnh gốc
    images_dir = Path('all_images')
    target = images_dir / base_name

    if not target.exists():
        # Thử tìm với các đuôi mở rộng phổ biến
        stem = target.stem
        for ext in ['.jpg', '.jpeg', '.png', '.gif', '.webp']:
            test_path = images_dir / (stem + ext)
            if test_path.exists():
                return send_from_directory('all_images', test_path.name)
        # Không tìm thấy
        return jsonify({'error': 'Image not found'}), 404

    return send_from_directory('all_images', base_name)

@app.route('/stats')
def get_stats():
    """Trả về thống kê cơ sở dữ liệu"""
    total = db.count_images()
    # Lấy một mẫu để biết số chiều
    sample = db.get_all_features(limit=1)
    feature_dim = len(sample[0]['feature_vector']) if sample else 0
    return jsonify({
        'total_images': total,
        'feature_dimension': feature_dim,
        'database': 'features',
        'status': 'connected' if db.connection else 'disconnected'
    })

@app.route('/about')
def about():
    """Trang giới thiệu"""
    return render_template('about.html')

# ------------------ ERROR HANDLERS ------------------
@app.errorhandler(413)
def too_large(e):
    return jsonify({'error': 'File quá lớn (tối đa 16MB)'}), 413

@app.errorhandler(404)
def not_found(e):
    return jsonify({'error': 'Không tìm thấy tài nguyên'}), 404

# ------------------ MAIN ------------------
if __name__ == '__main__':
    print("="*60)
    print("🌸 FLOWER IMAGE SEARCH ENGINE - 543 FEATURES")
    print("="*60)
    print(f"📊 Tổng số ảnh trong database: {db.count_images()}")
    print(f"🌐 Truy cập: http://localhost:5000")
    print("="*60)
    app.run(debug=True, port=5000)