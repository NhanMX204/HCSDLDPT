# file: extract_to_mysql_simple.py
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import time
import csv
from datetime import datetime
from mysql_manager import SimpleMySQLManager
from feature_extraction import extract_feature_vector_simple

def save_features_to_csv(features_data, csv_path):
    """Lưu feature vectors vào file CSV"""
    if not features_data:
        return
    
    # Xác định số chiều của feature vector
    feature_dim = len(features_data[0]['feature_vector'])
    
    # Tạo header
    header = ['filename', 'timestamp'] + [f'feature_{i}' for i in range(feature_dim)]
    
    with open(csv_path, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(header)
        
        for item in features_data:
            row = [item['filename'], item['timestamp']] + item['feature_vector'].tolist()
            writer.writerow(row)
    
    print(f"   ✅ Đã lưu CSV: {csv_path}")

def main():
    print("="*60)
    print(" TRÍCH XUẤT FEATURES CHO ẢNH HOA VÀ LƯU VÀO MYSQL")
    print("="*60)
    
    # ==================== CẤU HÌNH ====================
    # Chọn chế độ trích xuất
    print("\n🔧 CHỌN CHẾ ĐỘ TRÍCH XUẤT:")
    print("   1. Đơn giản (Simple) - Nhanh, ~543 features")
    print("   2. Đầy đủ (Full) - Chậm hơn, ~6000 features, độ chính xác cao")
    mode_choice = input("Lựa chọn (1/2): ").strip()
    
    use_simple_mode = (mode_choice == '1')
    
    if use_simple_mode:
        print("✅ Sử dụng chế độ SIMPLE (khuyến nghị cho dataset nhỏ)")
        extract_func = extract_feature_vector_simple
    else:
        print("✅ Chế độ FULL đang bảo trì, tự động dùng chế độ SIMPLE.")
        extract_func = extract_feature_vector_simple
    
    # Hỏi có lưu CSV không
    save_csv = input("\n💾 Có muốn lưu feature vectors vào file CSV? (y/n): ").lower() == 'y'
    
    # ==================== KẾT NỐI MySQL ====================
    db = SimpleMySQLManager(
        host='localhost',
        user='root',
        password='0504',
        database='features'
    )
    
    # Tạo bảng nếu chưa có (cập nhật cấu trúc cho feature vector mới)
    db.create_table_if_not_exists()
    
    # ==================== ĐỌC ẢNH ====================
    # Có thể chọn giữa ảnh gốc hoặc ảnh đã xử lý
    print("\n📁 CHỌN THƯ MỤC ẢNH:")
    print("   1. Ảnh gốc (pictures/)")
    print("   2. Ảnh đã tiền xử lý (processed_pictures/)")
    folder_choice = input("Lựa chọn (1/2): ").strip()
    
    if folder_choice == '2':
        image_dir = Path("processed_pictures")
        already_resized = True  # Ảnh đã được resize sẵn
    else:
        image_dir = Path("pictures")
        already_resized = False  # Ảnh gốc cần resize
    
    if not image_dir.exists():
        print(f"❌ Không tìm thấy thư mục: {image_dir}")
        return
    
    # Lấy danh sách ảnh
    image_files = list(image_dir.glob("*.jpg")) + \
                  list(image_dir.glob("*.jpeg")) + \
                  list(image_dir.glob("*.png")) + \
                  list(image_dir.glob("*.webp"))
    
    print(f"📁 Tìm thấy {len(image_files)} ảnh trong {image_dir}")
    
    if already_resized:
        print("   ℹ️ Ảnh đã được resize sẵn (không resize lại)")
    else:
        print("   ℹ️ Ảnh sẽ được resize về 224x224 khi xử lý")
    
    # ==================== XỬ LÝ DB CŨ ====================
    existing_count = db.count_images()
    print(f"📊 Vector đã có trong DB: {existing_count}")
    
    if existing_count > 0:
        choice = input(f"\n⚠️ Đã có {existing_count} vector. Xóa hết và chạy lại? (y/n): ")
        if choice.lower() == 'y':
            db.clear_all()
            print("   ✅ Đã xóa dữ liệu cũ")
        else:
            print("   ℹ️ Giữ nguyên dữ liệu cũ, chỉ thêm mới")
    
    # ==================== TRÍCH XUẤT FEATURES ====================
    print("\n🚀 Bắt đầu trích xuất features...")
    
    processed = 0
    errors = 0
    skipped = 0
    features_for_csv = [] if save_csv else None
    
    start_time = time.time()
    
    for img_path in tqdm(image_files, desc="Đang xử lý"):
        try:
            # Kiểm tra xem ảnh đã có trong DB chưa (nếu không xóa cũ)
            if existing_count > 0 and choice.lower() != 'y':
                existing = db.get_feature_by_filename(img_path.name)
                if existing:
                    skipped += 1
                    continue
            
            # Đọc ảnh
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"\n⚠️ Không đọc được: {img_path.name}")
                errors += 1
                continue
            
            # Resize nếu cần (chỉ resize 1 lần)
            if already_resized:
                # Ảnh đã được resize từ bước tiền xử lý
                img_processed = img
            else:
                # Resize ảnh gốc về 224x224
                img_processed = cv2.resize(img, (224, 224))
            
            # Trích xuất feature vector
            feature_vector = extract_func(img_processed)
            
            # Kiểm tra kích thước feature vector
            if len(feature_vector) == 0:
                print(f"\n⚠️ Feature vector rỗng: {img_path.name}")
                errors += 1
                continue
            
            # Lưu vào MySQL
            db.insert_feature(
                filename=img_path.name,
                feature_vector=feature_vector
            )
            
            # Lưu để export CSV (nếu cần)
            if save_csv:
                features_for_csv.append({
                    'filename': img_path.name,
                    'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    'feature_vector': feature_vector
                })
            
            processed += 1
            
            # In thông tin chi tiết cho 5 ảnh đầu
            if processed <= 5:
                print(f"\n   📸 {img_path.name}: feature dim = {len(feature_vector)}")
                print(f"      First 5 values: {feature_vector[:5]}")
            
        except Exception as e:
            print(f"\n❌ Lỗi xử lý {img_path.name}: {e}")
            errors += 1
    
    # ==================== KẾT QUẢ ====================
    end_time = time.time()
    total_time = end_time - start_time
    
    print("\n" + "="*60)
    print("📊 KẾT QUẢ TRÍCH XUẤT")
    print("="*60)
    print(f"✅ Xử lý thành công: {processed} ảnh")
    print(f"⏭️ Đã có trong DB (bỏ qua): {skipped} ảnh")
    print(f"❌ Lỗi: {errors} ảnh")
    print(f"⏱️ Thời gian: {total_time:.2f} giây")
    print(f"⚡ Tốc độ: {processed / total_time:.2f} ảnh/giây")
    
    # ==================== LƯU CSV ====================
    if save_csv and features_for_csv:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        mode_name = "simple" if use_simple_mode else "full"
        csv_path = f"features_export_{mode_name}_{timestamp}.csv"
        save_features_to_csv(features_for_csv, csv_path)
    
    # ==================== THỐNG KÊ DB ====================
    final_count = db.count_images()
    print(f"\n📊 Tổng số vector trong DB: {final_count}")
    
    # Hiển thị thông tin chi tiết về feature vectors trong DB
    if final_count > 0:
        print("\n📋 Thông tin chi tiết:")
        all_features = db.get_all_features(limit=5)
        for i, feat in enumerate(all_features[:5]):
            feature_dim = len(feat['feature_vector'])
            feature_min = np.min(feat['feature_vector'])
            feature_max = np.max(feat['feature_vector'])
            feature_mean = np.mean(feat['feature_vector'])
            print(f"   {i+1}. {feat['filename']}")
            print(f"      - Dimension: {feature_dim}")
            print(f"      - Range: [{feature_min:.4f}, {feature_max:.4f}]")
            print(f"      - Mean: {feature_mean:.4f}")
        
        # Hiển thị thống kê tổng thể
        print(f"\n📈 Thống kê feature vectors:")
        print(f"   - Tổng số: {final_count}")
        print(f"   - Số chiều trung bình: {np.mean([len(f['feature_vector']) for f in all_features]):.0f}")
    
    # ==================== KIỂM TRA NHANH ====================
    if processed > 0:
        print("\n🔍 KIỂM TRA NHANH:")
        test_img = image_files[0]
        test_feature = db.get_feature_by_filename(test_img.name)
        if test_feature:
            print(f"   ✅ {test_img.name}: đã lưu thành công")
            print(f"   📐 Vector shape: {len(test_feature['feature_vector'])}")
        else:
            print(f"   ❌ {test_img.name}: lưu thất bại")
    
    db.disconnect()
    
    print("\n" + "="*60)
    print("✅ HOÀN TẤT!")
    print("="*60)

if __name__ == "__main__":
    main()