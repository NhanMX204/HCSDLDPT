# mysql_manager.py
import mysql.connector
import numpy as np
import json

class SimpleMySQLManager:
    def __init__(self, host, user, password, database):
        self.host = host
        self.user = user
        self.password = password
        self.database = database
        self.connection = None
        self.cursor = None
        self.connect()
    
    def connect(self):
        """Kết nối đến MySQL database"""
        try:
            self.connection = mysql.connector.connect(
                host=self.host,
                user=self.user,
                password=self.password,
                database=self.database
            )
            self.cursor = self.connection.cursor()
            print(f"✅ Kết nối MySQL thành công: {self.database}")
        except mysql.connector.Error as err:
            print(f"❌ Lỗi kết nối MySQL: {err}")
            raise
    
    def create_table_if_not_exists(self):
        """Tạo bảng features nếu chưa tồn tại"""
        query = """
        CREATE TABLE IF NOT EXISTS flower_features (
            id INT AUTO_INCREMENT PRIMARY KEY,
            filename VARCHAR(255) NOT NULL UNIQUE,
            feature_vector JSON NOT NULL,
            feature_dim INT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            INDEX idx_filename (filename)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
        """
        try:
            self.cursor.execute(query)
            self.connection.commit()
            print("✅ Bảng 'flower_features' đã sẵn sàng")
        except mysql.connector.Error as err:
            print(f"❌ Lỗi tạo bảng: {err}")
    
    def insert_feature(self, filename, feature_vector):
        """Chèn feature vector vào database"""
        if isinstance(feature_vector, np.ndarray):
            feature_list = feature_vector.tolist()
        else:
            feature_list = list(feature_vector)
        
        feature_json = json.dumps(feature_list)
        feature_dim = len(feature_list)
        
        query = """
        INSERT INTO flower_features (filename, feature_vector, feature_dim)
        VALUES (%s, %s, %s)
        ON DUPLICATE KEY UPDATE
        feature_vector = VALUES(feature_vector),
        feature_dim = VALUES(feature_dim),
        created_at = CURRENT_TIMESTAMP
        """
        try:
            self.cursor.execute(query, (filename, feature_json, feature_dim))
            self.connection.commit()
            return True
        except mysql.connector.Error as err:
            print(f"❌ Lỗi insert {filename}: {err}")
            return False
    
    def get_feature_by_filename(self, filename):
        """Lấy feature vector theo tên file"""
        query = "SELECT filename, feature_vector, feature_dim FROM flower_features WHERE filename = %s"
        try:
            self.cursor.execute(query, (filename,))
            result = self.cursor.fetchone()
            if result:
                return {
                    'filename': result[0],
                    'feature_vector': np.array(json.loads(result[1]), dtype=np.float32),
                    'feature_dim': result[2]
                }
            return None
        except mysql.connector.Error as err:
            print(f"❌ Lỗi truy vấn: {err}")
            return None
    
    def get_all_features(self, limit=None):
        """Lấy tất cả feature vectors (có thể giới hạn số lượng)"""
        query = "SELECT filename, feature_vector, feature_dim FROM flower_features"
        if limit:
            query += f" LIMIT {limit}"
        
        try:
            self.cursor.execute(query)
            results = self.cursor.fetchall()
            features = []
            for row in results:
                try:
                    feature_list = json.loads(row[1])
                    feature_array = np.array(feature_list, dtype=np.float32)
                    # Debug: in thông tin feature đầu tiên
                    if len(features) == 0:
                        print(f"[DEBUG] First feature from DB: {row[0]} shape={feature_array.shape}")
                        print(f"[DEBUG] First 5 values: {feature_array[:5]}")
                        print(f"[DEBUG] Norm: {np.linalg.norm(feature_array)}")
                    features.append({
                        'filename': row[0],
                        'feature_vector': feature_array,
                        'feature_dim': row[2]
                    })
                except Exception as e:
                    print(f"[ERROR] Parse feature for {row[0]}: {e}")
                    continue
            return features
        except Exception as err:
            print(f"❌ Lỗi truy vấn: {err}")
            return []
    
    def count_images(self):
        """Đếm số lượng ảnh trong database"""
        query = "SELECT COUNT(*) FROM flower_features"
        try:
            self.cursor.execute(query)
            count = self.cursor.fetchone()[0]
            return count
        except Exception as err:
            print(f"❌ Lỗi đếm: {err}")
            return 0
    
    def clear_all(self):
        """Xóa tất cả dữ liệu trong bảng"""
        query = "TRUNCATE TABLE flower_features"
        try:
            self.cursor.execute(query)
            self.connection.commit()
            print("✅ Đã xóa toàn bộ dữ liệu")
        except mysql.connector.Error as err:
            print(f"❌ Lỗi xóa dữ liệu: {err}")
    
    def disconnect(self):
        """Đóng kết nối"""
        if self.cursor:
            self.cursor.close()
        if self.connection:
            self.connection.close()
        print("🔌 Đã ngắt kết nối MySQL")