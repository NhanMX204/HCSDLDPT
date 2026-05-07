// file: static/js/main.js
document.addEventListener('DOMContentLoaded', function() {
    const uploadArea = document.getElementById('uploadArea');
    const fileInput = document.getElementById('fileInput');
    const previewArea = document.getElementById('previewArea');
    const previewImage = document.getElementById('previewImage');
    const searchBtn = document.getElementById('searchBtn');
    const loading = document.getElementById('loading');
    const resultsContainer = document.getElementById('resultsContainer');
    const resultsGrid = document.getElementById('resultsGrid');
    const queryInfo = document.getElementById('queryInfo');

    // Xử lý kéo thả file
    uploadArea.addEventListener('click', () => fileInput.click());

    uploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadArea.style.borderColor = '#667eea';
        uploadArea.style.background = 'rgba(102,126,234,0.05)';
    });

    uploadArea.addEventListener('dragleave', (e) => {
        e.preventDefault();
        uploadArea.style.borderColor = '#ccc';
        uploadArea.style.background = 'transparent';
    });

    uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadArea.style.borderColor = '#ccc';
        uploadArea.style.background = 'transparent';
        
        const file = e.dataTransfer.files[0];
        if (file && isValidFile(file)) {
            handleFileSelect(file);
        } else {
            alert('File không hợp lệ. Chỉ chấp nhận JPG, JPEG, PNG!');
        }
    });

    fileInput.addEventListener('change', (e) => {
        const file = e.target.files[0];
        if (file) {
            handleFileSelect(file);
        }
    });

    searchBtn.addEventListener('click', () => {
        const file = fileInput.files[0];
        if (file) {
            searchImage(file);
        }
    });

    function isValidFile(file) {
        const validTypes = ['image/jpeg', 'image/jpg', 'image/png'];
        return validTypes.includes(file.type);
    }

    function handleFileSelect(file) {
        const reader = new FileReader();
        
        reader.onload = (e) => {
            previewImage.src = e.target.result;
            uploadArea.style.display = 'none';
            previewArea.style.display = 'block';
        };
        
        reader.readAsDataURL(file);
    }

    function searchImage(file) {
        const formData = new FormData();
        formData.append('file', file);

        // Hiển thị loading
        previewArea.style.display = 'none';
        loading.style.display = 'block';
        resultsContainer.style.display = 'none';

        fetch('/search', {
            method: 'POST',
            body: formData
        })
        .then(response => response.json())
        .then(data => {
            loading.style.display = 'none';

            if (data.error) {
                alert('Lỗi: ' + data.error);
                resetUpload();
                return;
            }

            // Hiển thị kết quả
            displayResults(data);
        })
        .catch(error => {
            loading.style.display = 'none';
            alert('Có lỗi xảy ra: ' + error);
            resetUpload();
        });
    }

    function displayResults(data) {
        resultsContainer.style.display = 'block';
        previewArea.style.display = 'none';
        
        // Hiển thị thông tin query
        queryInfo.innerHTML = `
            <i class="fas fa-clock"></i> Thời gian tìm kiếm: ${data.search_time}ms | 
            <i class="fas fa-database"></i> Tổng số ảnh: ${data.total_images}
        `;

        // Hiển thị kết quả
        let html = '';
        data.results.forEach(result => {
            html += `
                <div class="result-card">
                    <img src="/images/${result.filename}" alt="${result.filename}">
                    <div class="result-info">
                        <p class="filename">${result.filename}</p>
                        <div class="similarity-bar">
                            <div class="similarity-fill" style="width: ${result.similarity_percent}%"></div>
                        </div>
                        <p class="similarity">${result.similarity_percent}% tương đồng</p>
                    </div>
                </div>
            `;
        });
        
        resultsGrid.innerHTML = html;
    }

    window.resetUpload = function() {
        uploadArea.style.display = 'block';
        previewArea.style.display = 'none';
        resultsContainer.style.display = 'none';
        fileInput.value = '';
        previewImage.src = '';
    };
});

// Cập nhật số lượng ảnh mỗi khi load lại
function updateStats() {
    fetch('/stats')
        .then(response => response.json())
        .then(data => {
            const totalElement = document.getElementById('totalImages');
            if (totalElement) {
                totalElement.textContent = data.total_images;
            }
        });
}

// Gọi khi trang load
updateStats();