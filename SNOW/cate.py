import pandas as pd
import numpy as np
import re  # Thư viện cho biểu thức chính quy (dọn dẹp text)
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
import hdbscan
import os # Dùng để kiểm tra file tồn tại

# --- 1. PHẦN TẠO DỮ LIỆU GIẢ (MOCK DATA) ---
# Tôi tạo file này để bạn có thể chạy code ngay lập tức.
# Sau này, bạn hãy xóa phần này và chỉ dùng file "your_tickets.csv" thật của bạn.
def create_mock_data():
    """Tạo file 'your_tickets.csv' giả lập nếu nó chưa tồn tại."""
    if not os.path.exists("your_tickets.csv"):
        print("Không tìm thấy 'your_tickets.csv'. Đang tạo file giả lập...")
        data = {
            'ticket_id': [f"T-{i:04d}" for i in range(1, 201)],
            'ticket_body': [
                "My login password doesn't work.",
                "I cannot access my account, please reset my password.",
                "Failed login attempt.",
                "How do I reset my password?",
                "What is the policy for password strength?",
                "The server is down, I see a 500 error.",
                "Website is not loading, connection timed out.",
                "Cannot connect to the production server.",
                "Service unavailable, please check.",
                "I have a question about my invoice.",
                "Can you explain this charge on my bill?",
                "Billing issue, I was overcharged.",
                "Payment failed for last month's invoice.",
                "How to update my credit card details?",
                "I want to request a new feature.",
                "Please add integration for Slack.",
                "It would be great if you could add feature X.",
                "Suggestion for improvement: new dashboard.",
                "Hello, just writing to say thank you for the support.", # Đây là nhiễu
                "This is not relevant, ignore this ticket.", # Đây là nhiễu
            ] * 10 # Lặp lại 10 lần để có 200 ticket
        }
        df = pd.DataFrame(data)
        df.to_csv("your_tickets.csv", index=False, encoding='utf-8')
        print("Đã tạo file 'your_tickets.csv' với 200 ticket mẫu.")

# --- 2. PHẦN TIỀN XỬ LÝ (PREPROCESSING) ---
def preprocess_text(text):
    """
    Hàm dọn dẹp văn bản:
    1. Chuyển về chữ thường.
    2. Xóa số và dấu câu.
    3. Xóa các khoảng trắng thừa.
    """
    if not isinstance(text, str):
        return ""
    
    # 1. Chuyển về chữ thường
    text = text.lower()
    
    # 2. Xóa số và dấu câu (chỉ giữ lại chữ cái và khoảng trắng)
    text = re.sub(r'[^a-z\s]', '', text)
    
    # 3. Xóa khoảng trắng thừa
    text = " ".join(text.split())
    
    return text

# --- 3. HÀM TÍNH TOÁN CHÍNH ---
def run_clustering_pipeline():
    """Chạy toàn bộ quy trình: Tải dữ liệu, Xử lý, TF-IDF, Cụm, và Đặt tên."""
    
    print("\n--- Bắt đầu quy trình phân cụm ---")
    
    # --- A. Tải và Tiền xử lý dữ liệu ---
    try:
        df = pd.read_csv("your_tickets.csv", encoding='utf-8')
    except FileNotFoundError:
        print("Lỗi: Không tìm thấy file 'your_tickets.csv'.")
        print("Vui lòng tạo file này với một cột tên là 'ticket_body' hoặc chạy lại script để tạo file mẫu.")
        return

    if 'ticket_body' not in df.columns:
        print("Lỗi: File CSV phải có cột tên là 'ticket_body'.")
        return

    print(f"1. Đã tải {len(df)} ticket.")
    
    # Xóa các dòng rỗng và áp dụng hàm tiền xử lý
    df = df.dropna(subset=['ticket_body'])
    df['cleaned_text'] = df['ticket_body'].apply(preprocess_text)
    
    # Giữ lại các văn bản đã dọn dẹp để xử lý
    documents = df['cleaned_text'].tolist()
    
    if not documents:
        print("Không có dữ liệu văn bản nào sau khi dọn dẹp. Dừng lại.")
        return

    # --- B. Vector hóa TF-IDF (ĐÃ TỐI ƯU) ---
    
    # Thêm các stop words của riêng bạn
    custom_stop_words = list(ENGLISH_STOP_WORDS) + [
        "hello", "hi", "thanks", "thank", "you", "dear", "team",
        "support", "ticket", "issue", "problem", "please", "help"
    ]
    
    vectorizer = TfidfVectorizer(
        stop_words=custom_stop_words,
        ngram_range=(1, 2),  # Lấy cả từ đơn và cụm 2 từ (RẤT QUAN TRỌNG)
        min_df=3,            # Từ phải xuất hiện ít nhất 3 lần
        max_df=0.9,          # Bỏ từ nào xuất hiện > 90% ticket
        max_features=5000    # Chỉ giữ 5000 từ/cụm từ quan trọng nhất
    )
    
    print("2. Đang tạo ma trận TF-IDF...")
    tfidf_matrix = vectorizer.fit_transform(documents)
    print(f"   -> Ma trận TF-IDF có kích thước: {tfidf_matrix.shape}")

    # --- C. Phân cụm HDBSCAN (TỐT HƠN K-MEANS) ---
    
    # Tham số quan trọng nhất: min_cluster_size
    # "Một cụm phải có ít nhất (ví dụ) 5 ticket"
    # Bạn hãy thay đổi số này (5, 10, 15, 20...) để xem kết quả nào tốt nhất
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=5,
        min_samples=2,
        metric='euclidean',
        cluster_selection_method='eom'
    )
    
    print("3. Đang phân cụm bằng HDBSCAN...")
    clusterer.fit(tfidf_matrix.toarray()) # HDBSCAN thường chạy tốt hơn với ma trận dày
    
    # Gán nhãn vào DataFrame
    df['topic_id'] = clusterer.labels_
    
    num_clusters = len(set(clusterer.labels_)) - (1 if -1 in clusterer.labels_ else 0)
    num_noise = list(clusterer.labels_).count(-1)
    
    print(f"   -> Đã tìm thấy: {num_clusters} chủ đề (clusters).")
    print(f"   -> Đã tìm thấy: {num_noise} ticket 'nhiễu' (noise/outlier).")

    # --- D. Đặt tên chủ đề (Tự động) ---
    # Đây là kỹ thuật (gọi là c-TF-IDF) để tìm từ khóa đại diện cho mỗi cụm
    
    print("4. Đang tự động đặt tên cho các chủ đề...")
    
    # Lấy tên của tất cả các từ/cụm từ
    feature_names = vectorizer.get_feature_names_out()
    
    topic_name_map = {}
    
    # Vòng lặp qua từng chủ đề (trừ -1 là nhiễu)
    for label in set(clusterer.labels_):
        if label == -1:
            topic_name_map[-1] = "-1_Noise_Outlier"
            continue
        
        # Lấy chỉ số của các ticket trong cụm này
        indices = np.where(clusterer.labels_ == label)[0]
        
        # Lấy ma trận TF-IDF chỉ của các ticket này
        cluster_tfidf = tfidf_matrix[indices]
        
        # Tính điểm TF-IDF trung bình cho MỌI từ trong cụm này
        mean_scores = np.asarray(cluster_tfidf.mean(axis=0)).ravel()
        
        # Lấy 5 từ có điểm trung bình cao nhất
        top_5_indices = mean_scores.argsort()[-5:][::-1] # Lấy 5 index cao nhất
        
        # Lấy tên từ (keywords)
        keywords = [feature_names[i] for i in top_5_indices]
        
        # Tạo tên chủ đề
        topic_name = f"{label}_{'_'.join(keywords)}"
        topic_name_map[label] = topic_name

    # Áp dụng tên chủ đề vào DataFrame
    df['topic_name'] = df['topic_id'].map(topic_name_map)
    
    print("   -> Đã gán tên xong.")

    # --- E. Xuất kết quả ra CSV ---
    output_filename = "ticket_clusters_output.csv"
    
    # Chọn các cột cần xuất
    output_df = df[['ticket_id', 'ticket_body', 'topic_id', 'topic_name']]
    
    output_df.to_csv(output_filename, index=False, encoding='utf-8')
    
    print(f"\n--- HOÀN TẤT! ---")
    print(f"Kết quả đã được lưu vào file: {output_filename}")
    print("\nNội dung file CSV sẽ trông như sau:")
    print(output_df.head(15))


# --- HÀM CHẠY CHÍNH ---
if __name__ == "__main__":
    # Bước 0: Tạo file giả lập nếu cần (bạn có thể xóa sau này)
    create_mock_data()
    
    # Bước chính: Chạy quy trình
    run_clustering_pipeline()