import spacy
import numpy as np

# Tên model bạn đã tải (ví dụ: en_core_web_md hoặc en_core_web_lg)
MODEL_NAME = "en_core_web_md"

def check_spacy_installation(model_name):
    """
    Kiểm tra cài đặt spacy, tải model, và thử các chức năng cơ bản.
    """
    try:
        # --- 1. KIỂM TRA IMPORT ---
        print(f"Đang kiểm tra thư viện 'spacy'...")
        import spacy
        print("-> OK: Thư viện 'spacy' đã được cài đặt (pip install).")
    
    except ImportError:
        print("[LỖI] Không tìm thấy thư viện 'spacy'.")
        print("Vui lòng chạy: pip install spacy")
        return

    try:
        # --- 2. KIỂM TRA TẢI MODEL ---
        print(f"\nĐang tải model '{model_name}'...")
        # Đây là bước quan trọng nhất
        nlp = spacy.load(model_name)
        print(f"-> OK: Đã tải thành công model '{model_name}'.")
    
    except IOError:
        print(f"[LỖI] Không thể TẢI model '{model_name}'.")
        print("Nó chưa được tải về. Vui lòng chạy lệnh sau trong terminal:")
        print(f"python -m spacy download {model_name}")
        return

    print("\n--- KIỂM TRA CHỨC NĂNG CƠ BẢN ---")
    
    # --- 3. XỬ LÝ VĂN BẢN (NLP CƠ BẢN) ---
    text = "Apple is looking at buying U.K. startup for $1 billion"
    print(f"Đang xử lý câu mẫu: '{text}'")
    doc = nlp(text)
    
    # Kiểm tra Tokenization & Part-of-Speech
    print("\n1. Tách từ (Tokenization) & Gán nhãn (POS):")
    for token in doc:
        print(f"  - {token.text:<10} ({token.pos_})")

    # Kiểm tra Nhận diện Thực thể (NER)
    print("\n2. Nhận diện thực thể (NER):")
    if not doc.ents:
        print("  - Không tìm thấy thực thể.")
    for ent in doc.ents:
        print(f"  - {ent.text:<20} ({ent.label_})")

    # --- 4. KIỂM TRA VECTOR (QUAN TRỌNG NHẤT CHO BẠN) ---
    print("\n3. Kiểm tra Vector (cho Clustering):")
    
    # Kiểm tra vector của cả câu (doc.vector)
    if doc.has_vector:
        print(f"  - OK: Vector của CẢ CÂU (doc.vector) có kích thước: {doc.vector.shape}")
    else:
        print("  - [LỖI] Model này không có vector cho cả câu.")

    # Kiểm tra vector của 1 từ (token.vector)
    if doc[0].has_vector:
        print(f"  - OK: Vector của TỪ 'Apple' (token.vector) có kích thước: {doc[0].vector.shape}")
    else:
        print("  - [LỖI] Model này không có vector cho từ.")

    if doc.has_vector and doc[0].has_vector:
        print("\n>>> KẾT LUẬN: THÀNH CÔNG! Spacy và model đã sẵn sàng cho clustering.")
    else:
        print("\n>>> KẾT LUẬN: CÓ VẤN ĐỀ. Model này có thể không đủ vector. Hãy thử 'en_core_web_md' hoặc 'en_core_web_lg'.")

# Chạy hàm kiểm tra
if __name__ == "__main__":
    check_spacy_installation(MODEL_NAME)