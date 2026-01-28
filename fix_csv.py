import pandas as pd

# Cách 1: Đọc với error handling
try:
    df = pd.read_csv("raw.csv", on_bad_lines='skip', encoding='utf-8')
    print(f"✅ Đọc được {len(df)} dòng (bỏ qua dòng lỗi)")
except:
    # Cách 2: Parse thủ công
    print("🔍 Parsing CSV thủ công...")
    
    data = []
    with open("raw.csv", "r", encoding="utf-8") as f:
        lines = f.readlines()
    
    for i, line in enumerate(lines):
        if i == 0:  # Header
            continue
            
        line = line.strip()
        if not line:
            continue
            
        # Tìm dấu phẩy cuối cùng
        last_comma = line.rfind(',')
        if last_comma == -1:
            print(f"⚠️ Dòng {i+1}: Không có dấu phẩy - '{line[:50]}...'")
            continue
            
        text = line[:last_comma].strip()
        label = line[last_comma+1:].strip()
        
        # Kiểm tra label hợp lệ
        valid_labels = ['cong_nghe', 'the_thao', 'kinh_te', 'chinh_tri', 'doi_song']
        if label not in valid_labels:
            print(f"⚠️ Dòng {i+1}: Label không hợp lệ '{label}' - '{text[:50]}...'")
            continue
            
        data.append({"text": text, "label": label})
    
    df = pd.DataFrame(data)

print(f"\n📊 Tổng số dòng hợp lệ: {len(df)}")
print("\n📈 Phân bố class:")
print(df["label"].value_counts())

# Lưu file đã fix
df.to_csv("raw_fixed.csv", index=False)
print("\n✅ Đã lưu file đã fix: raw_fixed.csv")

# Hiển thị vài dòng đầu
print("\n📝 Mẫu dữ liệu:")
print(df.head())