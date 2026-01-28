import torch
import pickle
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.preprocessing import LabelEncoder

# Load model và tokenizer
model_path = "./phobert_text_classifier"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)

# Load label encoder
with open(f"{model_path}/label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

# Chuyển model sang device
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model.to(device)
model.eval()

def predict(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=64)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model(**inputs)
        prediction = torch.argmax(outputs.logits, dim=-1).item()
        probabilities = torch.softmax(outputs.logits, dim=-1)[0]
        
    label = le.inverse_transform([prediction])[0]
    
    # Hiển thị tất cả xác suất
    print(f"\n📝 Text: '{text}'")
    print(f"🏷️  Predicted label: {label}")
    print("📊 Probabilities:")
    for i, prob in enumerate(probabilities.cpu().numpy()):
        label_name = le.inverse_transform([i])[0]
        print(f"  - {label_name}: {prob:.4f}")
    
    return label

# Test nhiều mẫu hơn
test_samples = [
    "Công nghệ AI phát triển mạnh",
    "Việt Nam vô địch bóng đá",
    "Giá vàng tăng cao",
    "Chính phủ ra chính sách mới",
    "Thời tiết hôm nay đẹp",
    "Trí tuệ nhân tạo thay đổi thế giới",
    "Bóng đá Premier League hấp dẫn",
    "Kinh tế phục hồi sau đại dịch",
    "Quốc hội thông qua luật mới",
    "Gia đình hạnh phúc quan trọng nhất"
]

print("="*50)
print("🤖 PHOBERT TEXT CLASSIFICATION TEST")
print("="*50)

for text in test_samples:
    predict(text)

print("\n" + "="*50)
print("✅ Testing completed!")
print("="*50)