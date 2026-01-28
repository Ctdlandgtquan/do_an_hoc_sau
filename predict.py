import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# =====================
# CONFIG
# =====================
MODEL_DIR = "./phobert_text_classifier"
MAX_LEN = 256

# =====================
# LOAD MODEL
# =====================
print("[INFO] Loading model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, use_fast=False)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

id2label = model.config.id2label
label2id = model.config.label2id

print("[INFO] id2label:", id2label)
print("[INFO] Ready!\n")

# =====================
# PREDICT FUNCTION
# =====================
def predict(text: str):
    inputs = tokenizer(
        text,
        truncation=True,
        padding=True,
        max_length=MAX_LEN,
        return_tensors="pt"
    )

    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = F.softmax(logits, dim=-1)[0]

    pred_id = int(torch.argmax(probs).item())
    pred_label = id2label[pred_id]
    confidence = probs[pred_id].item()

    return pred_label, confidence, probs.cpu().numpy()

# =====================
# CLI
# =====================
if __name__ == "__main__":
    print("🔍 PhoBERT Text Classification")
    print("Nhập câu tiếng Việt (gõ 'exit' để thoát)\n")

    while True:
        text = input(">>> ").strip()
        if text.lower() in ["exit", "quit"]:
            print("👋 Bye!")
            break

        label, conf, probs = predict(text)

        print(f"\n🎯 Dự đoán: {label}")
        print(f"📊 Độ tin cậy: {conf*100:.2f}%")
        print("📈 Phân bố xác suất:")

        for i, p in enumerate(probs):
            print(f"  - {id2label[i]:15s}: {p*100:.2f}%")

        print("-" * 40)
