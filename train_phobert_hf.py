import os
import torch
import pandas as pd
import numpy as np
import pickle
import sys

from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)

from datasets import Dataset
from torch.nn import CrossEntropyLoss

# =====================
# CONFIG
# =====================
MODEL_NAME = "vinai/phobert-base"
DATA_PATH = "raw.csv"  # File gốc có lỗi
OUTPUT_DIR = "./phobert_final_model"
EPOCHS = 12
BATCH_SIZE = 8

print("="*80)
print("🤖 PHOBERT 5-CLASS TEXT CLASSIFICATION - OPTIMIZED")
print("="*80)

# =====================
# 1. LOAD AND FIX DATA
# =====================
print("\n📊 Loading and fixing dataset...")

# Function to load and fix CSV
def load_and_fix_csv(filepath):
    """Load CSV với fix lỗi parsing"""
    try:
        df = pd.read_csv(filepath, on_bad_lines='skip', encoding='utf-8')
        print(f"✅ Đọc được {len(df)} dòng (auto-skip bad lines)")
    except:
        print("🔍 Parsing CSV thủ công...")
        data = []
        with open(filepath, "r", encoding="utf-8") as f:
            lines = f.readlines()
        
        for i, line in enumerate(lines):
            if i == 0:  # Skip header
                continue
                
            line = line.strip()
            if not line:
                continue
                
            last_comma = line.rfind(',')
            if last_comma == -1:
                continue
                
            text = line[:last_comma].strip()
            label = line[last_comma+1:].strip()
            
            valid_labels = ['cong_nghe', 'the_thao', 'kinh_te', 'chinh_tri', 'doi_song']
            if label not in valid_labels:
                continue
                
            data.append({"text": text, "label": label})
        
        df = pd.DataFrame(data)
        print(f"✅ Đã parse được {len(df)} dòng hợp lệ")
    
    return df

# Load data
df = load_and_fix_csv(DATA_PATH)

if len(df) == 0:
    print("❌ Không có dữ liệu hợp lệ!")
    sys.exit(1)

print(f"\n📊 Tổng số dòng hợp lệ: {len(df)}")

# Kiểm tra phân bố class
class_dist = df["label"].value_counts()
print("\n📈 PHÂN BỐ DỮ LIỆU:")
print("-" * 50)
for label, count in class_dist.items():
    percentage = count / len(df) * 100
    print(f"{label:<15} : {count:>4} mẫu ({percentage:5.1f}%)")

# Lưu file đã fix
df.to_csv("raw_fixed_final.csv", index=False)
print(f"\n💾 Đã lưu file đã fix: raw_fixed_final.csv")

# =====================
# 2. BALANCE DATASET (OPTIONAL)
# =====================
print("\n⚖️ Balancing dataset...")

# Tìm số lượng mẫu tối thiểu
min_samples = class_dist.min()
target_samples = min(min_samples * 2, 200)  # Target reasonable size

balanced_data = []
for label in class_dist.index:
    label_data = df[df["label"] == label]
    
    if len(label_data) >= target_samples:
        sampled = label_data.sample(n=target_samples, random_state=42)
    else:
        sampled = label_data.copy()
        # Duplicate để đạt target
        while len(sampled) < target_samples:
            additional = label_data.sample(n=min(len(label_data), target_samples - len(sampled)), 
                                         random_state=42, replace=True)
            sampled = pd.concat([sampled, additional])
    
    balanced_data.append(sampled)

df_balanced = pd.concat(balanced_data, ignore_index=True)
print(f"✅ Sau khi cân bằng: {len(df_balanced)} mẫu")

balanced_dist = df_balanced["label"].value_counts()
print("\n📈 PHÂN BỐ SAU KHI CÂN BẰNG:")
for label, count in balanced_dist.items():
    percentage = count / len(df_balanced) * 100
    print(f"{label:<15} : {count:>4} mẫu ({percentage:5.1f}%)")

# =====================
# 3. ENCODE LABELS
# =====================
print("\n🔠 Encoding labels...")
le = LabelEncoder()
labels_enc = le.fit_transform(df_balanced["label"])

label2id = {label: i for i, label in enumerate(le.classes_)}
id2label = {i: label for i, label in enumerate(le.classes_)}

print("\n🎯 LABEL MAPPING:")
for label, idx in label2id.items():
    count = sum(labels_enc == idx)
    print(f"  {idx:2d} → {label:<15} : {count:>4} mẫu")

# =====================
# 4. TRAIN/VAL/TEST SPLIT
# =====================
print("\n🎯 Splitting data (70/15/15)...")

X = df_balanced["text"].tolist()
y = labels_enc

# Split: 70% train, 15% val, 15% test
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

print(f"✅ Train set : {len(X_train):>5} samples")
print(f"✅ Val set   : {len(X_val):>5} samples")
print(f"✅ Test set  : {len(X_test):>5} samples")

# =====================
# 5. CREATE DATASETS
# =====================
train_ds = Dataset.from_dict({"text": X_train, "label": y_train})
val_ds = Dataset.from_dict({"text": X_val, "label": y_val})
test_ds = Dataset.from_dict({"text": X_test, "label": y_test})

# =====================
# 6. TOKENIZATION
# =====================
print("\n🔤 Tokenizing data...")
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
    print("✅ Tokenizer loaded")
except Exception as e:
    print(f"⚠️ Tokenizer error: {e}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=128,
        padding="max_length",
        return_tensors=None
    )

print("📝 Tokenizing train set...")
train_ds = train_ds.map(tokenize_function, batched=True, batch_size=1000)

print("📝 Tokenizing validation set...")
val_ds = val_ds.map(tokenize_function, batched=True, batch_size=1000)

print("📝 Tokenizing test set...")
test_ds = test_ds.map(tokenize_function, batched=True, batch_size=1000)

train_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
val_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
test_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])

# =====================
# 7. LOAD MODEL
# =====================
print("\n🤖 Loading PhoBERT model...")
try:
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(label2id),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True
    )
    print("✅ Model loaded successfully")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    sys.exit(1)

# =====================
# 8. CLASS WEIGHTS
# =====================
print("\n⚖️ Calculating class weights...")
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train),
    y=y_train
)
class_weights = torch.tensor(class_weights, dtype=torch.float)

print("\n📊 CLASS WEIGHTS:")
for label, idx in label2id.items():
    print(f"  {label:<15} : {class_weights[idx]:.3f}")

# =====================
# 9. CUSTOM TRAINER
# =====================
class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        
        loss_fn = CrossEntropyLoss(weight=class_weights.to(logits.device))
        loss = loss_fn(logits, labels)
        
        return (loss, outputs) if return_outputs else loss

# =====================
# 10. TRAINING ARGUMENTS
# =====================
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    save_strategy="epoch",
    eval_strategy="epoch",
    learning_rate=2e-4,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    num_train_epochs=EPOCHS,
    weight_decay=0.01,
    logging_steps=20,
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    remove_unused_columns=False,
    dataloader_pin_memory=False,
    gradient_accumulation_steps=2,
    warmup_steps=50,
    report_to="none",
    push_to_hub=False,
)

# =====================
# 11. TRAINING
# =====================
print("\n" + "="*80)
print("🚀 STARTING TRAINING")
print("="*80)

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

trainer = WeightedTrainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    data_collator=data_collator,
)

# Train
print("\n🔥 Training in progress...")
try:
    train_results = trainer.train()
    print("\n✅ Training completed successfully!")
except Exception as e:
    print(f"\n❌ Training error: {e}")
    # Fallback to CPU
    print("Trying CPU fallback...")
    training_args.no_cuda = True
    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=data_collator,
    )
    train_results = trainer.train()

# =====================
# 12. SAVE MODEL
# =====================
print("\n💾 Saving model...")
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

# Save label encoder
with open(os.path.join(OUTPUT_DIR, "label_encoder.pkl"), "wb") as f:
    pickle.dump(le, f)

print(f"✅ Model saved to: {OUTPUT_DIR}")

# =====================
# 13. EVALUATION ON VALIDATION SET
# =====================
print("\n" + "="*80)
print("📊 EVALUATION ON VALIDATION SET")
print("="*80)

# Get predictions
val_predictions = trainer.predict(val_ds)
pred_labels = np.argmax(val_predictions.predictions, axis=1)
true_labels = val_predictions.label_ids

# Tính accuracy
val_accuracy = np.mean(pred_labels == true_labels)
print(f"\n🎯 VALIDATION ACCURACY: {val_accuracy:.3f}")

# Accuracy per class
print("\n📈 ACCURACY PER CLASS (Validation):")
print("-" * 50)
for i, class_name in enumerate(le.classes_):
    class_mask = true_labels == i
    if sum(class_mask) > 0:
        class_acc = np.mean(pred_labels[class_mask] == true_labels[class_mask])
        print(f"  {class_name:<15} : {class_acc:.3f} ({sum(class_mask)} samples)")

# Classification report
print("\n📋 CLASSIFICATION REPORT (Validation):")
print("-" * 80)
report = classification_report(true_labels, pred_labels, 
                              target_names=le.classes_,
                              digits=3)
print(report)

# =====================
# 14. TEST ON TEST SET
# =====================
print("\n" + "="*80)
print("🧪 TESTING ON TEST SET")
print("="*80)

test_predictions = trainer.predict(test_ds)
test_pred_labels = np.argmax(test_predictions.predictions, axis=1)
test_true_labels = test_predictions.label_ids

test_accuracy = np.mean(test_pred_labels == test_true_labels)
print(f"\n🎯 TEST ACCURACY: {test_accuracy:.3f}")

print("\n📈 ACCURACY PER CLASS (Test):")
print("-" * 50)
for i, class_name in enumerate(le.classes_):
    class_mask = test_true_labels == i
    if sum(class_mask) > 0:
        class_acc = np.mean(test_pred_labels[class_mask] == test_true_labels[class_mask])
        print(f"  {class_name:<15} : {class_acc:.3f} ({sum(class_mask)} samples)")

# =====================
# 15. MANUAL TESTING
# =====================
print("\n" + "="*80)
print("🧪 MANUAL TESTING WITH SAMPLE TEXTS")
print("="*80)

test_samples = [
    # Thể thao
    ("Đội tuyển U23 Việt Nam đánh bại U23 Thái Lan 2-0 tại bán kết SEA Games", "the_thao"),
    ("HLV Park Hang-seo trở lại dẫn dắt đội tuyển Việt Nam", "the_thao"),
    ("Messi giành quả bóng vàng FIFA lần thứ 8", "the_thao"),
    
    # Công nghệ
    ("Công nghệ AI đang cách mạng hóa ngành y tế và chẩn đoán bệnh", "cong_nghe"),
    ("Apple ra mắt iPhone 16 với chip A18 và camera 48MP", "cong_nghe"),
    ("Blockchain ứng dụng trong quản lý chuỗi cung ứng", "cong_nghe"),
    
    # Kinh tế
    ("GDP quý I tăng 5,66% so với cùng kỳ năm trước", "kinh_te"),
    ("Ngân hàng Nhà nước điều chỉnh lãi suất điều hành giảm 0,5%", "kinh_te"),
    ("Xuất khẩu dệt may đạt 4 tỷ USD trong 5 tháng đầu năm", "kinh_te"),
    
    # Chính trị
    ("Quốc hội thảo luật dự án Luật Đất đai sửa đổi", "chinh_tri"),
    ("Chính phủ ban hành Nghị định mới về cải cách thủ tục hành chính", "chinh_tri"),
    ("Hội nghị Trung ương bàn về công tác xây dựng Đảng", "chinh_tri"),
    
    # Đời sống
    ("Hà Nội triển khai nhiều giải pháp chống ngập úng đô thị", "doi_song"),
    ("Tết Nguyên đán 2024 được nghỉ 7 ngày liên tục", "doi_song"),
    ("Người dân thành phố ưa chuộng xu hướng sống xanh", "doi_song"),
]

model.eval()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

print("\n📝 TEST RESULTS:")
print("-" * 100)

results = []
for text, expected_label in test_samples:
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)[0]
        pred_idx = torch.argmax(outputs.logits, dim=-1).item()
        pred_label = le.inverse_transform([pred_idx])[0]
    
    confidence = probs[pred_idx].item()
    is_correct = pred_label == expected_label
    
    results.append({
        "text": text,
        "expected": expected_label,
        "predicted": pred_label,
        "correct": is_correct,
        "confidence": confidence,
    })
    
    status = "✅" if is_correct else "❌"
    print(f"{status} '{text[:50]}...'")
    print(f"   Expected: {expected_label:<12} → Predicted: {pred_label:<12} ({confidence:.2%})")
    
    if not is_correct:
        # Show top 3 predictions
        top_indices = probs.argsort(descending=True)[:3]
        print(f"   Top 3 predictions:")
        for idx in top_indices:
            label_name = le.inverse_transform([idx])[0]
            prob = probs[idx].item()
            print(f"     - {label_name:<12}: {prob:.2%}")
    print()

# Tổng kết
correct_count = sum(1 for r in results if r["correct"])
total_count = len(results)
manual_accuracy = correct_count / total_count

# Tính accuracy per category
category_stats = {}
for r in results:
    cat = r["expected"]
    if cat not in category_stats:
        category_stats[cat] = {"correct": 0, "total": 0}
    category_stats[cat]["total"] += 1
    if r["correct"]:
        category_stats[cat]["correct"] += 1

print("\n" + "="*80)
print(f"📊 MANUAL TEST SUMMARY: {correct_count}/{total_count} correct ({manual_accuracy:.1%})")
print("="*80)

print("\n📈 ACCURACY BY CATEGORY:")
for cat, stats in category_stats.items():
    acc = stats["correct"] / stats["total"]
    print(f"  {cat:<15}: {stats['correct']}/{stats['total']} ({acc:.1%})")

# =====================
# 16. SAVE RESULTS
# =====================
print("\n💾 Saving evaluation results...")

# Save training statistics
training_stats = {
    "dataset_info": {
        "original_samples": len(df),
        "balanced_samples": len(df_balanced),
        "train_samples": len(X_train),
        "val_samples": len(X_val),
        "test_samples": len(X_test),
    },
    "class_distribution": class_dist.to_dict(),
    "balanced_distribution": balanced_dist.to_dict(),
    "accuracy": {
        "validation": float(val_accuracy),
        "test": float(test_accuracy),
        "manual": float(manual_accuracy),
    },
    "training_params": {
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": 2e-4,
    },
    "label_mapping": label2id,
}

with open(os.path.join(OUTPUT_DIR, "training_results.json"), "w") as f:
    import json
    json.dump(training_stats, f, indent=2)

print(f"✅ Results saved to: {OUTPUT_DIR}/training_results.json")

# Save detailed test results
test_results = {
    "manual_tests": results,
    "category_stats": category_stats,
}

with open(os.path.join(OUTPUT_DIR, "test_results.json"), "w") as f:
    json.dump(test_results, f, indent=2, default=str)

# =====================
# 17. CREATE PREDICTION SCRIPT
# =====================
prediction_script = '''import torch
import pickle
from transformers import AutoTokenizer, AutoModelForSequenceClassification

class PhoBERTClassifier:
    """PhoBERT Text Classifier for 5 categories"""
    
    def __init__(self, model_path="./phobert_final_model"):
        self.model_path = model_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.load_model()
    
    def load_model(self):
        """Load model, tokenizer and label encoder"""
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_path)
        
        with open(f"{self.model_path}/label_encoder.pkl", "rb") as f:
            self.label_encoder = pickle.load(f)
        
        self.model.to(self.device)
        self.model.eval()
    
    def predict(self, text, return_probs=False):
        """Predict class for input text"""
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=128,
            padding=True
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)[0]
            pred_idx = torch.argmax(outputs.logits, dim=-1).item()
        
        predicted_label = self.label_encoder.inverse_transform([pred_idx])[0]
        
        if return_probs:
            return {
                "label": predicted_label,
                "confidence": probs[pred_idx].item(),
                "probabilities": probs.cpu().numpy(),
                "all_labels": self.label_encoder.classes_
            }
        return predicted_label
    
    def batch_predict(self, texts):
        """Predict for multiple texts"""
        return [self.predict(text) for text in texts]

# Usage example
if __name__ == "__main__":
    classifier = PhoBERTClassifier()
    
    test_texts = [
        "Đội tuyển Việt Nam vô địch SEA Games",
        "Công nghệ AI phát triển mạnh",
        "Kinh tế tăng trưởng ổn định",
    ]
    
    for text in test_texts:
        result = classifier.predict(text, return_probs=True)
        print(f"Text: {text}")
        print(f"Prediction: {result['label']} ({result['confidence']:.2%})")
        print()
'''

with open(os.path.join(OUTPUT_DIR, "predict.py"), "w") as f:
    f.write(prediction_script)

print(f"✅ Prediction script saved to: {OUTPUT_DIR}/predict.py")

print("\n" + "="*80)
print("🎉 TRAINING COMPLETED SUCCESSFULLY!")
print("="*80)
print(f"📁 Model: {OUTPUT_DIR}")
print(f"📊 Validation accuracy: {val_accuracy:.3f}")
print(f"📊 Test accuracy: {test_accuracy:.3f}")
print(f"📊 Manual test accuracy: {manual_accuracy:.3f}")
print("="*80)

# Show final summary
print("\n📋 FINAL SUMMARY:")
print("-" * 50)
print(f"• Model: PhoBERT-base (vinai/phobert-base)")
print(f"• Classes: {', '.join(le.classes_)}")
print(f"• Training samples: {len(X_train)}")
print(f"• Validation samples: {len(X_val)}")
print(f"• Test samples: {len(X_test)}")
print(f"• Epochs: {EPOCHS}")
print(f"• Batch size: {BATCH_SIZE}")
print(f"• Best validation accuracy: {val_accuracy:.3f}")
print("-" * 50)