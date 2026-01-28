import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import pickle

class PhoBERTClassifier:
    def __init__(self, model_path="./phobert_text_classifier"):
        """Initialize PhoBERT classifier"""
        self.model_path = model_path
        self.device = torch.device("cpu")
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
        # Tokenize
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=128,
            padding=True
        )
        
        # Move to device
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Predict
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)[0]
            pred_idx = torch.argmax(outputs.logits, dim=-1).item()
        
        # Get label
        predicted_label = self.label_encoder.inverse_transform([pred_idx])[0]
        
        if return_probs:
            return {
                "label": predicted_label,
                "confidence": probs[pred_idx].item(),
                "probabilities": probs.cpu().numpy(),
                "all_labels": self.label_encoder.classes_
            }
        else:
            return predicted_label
    
    def batch_predict(self, texts):
        """Predict for multiple texts"""
        return [self.predict(text) for text in texts]
    
    def get_label_mapping(self):
        """Get Vietnamese label mapping"""
        return {
            "cong_nghe": "Công nghệ",
            "the_thao": "Thể thao",
            "kinh_te": "Kinh tế",
            "chinh_tri": "Chính trị",
            "doi_song": "Đời sống"
        }