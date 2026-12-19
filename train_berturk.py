import os
os.environ["USE_TORCHVISION"] = "0"

import json
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel

BASE_MODEL_NAME = "dbmdz/bert-base-turkish-cased"
SAVE_DIR = "saved_berturk_cbt"
SEED = 42

EMOTION_LABELS = [
    "Kaygı / Telaş & Endişe",
    "Üzüntü / Kırgınlık",
    "Öfke / Hayal Kırıklığı",
    "Nötr / Umutlu"
]

DISTORTION_LABELS = [
    "Felaketleştirme",
    "Zihin Okuma & Kişiselleştirme",
    "Aşırı Genelleme",
    "Meli / Malı Katı Kuralları",
    "Duygusal Çıkarsama"
]

DISTORTION_DESCS = {
    "Felaketleştirme": "Mevcut bir aksaklığı veya belirsizliği geri dönülemez en kötü senaryo gibi algılamaktır.",
    "Zihin Okuma & Kişiselleştirme": "Karşı tarafın davranışının nedenini sormadan en olumsuz senaryoyu gerçek sanmaktır.",
    "Aşırı Genelleme": "Tek bir olaydan yola çıkarak genel ve kesin yargılara varma eğilimidir.",
    "Meli / Malı Katı Kuralları": "Kendine veya başkalarına karşı esnek olmayan katı beklentiler koymaktır.",
    "Duygusal Çıkarsama": "O an yoğun bir huzursuzluk hissettiğimiz için bunu kesin gerçeklik sanmaktır."
}


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CBTDataset(Dataset):
    def __init__(self, samples, tokenizer, max_len=128):
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        enc = self.tokenizer(
            item["text"],
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt"
        )
        return {
            "text": item["text"],
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "emo_label": torch.tensor(EMOTION_LABELS.index(item["emotion"]), dtype=torch.long),
            "dist_label": torch.tensor(DISTORTION_LABELS.index(item["distortion"]), dtype=torch.long)
        }


class BERTurkMultiTaskCBT(nn.Module):
    def __init__(self, model_name=BASE_MODEL_NAME, num_emotions=4, num_distortions=5, dropout=0.25):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.emotion_head = nn.Linear(hidden_size, num_emotions)
        self.distortion_head = nn.Linear(hidden_size, num_distortions)

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        mask = attention_mask.unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
        pooled = torch.sum(outputs.last_hidden_state * mask, 1) / torch.clamp(mask.sum(1), min=1e-9)
        feat = self.dropout(pooled)
        emo_logits = self.emotion_head(feat)
        dist_logits = self.distortion_head(feat)
        return emo_logits, dist_logits


def stratified_split(data, val_ratio=0.2, seed=SEED):
    rng = random.Random(seed)
    by_class = {}
    for item in data:
        by_class.setdefault(item["emotion"], []).append(item)

    train_set, val_set = [], []
    for _, items in by_class.items():
        shuffled = items.copy()
        rng.shuffle(shuffled)
        n_val = max(1, int(round(len(shuffled) * val_ratio)))
        val_set.extend(shuffled[:n_val])
        train_set.extend(shuffled[n_val:])

    rng.shuffle(train_set)
    rng.shuffle(val_set)
    return train_set, val_set


def compute_class_weights(samples, label_key, labels, device):
    counts = np.ones(len(labels), dtype=np.float32)
    for item in samples:
        idx = labels.index(item[label_key])
        counts[idx] += 1.0
    weights = (counts.sum() / (len(labels) * counts))
    weights = np.clip(weights, 0.5, 2.5)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def compute_metrics(y_true, y_pred, labels):
    n = len(labels)
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    acc = round(float(np.trace(cm) / max(1, np.sum(cm))) * 100, 1)
    f1_list = []
    for k in range(n):
        tp = cm[k, k]
        fp = int(np.sum(cm[:, k]) - tp)
        fn = int(np.sum(cm[k, :]) - tp)
        denom = 2 * tp + fp + fn
        f1_list.append((2 * tp / denom) if denom > 0 else 0.0)
    macro_f1 = round(float(np.mean(f1_list)), 3)
    return acc, macro_f1, cm


def evaluate(model, loader, device):
    model.eval()
    emo_true, emo_pred = [], []
    dist_true, dist_pred = [], []
    errors = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            emo_logits, dist_logits = model(input_ids=input_ids, attention_mask=attention_mask)

            p_emo = torch.argmax(emo_logits, dim=-1).cpu().numpy()
            p_dist = torch.argmax(dist_logits, dim=-1).cpu().numpy()
            t_emo = batch["emo_label"].numpy()
            t_dist = batch["dist_label"].numpy()

            emo_true.extend(t_emo.tolist())
            emo_pred.extend(p_emo.tolist())
            dist_true.extend(t_dist.tolist())
            dist_pred.extend(p_dist.tolist())

            for i, txt in enumerate(batch["text"]):
                if p_emo[i] != t_emo[i] or p_dist[i] != t_dist[i]:
                    errors.append({
                        "text": txt,
                        "true_emotion": EMOTION_LABELS[t_emo[i]],
                        "pred_emotion": EMOTION_LABELS[p_emo[i]],
                        "true_distortion": DISTORTION_LABELS[t_dist[i]],
                        "pred_distortion": DISTORTION_LABELS[p_dist[i]]
                    })

    emo_acc, emo_f1, emo_cm = compute_metrics(emo_true, emo_pred, EMOTION_LABELS)
    dist_acc, dist_f1, dist_cm = compute_metrics(dist_true, dist_pred, DISTORTION_LABELS)
    return {
        "emo_acc": emo_acc,
        "emo_f1": emo_f1,
        "emo_cm": emo_cm.tolist(),
        "dist_acc": dist_acc,
        "dist_f1": dist_f1,
        "errors": errors
    }


def main(epochs=6, batch_size=8, lr=2e-5):
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open("cbt_dataset_tr.json", "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    train_data, val_data = stratified_split(raw_data, val_ratio=0.2)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)

    train_loader = DataLoader(CBTDataset(train_data, tokenizer), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(CBTDataset(val_data, tokenizer), batch_size=batch_size, shuffle=False)

    model = BERTurkMultiTaskCBT().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    emo_weights = compute_class_weights(train_data, "emotion", EMOTION_LABELS, device)
    dist_weights = compute_class_weights(train_data, "distortion", DISTORTION_LABELS, device)
    emo_criterion = nn.CrossEntropyLoss(weight=emo_weights)
    dist_criterion = nn.CrossEntropyLoss(weight=dist_weights)

    best_score = -1.0
    best_metrics = None
    history = []

    os.makedirs(SAVE_DIR, exist_ok=True)
    tokenizer.save_pretrained(SAVE_DIR)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            t_emo = batch["emo_label"].to(device)
            t_dist = batch["dist_label"].to(device)

            emo_logits, dist_logits = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = emo_criterion(emo_logits, t_emo) + 0.9 * dist_criterion(dist_logits, t_dist)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        avg_loss = round(total_loss / max(1, len(train_loader)), 4)
        val_res = evaluate(model, val_loader, device)
        combined_score = val_res["emo_f1"] + 0.65 * val_res["dist_f1"]
        history.append({
            "epoch": epoch,
            "train_loss": avg_loss,
            "val_emo_acc": val_res["emo_acc"],
            "val_emo_f1": val_res["emo_f1"],
            "val_dist_acc": val_res["dist_acc"]
        })
        print(f"Epoch {epoch}/{epochs} | Loss: {avg_loss} | Val Duygu Acc: %{val_res['emo_acc']} | Macro F1: {val_res['emo_f1']} | Çarpıtma Acc: %{val_res['dist_acc']}")

        if combined_score >= best_score:
            best_score = combined_score
            best_metrics = val_res
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, "berturk_cbt_weights.pt"))

    report = {
        "base_model": BASE_MODEL_NAME,
        "total_samples": len(raw_data),
        "train_samples": len(train_data),
        "val_samples": len(val_data),
        "epochs": epochs,
        "best_val": best_metrics,
        "history": history,
        "emotion_labels": EMOTION_LABELS,
        "distortion_labels": DISTORTION_LABELS
    }
    with open(os.path.join(SAVE_DIR, "training_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"Eğitim tamamlandı. Ağırlıklar '{SAVE_DIR}' klasörüne kaydedildi.")


if __name__ == "__main__":
    main(epochs=6, batch_size=8, lr=2e-5)