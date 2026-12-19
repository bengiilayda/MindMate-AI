import os
os.environ["USE_TORCHVISION"] = "0"

import json
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModel
from train_berturk import (
    BASE_MODEL_NAME,
    SAVE_DIR,
    EMOTION_LABELS,
    DISTORTION_LABELS,
    DISTORTION_DESCS,
    BERTurkMultiTaskCBT
)


def _get_sentence_embedding(text, tokenizer, model):
    inputs = tokenizer(text[:512], return_tensors="pt", truncation=True, max_length=512, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
        mask = inputs["attention_mask"].unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
        summed = torch.sum(outputs.last_hidden_state * mask, 1)
        counts = torch.clamp(mask.sum(1), min=1e-9)
        emb = torch.nn.functional.normalize(summed / counts, p=2, dim=1)
    return emb[0]


@st.cache_resource
def load_nlp_system():
    weights_path = os.path.join(SAVE_DIR, "berturk_cbt_weights.pt")
    report_path = os.path.join(SAVE_DIR, "training_report.json")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if os.path.exists(weights_path):
        tokenizer = AutoTokenizer.from_pretrained(SAVE_DIR)
        model = BERTurkMultiTaskCBT(model_name=BASE_MODEL_NAME).to(device)
        state_dict = torch.load(weights_path, map_location=device)
        model.load_state_dict(state_dict)
        model.eval()
        report = None
        if os.path.exists(report_path):
            with open(report_path, "r", encoding="utf-8") as f:
                report = json.load(f)
        return {
            "mode": "fine_tuned",
            "tokenizer": tokenizer,
            "model": model,
            "device": device,
            "report": report
        }

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
    base_model = AutoModel.from_pretrained(BASE_MODEL_NAME).to(device)
    base_model.eval()

    emotion_anchors = {
        "Kaygı / Telaş & Endişe": [
            "Çok telaş yaptım, projem çok kötü oldu ve yetişmeyecek diye panikliyorum.",
            "Sürekli kontrol etme ihtiyacı duyuyorum, aklımdan takıntılı düşünceler çıkmıyor.",
            "Gelecekten ve sınavdan çok korkuyorum, büyük bir stres ve endişe içindeyim."
        ],
        "Üzüntü / Kırgınlık": [
            "Kendimi çok yalnız, kırgın ve dışlanmış hissediyorum, moralim çok bozuk.",
            "İnsanların bana soğuk davranması beni derinden üzdü, içimde bir hüzün var.",
            "Hiç enerjim kalmadı, her şey üstüme geliyor ve kendimi çaresiz hissediyorum."
        ],
        "Öfke / Hayal Kırıklığı": [
            "Bu yapılan haksızlığa çok sinirlendim, öfkeden deliye döndüm.",
            "Artık bıktım ve tahammül edemiyorum, büyük bir hayal kırıklığı yaşıyorum.",
            "Kimsenin sorumluluk almaması beni çok kızdırıyor."
        ],
        "Nötr / Umutlu": [
            "Bugün kendimi sakin, dengeli ve huzurlu hissediyorum.",
            "Sorunları adım adım çözebileceğime inanıyorum, umutluyum.",
            "Her şey yolunda gidiyor, zihnim gayet berrak ve rahat."
        ]
    }
    distortion_anchors = {
        "Felaketleştirme": [
            "Projem çok kötü oldu, her şey mahvoldu ve kesin başarısız olacağım.",
            "Bu iş asla yetişmeyecek, tam bir felaket yaşanacak."
        ],
        "Zihin Okuma & Kişiselleştirme": [
            "Bana soğuk davrandılar çünkü kesin benden hoşlanmıyorlar ve beni dışlıyorlar.",
            "Ortamdaki gerginliğin tek sebebi benim, hakkımda kötü düşünüyorlar."
        ],
        "Aşırı Genelleme": [
            "Zaten her zaman böyle oluyor, hiçbir işim asla yolunda gitmiyor.",
            "Kimse beni anlamıyor, herkes her defasında aynı hatayı yapıyor."
        ],
        "Meli / Malı Katı Kuralları": [
            "Asla hata yapmamalıyım, her zaman kusursuz olmak zorundayım.",
            "İnsanlar bana karşı her zaman anlayışlı davranmalı."
        ],
        "Duygusal Çıkarsama": [
            "Şu an içimde yoğun bir huzursuzluk ve kötü bir his var, demek ki kötü bir şey olacak.",
            "Kendimi yetersiz hissediyorum, o halde gerçekten başarısız biriyim."
        ]
    }

    emo_vecs = {
        k: torch.nn.functional.normalize(
            torch.stack([_get_sentence_embedding(s, tokenizer, base_model) for s in v]).mean(dim=0),
            p=2, dim=0
        )
        for k, v in emotion_anchors.items()
    }
    dist_vecs = {
        k: torch.nn.functional.normalize(
            torch.stack([_get_sentence_embedding(s, tokenizer, base_model) for s in v]).mean(dim=0),
            p=2, dim=0
        )
        for k, v in distortion_anchors.items()
    }

    return {
        "mode": "prototype",
        "tokenizer": tokenizer,
        "model": base_model,
        "device": device,
        "emo_vecs": emo_vecs,
        "dist_vecs": dist_vecs,
        "report": None
    }


def analyze_with_bert(text):
    sys_obj = load_nlp_system()
    tokenizer = sys_obj["tokenizer"]
    device = sys_obj["device"]

    if sys_obj["mode"] == "fine_tuned":
        model = sys_obj["model"]
        enc = tokenizer(text[:512], return_tensors="pt", truncation=True, max_length=128, padding=True)
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        with torch.no_grad():
            emo_logits, dist_logits = model(input_ids=input_ids, attention_mask=attention_mask)
            emo_probs = torch.softmax(emo_logits, dim=-1)[0].cpu()
            dist_probs = torch.softmax(dist_logits, dim=-1)[0].cpu()

        best_emo_idx = int(torch.argmax(emo_probs).item())
        best_dist_idx = int(torch.argmax(dist_probs).item())
        best_emotion = EMOTION_LABELS[best_emo_idx]
        best_distortion = DISTORTION_LABELS[best_dist_idx]
        emo_conf = round(float(emo_probs[best_emo_idx].item()) * 100, 1)
        all_emo_scores = {EMOTION_LABELS[i]: round(float(emo_probs[i].item()) * 100, 1) for i in range(len(EMOTION_LABELS))}
        raw_tag = "Fine-Tuned BERTurk (80-Örnek CBT)"
    else:
        base_model = sys_obj["model"]
        text_emb = _get_sentence_embedding(text, tokenizer, base_model)
        emo_sims = torch.tensor([torch.dot(text_emb, sys_obj["emo_vecs"][k]).item() for k in EMOTION_LABELS])
        emo_probs = torch.softmax(emo_sims * 18.0, dim=0)
        best_emo_idx = int(torch.argmax(emo_probs).item())
        best_emotion = EMOTION_LABELS[best_emo_idx]
        emo_conf = round(float(emo_probs[best_emo_idx].item()) * 100, 1)

        dist_sims = torch.tensor([torch.dot(text_emb, sys_obj["dist_vecs"][k]).item() for k in DISTORTION_LABELS])
        dist_probs = torch.softmax(dist_sims * 18.0, dim=0)
        best_dist_idx = int(torch.argmax(dist_probs).item())
        best_distortion = DISTORTION_LABELS[best_dist_idx]
        all_emo_scores = {EMOTION_LABELS[i]: round(float(emo_probs[i].item()) * 100, 1) for i in range(len(EMOTION_LABELS))}
        raw_tag = "BERTurk Semantik Prototip"

    return {
        "bert_raw": raw_tag,
        "confidence": emo_conf,
        "emotion": best_emotion,
        "distortion": best_distortion,
        "desc": DISTORTION_DESCS[best_distortion],
        "emotion_probs": all_emo_scores
    }


def get_benchmark_results():
    sys_obj = load_nlp_system()
    if sys_obj["mode"] == "fine_tuned" and sys_obj.get("report"):
        rep = sys_obj["report"]
        best = rep["best_val"]
        cm_list = best.get("emo_cm") or [[0] * len(EMOTION_LABELS) for _ in EMOTION_LABELS]
        return {
            "source": f"Fine-Tuned Eğitim Doğrulama Seti ({rep['val_samples']} örnek / {rep['epochs']} epoch)",
            "acc": best["emo_acc"],
            "f1": best["emo_f1"],
            "dist_acc": best["dist_acc"],
            "cm": cm_list,
            "labels": EMOTION_LABELS,
            "errors": best.get("errors", []),
            "history": rep.get("history", [])
        }

    eval_samples = [
        ("Projem çok kötü oldu, yetiştiremeyeceğim diye telaş yaptım.", "Kaygı / Telaş & Endişe"),
        ("Sürekli kapıyı kilitledim mi diye kontrol etme kaygısı yaşıyorum.", "Kaygı / Telaş & Endişe"),
        ("Yarınki sunumda heyecanlanıp her şeyi unutacağım diye endişeliyim.", "Kaygı / Telaş & Endişe"),
        ("Sınav sonuçları açıklanacak, içimde büyük bir panik ve stres var.", "Kaygı / Telaş & Endişe"),
        ("Arkadaşlarım beni davet etmedi, kendimi çok kırgın ve dışlanmış hissediyorum.", "Üzüntü / Kırgınlık"),
        ("Bugün kimseyle konuşmak istemiyorum, içimde derin bir hüzün var.", "Üzüntü / Kırgınlık"),
        ("Söylediği sözler kalbimi çok kırdı, moralim yerle bir oldu.", "Üzüntü / Kırgınlık"),
        ("Kendimi çok yalnız ve yorgun hissediyorum, ağlayacak gibiyim.", "Üzüntü / Kırgınlık"),
        ("Bana yapılan bu haksızlığa gerçekten çok sinirlendim.", "Öfke / Hayal Kırıklığı"),
        ("Verilen sözlerin tutulmaması beni öfkelendiriyor, bıktım artık.", "Öfke / Hayal Kırıklığı"),
        ("Takım arkadaşlarımın sorumsuzluğu yüzünden büyük hayal kırıklığı yaşadım.", "Öfke / Hayal Kırıklığı"),
        ("Bu kadar saygısızca davranmalarına tahammül edemiyorum.", "Öfke / Hayal Kırıklığı"),
        ("Bugün planladığım işleri tamamladım, kendimi sakin ve huzurlu hissediyorum.", "Nötr / Umutlu"),
        ("Zorluklara rağmen adım adım ilerleyebileceğime inanıyorum.", "Nötr / Umutlu"),
        ("Zihnim gayet rahat, güzel bir gün geçirdim.", "Nötr / Umutlu"),
        ("Kendime zaman ayırdım ve duygularımı sakince gözlemledim.", "Nötr / Umutlu")
    ]
    n = len(EMOTION_LABELS)
    cm = [[0] * n for _ in range(n)]
    errors = []
    for txt, true_lbl in eval_samples:
        pred_lbl = analyze_with_bert(txt)["emotion"]
        i = EMOTION_LABELS.index(true_lbl)
        j = EMOTION_LABELS.index(pred_lbl)
        cm[i][j] += 1
        if true_lbl != pred_lbl:
            errors.append({"text": txt, "true_emotion": true_lbl, "pred_emotion": pred_lbl})

    correct = sum(cm[k][k] for k in range(n))
    acc = round((correct / max(1, len(eval_samples))) * 100, 1)
    f1_scores = []
    for k in range(n):
        tp = cm[k][k]
        fp = sum(cm[r][k] for r in range(n)) - tp
        fn = sum(cm[k][c] for c in range(n)) - tp
        denom = 2 * tp + fp + fn
        f1_scores.append((2 * tp / denom) if denom > 0 else 0.0)

    return {
        "source": "16 Senaryoluk Prototip Doğrulama Seti",
        "acc": acc,
        "f1": round(sum(f1_scores) / len(f1_scores), 3),
        "dist_acc": None,
        "cm": cm,
        "labels": EMOTION_LABELS,
        "errors": errors,
        "history": []
    }