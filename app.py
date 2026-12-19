import json
import os
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import io
import wave
import base64
import plotly.express as px
import plotly.graph_objects as go
import random
from datetime import datetime
from database import init_db, add_record, get_all_records, delete_record
from nlp_engine import analyze_with_bert, get_benchmark_results

st.set_page_config(
    page_title="MindMate AI | Kozmik CBT & BERTurk Asistanı",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded"
)

init_db()

WEIGHTS_PATH = os.path.join("saved_berturk_cbt", "berturk_cbt_weights.pt")
REPORT_PATH = os.path.join("saved_berturk_cbt", "training_report.json")


def get_model_status_text():
    if os.path.exists(WEIGHTS_PATH):
        return "Model: `dbmdz/bert-base-turkish-cased` — Aktif Fine-Tuned Çok Görevli CBT Ağırlıkları Yüklü (`saved_berturk_cbt/berturk_cbt_weights.pt`)."
    return "Model: `dbmdz/bert-base-turkish-cased` — Semantik Prototip Modu (Ağırlık dosyası bulunamadı)."


def load_benchmark_data():
    bench = get_benchmark_results()
    if os.path.exists(REPORT_PATH):
        try:
            with open(REPORT_PATH, "r", encoding="utf-8") as f:
                report = json.load(f)
            best_val = report.get("best_val") or {}
            if best_val:
                bench["source"] = f"Fine-Tuned Eğitim Doğrulama Seti ({report.get('val_samples', 18)} örnek / {report.get('epochs', 6)} epoch, best_val)"
                bench["acc"] = best_val.get("emo_acc", bench.get("acc"))
                bench["f1"] = best_val.get("emo_f1", bench.get("f1"))
                bench["dist_acc"] = best_val.get("dist_acc", bench.get("dist_acc"))
                if best_val.get("emo_cm"):
                    bench["cm"] = best_val["emo_cm"]
                if best_val.get("errors") is not None:
                    bench["errors"] = best_val["errors"]
            if report.get("history"):
                bench["history"] = report["history"]
            if report.get("emotion_labels"):
                bench["labels"] = report["emotion_labels"]
        except Exception:
            pass
    return bench


@st.cache_data
def generate_ambient_audios():
    sr = 22050
    rng = np.random.default_rng(42)

    def to_base64_wav(samples):
        samples = np.clip(samples, -1.0, 1.0)
        int_samples = (samples * 32767).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(int_samples.tobytes())
        return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode('ascii')

    dur_rain = 10
    n_rain = sr * dur_rain
    white = rng.standard_normal(n_rain)
    kernel_rain = np.exp(-np.linspace(0, 5, 45))
    kernel_rain /= kernel_rain.sum()
    rain_bed = np.convolve(white, kernel_rain, mode='same') * 0.35

    t_drop = np.linspace(0, 0.045, int(sr * 0.045))
    for _ in range(280):
        pos = rng.integers(0, n_rain - len(t_drop))
        f0 = rng.uniform(650, 1850)
        drop = np.sin(2 * np.pi * f0 * (1 + 4.5 * t_drop) * t_drop) * np.exp(-t_drop * 85)
        rain_bed[pos:pos + len(t_drop)] += drop * rng.uniform(0.05, 0.14)

    fade = int(sr * 0.3)
    rain_bed[:fade] *= np.linspace(0, 1, fade)
    rain_bed[-fade:] *= np.linspace(1, 0, fade)

    dur_ocean = 12
    n_ocean = sr * dur_ocean
    t_oc = np.linspace(0, dur_ocean, n_ocean)
    brown = np.cumsum(rng.standard_normal(n_ocean))
    brown = brown / (np.max(np.abs(brown)) + 1e-6)
    foam = np.convolve(rng.standard_normal(n_ocean), kernel_rain, mode='same')

    wave_env = 0.25 + 0.75 * (0.5 - 0.5 * np.cos(2 * np.pi * t_oc / 6.0)) ** 1.6
    foam_env = (0.5 - 0.5 * np.cos(2 * np.pi * t_oc / 6.0)) ** 3.0
    ocean_sig = (brown * 0.55 * wave_env) + (foam * 0.45 * foam_env)

    dur_fire = 10
    n_fire = sr * dur_fire
    kernel_warm = np.exp(-np.linspace(0, 5, 160))
    kernel_warm /= kernel_warm.sum()
    fire_bed = np.convolve(rng.standard_normal(n_fire), kernel_warm, mode='same') * 0.7

    for _ in range(110):
        c_len = int(sr * rng.uniform(0.008, 0.022))
        pos = rng.integers(0, n_fire - c_len)
        tc = np.linspace(0, 1, c_len)
        crackle = rng.standard_normal(c_len) * np.exp(-tc * 6.5)
        fire_bed[pos:pos + c_len] += crackle * rng.uniform(0.15, 0.45)

    fire_bed[:fade] *= np.linspace(0, 1, fade)
    fire_bed[-fade:] *= np.linspace(1, 0, fade)

    return {
        "rain": to_base64_wav(rain_bed),
        "ocean": to_base64_wav(ocean_sig),
        "fire": to_base64_wav(fire_bed)
    }


AMBIENT_AUDIO_DATA = generate_ambient_audios()

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] { font-family: 'Plus Jakarta Sans', sans-serif !important; }

    .stApp {
        background:
            radial-gradient(circle at 18% 22%, rgba(139, 92, 246, 0.28) 0%, transparent 45%),
            radial-gradient(circle at 82% 18%, rgba(56, 189, 248, 0.24) 0%, transparent 45%),
            radial-gradient(circle at 50% 85%, rgba(217, 70, 239, 0.24) 0%, transparent 50%),
            linear-gradient(180deg, #060818 0%, #100d2b 50%, #080b1e 100%) !important;
        color: #f8fafc !important;
    }

    header[data-testid="stHeader"] { background: transparent !important; }

    .sky-wrapper {
        position: fixed; top: 0; left: 0; width: 100vw; height: 100vh;
        pointer-events: none; z-index: 0; overflow: hidden;
    }
    .stars-small {
        width: 2px; height: 2px; background: transparent; border-radius: 50%;
        box-shadow:
            10vw 12vh #fff, 22vw 8vh #e9d5ff, 35vw 18vh #bae6fd, 48vw 6vh #fff,
            62vw 14vh #f5d0fe, 74vw 9vh #fff, 88vw 16vh #c7d2fe, 95vw 22vh #fff,
            6vw 32vh #e0e7ff, 18vw 28vh #fff, 29vw 38vh #f0abfc, 41vw 26vh #fff,
            55vw 34vh #bae6fd, 68vw 29vh #fff, 81vw 36vh #e9d5ff, 92vw 42vh #fff,
            12vw 52vh #fff, 25vw 48vh #c7d2fe, 38vw 56vh #fff, 52vw 49vh #f5d0fe,
            64vw 58vh #fff, 77vw 51vh #bae6fd, 86vw 62vh #fff, 96vw 55vh #e9d5ff,
            8vw 72vh #f0abfc, 19vw 68vh #fff, 33vw 76vh #e0e7ff, 46vw 69vh #fff,
            59vw 78vh #fff, 71vw 71vh #c7d2fe, 84vw 79vh #fff, 93vw 74vh #f5d0fe,
            14vw 88vh #fff, 28vw 84vh #bae6fd, 44vw 91vh #fff, 67vw 86vh #e9d5ff,
            79vw 92vh #fff, 91vw 89vh #fff;
        animation: twinkle 3.5s infinite alternate ease-in-out;
    }
    .stars-medium {
        width: 3px; height: 3px; background: transparent; border-radius: 50%;
        box-shadow:
            15vw 15vh 4px #e879f9, 32vw 11vh 4px #38bdf8, 58vw 19vh 4px #c084fc,
            83vw 13vh 4px #818cf8, 9vw 44vh 4px #38bdf8, 27vw 33vh 4px #f0abfc,
            49vw 41vh 4px #a855f7, 73vw 45vh 4px #7dd3fc, 90vw 31vh 4px #e879f9,
            17vw 64vh 4px #c084fc, 42vw 61vh 4px #38bdf8, 66vw 67vh 4px #f0abfc,
            85vw 69vh 4px #818cf8, 21vw 82vh 4px #e879f9, 53vw 84vh 4px #38bdf8,
            76vw 85vh 4px #c084fc;
        animation: twinkle 2.5s infinite alternate-reverse ease-in-out;
    }
    @keyframes twinkle { 0% { opacity: 0.35; transform: scale(0.95); } 100% { opacity: 1; transform: scale(1.05); } }

    .sparkle { position: absolute; color: #f3e8ff; text-shadow: 0 0 12px #e879f9, 0 0 24px #818cf8; animation: pulseStar 3s infinite ease-in-out; }
    .sp1 { top: 14%; left: 24%; font-size: 20px; }
    .sp2 { top: 22%; left: 79%; font-size: 24px; animation-delay: 1s; color: #bae6fd; }
    .sp3 { top: 55%; left: 16%; font-size: 18px; animation-delay: 1.7s; color: #f5d0fe; }
    .sp4 { top: 68%; left: 82%; font-size: 22px; animation-delay: 0.5s; }
    @keyframes pulseStar { 0%, 100% { transform: scale(0.7) rotate(0deg); opacity: 0.4; } 50% { transform: scale(1.25) rotate(20deg); opacity: 1; } }

    .shooting-star {
        position: absolute; height: 2.5px;
        background: linear-gradient(-45deg, #ffffff, #e879f9, rgba(0, 0, 255, 0));
        border-radius: 999px; filter: drop-shadow(0 0 10px #d946ef);
        animation: tail 4.2s ease-in-out infinite, shooting 4.2s ease-in-out infinite;
    }
    .shooting-star::after { content: '✦'; position: absolute; left: -6px; top: -11px; color: #ffffff; font-size: 14px; text-shadow: 0 0 10px #fff, 0 0 20px #e879f9; }
    .s1 { top: 8%; left: 85%; animation-delay: 0.4s; }
    .s2 { top: 24%; left: 95%; animation-delay: 1.9s; }
    .s3 { top: 5%; left: 55%; animation-delay: 3.1s; }
    @keyframes tail { 0% { width: 0; } 35% { width: 150px; } 100% { width: 0; } }
    @keyframes shooting { 0% { transform: translateX(0) translateY(0) rotate(-35deg); opacity: 1; } 100% { transform: translateX(-550px) translateY(380px) rotate(-35deg); opacity: 0; } }

    .hero-banner {
        position: relative; z-index: 1;
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.25), rgba(192, 132, 252, 0.22));
        backdrop-filter: blur(18px); border: 1px solid rgba(216, 180, 254, 0.42);
        border-radius: 24px; padding: 1.2rem 1.8rem; margin-bottom: 1rem;
        box-shadow: 0 12px 40px rgba(88, 28, 135, 0.3);
    }
    .hero-title {
        font-size: 1.9rem; font-weight: 800;
        background: linear-gradient(90deg, #c7d2fe, #f5d0fe, #7dd3fc);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin: 0;
    }
    .hero-sub { color: #e2e8f0 !important; font-size: 0.94rem; margin-top: 0.25rem; }

    .stat-card {
        background: rgba(24, 22, 64, 0.68); backdrop-filter: blur(14px);
        border: 1px solid rgba(192, 132, 252, 0.35); border-radius: 18px;
        padding: 0.85rem 1.1rem; text-align: center; box-shadow: 0 6px 20px rgba(0, 0, 0, 0.25);
    }
    .stat-num { font-size: 1.55rem; font-weight: 800; background: linear-gradient(90deg, #e0e7ff, #f0abfc); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
    .stat-label { font-size: 0.78rem; color: #c4b5fd; font-weight: 600; margin-top: 2px; }

    .stTabs [data-baseweb="tab-list"] {
        display: flex; justify-content: center; gap: 14px;
        background: rgba(17, 14, 43, 0.72); backdrop-filter: blur(16px);
        border-radius: 22px; padding: 8px 12px; border: 1px solid rgba(192, 132, 252, 0.35);
        max-width: 860px; margin: 0.8rem auto 1.4rem auto;
    }
    .stTabs [data-baseweb="tab"] { flex: 1; justify-content: center; border-radius: 15px !important; padding: 0.7rem 1.3rem !important; color: #d8b4fe !important; font-weight: 700 !important; }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #4f46e5 0%, #9333ea 55%, #db2777 100%) !important;
        color: #ffffff !important; border: 1px solid rgba(245, 208, 254, 0.7) !important;
        box-shadow: 0 6px 24px rgba(168, 85, 247, 0.55) !important;
    }
    .stTabs [data-baseweb="tab-highlight"] { display: none !important; }

    .stButton > button, .stDownloadButton > button {
        background: linear-gradient(135deg, rgba(79, 70, 229, 0.35) 0%, rgba(168, 85, 247, 0.35) 100%) !important;
        color: #ffffff !important; border: 1px solid rgba(216, 180, 254, 0.55) !important;
        border-radius: 18px !important; padding: 0.7rem 1.2rem !important; font-weight: 700 !important;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        background: linear-gradient(135deg, #6366f1 0%, #c084fc 50%, #ec4899 100%) !important;
        border-color: #f5d0fe !important; transform: translateY(-2px);
    }

    [data-testid="stBottom"] { background: linear-gradient(to top, #060818 72%, transparent) !important; padding-bottom: 1.2rem !important; }
    [data-testid="stChatInput"] {
        max-width: 860px; margin: 0 auto; background: rgba(23, 21, 59, 0.9) !important;
        border: 1.5px solid rgba(192, 132, 252, 0.65) !important; border-radius: 28px !important;
    }
    [data-testid="stChatInput"] textarea { color: #ffffff !important; }
    [data-testid="stChatMessage"] {
        max-width: 860px; margin: 0 auto 1rem auto;
        background: rgba(24, 22, 64, 0.72) !important; border: 1px solid rgba(192, 132, 252, 0.32);
        border-radius: 22px; padding: 1.1rem 1.4rem;
    }

    [data-testid="stSidebar"] { background: linear-gradient(180deg, #0c0a24 0%, #1c0f40 100%) !important; border-right: 1px solid rgba(192, 132, 252, 0.25); }
    .glass-card { background: rgba(255, 255, 255, 0.06); border: 1px solid rgba(192, 132, 252, 0.28); border-left: 4px solid #c084fc; border-radius: 16px; padding: 0.85rem 1rem; margin-bottom: 0.75rem; font-size: 0.86rem; }
    .glass-label { font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 1px; color: #e9d5ff; margin-bottom: 0.25rem; }

    .breath-widget {
        background: radial-gradient(circle at center, rgba(168, 85, 247, 0.32), rgba(23, 21, 59, 0.72));
        border: 1.5px solid rgba(216, 180, 254, 0.48); border-radius: 22px; padding: 1.35rem 1rem; text-align: center; margin-bottom: 1rem;
    }
    .orb {
        width: 92px; height: 92px; margin: 0.4rem auto 0.9rem auto; border-radius: 50%;
        background: conic-gradient(from 90deg, #818cf8, #e879f9, #38bdf8, #c084fc, #818cf8);
        box-shadow: 0 0 38px rgba(217, 70, 239, 0.9), inset 0 0 18px rgba(255, 255, 255, 0.45);
        animation: orbPulse 7s infinite ease-in-out;
    }
    @keyframes orbPulse { 0%, 100% { transform: scale(0.78); opacity: 0.85; } 50% { transform: scale(1.3); opacity: 1; } }

    .journal-card {
        max-width: 860px; margin: 0 auto 1rem auto; background: rgba(24, 22, 64, 0.78);
        border: 1px solid rgba(192, 132, 252, 0.4); border-top: 4px solid #c084fc; border-radius: 20px; padding: 1.35rem;
    }
    .intensity-box {
        background: rgba(30, 27, 75, 0.78);
        border: 1.5px solid rgba(192, 132, 252, 0.5);
        border-radius: 20px;
        padding: 1rem 1.3rem;
        margin-bottom: 1rem;
        box-shadow: 0 8px 24px rgba(124, 58, 237, 0.22);
    }
    .pill { display: inline-block; padding: 0.28rem 0.85rem; border-radius: 999px; font-size: 0.78rem; font-weight: 600; margin-left: 0.4rem; }
    .pill-pink { background: rgba(244, 114, 182, 0.24); color: #fbcfe8; border: 1px solid #f472b6; }
    .pill-blue { background: rgba(56, 189, 248, 0.24); color: #bae6fd; border: 1px solid #38bdf8; }
    .pill-purple { background: rgba(192, 132, 252, 0.24); color: #f3e8ff; border: 1px solid #c084fc; }
    .pill-green { background: rgba(52, 211, 153, 0.22); color: #a7f3d0; border: 1px solid #34d399; }
</style>

<div class="sky-wrapper">
    <div class="stars-small"></div><div class="stars-medium"></div>
    <div class="sparkle sp1">✦</div><div class="sparkle sp2">✧</div><div class="sparkle sp3">✦</div><div class="sparkle sp4">✧</div>
    <div class="shooting-star s1"></div><div class="shooting-star s2"></div><div class="shooting-star s3"></div>
</div>
""", unsafe_allow_html=True)

SUPPORT_MESSAGES = [
    "✨ Bir düşünce zihninden geçti diye gerçek olmak zorunda değildir; düşünceler yalnızca zihinsel olaylardır.",
    "🌌 Zihnin seni korumaya çalışıyor ama çalan her alarm gerçek bir tehlike olduğu anlamına gelmez.",
    "🔮 Belirsizliğe tahammül edebilmek büyük bir güçtür; her şeyi şu saniye çözmek zorunda değilsin.",
    "🌙 Duygular gökyüzündeki bulutlar gibidir; yoğunlaşır, geçer ama gökyüzü hep yerindedir.",
    "💫 Bugün elinden gelenin en iyisi, sadece dinlenmek ve nefes almak olsa bile bu yeterlidir.",
    "🌿 Kontrol edemediğin şeyleri bırakmak pes etmek değil, enerjini kendine saklamaktır.",
    "🦋 Geçmişte atlattığın her zorluk, bugünkü dayanıklılığının sessiz bir kanıtıdır.",
    "⭐ Kusursuz olmaya değil, sadece şu an burada ve güvende olmaya ihtiyacın var."
]

# =====================================================================
# GELİŞTİRİLMİŞ RASTGELE CÜMLE & SOKRATİK SORU HAVUZU
# =====================================================================
APPROVAL_WORDS = {
    "onaylıyorum", "onayliyorum", "evet", "haklısın", "haklisin",
    "katılıyorum", "katiliyorum", "mantıklı", "mantikli", "doğru",
    "dogru", "aynen", "tamam", "olur", "güzel", "guzel", "kabul",
    "bencede", "bence de", "harika", "iyi", "süper", "super"
}

DISTORTION_QUESTIONS = {
    "Felaketleştirme": [
        "Bu en kötü senaryo gerçekten gerçekleşse bile 1 hafta veya 1 ay sonra hâlâ aynı ağırlıkta olur mu?",
        "Şu an zihnin olabilecek en karanlık sonuca odaklanmış gibi; bunun gerçekleşme ihtimali yüzde kaç sence?",
        "Diyelim ki işler tam istediğin gibi gitmedi, bunu telafi etmek için atabileceğin en küçük adım ne olurdu?",
        "Geçmişte 'mahvoldum' diye düşündüğün ama sonradan toparladığın benzer bir anı hatırlıyor musun?"
    ],
    "Aşırı Genelleme": [
        "Tek bir olay üzerinden 'hep böyle oluyor' diyor olabilir miyiz? Bu durum sadece şu ana mı özgü?",
        "Bu düşünceyi kural haline getirmeden önce, aksine giden en az bir küçük istisna bulabilir misin?",
        "Bir anlık zorlanmayı tüm karakterine veya geleceğine yaymak sence ne kadar adil?",
        "Aynı durum hayatında her seferinde mi yaşandı, yoksa sadece bu hafta üst üste mi geldi?"
    ],
    "Zihin Okuma & Kişiselleştirme": [
        "Karşındakinin tam olarak böyle düşündüğünü gösteren somut bir kanıtın var mı, yoksa bir tahmin mi yürütüyorsun?",
        "O kişinin davranışının senden tamamen bağımsız (yorgunluk, stres, dalgınlık gibi) başka bir sebebi olabilir mi?",
        "Biri sana doğrudan bunu söylemediyse, zihninin bu boşluğu en olumsuz ihtimalle dolduruyor olması mümkün mü?",
        "Başka birinin ruh halinden kendini sorumlu tutmak sana gereğinden fazla yük bindirmiyor mu?"
    ],
    "Meli / Malı Katı Kuralları": [
        "Kendine koyduğun bu 'kesinlikle böyle olmalı' kuralını biraz esnetsek, 'tercih ederim ama şart değil' desek nasıl hissettirir?",
        "Sence mükemmel olmayan bir sonuç da 'yeterince iyi' ve değerli sayılabilir mi?",
        "Bu katı kuralı en yakın arkadaşına da aynı sertlikle uygular mıydın?",
        "Hata yapma payı bıraktığında gerçekten her şey bozulur mu, yoksa nefes alacak alan mı açılır?"
    ],
    "Duygusal Çıkarsama": [
        "Şu an çok yoğun hissetmen, bu düşüncenin %100 gerçek bir tehlike olduğu anlamına mı geliyor?",
        "Duygularımızı birer hava durumu gibi düşünsek; fırtına çıkması o anki gerçeğin kalıcı olduğunu kanıtlar mı?",
        "Şu anki kaygı/suçluluk hissin biraz yatışmış olsaydı, bu olayı yine aynı şekilde mi yorumlardın?",
        "İçindeki bu ağır his bir alarm olabilir; ama çalan her alarm gerçekten yangın olduğu anlamına gelir mi?"
    ]
}

STEP_0_ACKS = [
    "Seni anlıyorum; **'{sit}'** durumu şu an sende **{int_b}/10** şiddetinde bir yük yaratmış.",
    "Bunu açıkça paylaştığın için teşekkürler. **'{sit}'** sende **{int_b}/10** gibi belirgin bir ağırlık oluşturmuş.",
    "**'{sit}'** olayının şu an **{int_b}/10** şiddetinde hissettirmesi çok anlaşılır."
]

STEP_0_QUESTIONS = [
    "CBT'de olayların kendisinden çok, o an zihnimizden geçen cümleler bizi yorar. Şimdi o sese odaklanalım:\n\n**2. Adım — Otomatik Düşünce:** Bu olay yaşandığında içinden geçen en acımasız veya en endişeli cümle tam olarak neydi?",
    "Şimdi olayın içindeki o ilk iç sese kulak verelim:\n\n**2. Adım — Otomatik Düşünce:** O an aklından hızla geçen ve seni en çok sarsan cümle hangisiydi?",
    "Duyguyu büyüten çoğu zaman olay değil, zihnin ona verdiği ilk yorumdur:\n\n**2. Adım — Otomatik Düşünce:** Zihninin o saniye ürettiği en keskin veya korkutucu yorum ne oldu?"
]

STEP_1_QUESTIONS = [
    "**3. Adım — Somut Kanıt Kontrolü:** Şimdi bir dedektif gibi düşünelim 🔍 *'{thought}'* düşüncesinin **kesinlikle doğru olduğunu gösteren**, duygularından bağımsız somut gerçekler neler?",
    "**3. Adım — Somut Kanıt Kontrolü:** Bir mahkemede olsaydın, *'{thought}'* cümlesini savunmak için hangi nesnel kanıtları sunabilirdin?",
    "**3. Adım — Somut Kanıt Kontrolü:** Seni *'{thought}'* düşüncesine bu kadar inandıran gözlemlenebilir bir veri var mı?"
]

STEP_2_ACKS = [
    "Anladım, şu an bunu kanıt olarak görüyorsun. Şimdi zihninin karanlıkta bıraktığı diğer tarafa ışık tutalım ⚖️",
    "Not ettim; zihnin bu detayı ön plana çıkarmış. Şimdi madalyonun diğer yüzüne bakalım ⚖️",
    "Bunu dürüstçe yazman çok değerli. Şimdi bir de aksini gösterebilecek noktalara odaklanalım ⚖️"
]

STEP_2_QUESTIONS = [
    "**4. Adım — Karşıt Kanıtlar & İstisnalar:** Geçmişte buna benzer zorlandığın ama bir şekilde üstesinden geldiğin veya şu an *'{thought}'* düşüncesinin **%100 doğru olmadığını gösteren** en küçük bir detay bile olsa nedir? *(Aklına gelmiyorsa 'yok' yazabilirsin, birlikte bakarız)*",
    "**4. Adım — Karşıt Kanıtlar & İstisnalar:** *'{thought}'* düşüncesine karşı çıkan, aksini gösteren küçük de olsa bir istisna aklına geliyor mu? *(Bulamazsan 'yok' yazabilirsin)*",
    "**4. Adım — Karşıt Kanıtlar & İstisnalar:** Zihnin şu an görmezden geliyor olabilir ama elinde bu fikri zayıflatan herhangi bir gerçek var mı?"
]

STEP_3_POSITIVE_ACKS = [
    "Çok güzel bir nokta yakaladın; bu bile düşüncenin mutlak gerçek olmadığını gösteriyor.",
    "Harika bir farkındalık; zihninin çizdiği o katı tablo aslında küçük de olsa çatladı.",
    "İşte bu! Tek bir istisna bile otomatik düşüncenin %100 doğru olmadığını kanıtlar."
]

STEP_3_STUCK_ACKS = [
    "Şu an duygun yoğun olduğu için karşıt bir kanıt görememen çok normal; zihnimiz üzgün veya yorgunken olumlu kanıtlara karşı körleşir (Zihinsel Filtreleme).",
    "Aklına şu an bir kanıt gelmemesi çok insani; yoğun kaygı anında beyin yalnızca tehdide odaklanır.",
    "Zorlanman gayet anlaşılır; zaten bu yüzden şimdi farklı bir bakış açısı deneyeceğiz."
]

STEP_4_QUESTIONS = [
    "**5. Adım — Sokratik Çifte Standart Tekniği:** Diyelim ki çok sevdiğin en yakın arkadaşın tam olarak **'{sit}'** durumunu yaşıyor ve sana gelip *'{thought}'* diyor. Ona ne söylerdin? Kendine söylediğin kadar sert mi konuşurdun?",
    "**5. Adım — Sokratik Çifte Standart Tekniği:** En yakın dostun aynı **'{sit}'** olayını yaşayıp kendini *'{thought}'* diye yıpratsaydı, ona hangi şefkatli cümleyi kurardın?",
    "**5. Adım — Sokratik Çifte Standart Tekniği:** Bu olayı dışarıdan izleyen bilge ve anlayışlı bir arkadaş olsaydın, kendine ne tavsiye ederdin?"
]

STEP_5_ACKS = [
    "Bak, başkasına gösterebildiğin o sağduyuyu ve şefkati aslında içinde taşıyorsun 💜",
    "Ne kadar dengeli ve sıcak bir yaklaşım… Aynı şefkati kendine de gösterebilirsin 💜",
    "Bu bakış açısı çok kıymetli; dışarıdan bakınca tablo her zaman biraz daha netleşiyor 💜"
]

STEP_5_QUESTIONS = [
    "**6. Adım — Gerçekçi Senaryo Analizi:** Bu durumla ilgili en kötü ihtimal gerçekleşse bile dünyan tamamen yıkılır mı, yoksa telafi edilebilir mi? Sence en **gerçekçi** sonuç ne olur?",
    "**6. Adım — Gerçekçi Senaryo Analizi:** Zihninin çizdiği uç senaryoları bir kenara bıraksak, en gerçekçi ve makul sonuç ne olur? Bununla baş edebilecek gücün var mı?",
    "**6. Adım — Gerçekçi Senaryo Analizi:** Korktuğun o sonuçla yüzleşsen bile bunun üzerinden biraz zaman geçtiğinde olay sana nasıl görünecek?"
]

STEP_6_INTROS = [
    "Adım adım harika bir değerlendirme yaptık! Şimdi tüm konuştuklarımızı tek bir dengeli cümlede toplayalım 🌱",
    "Bak, başından beri ne kadar net bir tablo çıkardın. Şimdi bunu sana özel dengeli bir cümleye dönüştürelim 🌱",
    "Düşünceni tek taraflı bir alarm olmaktan çıkarıp daha gerçekçi bir çerçeveye oturttuk 🌱"
]


def is_approval_reply(text: str) -> bool:
    clean = text.strip().lower().strip(".,!?;:")
    words = clean.split()
    return (len(words) <= 4) and (clean in APPROVAL_WORDS or any(w in APPROVAL_WORDS for w in words))


if "step" not in st.session_state:
    st.session_state.step = 0
if "messages" not in st.session_state:
    st.session_state.messages = []
if "current_record" not in st.session_state:
    st.session_state.current_record = {}
if "support_msg" not in st.session_state:
    st.session_state.support_msg = random.choice(SUPPORT_MESSAGES)
if "start_intensity" not in st.session_state:
    st.session_state.start_intensity = 7
if "awaiting_post_rating" not in st.session_state:
    st.session_state.awaiting_post_rating = False
if "benchmark_cache" not in st.session_state:
    st.session_state.benchmark_cache = None

STEPS_INFO = [
    ("1/7 • Yaşanan Olay & Duygu Şiddeti", 0.14),
    ("2/7 • Otomatik Düşünce & BERTurk Analizi", 0.28),
    ("3/7 • Destekleyen Somut Kanıtlar", 0.42),
    ("4/7 • Karşıt Kanıtlar & Gözden Kaçanlar", 0.56),
    ("5/7 • Sokratik Perspektif (Çifte Standart)", 0.70),
    ("6/7 • Gerçekçi Senaryo Analizi", 0.85),
    ("7/7 • Dengeli Alternatif Düşünce & Kapanış", 1.0)
]


def get_context_flags(tags, custom_note):
    full = (" ".join(tags) + " " + custom_note).lower()
    return {
        "has_okb": "okb" in full or "takıntı" in full,
        "low_energy": "düşük enerji" in full or "yorgun" in full or "halsiz" in full,
        "social": "sosyal kaygı" in full,
        "raw_note": custom_note.strip()
    }


def is_stuck_or_negative(text):
    clean = text.strip().lower().rstrip(".!?")
    stuck_words = ["yok", "bilmiyorum", "bakamam", "bulamıyorum", "hiç", "sanmam", "hayır", "yoktur", "aklıma gelmiyor", "değiştirmiyor", "kötü olduğu"]
    return (len(clean) <= 12 and any(w in clean for w in stuck_words)) or any(p in clean for p in ["değiştirmiyor", "hep aynı", "düzelmez", "imkansız", "berbat"])


def build_context_aware_reframe(situation, auto_thought, distortion, flags, realistic="", friend_view=""):
    sit_lower = situation.lower()
    extra_parts = []
    if realistic and len(realistic.strip()) > 3:
        extra_parts.append(f"En gerçekçi değerlendirmem: '{realistic.strip()}'.")
    if friend_view and len(friend_view.strip()) > 3:
        extra_parts.append(f"Kendime bir dostuma yaklaşır gibi '{friend_view.strip()}' diyebilirim.")
    extra_txt = (" " + " ".join(extra_parts)) if extra_parts else ""

    if any(k in sit_lower for k in ["proje", "kod", "hata", "ödev", "sınav", "çalışmıyor"]):
        templates = [
            f"Şu an '{situation}' durumu nedeniyle zihnim '{auto_thought}' diyerek {distortion} yapıyor. Oysa bir şeyin şu an eksik olması benim yetersiz olduğum anlamına gelmez; bu sadece henüz çözülmemiş bir aşama.{extra_txt}",
            f"'{situation}' anında aklıma '{auto_thought}' düşüncesi geldi ama bu mutlak bir gerçek değil. Kısa bir mola verip küçük bir adımdan devam edebilirim.{extra_txt}"
        ]
    elif flags["has_okb"]:
        templates = [
            f"'{situation}' anında zihnime '{auto_thought}' düşüncesi geldi ama bu bir gerçek değil, OKB kaynaklı bir yanlış alarm. Bu düşünceyi şu an çözmek zorunda değilim; sadece geçmesine izin veriyorum.{extra_txt}",
            f"Zihnim '{auto_thought}' diyerek kontrol etmemi istese de çalan her alarm gerçek bir tehlike değildir.{extra_txt}"
        ]
    else:
        templates = [
            f"'{situation}' olayını yaşarken '{auto_thought}' diye düşündüm ama hissettiğim yoğun duygu bu düşüncenin %100 gerçek olduğunu kanıtlamaz.{extra_txt}",
            f"Zihnim '{auto_thought}' dese de şu anki hislerim kesin kanıt değildir. Kendime en yakın arkadaşıma göstereceğim anlayışı gösterip adım adım ilerleyebilirim.{extra_txt}"
        ]
    return random.choice(templates)


def process_user_input(user_text, notes_text, selected_tags, custom_note):
    if st.session_state.awaiting_post_rating:
        st.warning("Önce yukarıdaki karttan çalışma sonrası duygu şiddeti puanını seçip 'Günlüğe Kaydet' butonuna basabilirsin.")
        return

    st.session_state.messages.append({"role": "user", "content": user_text})
    step = st.session_state.step
    rec = st.session_state.current_record
    flags = get_context_flags(selected_tags, custom_note)

    if step == 0:
        rec["situation"] = user_text
        rec["int_before"] = st.session_state.start_intensity
        note_ack = f"\n> 💜 *Profil notunu (`{notes_text}`) dikkate alarak ilerliyorum.*" if notes_text else ""
        ack = random.choice(STEP_0_ACKS).format(sit=user_text, int_b=rec["int_before"])
        q = random.choice(STEP_0_QUESTIONS)
        reply = f"{ack}{note_ack}\n\n{q}"
        st.session_state.step = 1

    elif step == 1:
        rec["automatic_thought"] = user_text
        with st.spinner("🤖 Eğitilmiş BERTurk cümlendeki duygu ve bilişsel kalıbı çözümlüyor..."):
            bert_res = analyze_with_bert(f"{rec['situation']}. {user_text}")

        rec["emotion"] = bert_res["emotion"]
        rec["distortion"] = bert_res["distortion"]

        okb_note = (
            "\n> 🧠 **OKB Perspektifi:** Zihnin belirsizliği 'kesin felaket' gibi etiketleyerek seni kontrol etmeye zorluyor; ancak bu sadece bir zihin alarmı."
            if flags["has_okb"] else ""
        )

        # BERTurk çarpıtma tespit ettiyse %60 ihtimalle çarpıtmaya özel Sokratik soru seç
        dist_name = bert_res["distortion"]
        if dist_name in DISTORTION_QUESTIONS and random.random() < 0.6:
            q_step2 = f"**3. Adım — Bilişsel Çarpıtma Sorgulaması ({dist_name}):** {random.choice(DISTORTION_QUESTIONS[dist_name])}"
        else:
            q_step2 = random.choice(STEP_1_QUESTIONS).format(thought=user_text)

        reply = (
            f"🤖 **BERTurk Bilişsel Çözümleme:**\n"
            f"- **Model:** `{bert_res['bert_raw']}`\n"
            f"- **Baskın Duygu:** `{bert_res['emotion']}` *(Güven: **%{bert_res['confidence']}**)*\n"
            f"- **Tespit Edilen Düşünce Tuzağı:** `{bert_res['distortion']}` — *{bert_res['desc']}*"
            f"{okb_note}\n\n"
            f"{q_step2}"
        )
        st.session_state.step = 2

    elif step == 2:
        rec["evidence_for"] = user_text
        ack = random.choice(STEP_2_ACKS)
        q = random.choice(STEP_2_QUESTIONS).format(thought=rec["automatic_thought"])
        reply = f"{ack}\n\n{q}"
        st.session_state.step = 3

    elif step == 3:
        if is_stuck_or_negative(user_text):
            rec["evidence_against"] = "Kişi o an karşıt kanıt bulmakta zorlandı; Sokratik çifte standart tekniğine geçildi."
            empathy_bridge = random.choice(STEP_3_STUCK_ACKS)
        else:
            rec["evidence_against"] = user_text
            empathy_bridge = random.choice(STEP_3_POSITIVE_ACKS)

        q = random.choice(STEP_4_QUESTIONS).format(sit=rec["situation"], thought=rec["automatic_thought"])
        reply = f"{empathy_bridge}\n\n{q}"
        st.session_state.step = 4

    elif step == 4:
        rec["socratic_friend"] = user_text
        ack = random.choice(STEP_5_ACKS)
        dist_name = rec.get("distortion", "")
        if dist_name in DISTORTION_QUESTIONS and random.random() < 0.5:
            q = f"**6. Adım — Gerçekçi Senaryo Analizi:** {random.choice(DISTORTION_QUESTIONS[dist_name])}"
        else:
            q = random.choice(STEP_5_QUESTIONS)
        reply = f"{ack}\n\n{q}"
        st.session_state.step = 5

    elif step == 5:
        rec["realistic_outcome"] = user_text
        suggested_reframe = build_context_aware_reframe(
            rec["situation"],
            rec["automatic_thought"],
            rec["distortion"],
            flags,
            realistic=rec.get("realistic_outcome", ""),
            friend_view=rec.get("socratic_friend", "")
        )
        rec["suggested_reframe"] = suggested_reframe
        intro = random.choice(STEP_6_INTROS)

        reply = (
            f"{intro}\n\n"
            f"**7. Adım — Yeni Dengeli Düşüncen:**\n"
            f"Senin durumuna özel hazırladığım şu dengeli cümleyi kullanabilir ya da kendi cümleni yazabilirsin:\n\n"
            f"> ✨ *\"{suggested_reframe}\"*\n\n"
            f"*(Bu cümleyi onaylıyorsan **'onaylıyorum'** veya **'haklısın'** yazabilir, ya da kendi dengeli cümleni gönderebilirsin)*"
        )
        st.session_state.step = 6

    elif step == 6:
        if is_approval_reply(user_text) or is_stuck_or_negative(user_text):
            final_alt = rec.get("suggested_reframe") or build_context_aware_reframe(
                rec["situation"], rec["automatic_thought"], rec["distortion"], flags,
                realistic=rec.get("realistic_outcome", ""),
                friend_view=rec.get("socratic_friend", "")
            )
            prefix = (
                "Zihninin direncini fark ediyorum, o yüzden senin yerine bu şefkatli ve gerçekçi çerçeveyi kaydediyorum:\n\n"
                if is_stuck_or_negative(user_text) and not is_approval_reply(user_text) else ""
            )
        else:
            final_alt = user_text
            prefix = ""

        combined_against = f"{rec.get('evidence_against', '')} | Arkadaş perspektifi: {rec.get('socratic_friend', '')} | Gerçekçi sonuç: {rec.get('realistic_outcome', '')}"
        rec["evidence_against"] = combined_against
        rec["alternative_thought"] = final_alt
        rec["notes_snapshot"] = notes_text
        st.session_state.awaiting_post_rating = True

        reply = (
            f"{prefix}🌱 **Dengeli Alternatif Düşüncen Belirlendi:**\n"
            f"> *\"{final_alt}\"*\n\n"
            f"Sohbetin başında duygu şiddetin **{rec.get('int_before', 7)}/10** idi. "
            f"Şimdi aşağıda açılan kutudan **şu anki (çalışma sonrası) duygu şiddetini** seçip günlüğüne kaydet 👇"
        )

    st.session_state.messages.append({"role": "assistant", "content": reply})


all_records = get_all_records()
total_count = len(all_records)
today_str = datetime.now().strftime("%Y-%m-%d")
today_count = sum(1 for r in all_records if r[1].startswith(today_str))

if total_count > 0:
    emotions_list = [r[4] for r in all_records]
    top_emotion = max(set(emotions_list), key=emotions_list.count).split(" ")[0]
    relief_scores = [max(0, round(((r[10] - r[11]) / r[10]) * 100)) for r in all_records if len(r) >= 12 and r[10] and r[10] > 0]
    avg_relief = f"%{round(sum(relief_scores)/len(relief_scores))}" if relief_scores else "%42"
else:
    top_emotion = "Henüz Yok"
    avg_relief = "%0"

with st.sidebar:
    st.markdown("### 🎧 Huzur & Doğa Sesleri")
    components.html(f"""
    <div style="background: linear-gradient(135deg, rgba(79,70,229,0.32), rgba(192,132,252,0.28));
                border: 1px solid rgba(216,180,254,0.5); border-radius: 18px; padding: 12px;
                font-family: 'Plus Jakarta Sans', sans-serif; color: white;">
        <div style="display:grid; grid-template-columns: 1fr 1fr; gap: 7px; margin-bottom: 10px;">
            <button onclick="playLocal('rain')" style="background: rgba(99,102,241,0.45); border: 1px solid #c084fc; color: white; border-radius: 12px; padding: 8px 5px; font-weight: 700; font-size: 11.5px; cursor: pointer;">🌧️ Yağmur Sesi</button>
            <button onclick="playLocal('ocean')" style="background: rgba(56,189,248,0.38); border: 1px solid #7dd3fc; color: white; border-radius: 12px; padding: 8px 5px; font-weight: 700; font-size: 11.5px; cursor: pointer;">🌊 Okyanus Dalgası</button>
            <button onclick="playLocal('fire')" style="background: rgba(244,114,182,0.38); border: 1px solid #f472b6; color: white; border-radius: 12px; padding: 8px 5px; font-weight: 700; font-size: 11.5px; cursor: pointer;">🔥 Şömine Ateşi</button>
            <button onclick="playFreq('meditation')" style="background: rgba(168,85,247,0.42); border: 1px solid #e879f9; color: white; border-radius: 12px; padding: 8px 5px; font-weight: 700; font-size: 11.5px; cursor: pointer;">🧘 528Hz Meditasyon</button>
            <button onclick="playFreq('freq432')" style="grid-column: span 2; background: linear-gradient(90deg, rgba(99,102,241,0.45), rgba(217,70,239,0.45)); border: 1px solid #f0abfc; color: white; border-radius: 12px; padding: 7px; font-weight: 700; font-size: 11.5px; cursor: pointer;">🔮 432Hz Kozmik Şifa & Derin Odak Frekansı</button>
        </div>
        <div style="display:flex; align-items:center; gap:8px; margin-bottom: 6px;">
            <span style="font-size:13px;">🔊</span>
            <input type="range" id="volSlider" min="0" max="1" step="0.05" value="0.7" oninput="setVol(this.value)" style="width:100%; accent-color:#e879f9; cursor:pointer;">
            <button onclick="stopAll()" style="background: rgba(244,63,94,0.45); border: 1px solid #fda4af; color: #ffe4e6; border-radius: 8px; padding: 4px 9px; font-weight: 700; font-size: 11px; cursor: pointer;">🔇</button>
        </div>
        <div id="statusTxt" style="font-size: 11px; color: #f3e8ff; text-align: center; font-weight:600;">Ses kapalı • Bir atmosfer seç ✨</div>
    </div>
    <script>
        const LOCAL_AUDIO_DATA = {{ rain: "{AMBIENT_AUDIO_DATA['rain']}", ocean: "{AMBIENT_AUDIO_DATA['ocean']}", fire: "{AMBIENT_AUDIO_DATA['fire']}" }};
        const LABELS = {{ rain: "🌧️ Yağmur Damlaları Çalıyor...", ocean: "🌊 Okyanus Dalgaları Çalıyor...", fire: "🔥 Sıcak Şömine Ateşi Çalıyor..." }};
        let localAudio = new Audio(); localAudio.loop = true; let ctx = null, masterGain = null, activeOscs = [];
        function setVol(val) {{ localAudio.volume = val; if (masterGain && ctx) masterGain.gain.setTargetAtTime(val, ctx.currentTime, 0.05); }}
        function stopAll() {{ localAudio.pause(); localAudio.currentTime = 0; activeOscs.forEach(n => {{ try {{ n.stop(); }} catch(e) {{}} }}); activeOscs = []; document.getElementById('statusTxt').innerText = "🔇 Ses durduruldu"; }}
        function playLocal(type) {{ stopAll(); localAudio.src = LOCAL_AUDIO_DATA[type]; localAudio.volume = document.getElementById('volSlider').value; localAudio.play(); document.getElementById('statusTxt').innerText = LABELS[type]; }}
        function playFreq(type) {{
            stopAll();
            if (!ctx) {{ const AudioCtx = window.AudioContext || window.webkitAudioContext; ctx = new AudioCtx(); masterGain = ctx.createGain(); masterGain.gain.value = document.getElementById('volSlider').value; masterGain.connect(ctx.destination); }}
            if (ctx.state === 'suspended') ctx.resume();
            const freqs = type === 'meditation' ? [264, 396, 528] : [108, 216, 432, 435];
            freqs.forEach((freq, idx) => {{
                const osc = ctx.createOscillator(), g = ctx.createGain();
                osc.type = 'sine'; osc.frequency.value = freq; g.gain.value = 0.06;
                osc.connect(g); g.connect(masterGain); osc.start(); activeOscs.push(osc);
            }});
            document.getElementById('statusTxt').innerText = type === 'meditation' ? "🧘 528Hz Meditasyon Çalıyor..." : "🔮 432Hz Kozmik Frekans Çalıyor...";
        }}
    </script>
    """, height=185)

    st.markdown("### 📝 Danışan & Kişisel Notlar")
    selected_tags = st.multiselect("Durum / Hassasiyet Etiketleri:", ["OKB / Takıntılı Düşünceler", "Genel Kaygı", "Sosyal Kaygı", "Panik Hissi", "Mükemmeliyetçilik", "Düşük Enerji"], placeholder="Etiket seç...")
    custom_note = st.text_area("Özel Notun (Tetikleyiciler, OKB vb.):", placeholder="Örn: OKB kaynaklı kontrol etme dürtüm tetiklendi...", height=65)
    combined_notes = (f"[{', '.join(selected_tags)}] " if selected_tags else "") + custom_note.strip()

    if combined_notes:
        st.success(f"✨ **Aktif Sohbet Modu:** {combined_notes}")

    st.divider()
    st.markdown("""
    <div class="breath-widget">
        <div class="orb"></div>
        <div style="font-weight:700; color:#f3e8ff; font-size:0.95rem;">🫧 Sakinleşme Nefesi</div>
        <div style="font-size:0.78rem; color:#c4b5fd; margin-top:4px;">Balon büyürken derin nefes al, küçülürken yavaşça ver...</div>
    </div>
    """, unsafe_allow_html=True)

    with st.expander("🌿 5-4-3-2-1 Topraklama Tekniği"):
        st.markdown("- 👀 **5** gördüğün nesne\n- ✋ **4** dokunduğun yüzey\n- 👂 **3** duyduğun ses\n- 👃 **2** koku\n- 💧 **1** derin nefes")

    st.info(st.session_state.support_msg)
    if st.button("✨ Yeni Destekleyici Mesaj", use_container_width=True):
        st.session_state.support_msg = random.choice([m for m in SUPPORT_MESSAGES if m != st.session_state.support_msg])
        st.rerun()

    st.divider()
    st.markdown("### 🧭 Canlı Düşünce Özeti")
    rec = st.session_state.current_record
    st.markdown(f"""
    <div class="glass-card"><div class="glass-label">🎚️ Başlangıç Şiddeti</div><div><b>{rec.get("int_before", st.session_state.start_intensity)} / 10</b></div></div>
    <div class="glass-card"><div class="glass-label">📌 Yaşanan Olay</div><div>{rec.get("situation", "<i>Bekleniyor...</i>")}</div></div>
    <div class="glass-card"><div class="glass-label">💭 Otomatik Düşünce</div><div>{rec.get("automatic_thought", "<i>Bekleniyor...</i>")}</div></div>
    """, unsafe_allow_html=True)

    if st.button("🔄 Sohbeti Sıfırla", use_container_width=True):
        st.session_state.step = 0
        st.session_state.current_record = {}
        st.session_state.messages = []
        st.session_state.awaiting_post_rating = False
        st.rerun()

st.markdown("""
<div class="hero-banner">
    <div class="hero-title">🔮 MindMate AI • Kozmik CBT & BERTurk Asistanı</div>
    <div class="hero-sub">dbmdz/bert-base-turkish-cased destekli Türkçe bilişsel modelleme ve Sokratik düşünce günlüğü asistanı.</div>
</div>
""", unsafe_allow_html=True)

s1, s2, s3, s4 = st.columns(4)
with s1:
    st.markdown(f'<div class="stat-card"><div class="stat-num">📓 {total_count}</div><div class="stat-label">Toplam Günlük Kaydı</div></div>', unsafe_allow_html=True)
with s2:
    st.markdown(f'<div class="stat-card"><div class="stat-num">✨ {today_count}</div><div class="stat-label">Bugünkü Kayıt</div></div>', unsafe_allow_html=True)
with s3:
    st.markdown(f'<div class="stat-card"><div class="stat-num">📉 {avg_relief}</div><div class="stat-label">Ortalama Rahatlama</div></div>', unsafe_allow_html=True)
with s4:
    st.markdown(f'<div class="stat-card"><div class="stat-num">🎭 {top_emotion}</div><div class="stat-label">Baskın Duygu</div></div>', unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["🔮 Asistan Sohbeti", f"📓 Düşünce Günlüğüm ({total_count})", "📊 BERTurk & Sınıflandırma Analizi"])

with tab1:
    c_left, c_mid, c_right = st.columns([1, 6, 1])
    with c_mid:
        current_label, progress_val = STEPS_INFO[st.session_state.step]
        st.progress(progress_val, text=f"✨ **{current_label}**")

        if len(st.session_state.messages) == 0:
            st.markdown("""
            <div style="text-align:center; padding: 1.4rem 1rem 0.6rem 1rem;">
                <h2 style="background: linear-gradient(90deg, #c7d2fe, #f5d0fe, #bae6fd); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-weight:800; font-size:2rem;">
                    Merhaba, bugün zihninden neler geçiyor?
                </h2>
                <p style="color:#cbd5e1; font-size:0.95rem;">Önce şu anki duygu şiddetini seç, ardından aşağıdaki kartlardan ya da alt kutudan hemen başla.</p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown('<div class="intensity-box">', unsafe_allow_html=True)
            st.session_state.start_intensity = st.select_slider(
                "🎚️ Sohbete Başlarken Duygu Şiddetin Kaç? (1: Çok Hafif — 10: Çok Yoğun)",
                options=list(range(1, 11)),
                value=st.session_state.start_intensity
            )
            st.markdown('</div>', unsafe_allow_html=True)

            b1, b2, b3 = st.columns(3)
            with b1:
                if st.button("🌀 OKB / Takıntılı düşünce beni yoruyor", use_container_width=True):
                    process_user_input("Bugün OKB kaynaklı takıntılı bir düşünce aklımdan çıkmıyor ve sürekli kontrol etme isteği duyuyorum.", combined_notes, selected_tags, custom_note)
                    st.rerun()
            with b2:
                if st.button("📚 Sınav / Proje telaşı hissediyorum", use_container_width=True):
                    process_user_input("Projem çok kötü oldu ve zamanında yetişmeyecek diye büyük bir telaş yapıyorum.", combined_notes, selected_tags, custom_note)
                    st.rerun()
            with b3:
                if st.button("💔 İletişimde kırıldım / dışlanmış hissettim", use_container_width=True):
                    process_user_input("Bugün çevremdeki insanların bana karşı soğuk davrandığını hissettim ve moralim bozuldu.", combined_notes, selected_tags, custom_note)
                    st.rerun()

        for msg in st.session_state.messages:
            avatar = "🔮" if msg["role"] == "assistant" else "🌙"
            with st.chat_message(msg["role"], avatar=avatar):
                st.markdown(msg["content"])

        if st.session_state.awaiting_post_rating:
            rec = st.session_state.current_record
            before_val = rec.get("int_before", 7)
            st.markdown('<div class="intensity-box">', unsafe_allow_html=True)
            post_val = st.select_slider(
                f"✨ Çalışma Sonrası Güncel Duygu Şiddetin Kaç Oldu? (Başlangıç: {before_val}/10)",
                options=list(range(1, 11)),
                value=max(1, before_val - 2),
                key="post_intensity_slider"
            )
            if st.button("💾 Günlüğe Kaydet ve Tamamla", use_container_width=True):
                add_record(
                    rec["situation"], rec["automatic_thought"], rec["emotion"],
                    rec["distortion"], rec["evidence_for"], rec["evidence_against"],
                    rec["alternative_thought"], rec.get("notes_snapshot", combined_notes),
                    before_val, post_val
                )
                diff = before_val - post_val
                if diff > 0:
                    outcome_txt = f"**-{diff} puan** rahatlama sağlandı 🌟"
                elif diff == 0:
                    outcome_txt = "duygu şiddeti sabit kaldı; farkındalık kazanıldı 💜"
                else:
                    outcome_txt = f"duygu yoğunluğu {post_val}/10 olarak güncellendi; zorlayıcı duygularla yüzleşmek cesaret ister 🌿"

                final_msg = (
                    f"🎉 **Düşünce Günlüğün Başarıyla Kaydedildi!**\n\n"
                    f"- **Duygu Şiddeti Değişimi:** `{before_val}/10` ➔ `{post_val}/10` ({outcome_txt})\n"
                    f"- **Kaydedilen Bağlam:** `{rec.get('notes_snapshot') or 'Genel'}`\n"
                    f"- **Alternatif Düşüncen:** *\"{rec['alternative_thought']}\"*\n\n"
                    f"Üstteki **Düşünce Günlüğüm** ve **BERTurk & Sınıflandırma Analizi** sekmelerinden sonuçlarını görebilir, aşağıdan yeni bir kayıt başlatabilirsin."
                )
                st.session_state.messages.append({"role": "assistant", "content": final_msg})
                st.session_state.step = 0
                st.session_state.current_record = {}
                st.session_state.awaiting_post_rating = False
                st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)

    if prompt := st.chat_input("MindMate'e düşüncelerini yaz..."):
        process_user_input(prompt, combined_notes, selected_tags, custom_note)
        st.rerun()

with tab2:
    if not all_records:
        st.info("Henüz kaydedilmiş bir düşünce günlüğü bulunmuyor.")
    else:
        col_search, col_dl = st.columns([3, 1])
        with col_search:
            search_q = st.text_input("🔍 Günlüklerde ara (olay, düşünce veya OKB/not):", placeholder="Kelime yaz...")
        with col_dl:
            st.write("")
            export_df = pd.DataFrame(all_records, columns=[
                "ID", "Tarih", "Olay", "Otomatik Düşünce", "Duygu", "Çarpıtma",
                "Destekleyen Kanıt", "Karşıt Kanıt", "Alternatif Düşünce", "Klinik Not", "Şiddet Öncesi", "Şiddet Sonrası"
            ][:len(all_records[0])])
            st.download_button("📥 CSV Olarak İndir", data=export_df.to_csv(index=False).encode("utf-8-sig"), file_name="mindmate_gunluklerim.csv", mime="text/csv", use_container_width=True)

        for r in all_records:
            row_text = " ".join(str(x) for x in r).lower()
            if search_q and search_q.lower() not in row_text:
                continue
            note_pill = f'<span class="pill pill-purple">📝 {r[9]}</span>' if len(r) > 9 and r[9] else ""
            intensity_pill = f'<span class="pill pill-green">📉 Şiddet: {r[10]}/10 ➔ {r[11]}/10</span>' if len(r) >= 12 else ""
            st.markdown(f"""
            <div class="journal-card">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; margin-bottom:0.8rem;">
                    <span style="font-weight:700; color:#e9d5ff;">📅 {r[1]}</span>
                    <div>{note_pill}{intensity_pill}<span class="pill pill-pink">🎭 {r[4]}</span><span class="pill pill-blue">🧠 {r[5]}</span></div>
                </div>
                <p><b>📌 Olay:</b> {r[2]}</p>
                <p><b>💭 Otomatik Düşünce:</b> {r[3]}</p>
                <p><b>⚖️ Kanıtlar & Sokratik Analiz:</b> (+) {r[6]} &nbsp;|&nbsp; (-) {r[7]}</p>
                <div style="background: rgba(52, 211, 153, 0.14); border: 1px solid #34d399; color:#d1fae5; padding:0.9rem; border-radius:14px; margin-top:0.6rem;">
                    <b>🌱 Alternatif Dengeli Düşünce:</b> {r[8]}
                </div>
            </div>
            """, unsafe_allow_html=True)
            if st.button(f"🗑️ Kaydı Sil (#{r[0]})", key=f"del_{r[0]}"):
                delete_record(r[0])
                st.rerun()

with tab3:
    st.markdown("### 🤖 Canlı BERTurk Semantik Duygu & Bilişsel Çarpıtma Testi")
    st.caption(get_model_status_text())
    test_col1, test_col2 = st.columns([4, 1])
    with test_col1:
        test_sentence = st.text_input("Test Cümlesi:", placeholder="Örn: Projem çok kötü oldu, telaş yaptım...")
    with test_col2:
        st.write("")
        st.write("")
        run_bert_test = st.button("🔍 BERTurk ile Analiz Et", use_container_width=True)

    if run_bert_test and test_sentence.strip():
        with st.spinner("BERTurk bağlamsal temsilleri hesaplanıyor..."):
            res = analyze_with_bert(test_sentence)
        m1, m2, m3 = st.columns(3)
        m1.metric("Tespit Edilen Duygu", res["emotion"])
        m2.metric("Güven Skoru", f"%{res['confidence']}")
        m3.metric("Bilişsel Çarpıtma", res["distortion"])

        prob_df = pd.DataFrame({
            "Duygu Sınıfı": list(res["emotion_probs"].keys()),
            "Olasılık (%)": list(res["emotion_probs"].values())
        })
        fig_prob = px.bar(prob_df, x="Duygu Sınıfı", y="Olasılık (%)", title="BERTurk Çok Sınıflı Duygu Olasılık Dağılımı", color="Duygu Sınıfı", color_discrete_sequence=["#c084fc", "#38bdf8", "#f472b6", "#34d399"])
        fig_prob.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="white", showlegend=False)
        st.plotly_chart(fig_prob, use_container_width=True)

    st.divider()

    st.markdown("### 📐 Akademik Model Değerlendirme, Sınıflandırma Matrisi & Hata Analizi")
    if st.button("🧪 Doğrulama Metriklerini & Hata Analizini Göster"):
        st.session_state.benchmark_cache = load_benchmark_data()

    bench = st.session_state.benchmark_cache
    if bench:
        st.caption(f"Kaynak: **{bench['source']}**")
        b1, b2, b3 = st.columns(3)
        b1.metric("Duygu Doğruluğu (Accuracy)", f"%{bench['acc']}")
        b2.metric("Macro F1-Score", f"{float(bench['f1']):.3f}")
        b3.metric("Çarpıtma Doğruluğu", f"%{bench['dist_acc']}" if bench["dist_acc"] is not None else "Semantik")

        fig_cm = px.imshow(
            bench["cm"],
            text_auto=True,
            x=[l.split(" ")[0] for l in bench["labels"]],
            y=[l.split(" ")[0] for l in bench["labels"]],
            labels=dict(x="Tahmin Edilen Duygu", y="Gerçek Duygu", color="Örnek Sayısı"),
            title="Sınıflandırma Matrisi (Confusion Matrix)",
            color_continuous_scale="Purples"
        )
        fig_cm.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="white")
        st.plotly_chart(fig_cm, use_container_width=True)

        if bench.get("history"):
            hist_df = pd.DataFrame(bench["history"])
            fig_hist = go.Figure()
            fig_hist.add_trace(go.Scatter(x=hist_df["epoch"], y=hist_df["val_emo_acc"], mode="lines+markers", name="Val Duygu Acc (%)", line=dict(color="#c084fc", width=3)))
            fig_hist.add_trace(go.Scatter(x=hist_df["epoch"], y=hist_df["val_dist_acc"], mode="lines+markers", name="Val Çarpıtma Acc (%)", line=dict(color="#38bdf8", width=3)))
            fig_hist.update_layout(
                title="📈 Epoch Bazlı Doğrulama Performansı",
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="white",
                xaxis_title="Epoch", yaxis_title="Doğruluk (%)"
            )
            st.plotly_chart(fig_hist, use_container_width=True)

        if bench.get("errors"):
            st.markdown("#### 🔍 Hata Analizi (Zorlanılan Örnekler)")
            st.dataframe(pd.DataFrame(bench["errors"]), use_container_width=True)
        else:
            st.success("Doğrulama setindeki tüm örnekler hatasız sınıflandırıldı.")

    st.divider()

    if not all_records:
        st.warning("Geçmiş grafiklerin oluşması için en az 1 kayıt tamamlamalısın.")
    else:
        cols = ["ID", "Tarih", "Olay", "Otomatik Düşünce", "Duygu", "Çarpıtma", "Destekleyen", "Karşıt", "Alternatif", "Klinik Not", "Şiddet Öncesi", "Şiddet Sonrası"][:len(all_records[0])]
        df = pd.DataFrame(all_records, columns=cols)

        c1, c2 = st.columns(2)
        with c1:
            fig1 = px.pie(df, names="Duygu", title="🎭 Kayıtlı Duygu Dağılımı", hole=0.48, color_discrete_sequence=["#c084fc", "#818cf8", "#f472b6", "#38bdf8"])
            fig1.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="white")
            st.plotly_chart(fig1, use_container_width=True)
        with c2:
            counts = df["Çarpıtma"].value_counts().reset_index()
            fig2 = px.bar(counts, x="Çarpıtma", y="count", title="🧠 Bilişsel Çarpıtma Sıklığı", color_discrete_sequence=["#a855f7"])
            fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="white")
            st.plotly_chart(fig2, use_container_width=True)

        if "Şiddet Öncesi" in df.columns and "Şiddet Sonrası" in df.columns:
            fig3 = go.Figure()
            fig3.add_trace(go.Scatter(x=df["Tarih"], y=df["Şiddet Öncesi"], mode="lines+markers", name="Çalışma Öncesi Şiddet", line=dict(color="#f472b6", width=3)))
            fig3.add_trace(go.Scatter(x=df["Tarih"], y=df["Şiddet Sonrası"], mode="lines+markers", name="Çalışma Sonrası Şiddet", line=dict(color="#34d399", width=3)))
            fig3.update_layout(
                title="📉 CBT Çalışması Öncesi ve Sonrası Duygu Şiddeti Değişimi",
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="white",
                yaxis=dict(range=[0, 11], title="Şiddet (1-10)")
            )
            st.plotly_chart(fig3, use_container_width=True)