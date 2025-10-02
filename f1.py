
import customtkinter as ctk
import threading
import time
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from datetime import datetime
from transformers import AutoTokenizer, AutoModelForSequenceClassification, MarianMTModel, MarianTokenizer

# ---------- Config ---------- #
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

EMOTION_MODEL = "SamLowe/roberta-base-go_emotions"
TRANS_MODEL = "Helsinki-NLP/opus-mt-ROMANCE-en"

emotion_tokenizer = AutoTokenizer.from_pretrained(EMOTION_MODEL)
emotion_model = AutoModelForSequenceClassification.from_pretrained(EMOTION_MODEL)

# Etichete dinamice din model
labels = list(emotion_model.config.id2label.values())

# Dicționar traduceri (doar pentru etichetele principale)
label_translation = {
    "admiration": "admirație", "amusement": "amuzament", "anger": "furie", "annoyance": "enervare",
    "approval": "aprobare", "caring": "grijă", "confusion": "confuzie", "curiosity": "curiozitate",
    "desire": "dorință", "disappointment": "dezamăgire", "disapproval": "dezaprobare",
    "disgust": "dezgust", "embarrassment": "jenă", "excitement": "entuziasm", "fear": "frică",
    "gratitude": "recunoștință", "grief": "durere", "joy": "bucurie", "love": "dragoste",
    "nervousness": "nervozitate", "optimism": "optimism", "pride": "mândrie", "realization": "realizare",
    "relief": "ușurare", "remorse": "remușcare", "sadness": "tristețe", "surprise": "surpriză", "neutral": "neutru"
}

trans_tokenizer = MarianTokenizer.from_pretrained(TRANS_MODEL)
trans_model = MarianMTModel.from_pretrained(TRANS_MODEL)


def translate_to_english(text):
    inputs = trans_tokenizer(text, return_tensors="pt", padding=True, truncation=True)
    translated = trans_model.generate(**inputs)
    return trans_tokenizer.decode(translated[0], skip_special_tokens=True)


# ---------- Funcții ---------- #
def detect_emotion_thread():
    detect_button.configure(state="disabled", text="🔄 Analizez...")
    progress_bar.set(0.2)

    raw_text = text_input.get("0.0", "end").strip()
    if not raw_text:
        result_label.configure(text="⚠️ Introdu un text.")
        detect_button.configure(state="normal", text="🔍 Detectează Emoția")
        return

    translated_text = translate_to_english(raw_text)
    translated_label.configure(text=f"Traducere: {translated_text}")
    progress_bar.set(0.5)

    inputs = emotion_tokenizer(translated_text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        logits = emotion_model(**inputs).logits
        probs = F.softmax(logits, dim=1).squeeze()

    top_prob, top_index = torch.max(probs, dim=0)
    index = top_index.item()

    if index >= len(labels):
        result_label.configure(text="Eroare: Index etichetă invalid.")
        return

    label_eng = labels[index]
    label_ro = label_translation.get(label_eng, label_eng)

    if top_prob.item() < 0.35:
        result = "Emoție incertă (sub 35%)"
    else:
        result = f"{label_ro} ({top_prob.item():.2f})"

    result_label.configure(text=result)
    progress_bar.set(1)
    detect_button.configure(state="normal", text="🔍 Detectează Emoția")

    show_emotion_chart(probs)
    log_history(raw_text, result)


def start_analysis():
    threading.Thread(target=detect_emotion_thread).start()


def show_emotion_chart(prob_tensor):
    probs = prob_tensor.tolist()
    top5 = sorted(list(enumerate(probs)), key=lambda x: x[1], reverse=True)[:5]
    emo_names = [label_translation.get(labels[i], labels[i]) for i, _ in top5]
    emo_values = [p for _, p in top5]

    plt.figure(figsize=(6, 4))
    plt.barh(emo_names[::-1], emo_values[::-1], color="#00bcd4")
    plt.xlabel("Probabilitate")
    plt.title("Top 5 Emoții")
    plt.tight_layout()
    plt.show()


def log_history(text, emotion):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    history_entry = f"""[{now}]
{text}
➡️ {emotion}

"""
    history_textbox.insert("end", history_entry)
    history_textbox.see("end")


def reset_all():
    text_input.delete("0.0", "end")
    translated_label.configure(text="")
    result_label.configure(text="")
    progress_bar.set(0)
    history_textbox.delete("0.0", "end")


def show_help():
    ctk.CTkMessagebox(title="Ajutor", message="Scrie un text în română și apasă pe 'Detectează Emoția'.\n"
                                              "Textul e tradus automat și analizat cu RoBERTa.\n"
                                              "Vezi istoricul în partea dreaptă.")

# ---------- UI ---------- #
app = ctk.CTk()
app.title("💬 Detector Emoții – VE Chat")
app.geometry("1000x600")

main_frame = ctk.CTkFrame(app)
main_frame.pack(side="left", fill="both", expand=True, padx=10, pady=10)

sidebar = ctk.CTkFrame(app, width=300)
sidebar.pack(side="right", fill="y", padx=(0, 10), pady=10)

# Text Input
text_input = ctk.CTkTextbox(main_frame, width=640, height=140, font=("Inter", 14))
text_input.pack(pady=10, padx=10)

detect_button = ctk.CTkButton(main_frame, text="🔍 Detectează Emoția", command=start_analysis)
detect_button.pack(pady=(0, 10))

translated_label = ctk.CTkLabel(main_frame, text="", font=("Inter", 12), text_color="#a0ffa0")
translated_label.pack()

result_label = ctk.CTkLabel(main_frame, text="", font=("Inter", 14, "bold"), text_color="#00ffff")
result_label.pack(pady=10)

progress_bar = ctk.CTkProgressBar(main_frame, width=300)
progress_bar.set(0)
progress_bar.pack()

# Toolbar
toolbar = ctk.CTkFrame(main_frame)
toolbar.pack(pady=20)

ctk.CTkButton(toolbar, text="🆕 New Chat", command=reset_all).pack(side="left", padx=10)
ctk.CTkButton(toolbar, text="❓ Ajutor", command=show_help).pack(side="left", padx=10)
ctk.CTkButton(toolbar, text="❌ Închide", command=app.destroy).pack(side="left", padx=10)

# History Sidebar
sidebar_title = ctk.CTkLabel(sidebar, text="📜 Istoric Emoții", font=("Inter", 14, "bold"))
sidebar_title.pack(pady=5)

history_textbox = ctk.CTkTextbox(sidebar, width=280, height=500, font=("Inter", 12), wrap="word")
history_textbox.pack(padx=10, pady=5)

app.mainloop()
