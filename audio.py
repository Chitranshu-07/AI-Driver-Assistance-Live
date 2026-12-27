import os

import config

# Har alert ka bola jaane wala text.
# Key sign ke label (chhote akshar) ya driver state ke naam se match hoti hai.
PHRASES = {
    "en": {
        "stop": "Warning. Stop sign ahead.",
        "noentry": "Warning. No entry ahead.",
        "pedestrian": "Caution. Pedestrian crossing ahead.",
        "speedlimit": "Caution. Speed limit ahead.",
        "yield": "Caution. Yield sign ahead.",
        "drowsy": "Warning! You seem drowsy. Please wake up and take a break.",
        "fatigue": "You look tired. Please take a break soon.",
    },
    "hi": {
        "stop": "सावधान! आगे स्टॉप साइन है।",
        "noentry": "सावधान! आगे प्रवेश निषेध है।",
        "pedestrian": "ध्यान दें! आगे पैदल यात्री क्रॉसिंग है।",
        "speedlimit": "ध्यान दें! आगे गति सीमा है।",
        "yield": "ध्यान दें! आगे यील्ड साइन है।",
        "drowsy": "सावधान! आपको नींद आ रही है। कृपया रुककर आराम करें।",
        "fatigue": "आप थके हुए लग रहे हैं। कृपया जल्दी ब्रेक लें।",
    },
}

AUDIO_DIR = os.path.join(config.BASE_DIR, "static", "audio")


def ensure_audio(lang=None):
    """Jo mp3 files nahi bani hain unhe gTTS se banao (internet chahiye). Bani hui files chhod do."""
    from gtts import gTTS

    lang = lang or config.ALERT_LANG
    os.makedirs(AUDIO_DIR, exist_ok=True)

    for key, text in PHRASES[lang].items():
        path = os.path.join(AUDIO_DIR, f"{lang}_{key}.mp3")
        if os.path.exists(path) and os.path.getsize(path) > 0:
            continue
        try:
            gTTS(text=text, lang=lang).save(path)
            print("Awaaz bani:", path)
        except Exception as e:
            print(f"Awaaz nahi bani ({key}): {e}")


if __name__ == "__main__":
    # python audio.py  ->  English aur Hindi dono ki files bana deta hai
    for language in PHRASES:
        ensure_audio(language)