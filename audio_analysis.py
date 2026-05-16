# imports
import os
import numpy as np
import pandas as pd
import librosa

# paths
AUDIO_DIR  = r"E:\NeuEng\audi_p_p\dataset\DEAM_audio\MEMD_audio"
OUTPUT_CSV = r"E:\NeuEng\audi_p_p\results\song_analysis.csv"

# key profiles
# Krumhansl-Schmuckler key profiles from music psychology research published by Carol Krumhansl 
# in 1990 in her book Cognitive Foundations of Musical Pitch
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

def detect_key_mode(y, sr):
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    chroma_mean = chroma.mean(axis=1)

    major_scores = []
    minor_scores = []

    for i in range(12):
        rolled = np.roll(MAJOR_PROFILE, i)
        major_scores.append(np.corrcoef(chroma_mean, rolled)[0, 1])
        rolled = np.roll(MINOR_PROFILE, i)
        minor_scores.append(np.corrcoef(chroma_mean, rolled)[0, 1])

    best_major = np.argmax(major_scores)
    best_minor = np.argmax(minor_scores)

    if major_scores[best_major] >= minor_scores[best_minor]:
        key  = NOTE_NAMES[best_major]
        mode = "major"
        confidence = float(major_scores[best_major])
    else:
        key  = NOTE_NAMES[best_minor]
        mode = "minor"
        confidence = float(minor_scores[best_minor])

    return key, mode, confidence

def analyze_song(path):
    y, sr = librosa.load(path, sr=None, mono=True, duration=60)

    key, mode, confidence = detect_key_mode(y, sr)

    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)

    rms        = float(librosa.feature.rms(y=y).mean())
    zcr        = float(librosa.feature.zero_crossing_rate(y).mean())
    centroid   = float(librosa.feature.spectral_centroid(y=y, sr=sr).mean())
    bandwidth  = float(librosa.feature.spectral_bandwidth(y=y, sr=sr).mean())
    rolloff    = float(librosa.feature.spectral_rolloff(y=y, sr=sr).mean())
    contrast   = float(librosa.feature.spectral_contrast(y=y, sr=sr).mean())

    mfcc       = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_means = mfcc.mean(axis=1).tolist()

    chroma     = librosa.feature.chroma_cqt(y=y, sr=sr)
    chroma_means = chroma.mean(axis=1).tolist()

    result = {
        "key":        key,
        "mode":       mode,
        "confidence": round(confidence, 4),
        "tempo":      round(float(tempo), 2),
        "rms":        round(rms, 6),
        "zcr":        round(zcr, 6),
        "centroid":   round(centroid, 2),
        "bandwidth":  round(bandwidth, 2),
        "rolloff":    round(rolloff, 2),
        "contrast":   round(contrast, 4),
    }

    for i, v in enumerate(mfcc_means):
        result[f"mfcc_{i+1}"] = round(v, 4)

    for i, v in enumerate(chroma_means):
        result[f"chroma_{NOTE_NAMES[i]}"] = round(v, 4)

    return result

# run all
records = []
files   = [f for f in os.listdir(AUDIO_DIR) if f.endswith(".mp3")]
total   = len(files)

print(f"found {total} songs")

for idx, fname in enumerate(sorted(files)):
    song_id = int(fname.replace(".mp3", ""))
    path    = os.path.join(AUDIO_DIR, fname)

    try:
        result = analyze_song(path)
        result["song_id"] = song_id
        records.append(result)

        if idx % 50 == 0:
            print(f"{idx}/{total}")

    except Exception as e:
        print(f"failed {song_id}: {e}")
        records.append({"song_id": song_id, "mode": "unknown"})

# save
df = pd.DataFrame(records).set_index("song_id")
os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
df.to_csv(OUTPUT_CSV)

print("done")
print(OUTPUT_CSV)