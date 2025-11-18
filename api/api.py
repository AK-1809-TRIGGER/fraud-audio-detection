import os
import sys
import torch
import torchaudio
import torchaudio.transforms as T
from fastapi import FastAPI, UploadFile, File, HTTPException
import numpy as np
# -------------------------------------------------------------------
# FIX 1: Disable torchcodec (required on Windows)
# -------------------------------------------------------------------
os.environ["TORCHAUDIO_USE_TORCHCODEC"] = "0"

# -------------------------------------------------------------------
# FIX 2: Allow python to find ../models folder
# -------------------------------------------------------------------
sys.path.append("..")
from models.CRNNWithAttn import CRNNWithAttn

# -------------------------------------------------------------------
# FastAPI App
# -------------------------------------------------------------------
app = FastAPI()

# -------------------------------------------------------------------
# Load model
# -------------------------------------------------------------------
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

model = CRNNWithAttn().to(device)
model_path = "../models/best_model10.pth"

if not os.path.exists(model_path):
    raise RuntimeError(f"Model weights not found at {model_path}")

model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

# -------------------------------------------------------------------
# Normalization constants
# -------------------------------------------------------------------
imagenet_mean = torch.tensor([0.485]).view(1, 1, 1, 1).to(device)
imagenet_std = torch.tensor([0.229]).view(1, 1, 1, 1).to(device)


# -------------------------------------------------------------------
# Preprocessing
# -------------------------------------------------------------------
def preprocess(waveform, sample_rate):
    # Resample to 16k
    if sample_rate != 16000:
        waveform = T.Resample(orig_freq=sample_rate, new_freq=16000)(waveform)

    # If mono → repeat to 2 channels
    if waveform.shape[0] == 1:
        waveform = waveform.repeat(2, 1)

    max_len = 16000 * 4  # 4 seconds
    all_waveforms = []

    while waveform.shape[1] > 0:
        if waveform.shape[1] > max_len:
            all_waveforms.append(waveform[:, :max_len])
            waveform = waveform[:, max_len:]
        else:
            pad_len = max_len - waveform.shape[1]
            all_waveforms.append(torch.nn.functional.pad(waveform, (0, pad_len)))
            break

    specs = []
    for wf in all_waveforms:
        mel = T.MelSpectrogram(
            sample_rate=16000,
            n_fft=780,
            hop_length=195,
            n_mels=64
        )(wf)
        mel = T.AmplitudeToDB(top_db=80)(mel)
        specs.append(mel)

    return specs


# -------------------------------------------------------------------
# API Endpoint
# -------------------------------------------------------------------
import soundfile as sf

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.filename.lower().endswith((".wav", ".flac")):
        raise HTTPException(status_code=400, detail="File must be wav or flac audio")

    # Save the uploaded file temporarily
    temp_path = f"./{file.filename}"
    with open(temp_path, "wb") as f:
        f.write(await file.read())

    # ------------------------------------------------------------
    # FIX: Load audio with soundfile instead of torchaudio
    # ------------------------------------------------------------
    data, sample_rate = sf.read(temp_path)

    # Ensure 2D array: (channels, samples)
    if len(data.shape) == 1:
        data = np.expand_dims(data, axis=1).T
    else:
        data = data.T

    waveform = torch.tensor(data, dtype=torch.float32)

    # Preprocess
    inputs = preprocess(waveform, sample_rate)

    scores = []
    for inp in inputs:
        inp = inp.unsqueeze(0).to(device)
        inp = (inp - imagenet_mean) / imagenet_std

        with torch.no_grad():
            out = model(inp)
            prob = torch.sigmoid(out).item()
            scores.append(prob)

    try:
        os.remove(temp_path)
    except:
        pass

    avg_score = sum(scores) / len(scores)
    label = "Real" if avg_score >= 0.4 else "Fake"

    return {
        "prediction": label,
        "confidence": round(avg_score, 4),
        "scores": scores
    }
