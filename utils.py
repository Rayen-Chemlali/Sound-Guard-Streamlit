import numpy as np
import librosa
import cv2
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import load_model
from groq import Groq
from config import *

# Audio preprocessing functions
def trim_silence(audio):
    """Trim silence from audio signal"""
    trimmed, _ = librosa.effects.trim(audio, top_db=30)
    return trimmed if len(trimmed) > 1000 else audio

def normalize(audio):
    """Normalize audio amplitude"""
    return audio / (np.max(np.abs(audio)) + 1e-9)

def split_segments(audio):
    """Split audio into fixed-length segments"""
    if len(audio) < SEG_SAMPLES:
        audio = np.pad(audio, (0, SEG_SAMPLES - len(audio)))
    segments = []
    num_segments = len(audio) // SEG_SAMPLES
    for i in range(num_segments):
        segments.append(audio[i*SEG_SAMPLES:(i+1)*SEG_SAMPLES])
    return segments

def extract_features(segment):
    """Extract mel-spectrogram and delta features"""
    mel = librosa.feature.melspectrogram(
        y=segment, sr=INFER_SR, n_fft=N_FFT,
        hop_length=HOP, n_mels=N_MELS, fmin=FMIN
    )
    mel_db = librosa.power_to_db(S=mel, ref=np.max)
    delta1 = librosa.feature.delta(mel_db)
    delta2 = librosa.feature.delta(mel_db, order=2)
    return mel_db, delta1, delta2

def preprocess_audio(audio_path):
    """Complete audio preprocessing pipeline"""
    audio, _ = librosa.load(audio_path, sr=INFER_SR)
    audio = normalize(trim_silence(audio))
    segments = split_segments(audio)
    
    images = []
    for seg in segments:
        mel, d1, d2 = extract_features(seg)
        mel = (mel - GLOBAL_MEAN) / GLOBAL_STD
        d1 = (d1 - GLOBAL_MEAN) / GLOBAL_STD
        d2 = (d2 - GLOBAL_MEAN) / GLOBAL_STD
        img = np.stack([mel, d1, d2], axis=-1)
        img = cv2.resize(img, (224, 224))
        images.append(img.astype(np.float32))
    
    return np.array(images)

def predict_audio(audio_path, model):
    """Predict anomalies in audio file"""
    images = preprocess_audio(audio_path)
    results = []
    for i, img in enumerate(images):
        pred = model.predict(img[np.newaxis], verbose=0)[0]
        cls = np.argmax(pred)
        results.append({
            "segment": i,
            "time_range": f"{i*SEG_SEC}s-{(i+1)*SEG_SEC}s",
            "class": CLASS_NAMES[cls],
            "confidence": float(pred[cls]),
            "probabilities": pred.tolist()
        })
    return results, images

# Grad-CAM functions
def generate_gradcam(model, image, last_conv_layer_name="conv5_block3_out"):
    """Generate Grad-CAM heatmap for model interpretation"""
    x = tf.expand_dims(image, 0)
    resnet_model = model.get_layer("resnet50")
    last_conv_layer = resnet_model.get_layer(last_conv_layer_name)
    conv_model = tf.keras.Model(inputs=resnet_model.input, outputs=last_conv_layer.output)
    
    with tf.GradientTape() as tape:
        predictions = model(x, training=False)
        pred_index = tf.argmax(predictions[0])
        conv_outputs = conv_model(x, training=False)
        tape.watch(conv_outputs)
        pooled = model.get_layer('global_average_pooling2d')(conv_outputs)
        dropped = model.get_layer('dropout')(pooled, training=False)
        final_pred = model.get_layer('dense')(dropped)
        class_output = final_pred[:, pred_index]
    
    grads = tape.gradient(class_output, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    conv_outputs_np = conv_outputs.numpy()[0]
    heatmap = conv_outputs_np @ pooled_grads.numpy()[..., tf.newaxis]
    heatmap = np.squeeze(heatmap)
    heatmap = np.maximum(heatmap, 0) / (np.max(heatmap) + 1e-10)
    return heatmap

def apply_gradcam_overlay(image, heatmap, alpha=0.4):
    """Apply Grad-CAM heatmap as overlay on image"""
    heatmap_resized = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    img_norm = np.uint8(255 * (image - image.min()) / (image.max() - image.min() + 1e-9))
    overlay = cv2.addWeighted(img_norm, 1-alpha, heatmap_colored, alpha, 0)
    overlay = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    return overlay, heatmap_colored

def visualize_gradcam(image, heatmap, prediction_text):
    """Create Grad-CAM visualization figure"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(np.uint8(255 * (image - image.min()) / (image.max() - image.min() + 1e-9)))
    axes[0].set_title("Original Spectrogram", fontsize=12, fontweight='bold')
    axes[0].axis("off")
    
    overlay, heatmap_colored = apply_gradcam_overlay(image, heatmap)
    axes[1].imshow(heatmap_colored)
    axes[1].set_title("Grad-CAM Heatmap", fontsize=12, fontweight='bold')
    axes[1].axis("off")
    
    axes[2].imshow(overlay)
    axes[2].set_title(f"Overlay - {prediction_text}", fontsize=12, fontweight='bold')
    axes[2].axis("off")
    
    plt.tight_layout()
    return fig

# Model loading
def load_model_from_path(path):
    """Load Keras model from file path"""
    return load_model(path)

# Chatbot function
def chat_with_groq(message, chat_history):
    """Send message to Groq API and get response"""
    try:
        client = Groq(api_key=GROQ_API_KEY)
        
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        
        for msg in chat_history:
            messages.append(msg)
        
        messages.append({"role": "user", "content": message})
        
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
            temperature=0.7,
            max_tokens=500
        )
        
        return response.choices[0].message.content
    except Exception as e:
        return f"Sorry, I encountered an error: {str(e)}"