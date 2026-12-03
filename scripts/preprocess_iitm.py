import os
import pandas as pd
from tqdm import tqdm

# 1. Paths (Updated to target the Training set)
TEXT_FILE = "transcription/train_English/text_train_unnormalized" 

# Fallback just in case you run it from inside the scripts folder
if not os.path.exists(TEXT_FILE) and os.path.exists(f"../{TEXT_FILE}"):
    TEXT_FILE = f"../{TEXT_FILE}"

AUDIO_DIR = "Audio/" 
OUTPUT_CSV = "processed_iitm_dataset/processed_metadata.csv"

def preprocess_iitm():
    if not os.path.exists(TEXT_FILE):
        print(f"Error: Could not find {TEXT_FILE}")
        return

    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    data = []

    print("Reading IITM Training transcripts...")
    with open(TEXT_FILE, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    print(f"Searching for audio files in: {os.path.abspath(AUDIO_DIR)}")
    
    missing_count = 0
    
    for line in tqdm(lines):
        line = line.strip()
        if not line: continue
        
        # Split on the first space. Part 1 is ID, Part 2 is transcript.
        parts = line.split(" ", 1)
        if len(parts) < 2: continue
            
        audio_id = parts[0]
        transcript = parts[1]
        
        # Checking for both .wav and .flac formats in the Audio folder
        audio_path_wav = os.path.join(AUDIO_DIR, f"{audio_id}.wav")
        audio_path_flac = os.path.join(AUDIO_DIR, f"{audio_id}.flac")
        
        valid_path = None
        if os.path.exists(audio_path_wav):
            valid_path = audio_path_wav
        elif os.path.exists(audio_path_flac):
            valid_path = audio_path_flac
        
        if valid_path:
            data.append({
                "file_path": valid_path,
                "cleaned_transcript": transcript
            })
        else:
            missing_count += 1
            if missing_count == 1:
                print(f"\n[DEBUG] Example of missing audio! The script looked here:")
                print(f" -> {os.path.abspath(audio_path_wav)}")

    if len(data) == 0:
        print(f"\nFAILURE: 0 audio files found out of {len(lines)} transcripts.")
        return

    df = pd.DataFrame(data)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSuccess! Preprocessed {len(df)} files into {OUTPUT_CSV}")

if __name__ == "__main__":
    preprocess_iitm()