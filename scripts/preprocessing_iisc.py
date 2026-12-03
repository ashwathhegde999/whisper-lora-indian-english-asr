import pandas as pd
import librosa
import soundfile as sf
import re
import os
from num2words import num2words
from tqdm import tqdm

# 1. Configuration and Setup
INPUT_DIR = "raw_data/spire"
OUTPUT_DIR = "processed_spire_dataset"
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "processed_metadata_iisc.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)

STATE_MAP = {
    'ASS': 'Assam', 'BEN': 'West Bengal', 'GUJ': 'Gujarat',
    'HIN': 'Hindi Belt', 'KAN': 'Karnataka', 'MAL': 'Kerala',
    'MAR': 'Maharashtra', 'ORI': 'Odisha', 'PUN': 'Punjab',
    'TAM': 'Tamil Nadu', 'TEL': 'Telangana/Andhra Pradesh'
}

def clean_transcript(text):
    if pd.isna(text) or not text:
        return ""
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\d+', lambda x: num2words(int(x.group())), text)
    text = " ".join(text.split())
    return text

def process_and_save_audio(input_wav_path, save_path, target_sr=16000):
    try:
        y, sr = sf.read(input_wav_path)
        if len(y.shape) > 1:
            y = librosa.to_mono(y.T)
        if sr != target_sr:
            y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
        sf.write(save_path, y, target_sr)
        return True
    except Exception as e:
        print(f"Error processing audio {input_wav_path}: {e}")
        return False

# ENHANCED: Recursively search for the text file anywhere in the speaker's directory
def find_transcript_file(root_dir, wav_filename):
    base_name = wav_filename.replace('.wav', '')
    for dirpath, _, filenames in os.walk(root_dir):
        for f in filenames:
            if f.lower() == f"{base_name.lower()}.txt":
                return os.path.join(dirpath, f)
    return None

def process_dataset():
    print(f"Scanning directory: {INPUT_DIR}")
    processed_records = []
    
    for root, dirs, files in os.walk(INPUT_DIR):
        wav_files = [f for f in files if f.endswith('.wav')]
        if not wav_files:
            continue
            
        path_parts = root.replace('\\', '/').split('/')
        if len(path_parts) < 2:
            continue
            
        speaker_folder = path_parts[-1]
        lang_folder = path_parts[-2]
        
        lang_code = lang_folder.split('_')[-1] if '_' in lang_folder else "UNKNOWN"
        native_place_state = STATE_MAP.get(lang_code, "Unknown")
        gender = 'Male' if speaker_folder.lower().startswith('m') else 'Female'
        
        group_dir = os.path.join(OUTPUT_DIR, lang_code)
        os.makedirs(group_dir, exist_ok=True)

        for file in tqdm(wav_files, desc=f"Processing {lang_code}/{speaker_folder}"):
            file_id = file.replace('.wav', '')
            input_wav_path = os.path.join(root, file)
            save_path = os.path.join(group_dir, f"{speaker_folder}_{file}")
            
            # Find and extract the transcript text
            original_transcript = ""
            txt_file_path = find_transcript_file(root, file)
            
            if txt_file_path and os.path.exists(txt_file_path):
                with open(txt_file_path, 'r', encoding='utf-8') as t_file:
                    original_transcript = t_file.read().strip()
            else:
                # Warning if no text is found, so you know exactly which files are missing data
                print(f"\nWarning: No transcript found for {file}")

            # Process audio only if we actually found the transcript
            if original_transcript:
                if not os.path.exists(save_path):
                    process_and_save_audio(input_wav_path, save_path)
                
                processed_records.append({
                    'file_id': f"{speaker_folder}_{file_id}",
                    'file_path': save_path.replace('\\', '/'),
                    'original_transcript': original_transcript,
                    'cleaned_transcript': clean_transcript(original_transcript),
                    'primary_language': lang_code,
                    'gender': gender,
                    'native_place_state': native_place_state
                })

    if processed_records:
        final_df = pd.DataFrame(processed_records)
        final_df.to_csv(OUTPUT_CSV, index=False)
        print(f"\nProcessing complete. Organized dataset saved to {OUTPUT_DIR}")
        print(f"Metadata mapping saved to {OUTPUT_CSV}")
    else:
        print("\nNo audio files found or processed.")

if __name__ == "__main__":
    process_dataset()