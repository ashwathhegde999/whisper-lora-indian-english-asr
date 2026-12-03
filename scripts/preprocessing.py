import pandas as pd
import librosa
import soundfile as sf
import io
import re
import os
from num2words import num2words

# 1. Configuration and Setup
# Configured based on the Svarah Parquet schema:
# Columns: ['audio_filepath', 'duration', 'text', 'gender', 'age-group', 'primary_language', ...]
PARQUET_FILE = "raw_data/svarah/parquet/test-00000-of-00003.parquet"
OUTPUT_DIR = "processed_svarah_dataset"
TEXT_COLUMN = "text"                # Actual transcript column in Svarah
AUDIO_COLUMN = "audio_filepath"    # Actual audio dictionary column in Svarah
METADATA_COLUMN = "primary_language"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# 2. Text Normalization Function
def clean_transcript(text):
    if pd.isna(text):
        return ""

    text = str(text).lower()
    # Remove punctuation
    text = re.sub(r'[^\w\s]', '', text)
    # Expand numbers into words (e.g., 404 -> four hundred and four)
    text = re.sub(r'\d+', lambda x: num2words(int(x.group())), text)
    # Remove extra spaces
    text = " ".join(text.split())

    return text

# 3. Audio Processing Function
def process_and_save_audio(audio_data, file_name, save_path, target_sr=16000):
    try:
        # Extract audio from Hugging Face Parquet dictionary structure
        if isinstance(audio_data, dict) and 'bytes' in audio_data:
            audio_bytes = audio_data['bytes']
            y, sr = sf.read(io.BytesIO(audio_bytes))
        elif isinstance(audio_data, dict) and 'array' in audio_data:
            y = audio_data['array']
            sr = audio_data.get('sampling_rate', target_sr)
        else:
            return False

        # Convert stereo to mono if needed
        if len(y.shape) > 1:
            y = librosa.to_mono(y.T)

        # Resample to 16 kHz
        if sr != target_sr:
            y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)

        # Save the processed audio
        sf.write(save_path, y, target_sr)
        return True
    except Exception as e:
        print(f"Error processing audio for {file_name}: {e}")
        return False

# 4. Main Execution Pipeline
def process_dataset():
    print("Loading dataset...")
    df = pd.read_parquet(PARQUET_FILE)

    # Auto-detect text column fallback
    text_col = TEXT_COLUMN
    if text_col not in df.columns:
        for col in ["text", "transcript", "sentence"]:
            if col in df.columns:
                text_col = col
                break

    # Auto-detect audio column fallback
    audio_col = AUDIO_COLUMN
    if audio_col not in df.columns:
        for col in ["audio_filepath", "audio"]:
            if col in df.columns:
                audio_col = col
                break

    print(f"Using text column: '{text_col}', audio column: '{audio_col}', metadata column: '{METADATA_COLUMN}'")

    # Clean all transcripts
    print("Normalizing transcripts...")
    df['cleaned_transcript'] = df[text_col].apply(clean_transcript)

    processed_records = []

    print("Processing audio and organizing by metadata...")
    for index, row in df.iterrows():
        # Get metadata for grouping
        group_name = str(row.get(METADATA_COLUMN, "unknown")).strip().replace(" ", "_")
        group_dir = os.path.join(OUTPUT_DIR, group_name)
        os.makedirs(group_dir, exist_ok=True)

        # Generate a unique filename
        file_id = f"audio_{index}.wav"
        save_path = os.path.join(group_dir, file_id)

        # Process and save audio
        success = process_and_save_audio(row[audio_col], file_id, save_path)

        if success:
            processed_records.append({
                'file_id': file_id,
                'file_path': save_path,
                'original_transcript': row[text_col],
                'cleaned_transcript': row['cleaned_transcript'],
                'primary_language': group_name,
                'gender': row.get('gender', ''),
                'native_place_state': row.get('native_place_state', '')
            })

        if index > 0 and index % 100 == 0:
            print(f"Processed {index}/{len(df)} files...")

    # Save the updated metadata mapping for your Whisper DataLoader
    final_df = pd.DataFrame(processed_records)
    csv_path = os.path.join(OUTPUT_DIR, "processed_metadata.csv")
    final_df.to_csv(csv_path, index=False)
    print(f"Processing complete. Organized dataset saved to {OUTPUT_DIR}")
    print(f"Metadata mapping saved to {csv_path}")

if __name__ == "__main__":
    process_dataset()