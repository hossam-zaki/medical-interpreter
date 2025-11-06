#!/usr/bin/env python3
"""
Simple microphone listener with Whisper speech-to-text transcription.
Press Ctrl+C to stop recording and transcribe.
"""

import whisper
import numpy as np
import sounddevice as sd
import wave
import tempfile
import os
from datetime import datetime
from pydub import AudioSegment
from hume import HumeClient
from hume.expression_measurement.batch.types import InferenceBaseRequest, Models, Prosody
from hume.tts.types import PostedUtterance, FormatMp3
import json
import time
import base64
from deep_translator import GoogleTranslator
import queue
import threading
from pydub.playback import play
from lingua import Language, LanguageDetectorBuilder

def detect_silence(audio_chunk, threshold=0.01):
    """
    Detect if an audio chunk is silent.
    
    Args:
        audio_chunk: Audio data as numpy array
        threshold: Energy threshold for silence detection
    
    Returns:
        True if silent, False otherwise
    """
    energy = np.sqrt(np.mean(audio_chunk**2))
    return energy < threshold

def record_audio_with_vad(sample_rate=16000, silence_threshold=0.01, silence_duration=1.5):
    """
    Record audio with Voice Activity Detection (VAD).
    Automatically stops recording after detecting silence.
    
    Args:
        sample_rate: Sample rate for audio recording
        silence_threshold: Energy threshold for silence detection
        silence_duration: Duration of silence (seconds) before stopping
    
    Returns:
        numpy array of audio data (without trailing silence)
    """
    audio_queue = queue.Queue()
    recording = []
    silent_chunks = 0
    max_silent_chunks = int(silence_duration * sample_rate / 1024)  # chunks of ~1024 samples
    is_speaking = False
    
    def audio_callback(indata, frames, time_info, status):
        """Callback for audio stream."""
        if status:
            print(f"Status: {status}")
        audio_queue.put(indata.copy())
    
    print("🎤 Listening... (speak now)")
    
    with sd.InputStream(callback=audio_callback, channels=1, samplerate=sample_rate, dtype='float32', blocksize=1024):
        while True:
            try:
                chunk = audio_queue.get(timeout=0.1)
                recording.append(chunk)
                
                # Check if speaking or silent
                if detect_silence(chunk, silence_threshold):
                    if is_speaking:
                        silent_chunks += 1
                        if silent_chunks >= max_silent_chunks:
                            print("   🔇 Silence detected, processing...")
                            break
                else:
                    if not is_speaking:
                        is_speaking = True
                        print("   🗣️  Speech detected...")
                    silent_chunks = 0
                    
            except queue.Empty:
                continue
            except KeyboardInterrupt:
                print("\n⏹️  Stopped by user")
                break
    
    if not recording:
        return None
    
    # Concatenate and flatten
    audio_data = np.concatenate(recording, axis=0).flatten()
    
    # Remove trailing silence
    if silent_chunks > 0:
        samples_to_remove = silent_chunks * 1024
        audio_data = audio_data[:-samples_to_remove]
    
    return audio_data

def record_audio(duration=None, sample_rate=16000):
    """
    Record audio from the microphone.
    
    Args:
        duration: Recording duration in seconds. If None, records until Ctrl+C
        sample_rate: Sample rate for audio recording (16kHz is optimal for Whisper)
    
    Returns:
        numpy array of audio data
    """
    print("Loading Whisper model...")
    model = whisper.load_model("base")  # Options: tiny, base, small, medium, large
    
    print("\n🎤 Recording... Press Ctrl+C to stop and transcribe\n")
    
    try:
        if duration:
            # Record for specific duration
            audio_data = sd.rec(
                int(duration * sample_rate),
                samplerate=sample_rate,
                channels=1,
                dtype='float32'
            )
            sd.wait()
        else:
            # Record until interrupted
            audio_data = []
            with sd.InputStream(samplerate=sample_rate, channels=1, dtype='float32') as stream:
                while True:
                    chunk, _ = stream.read(sample_rate)  # Read 1 second at a time
                    audio_data.append(chunk)
                    
    except KeyboardInterrupt:
        print("\n\n⏹️  Recording stopped. Transcribing...\n")
        if not duration:
            audio_data = np.concatenate(audio_data, axis=0)
    
    # Ensure audio_data is the right shape
    if isinstance(audio_data, list):
        audio_data = np.concatenate(audio_data, axis=0)
    
    # Flatten if needed
    audio_data = audio_data.flatten()
    
    return audio_data, model

def save_audio_as_mp4(audio_data, output_filename=None, sample_rate=16000):
    """
    Save audio data as an MP4 file.
    
    Args:
        audio_data: numpy array of audio data
        output_filename: Output filename. If None, generates timestamped filename
        sample_rate: Sample rate of the audio
    
    Returns:
        Path to the saved MP4 file
    """
    if output_filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_filename = f"recording_{timestamp}.mp4"
    
    # Create temporary WAV file
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_wav:
        temp_wav_path = temp_wav.name
        
        # Write audio data to WAV file
        with wave.open(temp_wav_path, 'wb') as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)  # 16-bit
            wav_file.setframerate(sample_rate)
            # Convert float32 to int16
            audio_int16 = (audio_data * 32767).astype(np.int16)
            wav_file.writeframes(audio_int16.tobytes())
    
    try:
        # Convert WAV to MP4 using pydub
        audio = AudioSegment.from_wav(temp_wav_path)
        audio.export(output_filename, format="mp4", codec="aac", bitrate="128k")
        return output_filename
    finally:
        # Clean up temporary WAV file
        os.unlink(temp_wav_path)

def analyze_emotions_hume(audio_file_path, api_key=None):
    """
    Analyze emotional expressions in audio using Hume AI.
    
    Args:
        audio_file_path: Path to the audio file
        api_key: Hume API key (if None, reads from HUME_API_KEY env variable)
    
    Returns:
        Dictionary with emotion analysis results
    """
    if api_key is None:
        api_key = os.environ.get("HUME_API_KEY")
        if not api_key:
            print("⚠️  Warning: HUME_API_KEY not found in environment variables")
            print("   Set it with: export HUME_API_KEY='your_api_key'")
            return None
    
    try:
        # Initialize Hume client
        client = HumeClient(api_key=api_key)
        
        # Configure the models to use
        config = InferenceBaseRequest(
            models=Models(prosody=Prosody())
        )
        
        # Submit the audio file for batch processing
        with open(audio_file_path, "rb") as audio_file:
            job_id = client.expression_measurement.batch.start_inference_job_from_local_file(
                file=[audio_file],
                json=config,
            )
        
        print(f"   Job ID: {job_id}")
        print("   Waiting for results...", end="", flush=True)
        
        # Poll for job completion
        while True:
            details = client.expression_measurement.batch.get_job_details(job_id)
            
            if hasattr(details, 'state') and hasattr(details.state, 'status'):
                status = details.state.status
            elif hasattr(details, 'status'):
                status = details.status
            else:
                status = str(details)
            
            if status in ["COMPLETED", "completed"]:
                print(" Done! ✓")
                break
            elif status in ["FAILED", "failed"]:
                print(" Failed ✗")
                print(f"❌ Job failed: {details}")
                return None
            else:
                print(".", end="", flush=True)
                time.sleep(2)
        
        # Get the predictions
        predictions = client.expression_measurement.batch.get_job_predictions(job_id)
        
        return predictions
        
    except Exception as e:
        print(f"\n❌ Error analyzing with Hume: {e}")
        import traceback
        traceback.print_exc()
        return None

def extract_top_emotions(hume_result, top_n=5):
    """
    Extract top N emotions from Hume analysis results.
    
    Args:
        hume_result: Results from Hume API
        top_n: Number of top emotions to extract
    
    Returns:
        List of emotion names sorted by score (highest first), or None
    """
    if not hume_result:
        return None
    
    try:
        # The result is a list of prediction results
        if isinstance(hume_result, list) and len(hume_result) > 0:
            result = hume_result[0]
            
            # Check if it has results attribute
            if hasattr(result, 'results'):
                predictions_data = result.results
                
                # Get prosody predictions
                if hasattr(predictions_data, 'predictions'):
                    predictions = predictions_data.predictions
                    
                    if predictions and len(predictions) > 0:
                        prediction = predictions[0]
                        
                        # Get models data
                        if hasattr(prediction, 'models'):
                            models = prediction.models
                            
                            # Get prosody data
                            if hasattr(models, 'prosody'):
                                prosody = models.prosody
                                
                                if hasattr(prosody, 'grouped_predictions'):
                                    grouped = prosody.grouped_predictions
                                    
                                    if grouped and len(grouped) > 0:
                                        emotions = grouped[0].predictions[0].emotions
                                        
                                        # Convert to list of dicts for sorting
                                        emotion_list = [{"name": e.name, "score": e.score} for e in emotions]
                                        
                                        # Sort emotions by score (highest first)
                                        emotions_sorted = sorted(emotion_list, key=lambda x: x['score'], reverse=True)
                                        
                                        # Return top N emotion names
                                        return [e['name'] for e in emotions_sorted[:top_n]]
        
        return None
        
    except Exception as e:
        print(f"❌ Error extracting emotions: {e}")
        return None

def display_emotion_results(hume_result):
    """
    Display Hume emotion analysis results in a readable format.
    
    Args:
        hume_result: Results from Hume API
    """
    if not hume_result:
        return
    
    try:
        print("\n" + "=" * 60)
        print("EMOTION ANALYSIS (Hume AI)")
        print("=" * 60)
        
        # The result is a list of prediction results
        if isinstance(hume_result, list) and len(hume_result) > 0:
            result = hume_result[0]
            
            # Check if it has results attribute
            if hasattr(result, 'results'):
                predictions_data = result.results
                
                # Get prosody predictions
                if hasattr(predictions_data, 'predictions'):
                    predictions = predictions_data.predictions
                    
                    if predictions and len(predictions) > 0:
                        prediction = predictions[0]
                        
                        # Get models data
                        if hasattr(prediction, 'models'):
                            models = prediction.models
                            
                            # Get prosody data
                            if hasattr(models, 'prosody'):
                                prosody = models.prosody
                                
                                if hasattr(prosody, 'grouped_predictions'):
                                    grouped = prosody.grouped_predictions
                                    
                                    if grouped and len(grouped) > 0:
                                        emotions = grouped[0].predictions[0].emotions
                                        
                                        # Convert to list of dicts for sorting
                                        emotion_list = [{"name": e.name, "score": e.score} for e in emotions]
                                        
                                        # Sort emotions by score (highest first)
                                        emotions_sorted = sorted(emotion_list, key=lambda x: x['score'], reverse=True)
                                        
                                        # Display top 10 emotions
                                        print("\nTop Detected Emotions:")
                                        print("-" * 60)
                                        for i, emotion in enumerate(emotions_sorted[:10], 1):
                                            name = emotion['name'].capitalize()
                                            score = emotion['score']
                                            bar_length = int(score * 30)  # Scale bar to 30 chars max
                                            bar = "█" * bar_length
                                            print(f"{i:2d}. {name:20s} {score:.3f} {bar}")
                                        
                                        print("=" * 60)
                                        return
        
        # If we couldn't parse it with the expected structure, show what we got
        print(f"Unexpected result format. Raw result type: {type(hume_result)}")
        if hasattr(hume_result, '__dict__'):
            print(f"Attributes: {list(hume_result.__dict__.keys())}")
        
    except Exception as e:
        print(f"❌ Error displaying emotion results: {e}")
        import traceback
        traceback.print_exc()

def play_audio_file(filename):
    """
    Play an audio file.
    
    Args:
        filename: Path to audio file
    """
    try:
        print(f"   🔊 Playing audio...")
        audio = AudioSegment.from_mp3(filename)
        play(audio)
        print("   ✓ Playback complete")
    except Exception as e:
        print(f"   ⚠️  Could not play audio: {e}")

def translate_text(text, target_language='es', source_language='auto'):
    """
    Translate text to target language.
    
    Args:
        text: Text to translate
        target_language: Target language code (e.g., 'es' for Spanish, 'fr' for French, 'de' for German)
        source_language: Source language code ('auto' for automatic detection)
    
    Returns:
        Translated text, or original text if translation fails
    """
    try:
        translator = GoogleTranslator(source=source_language, target=target_language)
        translated = translator.translate(text)
        return translated
    except Exception as e:
        print(f"⚠️  Translation failed: {e}")
        print(f"   Using original text")
        return text

def text_to_speech_with_emotions(text, emotion_names, api_key=None, output_filename=None, language='es'):
    """
    Convert text to speech using Hume AI TTS with emotion prosody.
    
    Args:
        text: Text to convert to speech
        emotion_names: List of emotion names to use for prosody guidance
        api_key: Hume API key (if None, reads from HUME_API_KEY env variable)
        output_filename: Output filename for the audio. If None, generates timestamped filename
        language: Language code for speech (e.g., 'es' for Spanish, 'en' for English)
    
    Returns:
        Path to the generated audio file, or None if failed
    """
    if api_key is None:
        api_key = os.environ.get("HUME_API_KEY")
        if not api_key:
            print("⚠️  Warning: HUME_API_KEY not found in environment variables")
            return None
    
    if output_filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_filename = f"tts_output_{language}_{timestamp}.mp3"
    
    try:
        # Initialize Hume client
        client = HumeClient(api_key=api_key)
        
        # Language names for instructions
        language_names = {
            'es': 'Spanish',
            'en': 'English',
            'fr': 'French',
            'de': 'German',
            'it': 'Italian',
            'pt': 'Portuguese',
            'zh': 'Chinese',
            'ja': 'Japanese',
            'ko': 'Korean',
            'ar': 'Arabic'
        }
        lang_name = language_names.get(language, language)
        
        # Create prosody instruction string from emotions
        if emotion_names:
            emotion_str = ", ".join([e.capitalize() for e in emotion_names[:5]])
            instruction = f"Speak in {lang_name} with the following emotional qualities: {emotion_str}."
            print(f"   🎬 Acting instruction: {instruction}")
        else:
            instruction = f"Speak naturally and clearly in {lang_name}."
        
        # Create utterance with emotion-guided description
        utterance = PostedUtterance(
            text=text,
            description=instruction
        )
        
        # Generate speech with TTS
        print("   Generating speech...", end="", flush=True)
        
        # Use the TTS API with emotion guidance
        result = client.tts.synthesize_json(
            utterances=[utterance],
            format=FormatMp3(),
            num_generations=1,
        )
        
        # Extract audio from response
        # The result has generations[0].audio which is a base64 string
        if hasattr(result, 'generations') and result.generations:
            generation = result.generations[0]
            if hasattr(generation, 'audio'):
                audio_bytes = base64.b64decode(generation.audio)
            else:
                print(f"\n❌ No audio field in generation: {generation}")
                return None
        else:
            print(f"\n❌ No generations in response: {result}")
            return None
        
        # Save the audio
        with open(output_filename, "wb") as f:
            f.write(audio_bytes)
        
        print(" Done! ✓")
        return output_filename
        
    except Exception as e:
        print(f"\n❌ Error generating TTS: {e}")
        import traceback
        traceback.print_exc()
        return None

def transcribe_audio(audio_data, model, language=None):
    """
    Transcribe audio using Whisper.
    
    Args:
        audio_data: numpy array of audio data
        model: Whisper model instance
        language: Optional language code (e.g., 'en', 'es', 'fr')
    
    Returns:
        Tuple of (transcription text, detected language code)
    """
    # Save to temporary file (Whisper works with files)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_audio:
        temp_filename = temp_audio.name
        
        # Write audio data to WAV file
        with wave.open(temp_filename, 'wb') as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)  # 16-bit
            wav_file.setframerate(16000)
            # Convert float32 to int16
            audio_int16 = (audio_data * 32767).astype(np.int16)
            wav_file.writeframes(audio_int16.tobytes())
    
    try:
        # Transcribe with language detection
        if language:
            result = model.transcribe(temp_filename, language=language)
        else:
            result = model.transcribe(temp_filename)
            detected_language = result.get("language", "unknown")
        languages = [Language.ENGLISH, Language.FRENCH, Language.GERMAN, Language.SPANISH, Language.ARABIC]
        detector = LanguageDetectorBuilder.from_languages(*languages).build()
        print(result)
        lang = detector.detect_language_of(result["text"])
        detected_language = lang.iso_code_639_1.name.lower()
        print(result)
        return result["text"], detected_language
    finally:
        # Clean up temp file
        os.unlink(temp_filename)

def determine_target_language(detected_language, language_pair=('en', 'es')):
    """
    Determine target language based on detected source language.
    Supports bidirectional translation between configured language pairs.
    
    Args:
        detected_language: Detected language code from Whisper
        language_pair: Tuple of two language codes to translate between
    
    Returns:
        Target language code
    """
    lang1, lang2 = language_pair
    
    # Normalize detected language (handle variants)
    detected_language = detected_language.lower().strip()
    
    # Language code mappings (Whisper can return different variants)
    language_mappings = {
        'en': ['en', 'eng', 'english'],
        'es': ['es', 'spa', 'spanish', 'español'],
        'ar': ['ar', 'ara', 'arabic', 'العربية', 'arb']
    }
    
    # Check if detected language matches first language in pair
    if detected_language in language_mappings.get(lang1, [lang1]):
        return lang2
    # Check if detected language matches second language in pair
    elif detected_language in language_mappings.get(lang2, [lang2]):
        return lang1
    # Default: if unsure, assume first language and translate to second
    else:
        print(f"   ⚠️  Detected language '{detected_language}' not in pair, defaulting to {lang2.upper()}")
        return lang2

def process_speech_chunk(audio_data, model, language_pair=('en', 'es'), save_files=True):
    """
    Process a single speech chunk through the full pipeline with automatic language detection.
    
    Args:
        audio_data: Audio data as numpy array
        model: Whisper model instance
        language_pair: Tuple of two languages to translate between (e.g., ('en', 'es'))
        save_files: Whether to save audio files
    
    Returns:
        Path to generated TTS file, or None if failed
    """
    # Save as MP4 if requested
    if save_files:
        mp4_filename = save_audio_as_mp4(audio_data)
    else:
        # Use temporary file
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as temp_file:
            mp4_filename = temp_file.name
            # Convert audio data to MP4
            with wave.open(mp4_filename, 'wb') as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(16000)
                audio_int16 = (audio_data * 32767).astype(np.int16)
                wav_file.writeframes(audio_int16.tobytes())
    
    try:
        # Transcribe with language detection
        print("   📝 Transcribing...")
        text, detected_language = transcribe_audio(audio_data, model)
        
        # Language names for display
        language_names = {
            'en': 'English', 'eng': 'English', 'english': 'English',
            'es': 'Spanish', 'spa': 'Spanish', 'spanish': 'Spanish', 'español': 'Spanish',
            'ar': 'Arabic', 'ara': 'Arabic', 'arabic': 'Arabic', 'العربية': 'Arabic', 'arb': 'Arabic',
            'fr': 'French', 'de': 'German',
            'it': 'Italian', 'pt': 'Portuguese', 'zh': 'Chinese', 'ja': 'Japanese',
            'ko': 'Korean', 'ru': 'Russian', 'hi': 'Hindi'
        }
        detected_lang_name = language_names.get(detected_language.lower(), detected_language.upper())
        
        # Debug: Show detected language code
        print(f"   🗣️  Detected: {detected_lang_name} (code: {detected_language})")
        print(f"   Original: \"{text}\"")
        
        # Determine target language based on detected language
        target_language = determine_target_language(detected_language, language_pair)
        target_lang_name = language_names.get(target_language, target_language.upper())
        
        # Always translate to the target language (unless already in target)
        # Normalize both for comparison
        detected_normalized = detected_language.lower().strip()
        target_normalized = target_language.lower().strip()
        
        # Check if we need to translate
        should_translate = True
        if detected_normalized == target_normalized:
            should_translate = False
        # Check against language variants
        elif detected_normalized in ['es', 'spa', 'spanish', 'español'] and target_normalized in ['es', 'spa', 'spanish', 'español']:
            should_translate = False
        elif detected_normalized in ['en', 'eng', 'english'] and target_normalized in ['en', 'eng', 'english']:
            should_translate = False
        elif detected_normalized in ['ar', 'ara', 'arabic', 'العربية', 'arb'] and target_normalized in ['ar', 'ara', 'arabic', 'العربية', 'arb']:
            should_translate = False
        
        if should_translate:
            print(f"   🌐 Translating {detected_lang_name} → {target_lang_name}...")
            translated_text = translate_text(text, target_language=target_language, source_language=detected_language)
            print(f"   {target_lang_name}: \"{translated_text}\"")
        else:
            # Same language detected, no translation needed
            print(f"   ℹ️  Already in {target_lang_name}, no translation needed")
            translated_text = text
        
        # Quick emotion analysis (optional, can be skipped for speed)
        print("   🎭 Analyzing emotions...")
        hume_result = analyze_emotions_hume(mp4_filename)
        
        top_emotions = None
        if hume_result:
            top_emotions = extract_top_emotions(hume_result, top_n=5)
            if top_emotions:
                emotion_str = ", ".join([e.capitalize() for e in top_emotions[:3]])
                print(f"   Emotions: {emotion_str}")
        
        # Generate TTS in target language
        print(f"   🔊 Generating {target_lang_name} speech...")
        tts_filename = text_to_speech_with_emotions(
            translated_text, 
            top_emotions or [],
            language=target_language
        )
        
        return tts_filename
        
    finally:
        # Clean up temporary file if not saving
        if not save_files and os.path.exists(mp4_filename):
            os.unlink(mp4_filename)

def streaming_mode(language_pair=('en', 'es'), silence_threshold=0.01, silence_duration=1.5):
    """
    Continuous streaming mode with Voice Activity Detection and bidirectional translation.
    
    Args:
        language_pair: Tuple of two language codes for bidirectional translation (e.g., ('en', 'es'))
        silence_threshold: Energy threshold for silence detection
        silence_duration: Duration of silence before processing
    """
    lang1, lang2 = language_pair
    
    # Language names for display
    language_names = {
        'en': 'English', 'eng': 'English',
        'es': 'Spanish', 'spa': 'Spanish',
        'ar': 'Arabic', 'ara': 'Arabic', 'arb': 'Arabic',
        'fr': 'French', 'de': 'German',
        'it': 'Italian', 'pt': 'Portuguese', 'zh': 'Chinese', 'ja': 'Japanese',
        'ko': 'Korean', 'ru': 'Russian', 'hi': 'Hindi'
    }
    lang1_name = language_names.get(lang1, lang1.upper())
    lang2_name = language_names.get(lang2, lang2.upper())
    
    print("=" * 60)
    print("🎙️  STREAMING MODE - Medical Interpreter")
    print("=" * 60)
    print(f"🌍 {lang1_name} ↔️ {lang2_name} Translation")
    print(f"💡 Speak in {lang1_name} → Get {lang2_name}")
    print(f"💡 Speak in {lang2_name} → Get {lang1_name}")
    print("⏸️  Press Ctrl+C to quit")
    print("=" * 60)
    
    # Load model once
    print("\nLoading Whisper model...")
    model = whisper.load_model("medium")
    print("✓ Model loaded\n")
    
    session_count = 0
    
    try:
        while True:
            session_count += 1
            print(f"\n{'='*60}")
            print(f"Session #{session_count}")
            print(f"{'='*60}")
            
            # Record with VAD
            audio_data = record_audio_with_vad(
                sample_rate=16000,
                silence_threshold=silence_threshold,
                silence_duration=silence_duration
            )
            
            if audio_data is None or len(audio_data) < 8000:  # Less than 0.5 seconds
                print("   ⚠️  No speech detected, listening again...")
                continue
            
            # Process the speech with automatic language detection
            print("\n   Processing...")
            tts_filename = process_speech_chunk(
                audio_data, 
                model, 
                language_pair=language_pair,
                save_files=True  # Set to False to save disk space
            )
            
            # Play the translated audio
            if tts_filename:
                print(f"\n   ▶️  Playing translation...")
                play_audio_file(tts_filename)
            
            print(f"\n   ✓ Session #{session_count} complete")
            print(f"   {'─'*56}")
            print(f"   Ready for next input...\n")
            
    except KeyboardInterrupt:
        print("\n\n" + "="*60)
        print(f"👋 Streaming mode ended. Processed {session_count} sessions.")
        print("="*60)

def main(target_language='es'):
    """
    Main function to run the speech-to-text system.
    
    Args:
        target_language: Target language code for translation and TTS (default: 'es' for Spanish)
                        Options: 'es' (Spanish), 'en' (English), 'fr' (French), 'de' (German), etc.
    """
    print("=" * 60)
    print("Whisper Speech-to-Text + Emotion Analysis + Translation + TTS")
    print("=" * 60)
    print(f"🌍 Target language: {target_language.upper()}")
    print("=" * 60)
    
    # Record audio
    audio_data, model = record_audio()
    
    # Save as MP4
    print("Saving audio as MP4...")
    mp4_filename = save_audio_as_mp4(audio_data)
    print(f"✅ Audio saved as: {mp4_filename}")
    
    # Transcribe with language detection
    print("\nTranscribing audio...")
    text, detected_language = transcribe_audio(audio_data, model)
    
    # Display transcription results
    print("\n" + "=" * 60)
    print(f"ORIGINAL TRANSCRIPTION ({detected_language.upper()}):")
    print("=" * 60)
    print(text)
    print("=" * 60)
    
    # Translate to target language
    if target_language != 'en':  # Assuming original is English
        print(f"\n🌐 Translating to {target_language.upper()}...")
        translated_text = translate_text(text, target_language=target_language)
        
        print("\n" + "=" * 60)
        print(f"TRANSLATED TEXT ({target_language.upper()}):")
        print("=" * 60)
        print(translated_text)
        print("=" * 60)
    else:
        translated_text = text
    
    # Analyze emotions with Hume AI
    print("\n🎭 Analyzing emotional expressions with Hume AI...")
    hume_result = analyze_emotions_hume(mp4_filename)
    
    top_emotions = None
    if hume_result:
        display_emotion_results(hume_result)
        top_emotions = extract_top_emotions(hume_result, top_n=5)
    
    # Generate TTS with detected emotions in target language
    if translated_text and top_emotions:
        print(f"\n🔊 Generating Text-to-Speech in {target_language.upper()} with detected emotions...")
        tts_filename = text_to_speech_with_emotions(
            translated_text, 
            top_emotions,
            language=target_language
        )
        
        if tts_filename:
            print(f"✅ TTS audio saved as: {tts_filename}")
    
    print(f"\n📁 Original recording saved to: {mp4_filename}")

if __name__ == "__main__":
    import sys
    
    # ============================================================
    # CONFIGURATION - Bidirectional Medical Interpreter
    # ============================================================
    # Choose your language pair by uncommenting one of the options below:
    
    # Option 1: English ↔️ Spanish (Default)
    # LANGUAGE_PAIR = ('en', 'es')
    # TARGET_LANGUAGE = 'es'
    
    # Option 2: English ↔️ Arabic (Uncomment to use)
    LANGUAGE_PAIR = ('en', 'ar')
    TARGET_LANGUAGE = 'ar'
    
    # Option 3: Spanish ↔️ Arabic (Uncomment to use)
    # LANGUAGE_PAIR = ('es', 'ar')
    # TARGET_LANGUAGE = 'ar'
    
    # The system will automatically:
    #   - Detect which language you're speaking
    #   - Translate to the other language in the pair
    #   - Play back the translation with emotion-guided prosody
    # ============================================================
    
    # Check if streaming mode is requested
    if len(sys.argv) > 1 and sys.argv[1] == '--stream':
        # Streaming mode with automatic bidirectional translation
        lang_names = {
            'en': 'English', 'es': 'Spanish', 'ar': 'Arabic',
            'fr': 'French', 'de': 'German', 'zh': 'Chinese'
        }
        lang1_name = lang_names.get(LANGUAGE_PAIR[0], LANGUAGE_PAIR[0].upper())
        lang2_name = lang_names.get(LANGUAGE_PAIR[1], LANGUAGE_PAIR[1].upper())
        print(f"\n💡 System configured for {lang1_name} ↔️ {lang2_name} translation")
        print("   Speak in either language, and I'll translate to the other!\n")
        streaming_mode(language_pair=LANGUAGE_PAIR)
    else:
        # Single recording mode (original behavior)
        main(target_language=TARGET_LANGUAGE)
