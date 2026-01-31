"""
Medical Interpreter Web Application
Flask backend for real-time speech translation with emotion analysis
"""

from flask import Flask, render_template, request, jsonify
from flask_socketio import SocketIO, emit
from flask_cors import CORS
try:
    import sounddevice as sd
except Exception:
    sd = None  # optional (not required for UI)
try:
    import numpy as np
except Exception:
    np = None  # optional (not required for UI)
try:
    import whisper
except Exception:
    whisper = None  # optional; install openai-whisper to enable STT
import os
import base64
import io
import wave
import tempfile
from threading import Lock
import time

# Import functions from our existing script
# Heavy deps live in speech_to_text; import lazily inside handlers so the UI can run without full audio stack.
speech_to_text = None

app = Flask(__name__)
app.config['SECRET_KEY'] = 'medical-interpreter-secret-key'
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# Global state
whisper_model = None
model_lock = Lock()
current_language_pair = ('en', 'es')

# Language configuration
LANGUAGE_PAIRS = {
    'en-es': {
        'pair': ('en', 'es'),
        'name': 'English ↔️ Spanish',
        'flag1': '🇺🇸',
        'flag2': '🇪🇸'
    },
    'en-ar': {
        'pair': ('en', 'ar'),
        'name': 'English ↔️ Arabic',
        'flag1': '🇺🇸',
        'flag2': '🇸🇦'
    },
    'es-ar': {
        'pair': ('es', 'ar'),
        'name': 'Spanish ↔️ Arabic',
        'flag1': '🇪🇸',
        'flag2': '🇸🇦'
    }
}

def _st():
    """Lazy import speech_to_text module (keeps UI runnable without heavy deps)."""
    global speech_to_text
    if speech_to_text is None:
        import importlib
        speech_to_text = importlib.import_module('speech_to_text')
    return speech_to_text


def load_whisper_model():
    """Load Whisper model (singleton).

    Note: Whisper is optional. If it's not installed, the UI can still run but
    speech transcription will be unavailable.
    """
    global whisper_model
    if whisper is None:
        raise RuntimeError('Whisper is not installed. Install openai-whisper to enable transcription.')
    with model_lock:
        if whisper_model is None:
            print("Loading Whisper model...")
            whisper_model = whisper.load_model("base")
            print("Model loaded!")
    return whisper_model

@app.route('/')
def index():
    """Intro page - language selection"""
    return render_template('index.html', language_pairs=LANGUAGE_PAIRS)

@app.route('/interpreter')
def interpreter():
    """Main interpreter page"""
    lang_pair_key = request.args.get('lang_pair', 'en-es')
    config = LANGUAGE_PAIRS.get(lang_pair_key, LANGUAGE_PAIRS['en-es'])
    return render_template('interpreter.html', config=config, lang_pair_key=lang_pair_key)

@socketio.on('connect')
def handle_connect():
    """Handle client connection"""
    print(f"Client connected: {request.sid}")
    emit('status', {'message': 'Connected to server'})

@socketio.on('disconnect')
def handle_disconnect():
    """Handle client disconnection"""
    print(f"Client disconnected: {request.sid}")

@socketio.on('set_language_pair')
def handle_set_language_pair(data):
    """Set the language pair for translation"""
    global current_language_pair
    lang_pair_key = data.get('lang_pair', 'en-es')
    config = LANGUAGE_PAIRS.get(lang_pair_key, LANGUAGE_PAIRS['en-es'])
    current_language_pair = config['pair']
    print(f"Language pair set to: {config['name']}")
    emit('status', {'message': f"Language pair set to {config['name']}"})

@socketio.on('start_recording')
def handle_start_recording():
    """Notify that recording has started"""
    emit('recording_status', {'status': 'recording'})

@socketio.on('process_audio')
def handle_process_audio(data):
    """Process audio chunk from client"""
    try:
        emit('status', {'message': 'Processing audio...', 'stage': 'processing'})
        
        # Decode base64 audio data
        audio_data_base64 = data.get('audio')
        if not audio_data_base64:
            emit('error', {'message': 'No audio data received'})
            return
        
        # Decode base64 to bytes
        audio_bytes = base64.b64decode(audio_data_base64)
        
        # Save to temporary WAV file for processing
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_wav:
            temp_wav_path = temp_wav.name
            temp_wav.write(audio_bytes)
        
        try:
            # Read WAV file and extract audio data
            with wave.open(temp_wav_path, 'rb') as wav_file:
                sample_rate = wav_file.getframerate()
                n_channels = wav_file.getnchannels()
                audio_data = wav_file.readframes(wav_file.getnframes())
                
                # Convert to numpy array
                audio_array = np.frombuffer(audio_data, dtype=np.int16)
                
                # If stereo, convert to mono
                if n_channels == 2:
                    audio_array = audio_array.reshape(-1, 2).mean(axis=1).astype(np.int16)
                
                # Normalize to [-1, 1]
                audio_float = audio_array.astype(np.float32) / 32768.0
                
                print(f"Received audio: {len(audio_float)} samples, {len(audio_float)/sample_rate:.2f}s, {sample_rate}Hz")
        finally:
            # Clean up temp file
            if os.path.exists(temp_wav_path):
                os.unlink(temp_wav_path)
        
        # Load model
        model = load_whisper_model()
        
        # Step 1: Transcribe
        emit('status', {'message': 'Transcribing...', 'stage': 'transcribing'})
        text, detected_language = _st().transcribe_audio(audio_float, model)
        
        # Language names
        language_names = {
            'en': 'English', 'eng': 'English',
            'es': 'Spanish', 'spa': 'Spanish',
            'ar': 'Arabic', 'ara': 'Arabic', 'arb': 'Arabic'
        }
        detected_lang_name = language_names.get(detected_language.lower(), detected_language.upper())
        
        emit('transcription', {
            'text': text,
            'language': detected_lang_name,
            'language_code': detected_language
        })
        
        # Step 2: Determine target language
        target_lang_name = language_names.get(target_language, target_language.upper())
        
        # Step 3: Translate
        emit('status', {'message': f'Translating to {target_lang_name}...', 'stage': 'translating'})
        translated_text = _st().translate_text(text, target_language=target_language, source_language=detected_language)
        
        emit('translation', {
            'text': translated_text,
            'target_language': target_lang_name,
            'target_code': target_language
        })
        
        # Step 4: Analyze emotions (use the audio we already have)
        emit('status', {'message': 'Analyzing emotions...', 'stage': 'emotions'})
        
        # Save audio to temporary WAV file for Hume
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_audio:
            temp_filename = temp_audio.name
            with wave.open(temp_filename, 'wb') as wav_file:
                wav_file.setnchannels(1)  # Mono
                wav_file.setsampwidth(2)  # 16-bit
                wav_file.setframerate(sample_rate)
                # Convert back to int16 for saving
                audio_int16 = (audio_float * 32768.0).astype(np.int16)
                wav_file.writeframes(audio_int16.tobytes())
        
        try:
            
            emit('emotions', {
                'emotions': top_emotions
            })
            
            # Step 5: Generate TTS with emotions
            emit('status', {'message': 'Generating speech...', 'stage': 'tts'})
            tts_filename = _st().text_to_speech_with_emotions(
                translated_text,
                top_emotions,
                language=target_language
            )
            
            if tts_filename and os.path.exists(tts_filename):
                # Read the audio file and send as base64
                with open(tts_filename, 'rb') as audio_file:
                    audio_base64 = base64.b64encode(audio_file.read()).decode('utf-8')
                
                emit('audio_ready', {
                    'audio': audio_base64,
                    'filename': os.path.basename(tts_filename)
                })
                
                # Clean up TTS file
                os.unlink(tts_filename)
            else:
                emit('error', {'message': 'Failed to generate TTS audio'})
        
        finally:
            # Clean up temp audio file
            if os.path.exists(temp_filename):
                os.unlink(temp_filename)
        
        emit('status', {'message': 'Complete!', 'stage': 'complete'})
        
    except Exception as e:
        print(f"Error processing audio: {e}")
        import traceback
        traceback.print_exc()
        emit('error', {'message': f'Error: {str(e)}'})

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🏥 Medical Interpreter Web Application")
    print("="*60)
    print("\nStarting server on http://localhost:5000")
    print("Press Ctrl+C to stop\n")
    
    # Pre-load Whisper model (optional)
    if whisper is not None:
        try:
            load_whisper_model()
        except Exception as e:
            print(f"Whisper preload skipped: {e}")
    else:
        print("Whisper not installed; running in UI-only mode (no transcription).")

    socketio.run(app, host='0.0.0.0', port=5000, debug=True, allow_unsafe_werkzeug=True)

