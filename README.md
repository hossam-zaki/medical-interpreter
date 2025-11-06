# Medical Interpreter Project - Speech to Text

A simple Python application that uses OpenAI's Whisper model to transcribe speech from your microphone in real-time.

## Features

- 🎙️ **Streaming Mode** - Continuous real-time interpretation with automatic voice detection
- 🔄 **Bidirectional Translation** - Automatically detects language and translates both ways (e.g., English ↔️ Spanish)
- 🎤 Records audio from your microphone
- 🤖 Uses OpenAI's Whisper model for accurate speech-to-text transcription with language detection
- 🌐 Intelligent translation that adapts to the detected language
- 🎭 Analyzes emotional expressions using Hume AI's Expression Measurement
- 🔊 Generates emotion-guided Text-to-Speech in the target language with detected emotions
- ▶️ Automatically plays translated audio back to you
- 💾 Optionally saves recordings as MP4 files with timestamps
- ⌨️ Simple controls - just speak naturally and pause
- 🌍 Modular language pair support - easily configure any language pair

## Installation

1. Install the required Python packages:

```bash
pip install -r requirements.txt
```

2. You may also need to install `ffmpeg` for audio processing:

**macOS:**
```bash
brew install ffmpeg
```

**Linux:**
```bash
sudo apt update && sudo apt install ffmpeg
```

**Windows:**
Download from [ffmpeg.org](https://ffmpeg.org/download.html)

3. **Set up Hume AI API Key** (required for emotion analysis):

Sign up for a free account at [Hume AI](https://www.hume.ai/) to get your API key, then set it as an environment variable:

```bash
export HUME_API_KEY='your_api_key_here'
```

To make it permanent, add this line to your `~/.zshrc` or `~/.bashrc` file.

## Usage

### Web Application (Recommended) 🌐

The easiest way to use the Medical Interpreter is through the web interface:

1. **Start the web server:**
```bash
python app.py
```

2. **Open your browser:**
   - Navigate to `http://localhost:5000`
   - You'll see the intro page where you can select your language pair

3. **Start interpreting:**
   - Choose a language pair (English↔️Spanish, English↔️Arabic, or Spanish↔️Arabic)
   - Click "Start Listening" to record your speech
   - The system will automatically transcribe, translate, analyze emotions, and play back the translation

**Features:**
- 🎨 Beautiful, modern UI with animated visualizations
- 🎤 One-click recording with visual feedback
- 💬 Real-time text output showing transcription and translation
- 😊 Emotion detection display
- 🔊 Automatic audio playback of translations

---

### Command-Line Mode

#### Streaming Mode

Run with automatic voice detection via command line:

```bash
python speech_to_text.py --stream
```

**How it works:**
- 🎤 The system continuously listens to your microphone
- 🗣️ Detects when you start speaking
- 🔍 **Automatically detects the language you're speaking**
- ⏸️ Automatically triggers when you pause (1.5 seconds of silence)
- 🔄 Processes: Transcribe → Detect Language → Translate → Analyze → Generate Speech
- 🔊 **Plays the translation back to you in the opposite language**
- 🔁 Immediately ready for your next input

**Example:** Speak English → Get Spanish | Speak Spanish → Get English

Perfect for live medical consultations! Just speak naturally in either language.

#### Single Recording Mode

Run for one-time recording via command line:

```bash
python speech_to_text.py
```

- The script will load the Whisper model (first run may take a moment)
- Start speaking into your microphone
- Press `Ctrl+C` when you're done speaking
- The audio will be saved as an MP4 file (e.g., `recording_20250106_143022.mp4`)
- The original transcription will be displayed
- The transcription will be translated to Spanish (or your configured language)
- Emotional expression analysis will be performed and displayed with the top detected emotions
- A new audio file will be generated in Spanish using Text-to-Speech with the top 5 detected emotions as acting instructions (e.g., `tts_output_es_20250106_143030.mp3`)

## Configuration Options

### Adjust Voice Detection Sensitivity

For streaming mode, you can adjust the silence detection:

```python
# In speech_to_text.py, modify the streaming_mode call:
streaming_mode(
    target_language='es',
    silence_threshold=0.01,  # Lower = more sensitive (default: 0.01)
    silence_duration=1.5     # Seconds of silence before processing (default: 1.5)
)
```

### Current Language Configuration

The system supports bidirectional translation between language pairs. Choose from:

**Available Language Pairs:**
1. **English ↔️ Spanish** (Default)
2. **English ↔️ Arabic** 
3. **Spanish ↔️ Arabic**

**How it works:**
- System automatically detects which language you're speaking
- Translates to the other language in the configured pair
- Plays back the translation with emotion-guided prosody

### Switching Language Pairs

To change the language pair, edit `speech_to_text.py` at the bottom:

```python
# Option 1: English ↔️ Spanish (Default)
LANGUAGE_PAIR = ('en', 'es')
TARGET_LANGUAGE = 'es'

# Option 2: English ↔️ Arabic (Uncomment to use)
# LANGUAGE_PAIR = ('en', 'ar')
# TARGET_LANGUAGE = 'ar'

# Option 3: Spanish ↔️ Arabic (Uncomment to use)
# LANGUAGE_PAIR = ('es', 'ar')
# TARGET_LANGUAGE = 'ar'
```

Simply uncomment the pair you want to use and comment out the others.

### Supported Languages

Currently supported:
- 🇺🇸 **English** (`en`)
- 🇪🇸 **Spanish** (`es`)
- 🇸🇦 **Arabic** (`ar`)

> **Note:** Each language pair is tested and optimized for medical interpretation scenarios.

### Whisper Model Options

By default, the script uses the `base` model. You can change this in `speech_to_text.py`:

- `tiny` - Fastest, least accurate (~1GB RAM)
- `base` - Fast, good accuracy (~1GB RAM) [DEFAULT]
- `small` - Balanced (~2GB RAM)
- `medium` - Better accuracy (~5GB RAM)
- `large` - Best accuracy (~10GB RAM)

Edit line ~26 in `speech_to_text.py`:
```python
model = whisper.load_model("base")  # Change to: tiny, small, medium, or large
```

## Troubleshooting

### No audio input device found
Make sure your microphone is connected and accessible. On macOS, you may need to grant microphone permissions in System Preferences > Security & Privacy > Privacy > Microphone.

### FFmpeg not found
Install ffmpeg as described in the Installation section above.

## License

This project uses OpenAI's Whisper, which is released under the MIT License.
# medical-interpreter
