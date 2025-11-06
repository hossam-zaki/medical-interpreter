// Medical Interpreter - Client-side JavaScript

// Initialize Socket.IO connection
const socket = io();

// DOM elements
const recordButton = document.getElementById('recordButton');
const visualizer = document.getElementById('visualizer');
const processingStatus = document.getElementById('processingStatus');
const transcriptionOutput = document.getElementById('transcriptionOutput');
const translationOutput = document.getElementById('translationOutput');
const emotionsOutput = document.getElementById('emotionsOutput');
const audioPlayer = document.getElementById('audioPlayer');
const statusIndicator = document.querySelector('.status-indicator');
const statusText = document.querySelector('.status-text');

// State
let isListening = false;
let audioContext = null;
let mediaStream = null;
let processor = null;
let audioChunks = [];
let isSpeaking = false;
let silenceStart = null;
let isProcessing = false;

// VAD Configuration
const SILENCE_THRESHOLD = 0.01;
const SILENCE_DURATION = 1500; // 1.5 seconds in milliseconds
const SAMPLE_RATE = 16000;

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    console.log('Interpreter page loaded');
    
    // Set language pair
    socket.emit('set_language_pair', { lang_pair: langPairKey });
    
    // Setup event listeners
    recordButton.addEventListener('click', toggleListening);
    
    // Socket event listeners
    setupSocketListeners();
});

// Setup Socket.IO event listeners
function setupSocketListeners() {
    socket.on('connect', () => {
        console.log('Connected to server');
        updateStatus('Ready', 'ready');
    });
    
    socket.on('disconnect', () => {
        console.log('Disconnected from server');
        updateStatus('Disconnected', 'error');
    });
    
    socket.on('status', (data) => {
        console.log('Status:', data);
        processingStatus.innerHTML = `<span class="loading"></span> ${data.message}`;
        updateStatus(data.message, data.stage || 'processing');
    });
    
    socket.on('recording_status', (data) => {
        console.log('Recording status:', data);
    });
    
    socket.on('transcription', (data) => {
        console.log('Transcription:', data);
        displayTranscription(data);
    });
    
    socket.on('translation', (data) => {
        console.log('Translation:', data);
        displayTranslation(data);
    });
    
    socket.on('emotions', (data) => {
        console.log('Emotions:', data);
        displayEmotions(data.emotions);
    });
    
    socket.on('audio_ready', (data) => {
        console.log('Audio ready');
        playAudio(data.audio);
        processingStatus.textContent = '✅ Complete! Playing audio...';
        
        // Reset processing flag after a short delay
        setTimeout(() => {
            isProcessing = false;
            if (isListening) {
                processingStatus.textContent = '👂 Waiting for speech...';
            }
        }, 1000);
    });
    
    socket.on('error', (data) => {
        console.error('Error:', data);
        processingStatus.textContent = `❌ ${data.message}`;
        updateStatus('Error', 'error');
        
        // Reset processing flag
        isProcessing = false;
        if (isListening) {
            setTimeout(() => {
                processingStatus.textContent = '👂 Waiting for speech...';
            }, 3000);
        }
    });
}

// Toggle listening
async function toggleListening() {
    if (isListening) {
        stopListening();
    } else {
        await startListening();
    }
}

// Start continuous listening with VAD
async function startListening() {
    try {
        // Request microphone access
        mediaStream = await navigator.mediaDevices.getUserMedia({ 
            audio: {
                channelCount: 1,
                sampleRate: SAMPLE_RATE,
                echoCancellation: true,
                noiseSuppression: true,
                autoGainControl: true
            } 
        });
        
        // Create AudioContext
        audioContext = new (window.AudioContext || window.webkitAudioContext)({
            sampleRate: SAMPLE_RATE
        });
        
        const source = audioContext.createMediaStreamSource(mediaStream);
        
        // Create ScriptProcessor for audio processing
        const bufferSize = 4096;
        processor = audioContext.createScriptProcessor(bufferSize, 1, 1);
        
        processor.onaudioprocess = (e) => {
            if (!isListening || isProcessing) return;
            
            const inputData = e.inputBuffer.getChannelData(0);
            const audioData = new Float32Array(inputData);
            
            // Calculate RMS (root mean square) for voice detection
            const rms = Math.sqrt(audioData.reduce((sum, val) => sum + val * val, 0) / audioData.length);
            
            if (rms > SILENCE_THRESHOLD) {
                // Speech detected
                if (!isSpeaking) {
                    console.log('Speech detected, starting recording...');
                    isSpeaking = true;
                    audioChunks = [];
                    visualizer.classList.add('active');
                    processingStatus.textContent = '🎤 Listening...';
                }
                silenceStart = null;
                
                // Add to buffer (convert Float32Array to Int16Array)
                const int16Data = float32ToInt16(audioData);
                audioChunks.push(int16Data);
                
            } else if (isSpeaking) {
                // Silence detected while speaking
                if (silenceStart === null) {
                    silenceStart = Date.now();
                } else if (Date.now() - silenceStart > SILENCE_DURATION) {
                    // Silence threshold exceeded, process audio
                    console.log('Silence detected, processing audio...');
                    processRecordedAudio();
                }
                
                // Still add to buffer during silence period
                const int16Data = float32ToInt16(audioData);
                audioChunks.push(int16Data);
            }
        };
        
        source.connect(processor);
        processor.connect(audioContext.destination);
        
        isListening = true;
        
        // Update UI
        recordButton.classList.add('recording');
        recordButton.querySelector('.button-text').textContent = 'Stop Listening';
        recordButton.querySelector('.button-icon').textContent = '⏹️';
        updateStatus('Listening...', 'recording');
        processingStatus.textContent = '👂 Waiting for speech...';
        
    } catch (error) {
        console.error('Error accessing microphone:', error);
        alert('Could not access microphone. Please ensure you have granted permission.');
    }
}

// Stop listening
function stopListening() {
    isListening = false;
    isSpeaking = false;
    
    // Clean up audio context
    if (processor) {
        processor.disconnect();
        processor = null;
    }
    
    if (audioContext) {
        audioContext.close();
        audioContext = null;
    }
    
    // Stop media stream
    if (mediaStream) {
        mediaStream.getTracks().forEach(track => track.stop());
        mediaStream = null;
    }
    
    // Update UI
    recordButton.classList.remove('recording');
    recordButton.querySelector('.button-text').textContent = 'Start Continuous Listening';
    recordButton.querySelector('.button-icon').textContent = '🎤';
    visualizer.classList.remove('active');
    updateStatus('Ready', 'ready');
    processingStatus.textContent = '';
}

// Process recorded audio
async function processRecordedAudio() {
    if (isProcessing || audioChunks.length === 0) return;
    
    isProcessing = true;
    isSpeaking = false;
    silenceStart = null;
    visualizer.classList.remove('active');
    
    try {
        // Concatenate all audio chunks
        const totalLength = audioChunks.reduce((sum, chunk) => sum + chunk.length, 0);
        const combinedAudio = new Int16Array(totalLength);
        let offset = 0;
        for (const chunk of audioChunks) {
            combinedAudio.set(chunk, offset);
            offset += chunk.length;
        }
        
        // Create WAV file
        const wavBlob = createWavBlob(combinedAudio, SAMPLE_RATE);
        const arrayBuffer = await wavBlob.arrayBuffer();
        const base64Audio = arrayBufferToBase64(arrayBuffer);
        
        console.log(`Sending ${combinedAudio.length} samples (${(combinedAudio.length / SAMPLE_RATE).toFixed(2)}s) to server...`);
        
        // Send to server
        socket.emit('process_audio', { audio: base64Audio });
        
        // Clear buffer
        audioChunks = [];
        
    } catch (error) {
        console.error('Error processing audio:', error);
        processingStatus.textContent = '❌ Error processing audio';
        isProcessing = false;
    }
}

// Convert Float32Array to Int16Array
function float32ToInt16(float32Array) {
    const int16Array = new Int16Array(float32Array.length);
    for (let i = 0; i < float32Array.length; i++) {
        const s = Math.max(-1, Math.min(1, float32Array[i]));
        int16Array[i] = s < 0 ? s * 0x8000 : s * 0x7FFF;
    }
    return int16Array;
}

// Create WAV blob from Int16Array
function createWavBlob(samples, sampleRate) {
    const buffer = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(buffer);
    
    // WAV header
    writeString(view, 0, 'RIFF');
    view.setUint32(4, 36 + samples.length * 2, true);
    writeString(view, 8, 'WAVE');
    writeString(view, 12, 'fmt ');
    view.setUint32(16, 16, true); // PCM format
    view.setUint16(20, 1, true); // PCM
    view.setUint16(22, 1, true); // Mono
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true); // Byte rate
    view.setUint16(32, 2, true); // Block align
    view.setUint16(34, 16, true); // 16-bit
    writeString(view, 36, 'data');
    view.setUint32(40, samples.length * 2, true);
    
    // Write samples
    for (let i = 0; i < samples.length; i++) {
        view.setInt16(44 + i * 2, samples[i], true);
    }
    
    return new Blob([buffer], { type: 'audio/wav' });
}

// Write string to DataView
function writeString(view, offset, string) {
    for (let i = 0; i < string.length; i++) {
        view.setUint8(offset + i, string.charCodeAt(i));
    }
}

// Display transcription
function displayTranscription(data) {
    const html = `
        <div class="transcription-item">
            <span class="language-badge">${data.language}</span>
            <p class="text-content">${escapeHtml(data.text)}</p>
        </div>
    `;
    transcriptionOutput.innerHTML = html;
}

// Display translation
function displayTranslation(data) {
    const html = `
        <div class="translation-item">
            <span class="language-badge">${data.target_language}</span>
            <p class="text-content">${escapeHtml(data.text)}</p>
        </div>
    `;
    translationOutput.innerHTML = html;
}

// Display emotions
function displayEmotions(emotions) {
    if (!emotions || emotions.length === 0) {
        emotionsOutput.innerHTML = '<p class="placeholder">No emotions detected</p>';
        return;
    }
    
    const html = emotions.map(emotion => 
        `<span class="emotion-tag">${escapeHtml(emotion)}</span>`
    ).join('');
    
    emotionsOutput.innerHTML = html;
}

// Play audio
function playAudio(base64Audio) {
    try {
        const audioBlob = base64ToBlob(base64Audio, 'audio/mpeg');
        const audioUrl = URL.createObjectURL(audioBlob);
        
        audioPlayer.src = audioUrl;
        audioPlayer.play();
        
        audioPlayer.onended = () => {
            URL.revokeObjectURL(audioUrl);
            if (isListening) {
                updateStatus('Listening...', 'recording');
            } else {
                updateStatus('Ready', 'ready');
                processingStatus.textContent = '';
            }
        };
    } catch (error) {
        console.error('Error playing audio:', error);
        processingStatus.textContent = '❌ Error playing audio';
    }
}

// Update status indicator
function updateStatus(text, state) {
    statusText.textContent = text;
    statusIndicator.className = `status-indicator ${state}`;
}

// Utility: Convert ArrayBuffer to base64
function arrayBufferToBase64(buffer) {
    let binary = '';
    const bytes = new Uint8Array(buffer);
    const len = bytes.byteLength;
    for (let i = 0; i < len; i++) {
        binary += String.fromCharCode(bytes[i]);
    }
    return btoa(binary);
}

// Utility: Convert base64 to Blob
function base64ToBlob(base64, mimeType) {
    const byteCharacters = atob(base64);
    const byteNumbers = new Array(byteCharacters.length);
    for (let i = 0; i < byteCharacters.length; i++) {
        byteNumbers[i] = byteCharacters.charCodeAt(i);
    }
    const byteArray = new Uint8Array(byteNumbers);
    return new Blob([byteArray], { type: mimeType });
}

// Utility: Escape HTML
function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

