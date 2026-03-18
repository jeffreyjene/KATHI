#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32

import time
import threading
import subprocess
import requests
import datetime
import numpy as np

import sounddevice as sd
import pvporcupine
from faster_whisper import WhisperModel


############################################################
# CONFIG
############################################################

ACCESS_KEY = "YT4QQff0wPaiIg/G+PnrASeoIPlhG8c6T0pUXEtWOA5YexQ1cQ73dg=="
KEYWORD_PATH = "/home/jeffreyjene/KATHI/kathy.ppn"

PIPER_PATH = "/home/jeffreyjene/piper/piper"
PIPER_MODEL = "/home/jeffreyjene/piper_voices/en_US-lessac-medium.onnx"

OLLAMA_MODEL = "phi"

MIC_DEVICE = "default"

############################################################


class KathiVoice(Node):

    def __init__(self):

        super().__init__("kathi_voice")

        self.voltage = None
        self.ignore_audio = False
        self.last_speech_time = 0

        ####################################################
        # AUDIO
        ####################################################

        device_info = sd.query_devices(MIC_DEVICE, 'input')
        self.MIC_RATE = int(device_info['default_samplerate'])

        ####################################################
        # PORCUPINE
        ####################################################

        self.porcupine = pvporcupine.create(
            access_key=ACCESS_KEY,
            keyword_paths=[KEYWORD_PATH]
        )

        ####################################################
        # WHISPER
        ####################################################

        self.whisper = WhisperModel("base.en", compute_type="int8")

        ####################################################

        self.create_subscription(
            Float32,
            "/battery_voltage",
            self.voltage_callback,
            10
        )

        self.get_logger().info("Voice system ready")
        self.say("Voice system online")

        threading.Thread(target=self.listen, daemon=True).start()

    ########################################################
    # TTS
    ########################################################

    def say(self, text):

        self.ignore_audio = True
        self.get_logger().info(f"KATHY says: {text}")

        piper = subprocess.Popen(
            [PIPER_PATH, "--model", PIPER_MODEL, "--output-raw"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE
        )

        aplay = subprocess.Popen(
            ["aplay", "-r", "22050", "-f", "S16_LE", "-t", "raw", "-"],
            stdin=piper.stdout
        )

        piper.stdin.write(text.encode())
        piper.stdin.close()

        piper.wait()
        aplay.wait()

        self.last_speech_time = time.time()
        time.sleep(0.8)  # let sound clear
        self.ignore_audio = False

    #########################################################
    # WAKE TONE
    #########################################################

    def play_listen_tone(self):

        samplerate = 44100

        def tone(freq, duration, volume=0.3):
            t = np.linspace(0, duration, int(samplerate * duration), False)
            wave = np.sin(freq * 2 * np.pi * t) * volume
            return (wave * 32767).astype(np.int16)

        # 🔥 two-tone "assistant" sound (low → high)
        sound = np.concatenate([
            tone(600, 0.07),
            np.zeros(int(samplerate * 0.03), dtype=np.int16),  # tiny gap
            tone(1000, 0.08)
        ])

        sd.play(sound, samplerate)
        sd.wait()

    ########################################################
    # LISTENER
    ########################################################

    def listen(self):

        with sd.InputStream(
                samplerate=self.porcupine.sample_rate,
                device=MIC_DEVICE,
                channels=1,
                dtype="int16") as stream:

            while rclpy.ok():

                # block during speaking + cooldown
                if self.ignore_audio or (time.time() - self.last_speech_time < 1.2):
                    stream.read(self.porcupine.frame_length)
                    continue

                pcm = stream.read(self.porcupine.frame_length)[0]
                pcm = np.frombuffer(pcm, dtype=np.int16)

                keyword_index = self.porcupine.process(pcm)

                if keyword_index >= 0:

                    self.get_logger().info("Wake word detected")

                    self.ignore_audio = True   # 🔥 prevent self-trigger
                    self.play_listen_tone()           # 🔊 play tone
                    time.sleep(0.2)            # small buffer
                    self.ignore_audio = False

                    ################################################
                    # WAIT FOR USER TO START SPEAKING
                    ################################################

                    speech_threshold = 200   # 🔥 MUCH LOWER
                    timeout = 4.0

                    speech_started = False
                    start_wait = time.time()

                    while time.time() - start_wait < timeout:

                        frame = stream.read(self.porcupine.frame_length)[0]
                        pcm = np.frombuffer(frame, dtype=np.int16)

                        volume = np.max(np.abs(pcm))

                        print("Volume:", volume)  # 🔥 DEBUG

                        if volume > speech_threshold:
                            speech_started = True
                            print("Speech detected!")
                            break

                    if not speech_started:
                        self.get_logger().info("No speech detected, skipping")
                        continue
                    speech_started = False
                    start_wait = time.time()

                    while time.time() - start_wait < timeout:

                        frame = stream.read(self.porcupine.frame_length)[0]
                        pcm = np.frombuffer(frame, dtype=np.int16)

                        if np.max(np.abs(pcm)) > speech_threshold:
                            speech_started = True
                            break

                    if not speech_started:
                        self.get_logger().info("No speech detected, skipping")
                        continue

                    ################################################
                    # RECORD COMMAND (VAD)
                    ################################################

                    audio_frames = []
                    last_voice_time = time.time()
                    max_record_time = 5.0
                    silence_duration = 0.8

                    while True:

                        frame = stream.read(self.porcupine.frame_length)[0]
                        pcm = np.frombuffer(frame, dtype=np.int16)

                        audio_frames.append(pcm)

                        volume = np.max(np.abs(pcm))

                        if volume > speech_threshold:
                            last_voice_time = time.time()

                        if time.time() - last_voice_time > silence_duration:
                            break

                        if time.time() - start_wait > max_record_time:
                            break

                    if not audio_frames:
                        self.get_logger().info("Empty audio, skipping")
                        continue

                    audio = np.concatenate(audio_frames).astype(np.float32) / 32768.0

                    ################################################
                    # TRANSCRIBE
                    ################################################

                    segments, _ = self.whisper.transcribe(
                        audio,
                        beam_size=1,
                        vad_filter=True,
                        language="en",
                        condition_on_previous_text=False
                    )

                    text = " ".join([s.text for s in segments]).strip().lower()

                    if not text:
                        self.get_logger().info("Empty transcription, skipping")
                        continue

                    self.get_logger().info(f"Command: '{text}'")

                    self.handle_command(text)

    ########################################################
    # COMMAND HANDLER
    ########################################################

    def handle_command(self, text):

        if any(word in text for word in ["battery", "voltage", "power"]):

            if self.voltage is None:
                self.say("Battery telemetry not available")
                return

            v = round(self.voltage, 2)
            self.say(f"My battery voltage is {v} volts")
            return

        if "time" in text:
            t = datetime.datetime.now().strftime("%I:%M %p")
            self.say(f"It is {t}")
            return

        if "hello" in text:
            self.say("Hello. I am Kathy.")
            return

        ####################################################
        # AI FALLBACK
        ####################################################

        threading.Thread(
            target=lambda: self.say(self.ask_ai(text)),
            daemon=True
        ).start()

    ########################################################
    # AI
    ########################################################

    def ask_ai(self, text):

        try:
            r = requests.post(
                "http://localhost:11434/api/generate",
                json={
                    "model": OLLAMA_MODEL,
                    "prompt": f"You are Kathy, a friendly mobile robot. Reply in one short sentence.\nUser: {text}\nKathy:",
                    "stream": False,
                    "options": {
                        "temperature": 0.2,
                        "num_predict": 20,     # 🔥 VERY IMPORTANT
                        "top_k": 20,
                        "top_p": 0.9
                    }
                },
                timeout=8   # 🔥 shorter timeout
            )

            data = r.json()

            response = data.get("response", "").strip()

            # keep it short and clean
            if "." in response:
                response = response.split(".")[0] + "."

            return response

        except Exception as e:

            self.get_logger().error(f"AI error: {e}")
            return "I am having trouble thinking right now."

    ########################################################
    # ROS
    ########################################################

    def voltage_callback(self, msg):
        self.voltage = msg.data


############################################################

def main(args=None):

    rclpy.init(args=args)
    node = KathiVoice()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()