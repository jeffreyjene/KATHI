#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32

import json
import queue
import time
import threading
import subprocess
import requests

import sounddevice as sd
from vosk import Model, KaldiRecognizer


############################################################
# CONFIGURATION
############################################################

VOSK_MODEL = "/home/jeffreyjene/vosk_models/vosk-model-small-en-us-0.15"

PIPER_MODEL = "/home/jeffreyjene/piper_voices/en_US-lessac-medium.onnx"

OLLAMA_MODEL = "tinyllama"

MIC_DEVICE = 0
MIC_RATE = 48000

############################################################


class KathiVoice(Node):

    def __init__(self):

        super().__init__("kathi_voice")

        ####################################################
        # robot state
        ####################################################

        self.voltage = None
        self.speaking = False

        self.listening_for_command = False
        self.command_timeout = 0

        ####################################################
        # audio setup
        ####################################################

        sd.default.device = MIC_DEVICE
        sd.default.samplerate = MIC_RATE
        sd.default.channels = 1

        ####################################################
        # ROS subscriptions
        ####################################################

        self.create_subscription(
            Float32,
            "/battery_voltage",
            self.voltage_callback,
            10
        )

        ####################################################
        # speech recognition
        ####################################################

        self.q = queue.Queue()

        self.model = Model(VOSK_MODEL)

        self.rec = KaldiRecognizer(self.model, MIC_RATE)

        ####################################################

        self.get_logger().info("Kathy voice system ready")

        self.say("Voice system online")

        ####################################################
        # microphone thread
        ####################################################

        threading.Thread(target=self.listen, daemon=True).start()

    ########################################################
    # BATTERY
    ########################################################

    def voltage_callback(self, msg):

        self.voltage = msg.data

    ########################################################
    # TEXT TO SPEECH
    ########################################################

    def say(self, text):

        self.speaking = True

        self.get_logger().info(f"KATHY says: {text}")

        cmd = [
            "piper",
            "--model",
            PIPER_MODEL,
            "--length-scale", "1.1",
            "--output-raw"
        ]

        piper = subprocess.Popen(
            cmd,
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

        self.speaking = False

    ########################################################
    # AI QUERY
    ########################################################

    def ask_ai(self, text):

        try:

            r = requests.post(
                "http://localhost:11434/api/chat",
                json={
                    "model": OLLAMA_MODEL,
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are Kathy, a friendly mobile robot. Reply with one short spoken sentence."
                        },
                        {
                            "role": "user",
                            "content": text
                        }
                    ],
                    "stream": False,
                    "options": {
                        "temperature": 0.2,
                        "num_predict": 25
                    },
                    "keep_alive": "30m"
                },
                timeout=60
            )

            data = r.json()

            response = data["message"]["content"].strip()

            # remove weird prefixes
            response = response.replace("Kathy:", "")
            response = response.replace("Robot:", "")

            # keep only first sentence
            if "." in response:
                response = response.split(".")[0] + "."

            return response

        except Exception as e:

            self.get_logger().error(f"AI error: {e}")

            return "I am having trouble thinking right now."
    ########################################################
    # RUN AI IN BACKGROUND
    ########################################################

    def ai_response(self, text):

        response = self.ask_ai(text)

        self.say(response)

    ########################################################
    # MICROPHONE CALLBACK
    ########################################################

    def audio_callback(self, indata, frames, time_info, status):

        if self.speaking:
            return

        if status:
            print(status)

        self.q.put(bytes(indata))

    ########################################################
    # MICROPHONE LISTENER
    ########################################################

    def listen(self):

        with sd.RawInputStream(
                samplerate=MIC_RATE,
                blocksize=16000,
                dtype="int16",
                channels=1,
                callback=self.audio_callback):

            while rclpy.ok():

                data = self.q.get()

                if self.rec.AcceptWaveform(data):

                    result = json.loads(self.rec.Result())

                    text = result.get("text", "")

                    if not text:
                        continue

                    text = text.lower()

                    self.get_logger().info(f"Heard: {text}")

                    self.process_speech(text)

    ########################################################
    # SPEECH LOGIC
    ########################################################

    def process_speech(self, text):

        now = time.time()

        ####################################################
        # WAKE WORD
        ####################################################

        if "kathy" in text:

            self.say("Yes?")

            self.listening_for_command = True
            self.command_timeout = now + 15

            return

        ####################################################
        # COMMAND WINDOW
        ####################################################

        if self.listening_for_command:

            if now > self.command_timeout:

                self.listening_for_command = False
                return

            self.get_logger().info(f"Processing command: {text}")

            self.handle_command(text)

            self.listening_for_command = False

    ########################################################
    # COMMAND HANDLER
    ########################################################

    def handle_command(self, text):

        ####################################################
        # BATTERY
        ####################################################

        if "battery" in text or "voltage" in text:

            if self.voltage is None:

                self.say("Battery telemetry not available yet")
                return

            v = round(self.voltage, 2)

            self.say(f"My battery voltage is {v} volts")

            return

        ####################################################
        # GREETING
        ####################################################

        if "hello" in text:

            self.say("Hello. I am Kathy.")
            return

        ####################################################
        # TIME
        ####################################################

        if "time" in text:

            import datetime

            now = datetime.datetime.now()

            t = now.strftime("%I:%M %p")

            self.say(f"It is {t}")

            return

        ####################################################
        # AI FALLBACK
        ####################################################

        threading.Thread(
            target=self.ai_response,
            args=(text,),
            daemon=True
        ).start()


############################################################


def main(args=None):

    rclpy.init(args=args)

    node = KathiVoice()

    rclpy.spin(node)

    node.destroy_node()

    rclpy.shutdown()


if __name__ == "__main__":
    main()