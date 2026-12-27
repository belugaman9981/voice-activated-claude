"""Hey Claude: a hands-free voice assistant that needs no API key.

Say "Hey Claude, what's the tallest mountain in Canada?" in one breath, or say
"Hey Claude", wait for the beep, then ask.

  python hey_claude.py                    answers with Claude, through Claude Code
  python hey_claude.py --local llama3.2   answers with a local Ollama model
  python hey_claude.py --alexa            talk through an Amazon Echo instead
  python hey_claude.py --text             type instead of talking (for testing)
  python hey_claude.py --devices          list microphones

After "Hey Claude" you can also say "new chat" or "goodbye".

Speech is recognised on this computer. Audio is never saved or uploaded; only
the text of a question that follows "Hey Claude" goes to Claude. The natural voice
is made by Microsoft's online service, so the text of each answer goes there; use
--voice windows to keep that on this computer. With --alexa, Amazon hears the
question and speaks the answer.
"""
import argparse
import base64
import collections
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

RATE = 16000
BLOCK = 480                # samples per block: 30 ms
END_SILENCE = 0.9          # seconds of quiet that end a sentence
MAX_SECONDS = 25           # longest sentence
MIN_SPEECH = 0.25          # ignore clicks shorter than this
QUESTION_WAIT = 8          # seconds to wait for a question after the beep
ANSWER_TIMEOUT = 180
CLAUDE_MODEL = "claude-sonnet-5-6"
VOICE = "en-US-AndrewMultilingualNeural"

STYLE = (
    "You are a voice assistant and your reply is read out loud. "
    "Answer in one to three short plain sentences unless asked for more. "
    "Use no markdown, lists, code blocks, links or emoji. "
    "The question came from speech recognition, so allow for misheard words."
)

# Speech recognition often writes "Claude" as one of these.
WAKE = re.compile(
    r"\b(?:hey|hay)\W+(?:claude|claud|clawed|clod|cloud|clyde|klaud|klaus)\b\W*",
    re.IGNORECASE,
)


def after_wake(text):
    """Return what follows "Hey Claude", or None if it wasn't said near the start."""
    match = WAKE.search(text)
    if not match or match.start() > 25:
        return None
    return text[match.end():].strip()


class Segmenter:
    """Splits a stream of audio blocks into sentences, by loudness."""

    def __init__(self, sensitivity=3.0):
        self.sensitivity = sensitivity
        self.floor = 0.003
        self.reset()

    def reset(self):
        self.before = collections.deque(maxlen=12)   # keeps the first syllable
        self.blocks = []
        self.quiet = 0
        self.loud = 0

    @property
    def talking(self):
        return bool(self.blocks)

    def feed(self, block):
        """Add a block of float32 samples. Return a whole sentence when one ends."""
        import numpy as np

        level = float(np.sqrt(np.mean(block * block)))
        # Follow the room's background noise: down at once, up slowly.
        self.floor = max(0.0005, min(level, self.floor * 1.002))
        is_loud = level > max(0.004, self.floor * self.sensitivity)

        if not self.blocks:
            self.before.append(block)
            if is_loud:
                self.blocks = list(self.before)
                self.loud, self.quiet = 1, 0
            return None

        self.blocks.append(block)
        if is_loud:
            self.loud += 1
            self.quiet = 0
        else:
            self.quiet += 1

        seconds = BLOCK / RATE
        if (self.quiet * seconds < END_SILENCE
                and len(self.blocks) * seconds < MAX_SECONDS):
            return None
        audio = np.concatenate(self.blocks)
        long_enough = self.loud * seconds >= MIN_SPEECH
        self.reset()
        return audio if long_enough else None


class Ears:
    def __init__(self, model, device, sensitivity):
        import sounddevice
        from faster_whisper import WhisperModel

        print(f"Loading speech recognition ({model}). The first run downloads it...")
        self.model = WhisperModel(model, device="cpu", compute_type="int8")
        self.english = model.endswith(".en")
        self.segmenter = Segmenter(sensitivity)
        self.blocks = queue.Queue()
        self.muted = False
        self.stream = sounddevice.InputStream(
            samplerate=RATE, blocksize=BLOCK, channels=1, dtype="float32",
            device=device, callback=self._on_audio)
        self.stream.start()

    def _on_audio(self, data, frames, when, status):
        if not self.muted:
            self.blocks.put(data[:, 0].copy())

    def mute(self):
        self.muted = True

    def unmute(self):
        """Listen again, dropping anything heard meanwhile (such as our own voice)."""
        time.sleep(0.3)
        while not self.blocks.empty():
            self.blocks.get_nowait()
        self.segmenter.reset()
        self.muted = False

    def listen(self, wait=None):
        """Return the next sentence as text, or None if nobody starts within `wait`."""
        deadline = time.monotonic() + wait if wait else None
        while True:
            if deadline and not self.segmenter.talking and time.monotonic() > deadline:
                return None
            try:
                block = self.blocks.get(timeout=0.5)
            except queue.Empty:
                continue
            audio = self.segmenter.feed(block)
            if audio is not None:
                text = self.transcribe(audio)
                if text:
                    return text

    def transcribe(self, audio):
        segments, _ = self.model.transcribe(
            audio, language="en" if self.english else None, beam_size=1,
            vad_filter=True, condition_on_previous_text=False)
        return " ".join(s.text.strip() for s in segments).strip()


class ClaudeBrain:
    """Asks Claude through Claude Code, signed in with a Claude plan."""

    def __init__(self, model=None):
        self.exe = shutil.which("claude")
        if not self.exe:
            sys.exit(
                "Claude Code isn't installed. In PowerShell, run:\n"
                "  irm https://claude.ai/install.ps1 | iex\n"
                "Open a new window, run `claude` once to sign in, then try again.\n"
                "Or use a local model: python hey_claude.py --local llama3.2")
        self.model = model
        self.session = None
        # An empty folder, so no project's files, hooks or servers get loaded.
        self.folder = Path.home() / ".hey_claude"
        self.folder.mkdir(exist_ok=True)
        # With a key set, Claude Code could bill the API instead of your plan.
        self.env = {k: v for k, v in os.environ.items()
                    if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}

    def reset(self):
        self.session = None

    def command(self):
        # Web search is the only tool: it can't touch files or run commands.
        args = [self.exe, "-p", "--output-format", "json",
                "--system-prompt", STYLE,
                "--tools", "WebSearch", "--allowedTools", "WebSearch",
                "--strict-mcp-config"]
        if self.model:
            args += ["--model", self.model]
        if self.session:
            args += ["--resume", self.session]
        return args

    def ask(self, question):
        # The question goes in by stdin, never on the command line.
        done = subprocess.run(
            self.command(), input=question, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=ANSWER_TIMEOUT,
            cwd=self.folder, env=self.env)
        try:
            reply = json.loads(done.stdout)
        except ValueError:
            reply = None
        if not isinstance(reply, dict):
            raise RuntimeError((done.stderr or done.stdout).strip() or "no answer")
        if reply.get("is_error") or not reply.get("result"):
            self.session = None
            raise RuntimeError(str(reply.get("result") or reply.get("subtype")))
        self.session = reply.get("session_id")
        return reply["result"].strip()


class LocalBrain:
    """Asks a model that Ollama runs on this computer."""

    def __init__(self, model):
        self.model = model
        self.reset()

    def reset(self):
        self.messages = [{"role": "system", "content": STYLE}]

    def ask(self, question):
        messages = self.messages + [{"role": "user", "content": question}]
        request = urllib.request.Request(
            "http://127.0.0.1:11434/api/chat",
            json.dumps({"model": self.model, "messages": messages,
                        "stream": False}).encode(),
            {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=ANSWER_TIMEOUT) as response:
                answer = json.load(response)["message"]["content"].strip()
        except urllib.error.HTTPError as error:
            raise RuntimeError(error.read().decode(errors="replace")) from error
        except urllib.error.URLError as error:
            raise RuntimeError(f"can't reach Ollama. Is it running? ({error.reason})")
        self.messages = messages + [{"role": "assistant", "content": answer}]
        return answer


def speak_natural(text, voice):
    """Read text aloud with one of Microsoft's natural online voices."""
    import io

    import av
    import edge_tts
    import numpy as np
    import sounddevice

    mp3 = b"".join(part["data"] for part in edge_tts.Communicate(text, voice).stream_sync()
                   if part["type"] == "audio")
    sounddevice.play(decode(mp3, av, io, np), 24000, blocking=True)


def decode(mp3, av, io, np):
    """Turn MP3 bytes into 24 kHz mono samples."""
    resampler = av.AudioResampler(format="s16", layout="mono", rate=24000)
    pieces = []
    with av.open(io.BytesIO(mp3)) as sound:
        for frame in sound.decode(audio=0):
            pieces += [f.to_ndarray()[0] for f in resampler.resample(frame)]
    pieces += [f.to_ndarray()[0] for f in resampler.resample(None)]
    return np.concatenate(pieces)


def make_speaker(voice):
    """Return a function that speaks, using the built-in voice if the other fails."""
    def say(text):
        text = re.sub(r"[*_`#]", "", text)
        if voice != "windows":
            try:
                return speak_natural(text, voice)
            except ImportError:
                print("[for the natural voice, run: pip install edge-tts]")
            except Exception as error:
                print(f"[natural voice failed, using the built-in one: {error}]")
        speak(text)
    return say


def speak(text):
    """Read text aloud with the computer's own voice."""
    if sys.platform == "win32":
        # Base64 keeps accents and symbols intact whatever the console's encoding.
        script = (
            "Add-Type -AssemblyName System.Speech;"
            "$b=[Convert]::FromBase64String([Console]::In.ReadToEnd().Trim());"
            "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer;"
            "$s.Rate=1;"
            "$s.Speak([Text.Encoding]::UTF8.GetString($b))")
        command = ["powershell", "-NoProfile", "-Command", script]
        data = base64.b64encode(text.encode("utf-8"))
    elif sys.platform == "darwin":
        command, data = ["say"], text.encode()
    else:
        command, data = ["espeak", "--stdin"], text.encode()
    try:
        subprocess.run(command, input=data, check=True,
                       stdout=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError) as error:
        print(f"[couldn't speak: {error}]")


def beep():
    if sys.platform == "win32":
        import winsound
        winsound.Beep(880, 150)
    else:
        print("\a", end="", flush=True)


def handle(question, brain, say):
    """Act on one question. Return False when it's time to quit."""
    print(f"You:    {question}")
    plain = re.sub(r"[^a-z ]", "", question.lower()).strip()
    if plain in ("goodbye", "good bye", "bye"):
        say("Later.")
        return False
    if plain in ("new chat", "start a new chat"):
        brain.reset()
        say("Okay, fresh start.")
        return True
    try:
        answer = brain.ask(question)
    except subprocess.TimeoutExpired:
        print("[error] no answer in time")
        say("Sorry, that took too long.")
    except RuntimeError as error:
        print(f"[error] {error}")
        say("Sorry, something went wrong. The details are on the screen.")
    else:
        print(f"Answer: {answer}\n")
        say(answer)
    return True


def run_text(brain):
    print("Type a question, or goodbye to quit.")
    while True:
        try:
            question = input("> ").strip()
        except EOFError:
            return
        if question and not handle(question, brain, lambda text: None):
            return


def run_voice(brain, ears, say, ding=beep):
    print('Ready. Say "Hey Claude". Ctrl+C quits.\n')
    while True:
        question = after_wake(ears.listen())
        if question is None:
            continue           # not for us: forgotten, not printed or sent
        if not question:
            ears.mute()
            ding()
            ears.unmute()
            question = ears.listen(wait=QUESTION_WAIT)
            if not question:
                continue
        ears.mute()
        keep_going = handle(question, brain, say)
        ears.unmute()
        if not keep_going:
            return


def main():
    parser = argparse.ArgumentParser(description="Hands-free voice assistant.")
    parser.add_argument("--local", metavar="MODEL", help="use this Ollama model")
    parser.add_argument("--model", default=CLAUDE_MODEL,
                        help=f"Claude model (default {CLAUDE_MODEL})")
    parser.add_argument("--voice", default=VOICE,
                        help=f"voice name (default {VOICE}), or windows for the "
                             "built-in one. `edge-tts --list-voices` lists them")
    parser.add_argument("--alexa", action="store_true", help="talk through an Echo")
    parser.add_argument("--alexa-voice", default="Matthew",
                        help="Matthew (default), Joanna, or alexa for its own voice")
    parser.add_argument("--whisper", default="base.en",
                        help="speech model: tiny.en, base.en (default), small.en, "
                             "or base for other languages")
    parser.add_argument("--mic", type=int, help="microphone number from --devices")
    parser.add_argument("--sensitivity", type=float, default=3.0,
                        help="lower hears quieter speech (default 3)")
    parser.add_argument("--text", action="store_true", help="type instead of talking")
    parser.add_argument("--devices", action="store_true", help="list microphones")
    args = parser.parse_args()

    if args.devices:
        import sounddevice
        print(sounddevice.query_devices())
        return
    brain = LocalBrain(args.local) if args.local else ClaudeBrain(args.model)
    try:
        if args.text:
            run_text(brain)
        elif args.alexa:
            import alexa_bridge
            alexa_bridge.run(brain, args.alexa_voice)
        else:
            run_voice(brain, Ears(args.whisper, args.mic, args.sensitivity),
                      make_speaker(args.voice))
    except KeyboardInterrupt:
        print("\nBye.")


if __name__ == "__main__":
    main()
