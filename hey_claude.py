"""Hey Claude: a hands-free voice assistant that needs no API key.

Say "Hey Claude, what's the tallest mountain in Canada?" in one breath, or say
"Hey Claude", wait for the beep, then ask.

  python hey_claude.py                    answers with Claude, through Claude Code
  python hey_claude.py --debug            also shows everything it hears, to find problems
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
import atexit
import base64
import collections
import datetime
import io
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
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
VOICE = "en-US-AndrewNeural"
VOICE_RATE = 24000
LEAD_SILENCE = 0.5         # Bluetooth speakers clip the start of a sound after a rest
IDLE = 3.0                 # seconds of quiet that count as a rest
# Helps the speech recogniser spell the name right.
HINT = "Claude is an AI assistant made by Anthropic."

STYLE = (
    "You are a voice assistant and your reply is read out loud. "
    "Answer in one to three short plain sentences unless asked for more. "
    "Use no markdown, lists, code blocks, links or emoji. "
    "The question came from speech recognition, so allow for misheard words."
)

# Speech recognition often writes "Claude" as one of these.
WAKE = re.compile(
    r"\b(?:hey|hay|hei)\W+(?:claude|claud|clawed|clawd|clod|klod|cloud|cloyd|clowd"
    r"|clyde|klaud|klaus)\b\W*",
    re.IGNORECASE,
)
SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")


def clock():
    """Tell Claude the date and time, which it can't know by itself."""
    now = datetime.datetime.now().astimezone()
    return now.strftime("[Right now it is %A %d %B %Y, %I:%M %p, %Z. "
                        "Use this for any question about the time or date.]")


def after_wake(text):
    """Return what follows "Hey Claude", or None if it wasn't said near the start."""
    match = WAKE.search(text)
    if not match or match.start() > 25:
        return None
    return text[match.end():].strip()


def sentences(chunks):
    """Group streamed text into whole sentences, so speech can start early."""
    buffer = pending = ""
    for chunk in chunks:
        buffer += chunk
        parts = SENTENCE_END.split(buffer)
        buffer = parts.pop()
        for part in parts:
            pending = f"{pending} {part}".strip()
            if len(pending) >= 6:       # "Dr." or "No." alone sounds odd
                yield pending
                pending = ""
    rest = f"{pending} {buffer}".strip()
    if rest:
        yield rest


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
    def __init__(self, model, device, sensitivity, debug=False):
        import sounddevice
        from faster_whisper import WhisperModel

        print(f"Loading speech recognition ({model}). The first run downloads it...")
        self.model = WhisperModel(model, device="cpu", compute_type="int8")
        self.english = model.endswith(".en")
        self.debug = debug
        self.took = 0.0          # seconds the last sentence took to understand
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
        started = time.monotonic()
        segments, _ = self.model.transcribe(
            audio, language="en" if self.english else None, beam_size=1,
            vad_filter=True, condition_on_previous_text=False,
            initial_prompt=HINT)
        text = " ".join(s.text.strip() for s in segments).strip()
        self.took = time.monotonic() - started
        if self.debug:
            print(f"[heard, in {self.took:.1f}s] {text or '(nothing)'}")
        return text


class ClaudeBrain:
    """Asks Claude through Claude Code, signed in with a Claude plan.

    One Claude Code stays running between questions, so only the first one pays
    for starting it up, and answers arrive a piece at a time."""

    def __init__(self, model=None):
        self.exe = shutil.which("claude")
        if not self.exe:
            sys.exit(
                "Claude Code isn't installed. In PowerShell, run:\n"
                "  irm https://claude.ai/install.ps1 | iex\n"
                "Open a new window, run `claude` once to sign in, then try again.\n"
                "Or use a local model: python hey_claude.py --local llama3.2")
        self.model = model
        # An empty folder, so no project's files, hooks or servers get loaded.
        self.folder = Path.home() / ".hey_claude"
        self.folder.mkdir(exist_ok=True)
        # With a key set, Claude Code could bill the API instead of your plan.
        self.env = {k: v for k, v in os.environ.items()
                    if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
        self.lock = threading.Lock()
        self.proc = None
        self.lines = None
        atexit.register(self.stop)
        try:
            self.start()           # warm up while the speech model loads
        except OSError as error:
            sys.exit(f"Couldn't start Claude Code: {error}")

    def start(self):
        # Web search is the only tool: it can't touch files or run commands.
        args = [self.exe, "-p", "--input-format", "stream-json",
                "--output-format", "stream-json", "--verbose",
                "--include-partial-messages", "--system-prompt", STYLE,
                "--tools", "WebSearch", "--allowedTools", "WebSearch",
                "--strict-mcp-config", "--disable-slash-commands"]
        if self.model:
            args += ["--model", self.model]
        with open(self.folder / "claude.log", "wb") as log:
            self.proc = subprocess.Popen(
                args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
                cwd=self.folder, env=self.env)
        self.lines = queue.Queue()
        threading.Thread(target=self._read, args=(self.proc, self.lines),
                         daemon=True).start()

    @staticmethod
    def _read(proc, lines):
        for line in proc.stdout:
            lines.put(line)
        lines.put(None)            # the process has ended

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def stop(self):
        proc, self.proc = self.proc, None
        if proc and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    proc.kill()
                except OSError:
                    pass

    def reset(self):
        with self.lock:
            self.stop()
            self.start()

    def log_tail(self):
        try:
            return (self.folder / "claude.log").read_text(errors="replace")[-400:].strip()
        except OSError:
            return ""

    def send(self, question):
        message = json.dumps({"type": "user", "message": {
            "role": "user", "content": f"{clock()}\n\n{question}"}})
        self.proc.stdin.write(message + "\n")
        self.proc.stdin.flush()

    def stream(self, question):
        """Yield the answer in pieces as Claude writes it."""
        with self.lock:
            while not self.lines.empty():      # leftovers from an earlier turn
                self.lines.get_nowait()
            if not self.alive():
                self.start()
            try:
                self.send(question)
            except OSError:                    # it died just now: start over once
                self.stop()
                self.start()
                self.send(question)
            deadline = time.monotonic() + ANSWER_TIMEOUT
            got_text = False
            while True:
                try:
                    line = self.lines.get(timeout=max(0.1, deadline - time.monotonic()))
                except queue.Empty:
                    self.stop()
                    raise RuntimeError("no answer in time")
                if line is None:
                    self.stop()
                    raise RuntimeError(self.log_tail() or "Claude Code stopped")
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                kind = event.get("type")
                if kind == "stream_event":
                    inner = event.get("event") or {}
                    delta = inner.get("delta") or {}
                    if delta.get("type") == "text_delta":
                        got_text = True
                        yield delta.get("text", "")
                    elif (inner.get("type") == "content_block_start" and got_text
                          and (inner.get("content_block") or {}).get("type") == "text"):
                        yield "\n"             # a new message, after a web search
                elif kind == "result":
                    if event.get("is_error"):
                        self.stop()
                        raise RuntimeError(str(event.get("result") or event.get("subtype")))
                    if not got_text and event.get("result"):
                        yield event["result"]
                    return

    def ask(self, question):
        answer = "".join(self.stream(question)).strip()
        if not answer:
            raise RuntimeError("no answer")
        return answer


class LocalBrain:
    """Asks a model that Ollama runs on this computer."""

    def __init__(self, model):
        self.model = model
        self.reset()

    def reset(self):
        self.messages = [{"role": "system", "content": STYLE}]

    def ask(self, question):
        messages = self.messages + [
            {"role": "user", "content": f"{clock()}\n\n{question}"}]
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

    def stream(self, question):
        yield self.ask(question)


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


def decode(mp3, av, io, np):
    """Turn MP3 bytes into 24 kHz mono samples."""
    resampler = av.AudioResampler(format="s16", layout="mono", rate=VOICE_RATE)
    pieces = []
    with av.open(io.BytesIO(mp3)) as sound:
        for frame in sound.decode(audio=0):
            pieces += [f.to_ndarray()[0] for f in resampler.resample(frame)]
    pieces += [f.to_ndarray()[0] for f in resampler.resample(None)]
    return np.concatenate(pieces)


def synthesize(text, voice):
    """Make speech with one of Microsoft's natural online voices."""
    import av
    import edge_tts
    import numpy as np

    mp3 = b"".join(part["data"] for part in edge_tts.Communicate(text, voice).stream_sync()
                   if part["type"] == "audio")
    return decode(mp3, av, io, np)


def synth_stream(text, voice):
    """Yield speech from Microsoft's natural voice as it arrives, in small pieces."""
    import av
    import edge_tts

    codec = av.CodecContext.create("mp3", "r")
    resampler = av.AudioResampler(format="s16", layout="mono", rate=VOICE_RATE)

    def pieces(frames):
        for frame in frames:
            for out in resampler.resample(frame):
                yield out.to_ndarray()[0]

    def decoded(packet):
        try:
            return list(codec.decode(packet))
        except av.error.InvalidDataError:     # a tag or header, not sound: skip it
            return []

    for part in edge_tts.Communicate(text, voice).stream_sync():
        if part["type"] != "audio":
            continue
        for packet in codec.parse(part["data"]):
            yield from pieces(decoded(packet))
    for packet in codec.parse(None):
        yield from pieces(decoded(packet))
    yield from pieces(decoded(None))
    yield from pieces([None])


class Voice:
    """Speaks sentences in order, starting each as soon as its first audio arrives
    and fetching the next sentence while the current one plays."""

    PREBUFFER = 0.3        # seconds of audio to hold back, so network jitter doesn't crackle

    def __init__(self, voice, debug=False):
        self.voice = voice
        self.debug = debug
        self.failures = 0
        self.last_end = 0.0
        self.text = queue.Queue()
        self.audio = queue.Queue(maxsize=2)
        for work in (self._prepare, self._play):
            threading.Thread(target=work, daemon=True).start()

    def say(self, text):
        text = re.sub(r"[*_`#]", "", text).strip()
        if text:
            self.text.put(text)

    def wait(self):
        """Return once everything said so far has been spoken."""
        self.text.join()
        self.audio.join()

    def _prepare(self):
        while True:
            text = self.text.get()
            if self.voice == "windows" or self.failures >= 2:
                self.audio.put(text)
            else:
                chunks = queue.Queue()
                self.audio.put(chunks)           # playback starts on the first chunk
                started = time.monotonic()
                count = 0
                try:
                    for piece in synth_stream(text, self.voice):
                        if count == 0 and self.debug:
                            print(f"[voice: first audio after {time.monotonic() - started:.1f}s]")
                        count += len(piece)
                        chunks.put(piece)
                    self.failures = 0
                except ImportError:
                    self.failures = 99
                    print("[for the natural voice, run: pip install edge-tts]")
                except Exception as error:
                    self.failures += 1
                    print(f"[natural voice failed, using the built-in one: {error}]")
                if count == 0:
                    if self.failures == 0:
                        self.failures = 1        # an empty answer counts as a failure too
                    chunks.put(text)             # nothing arrived: say it the old way
                chunks.put(None)
            self.text.task_done()

    def _play(self):
        import numpy as np

        while True:
            item = self.audio.get()
            try:
                if isinstance(item, str):
                    speak(item)
                else:
                    self._play_stream(item, np)
            except Exception as error:
                print(f"[couldn't speak: {error}]")
            finally:
                self.last_end = time.monotonic()
                self.audio.task_done()

    def _play_stream(self, chunks, np):
        import sounddevice

        held, size, output = [], 0, None
        if time.monotonic() - self.last_end > IDLE:
            held.append(np.zeros(int(LEAD_SILENCE * VOICE_RATE), dtype=np.int16))
        try:
            while True:
                piece = chunks.get()
                if isinstance(piece, str):       # fallback to the built-in voice
                    speak(piece)
                    continue
                if piece is not None:
                    held.append(piece)
                    size += len(piece)
                if output is None and (piece is None or size >= self.PREBUFFER * VOICE_RATE):
                    output = sounddevice.OutputStream(
                        samplerate=VOICE_RATE, channels=1, dtype="int16")
                    output.start()
                if output is not None:
                    for part in held:
                        output.write(part.reshape(-1, 1))
                    held = []
                if piece is None:
                    break
        finally:
            if output is not None:
                output.stop()
                output.close()


class NoVoice:
    def say(self, text):
        pass

    def wait(self):
        pass


def beep():
    if sys.platform == "win32":
        import winsound
        winsound.Beep(880, 150)
    else:
        print("\a", end="", flush=True)


def handle(question, brain, voice, heard=None):
    """Act on one question. Return False when it's time to quit."""
    print(f"You:    {question}")
    plain = re.sub(r"[^a-z ]", "", question.lower()).strip()
    if plain in ("goodbye", "good bye", "bye"):
        voice.say("Later.")
        voice.wait()
        return False
    if plain in ("new chat", "start a new chat"):
        brain.reset()
        voice.say("Okay, fresh start.")
        voice.wait()
        return True

    start = time.monotonic()
    first = None
    spoken = []
    try:
        for sentence in sentences(brain.stream(question)):
            if first is None:
                first = time.monotonic() - start
            spoken.append(sentence)
            voice.say(sentence)
    except (RuntimeError, OSError) as error:
        print(f"[error] {error}")
        voice.say("Sorry, something went wrong. The details are on the screen.")
    else:
        if not spoken:
            voice.say("I didn't get an answer.")
    if spoken:
        print(f"Answer: {' '.join(spoken)}")
    voice.wait()

    times = []
    if heard is not None:
        times.append(f"understood you in {heard:.1f}s")
    if first is not None:
        times.append(f"Claude's first sentence after {first:.1f}s")
    times.append(f"finished speaking after {time.monotonic() - start:.1f}s")
    print(f"[{' · '.join(times)}]\n")
    return True


def run_text(brain):
    print("Type a question, or goodbye to quit.")
    voice = NoVoice()
    while True:
        try:
            question = input("> ").strip()
        except EOFError:
            return
        if question and not handle(question, brain, voice):
            return


def run_voice(brain, ears, voice, ding=beep):
    print('Ready. Say "Hey Claude". Ctrl+C quits.\n')
    while True:
        question = after_wake(ears.listen())
        if question is None:
            continue           # not for us: forgotten, not sent anywhere
        heard = ears.took
        if not question:
            ears.mute()
            ding()
            ears.unmute()
            question = ears.listen(wait=QUESTION_WAIT)
            if not question:
                continue
            heard = ears.took
        ears.mute()
        keep_going = handle(question, brain, voice, heard)
        ears.unmute()
        if not keep_going:
            return


def main():
    parser = argparse.ArgumentParser(description="Hands-free voice assistant.")
    parser.add_argument("--local", metavar="MODEL", help="use this Ollama model")
    parser.add_argument("--model", default=CLAUDE_MODEL,
                        help=f"Claude model (default {CLAUDE_MODEL}); haiku is faster")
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
    parser.add_argument("--debug", action="store_true",
                        help="show everything it hears, even without Hey Claude")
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
            ears = Ears(args.whisper, args.mic, args.sensitivity, args.debug)
            run_voice(brain, ears, Voice(args.voice, args.debug))
    except KeyboardInterrupt:
        print("\nBye.")


if __name__ == "__main__":
    main()
