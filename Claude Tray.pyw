"""Hey Claude in the system tray (the little ^ arrow at the bottom right of Windows).

Click the icon to switch listening on or off:
  grey   = off, the mic is not listening
  green  = on, listening
  orange = thinking or speaking
While on, everything you say goes to Claude, with no "Hey Claude" needed.
Right-click for the menu: turn on the wake word, or quit.
Problems are written to ~/.hey_claude/tray.log.
"""
import sys
import threading
import traceback
from pathlib import Path

HOME = Path.home() / ".hey_claude"
HOME.mkdir(exist_ok=True)
if sys.stdout is None or sys.stderr is None:      # no console under pythonw
    log = open(HOME / "tray.log", "a", encoding="utf-8", buffering=1)
    sys.stdout = sys.stderr = log

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hey_claude as h  # noqa: E402

GREY, GREEN, ORANGE = (130, 130, 130), (46, 160, 67), (230, 140, 20)


class Assistant:
    def __init__(self, on_state):
        self.on_state = on_state          # called with "off" | "on" | "busy"
        self.active = False
        self.need_wake = False
        self.quit = False
        self.ears = self.brain = self.voice = None

    def load(self):
        self.brain = h.ClaudeBrain(h.CLAUDE_MODEL)
        self.ears = h.Ears("base.en", None, 3.0)
        self.ears.mute()
        self.voice = h.Voice("windows", debug=True)   # instant; the menu can switch to the natural one
        self.on_state("off")

    def toggle(self):
        if self.ears is None:
            return                         # still loading
        self.active = not self.active
        if self.active:
            self.ears.unmute()
            h.beep()
        else:
            self.ears.mute()
        self.on_state("on" if self.active else "off")

    def loop(self):
        while not self.quit:
            if not self.active:
                threading.Event().wait(0.2)
                continue
            text = self.ears.listen(wait=1)
            if not self.active or not text:
                continue
            question = h.after_wake(text) if self.need_wake else text
            if not question:
                continue
            heard = self.ears.took
            self.on_state("busy")
            self.ears.mute()
            try:
                keep_going = h.handle(question, self.brain, self.voice, heard)
            except Exception:
                traceback.print_exc()
                keep_going = True
            if not keep_going:
                self.active = False
            elif self.active:
                self.ears.unmute()
            self.on_state("on" if self.active else "off")


def picture(color):
    from PIL import Image, ImageDraw
    image = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.ellipse((6, 6, 58, 58), fill=color)
    draw.rounded_rectangle((26, 16, 38, 38), 6, fill="white")      # microphone
    draw.arc((20, 24, 44, 46), 0, 180, fill="white", width=3)
    draw.line((32, 46, 32, 52), fill="white", width=3)
    return image


def main():
    import pystray

    titles = {"off": "Hey Claude: off (click to turn on)",
              "on": "Hey Claude: listening (click to turn off)",
              "busy": "Hey Claude: thinking"}
    colors = {"off": GREY, "on": GREEN, "busy": ORANGE}
    images = {k: picture(v) for k, v in colors.items()}
    icon = pystray.Icon("hey_claude", images["busy"], "Hey Claude: loading...")

    def on_state(state):
        icon.icon = images[state]
        icon.title = titles[state]

    assistant = Assistant(on_state)

    def toggle(icon, item):
        assistant.toggle()

    def wake(icon, item):
        assistant.need_wake = not assistant.need_wake

    def natural(icon, item):
        v = assistant.voice
        v.failures = 0
        v.voice = "windows" if v.voice != "windows" else h.VOICE

    def quit_(icon, item):
        assistant.quit = True
        icon.stop()

    icon.menu = pystray.Menu(
        pystray.MenuItem("Turn on / off", toggle, default=True),
        pystray.MenuItem('Need "Hey Claude" first', wake,
                         checked=lambda item: assistant.need_wake),
        pystray.MenuItem("Natural voice (sounds better, slower)", natural,
                         checked=lambda item: bool(assistant.voice)
                         and assistant.voice.voice != "windows"),
        pystray.MenuItem("Quit", quit_))

    def start(icon):
        icon.visible = True
        try:
            assistant.load()
            assistant.loop()
        except Exception:
            traceback.print_exc()
            icon.title = "Hey Claude: error, see ~/.hey_claude/tray.log"

    icon.run(start)


if __name__ == "__main__":
    main()
