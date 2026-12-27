"""Lets an Amazon Echo talk to hey_claude.py through a private Alexa skill.

You don't run this file. Run:  python hey_claude.py --alexa
"""
import concurrent.futures
import datetime
import json
import re
import secrets
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from xml.sax.saxutils import escape

PORT = 8765
# Alexa gives up on a skill after 8 seconds, so say "still thinking" before that.
PATIENCE = 6.0
SETTINGS = Path.home() / ".hey_claude" / "alexa.json"

# Alexa only passes on free speech that follows a fixed word, and drops that word.
# So each starter is its own intent, and the word is put back here.
STARTERS = [
    "what", "what's", "who", "who's", "when", "where", "where's", "why", "how",
    "how's", "which", "is", "are", "am", "was", "were", "do", "does", "did", "can",
    "could", "should", "would", "will", "if", "tell me", "give me", "explain",
    "write", "help me", "i", "i'm", "let's", "make", "find", "search for", "say",
]


def intent_name(starter):
    return "Ask_" + re.sub(r"[^a-z]", "_", starter)


PREFIX = {intent_name(s): s for s in STARTERS}


def interaction_model():
    """The JSON to paste into the Alexa developer console."""
    slot = {"name": "question", "type": "AMAZON.SearchQuery"}
    intents = [{"name": f"AMAZON.{n}Intent", "samples": []}
               for n in ("Cancel", "Help", "Stop", "NavigateHome", "Fallback")]
    intents.append({"name": "GoOn", "samples": [
        "go on", "continue", "keep going", "go ahead", "are you done", "ready"]})
    intents.append({"name": "NewChat", "samples": ["new chat", "start a new chat"]})
    intents.append({"name": "Ask", "slots": [slot],
                    "samples": ["question {question}", "my question is {question}"]})
    intents += [{"name": name, "slots": [slot], "samples": [f"{starter} {{question}}"]}
                for name, starter in PREFIX.items()]
    prompt = "Elicit.Slot.question"
    return {"interactionModel": {
        "languageModel": {"invocationName": "hey claude", "intents": intents,
                          "types": []},
        "dialog": {"delegationStrategy": "SKILL_RESPONSE", "intents": [{
            "name": "Ask", "confirmationRequired": False, "prompts": {},
            "slots": [{**slot, "confirmationRequired": False,
                       "elicitationRequired": True,
                       "prompts": {"elicitation": prompt}}]}]},
        "prompts": [{"id": prompt, "variations": [
            {"type": "PlainText", "value": "What do you want to know?"}]}]}}


class Skill:
    """Turns Alexa requests into questions for the brain, and answers into speech."""

    def __init__(self, brain, voice="Matthew"):
        self.brain = brain
        self.voice = voice
        self.worker = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self.pending = None
        SETTINGS.parent.mkdir(exist_ok=True)
        try:
            self.settings = json.loads(SETTINGS.read_text())
        except (OSError, ValueError):
            self.settings = {}
        if "path" not in self.settings:
            self.settings["path"] = secrets.token_urlsafe(24)
            self.save()

    def save(self):
        SETTINGS.write_text(json.dumps(self.settings))

    def allowed(self, body):
        """Only this skill, and only fresh requests. The first skill seen is kept."""
        try:
            skill = body["context"]["System"]["application"]["applicationId"]
            sent = datetime.datetime.fromisoformat(
                body["request"]["timestamp"].replace("Z", "+00:00"))
            now = datetime.datetime.now(datetime.timezone.utc)
            age = abs((now - sent).total_seconds())
        except (KeyError, TypeError, ValueError, AttributeError):
            return False
        if age > 150:
            print(f"[alexa] refused: request is {age:.0f}s off. Is the PC clock right?")
            return False
        if "skill" not in self.settings:
            self.settings["skill"] = skill
            self.save()
            print(f"[alexa] linked to your skill {skill}")
        if skill != self.settings["skill"]:
            print(f"[alexa] refused a different skill. If you remade it, delete {SETTINGS}")
            return False
        return True

    def reply(self, text, locale, listen=True, elicit=True):
        speech = escape(re.sub(r"[*_`#]", "", text)[:6000])
        if self.voice != "alexa":
            if locale == "en-US" and self.voice in ("Matthew", "Joanna"):
                speech = ('<amazon:domain name="conversational">'
                          f"{speech}</amazon:domain>")
            speech = f'<voice name="{self.voice}">{speech}</voice>'
        response = {"outputSpeech": {"type": "SSML", "ssml": f"<speak>{speech}</speak>"},
                    "shouldEndSession": not listen}
        if listen and elicit:
            # Take whatever is said next as the question.
            response["directives"] = [{
                "type": "Dialog.ElicitSlot", "slotToElicit": "question",
                "updatedIntent": {"name": "Ask", "confirmationStatus": "NONE", "slots": {
                    "question": {"name": "question", "confirmationStatus": "NONE"}}}}]
        return {"version": "1.0", "response": response}

    def wait(self, locale):
        try:
            answer = self.pending.result(timeout=PATIENCE)
        except concurrent.futures.TimeoutError:
            return self.reply("Still thinking. Say, go on.", locale, elicit=False)
        except Exception as error:
            self.pending = None
            print(f"[error] {error}")
            return self.reply("Sorry, something went wrong. The details are on your "
                              "computer's screen.", locale, listen=False)
        self.pending = None
        print(f"Answer: {answer}\n")
        return self.reply(answer, locale)

    def handle(self, body):
        request = body["request"]
        locale = request.get("locale", "en-US")
        kind = request["type"]
        if kind == "SessionEndedRequest":
            if request.get("error"):
                print(f"[alexa] {request['error']}")
            return {"version": "1.0", "response": {}}
        if kind == "LaunchRequest":
            if self.pending and self.pending.done():
                return self.wait(locale)      # finished after the last chat closed
            return self.reply("Hey, what's up?", locale)
        if kind != "IntentRequest":
            return {"version": "1.0", "response": {}}

        intent = request["intent"]
        name = intent["name"]
        if name in ("AMAZON.StopIntent", "AMAZON.CancelIntent",
                    "AMAZON.NavigateHomeIntent"):
            return self.reply("Later.", locale, listen=False)
        if name == "AMAZON.HelpIntent":
            return self.reply("Ask me anything. Say new chat to start over, "
                              "or stop to finish.", locale)
        slot = (intent.get("slots") or {}).get("question") or {}
        question = f"{PREFIX.get(name, '')} {slot.get('value') or ''}".strip()
        plain = question.lower()
        if self.pending and (name == "GoOn" or not self.pending.done()
                             or plain in ("go on", "continue", "keep going")):
            return self.wait(locale)
        if name == "NewChat" or plain == "new chat":
            self.brain.reset()
            return self.reply("Okay, fresh start. What's up?", locale)
        if plain in ("stop", "goodbye", "bye", "nothing", "no thanks"):
            return self.reply("Later.", locale, listen=False)
        if not slot.get("value"):
            return self.reply("I didn't catch that. Say it again?", locale)
        print(f"You:    {question}")
        self.pending = self.worker.submit(self.brain.ask, question)
        return self.wait(locale)


def make_server(skill, port=PORT):
    class Handler(BaseHTTPRequestHandler):
        lock = threading.Lock()

        def do_POST(self):
            size = int(self.headers.get("Content-Length") or 0)
            known = secrets.compare_digest(
                self.path.encode(), ("/" + skill.settings["path"]).encode())
            if not known or not 0 < size < 200_000:
                return self.send_error(404)
            try:
                body = json.loads(self.rfile.read(size))
            except ValueError:
                return self.send_error(400)
            if not isinstance(body, dict) or not skill.allowed(body):
                return self.send_error(403)
            with self.lock:
                out = json.dumps(skill.handle(body)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *args):
            pass

    # Only this computer can connect. ngrok carries Alexa's requests in.
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def open_tunnel(skill, port=PORT):
    """Give this computer a web address through ngrok, and return it."""
    try:
        import ngrok
    except ImportError:
        raise SystemExit("ngrok isn't installed. Run: pip install ngrok")

    token = skill.settings.get("ngrok_token")
    if not token:
        page = "https://dashboard.ngrok.com/get-started/your-authtoken"
        print("Sign in to ngrok (the free plan is fine) and copy your authtoken "
              f"from:\n  {page}")
        webbrowser.open(page)
        # Tolerate the whole "ngrok config add-authtoken ..." line being pasted.
        token = (input("Paste the authtoken here and press Enter: ").split() or [""])[-1]
    try:
        # The listener must stay referenced or the address goes away.
        skill.tunnel = ngrok.forward(port, authtoken=token)
    except Exception as error:
        if "auth" in str(error).lower() and skill.settings.pop("ngrok_token", None):
            skill.save()
        raise SystemExit(f"ngrok couldn't connect: {error}\nRun this again to retry.")
    skill.settings["ngrok_token"] = token
    skill.save()
    return skill.tunnel.url()


def run(brain, voice):
    skill = Skill(brain, voice)
    server = make_server(skill)
    endpoint = f"{open_tunnel(skill)}/{skill.settings['path']}"
    if skill.settings.get("endpoint") not in (None, endpoint):
        print("\nNOTE: the address changed. Update it in the Alexa console.")
    skill.settings["endpoint"] = endpoint
    skill.save()
    print("\nReady for Alexa. Your skill's endpoint (HTTPS, in the Alexa console):\n\n"
          f"  {endpoint}\n\n"
          "Keep it private: it's the key to your skill.\n"
          'Then say "Alexa, open hey Claude". Ctrl+C quits.\n')
    server.serve_forever()
