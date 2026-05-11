import os
import time
from openai import OpenAI
from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

DEBOUNCE_S = 5           # batch bursts of edits
MIN_API_INTERVAL_S = 60  # rate-limit OpenAI calls

pending = set()
last_evt = 0.0
last_api = 0.0


class H(FileSystemEventHandler):
    def on_modified(self, e):
        global last_evt
        if not getattr(e, "is_directory", False):
            pending.add(getattr(e, "src_path", ""))
            last_evt = time.time()


obs = Observer()
obs.schedule(H(), "/etc", recursive=True)
obs.start()

while True:
    time.sleep(0.5)
    now = time.time()
    if pending and (now - last_evt) >= DEBOUNCE_S and (now - last_api) >= MIN_API_INTERVAL_S:
        last_api = now
        prompt = (
            "The following /etc files were modified:\n"
            f"{', '.join(sorted(pending))}\n"
            "Should I create a backup now?\n"
            "Answer only 'YES' or 'NO' + brief reason."
        )
        r = client.chat.completions.create(model="gpt-4o-mini", messages=[{"role": "user", "content": prompt}])
        print("LLM response:", (r.choices[0].message.content or "").strip())
        pending.clear()