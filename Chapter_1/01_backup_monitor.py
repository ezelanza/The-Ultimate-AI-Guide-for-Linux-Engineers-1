import os, time
from openai import OpenAI
from dotenv import load_dotenv
from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Event-driven monitoring (Linux inotify under the hood via watchdog).
# Debounce batches many rapid changes into one LLM call.
pending_paths = set()
last_event_time = 0.0

WATCH_ROOT = "/etc"
DEBOUNCE_SECONDS = 10


class Handler(FileSystemEventHandler):
    def on_any_event(self, event):
        global last_event_time
        if event.is_directory:
            return
        path = getattr(event, "dest_path", None) or getattr(event, "src_path", None)
        if path:
            pending_paths.add(path)
            last_event_time = time.time()


observer = Observer()
observer.schedule(Handler(), WATCH_ROOT, recursive=True)
observer.start()

try:
    while True:
        time.sleep(1)
        if pending_paths and (time.time() - last_event_time) >= DEBOUNCE_SECONDS:
            changed_files = sorted(pending_paths)
            pending_paths.clear()

            allow_full = os.getenv("ALLOW_FULL_ETC_PATHS", "").lower() in ("1", "true", "yes")
            if allow_full:
                paths_for_prompt = changed_files
            else:
                redacted = []
                for p in changed_files:
                    norm = os.path.normpath(p)
                    base = os.path.basename(norm)
                    if norm.startswith("/etc/") and len(norm) > 5:
                        rest = norm[5:]
                        category = rest.split("/")[0] if "/" in rest else "etc"
                    elif norm.startswith("/etc"):
                        category = "etc"
                    else:
                        category = "other"
                    redacted.append(f"{category}:{base}")
                paths_for_prompt = sorted(set(redacted))

            prompt = (
                f"The following /etc files were modified:\n"
                f"{', '.join(paths_for_prompt)}\n"
                "Some are critical configuration files, some may be temporary or logs.\n"
                "Considering system reliability and last backup, should I create a backup now?\n"
                "Please answer with only 'YES' or 'NO' followed by a brief reason mention which files were modified."
            )
            decision = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
            )
            response = decision.choices[0].message.content.lower()
            print(f"LLM response: {response}")
finally:
    observer.stop()
    observer.join()
