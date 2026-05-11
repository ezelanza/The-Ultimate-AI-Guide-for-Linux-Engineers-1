import subprocess
import os
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Initialize OpenAI client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# -----------------------------
# 1. Read logs from journalctl
# -----------------------------
def read_journal_logs(lines=45000):
    """
    Reads the last `lines` logs from journalctl
    Falls back to sample data if journalctl is not available
    """
    try:
        result = subprocess.run(
            ["journalctl", "-n", str(lines), "--no-pager", "--output=short"],
            stdout=subprocess.PIPE,
            text=True,
            check=True
        )
        return result.stdout.splitlines()
    except (FileNotFoundError, subprocess.CalledProcessError):
        # Sample logs for testing on macOS
        return [
            "Nov 18 10:24:12 server kernel: Out of memory: Kill process 5678 (chrome)",
            "Nov 18 10:25:30 server sshd[2345]: Failed password for admin from 203.0.113.45",
            "Nov 18 10:25:31 server sshd[2346]: Failed password for admin from 203.0.113.45",
            "Nov 18 10:25:32 server sshd[2347]: Failed password for admin from 203.0.113.45",
            "Nov 18 10:29:45 server kernel: EXT4-fs error (device sda1): inode #12345",
            "Nov 18 10:30:12 server postgres[4567]: FATAL: too many connections",
            "Nov 18 10:32:30 server kernel: Possible SYN flooding on port 80",
            "Nov 18 10:35:22 server systemd[1]: nginx.service: Failed with result 'signal'",
        ]

# -----------------------------
# 2. Analyze logs with LLM
# -----------------------------
def analyze_logs_with_llm(log_lines):
    """
    Uses OpenAI's LLM to analyze log lines for anomalies
    """
    logs_text = "\n".join(log_lines)
    
    prompt = f"""Analyze these system logs for anomalies and security issues:

{logs_text}

For each anomaly, list:
- The log line
- Why it's a problem
- Severity (LOW/MEDIUM/HIGH/CRITICAL)"""

    response = client.chat.completions.create(
        model="gpt-4",
        messages=[
            {"role": "system", "content": "You are a Linux system administrator analyzing logs."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.3,
        max_tokens=4000
    )
    
    return response.choices[0].message.content

# -----------------------------
# 3. Run the pipeline
# -----------------------------
if __name__ == "__main__":
    print("Reading system logs...")
    logs = read_journal_logs(45000)
    
    print(f"Analyzing {len(logs)} log entries...\n")
    analysis = analyze_logs_with_llm(logs)
    
    print("=" * 60)
    print("ANOMALY DETECTION REPORT")
    print("=" * 60)
    print(analysis)
    print("=" * 60)

