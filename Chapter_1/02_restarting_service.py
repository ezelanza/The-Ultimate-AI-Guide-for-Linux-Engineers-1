import psutil 
import time 
import subprocess 
from openai import OpenAI 
import os 
from dotenv import load_dotenv 
load_dotenv() 

def get_recent_deployments(log_file="/var/log/deployments.log", lines=10): 

    """Read last few lines from a deployment log.""" 

    try: 

        output = subprocess.check_output(["tail", f"-n{lines}", log_file]) 

        return output.decode() 

    except Exception as e: 

        return f"Error reading deployment logs: {e}" 

def check_service_health(service="nginx"): 

    """Check if a systemd service is active.""" 

    try: 

        output = subprocess.check_output(["systemctl", "is-active", service]) 

        return output.decode().strip() 

    except Exception as e: 

        return f"Error checking service health: {e}" 

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY")) 

print(get_recent_deployments())

print(check_service_health())


def analyze_load(cpu, mem, recent_deployments, service_status): 

    """Prompt AI model with metrics, logs, and service info.""" 

    prompt = f""" 

    Current metrics: 

    CPU usage: {cpu}% 

    Memory usage: {mem}% 

     

    Recent deployments: 

    {recent_deployments} 

     

    Nginx service status: {service_status} 

     

    Recommend whether to restart Nginx, scale, or take other action. Explain reasoning. 

    """ 

    response = client.chat.completions.create( 

        model="gpt-4o-mini", 

        messages=[{"role": "user", "content": prompt}] 

    ) 

    return response.choices[0].message["content"] 

while True: 

    cpu = psutil.cpu_percent(interval=5) 

    mem = psutil.virtual_memory().percent 

    deployments = get_recent_deployments() 

    nginx_status = check_service_health("nginx") 

  

    if cpu > 85 or mem > 90: 

        decision = analyze_load(cpu, mem, deployments, nginx_status) 

        print(f"[AI Decision] {decision}") 

  

    time.sleep(60) 