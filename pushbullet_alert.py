from pushbullet import Pushbullet
import requests
import time

API_KEY = "o.8JqBTUXnP3RSF369RRwX4wSrw3Xj4ZJS"
pb = Pushbullet(API_KEY)

def send_alert():
    message = "🚨 You violated traffic rules.\nFine: ₹500"
    
    # Try sending notification with retry mechanism
    max_retries = 3
    for attempt in range(max_retries):
        try:
            push = pb.push_note("Traffic Violation", message)
            print("Alert sent successfully!")
            break  # success → exit loop
        except requests.exceptions.ConnectionError as e:
            print(f"Connection failed (attempt {attempt+1}/{max_retries}). Retrying in 2 seconds...")
            time.sleep(2)
        except Exception as e:
            print(f"Unexpected error: {e}")
            break
