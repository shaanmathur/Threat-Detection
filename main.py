import cv2
import time
import smtplib
import os
from dotenv import load_dotenv
from email.message import EmailMessage
from ultralytics import YOLO

# 1. Load the secret variables from the .env file
load_dotenv()

# Go into the .env file and fetch the secrets
SENDER_EMAIL = os.getenv("SENDER_EMAIL")
SENDER_PASSWORD = os.getenv("SENDER_PASSWORD")
RECEIVER_EMAIL = os.getenv("RECEIVER_EMAIL")

# --- EMAIL FUNCTION ---
def send_alert_email(image_path):
    print("📧 Attempting to send emergency email...")
    try:
        # Create the email text
        msg = EmailMessage()
        msg['Subject'] = '🚨 URGENT: THREAT DETECTED 🚨'
        msg['From'] = SENDER_EMAIL
        msg['To'] = RECEIVER_EMAIL
        msg.set_content("A threat was detected by the security camera! See attached evidence.")

        # Attach the picture
        with open(image_path, 'rb') as file:
            image_data = file.read()
            msg.add_attachment(image_data, maintype='image', subtype='jpeg', filename='threat.jpg')

        # Connect to Gmail and press send!
        with smtplib.SMTP_SSL('smtp.gmail.com', 465) as smtp:
            smtp.login(SENDER_EMAIL, SENDER_PASSWORD)
            smtp.send_message(msg)
            
        print("✅ Email sent successfully!")
    except Exception as e:
        print(f"❌ Failed to send email: {e}")

# 2. Load the custom AI model we trained on Kaggle
model = YOLO('best.pt')

# 3. Turn on the camera (0 is the default camera)
cap = cv2.VideoCapture(0)
last_alert_time = 0  

print("Camera starting... Press 'q' on your keyboard to quit.")

# 4. Create a loop to look at the video frame by frame
while True:
    success, frame = cap.read()
    if not success: 
        break

    # 5. Ask the AI to look at that single frame quietly (lowered confidence to 10% so we can see what it's thinking)
    results = model(frame, stream=True, verbose=False, conf=0.10)

    # 6. Draw the boxes and check for threats!
    for r in results:
        annotated_frame = r.plot()
        
        for box in r.boxes:
            class_id = int(box.cls[0])
            class_name = model.names[class_id]
            confidence = float(box.conf[0])
            
            # THE RULE: If it sees a Weapon AND is > 10% sure
            if class_name == 'Weapon' and confidence > 0.10:
                current_time = time.time()
                
                # Check cooldown (10 seconds)
                if (current_time - last_alert_time) > 10:
                    print(f"🚨 THREAT DETECTED: {class_name.upper()}! Confidence: {confidence:.2f}")
                    
                    # Save the evidence
                    cv2.imwrite("threat_captured.jpg", annotated_frame)
                    print("📸 Image saved as 'threat_captured.jpg'!")
                    
                    # SEND THE EMAIL
                    send_alert_email("threat_captured.jpg")
                    
                    # Reset cooldown
                    last_alert_time = current_time

    # 7. Show the frame on your screen
    cv2.imshow("Threat Detection System", annotated_frame)

    # 8. Check if you pressed 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Turn off the camera when the loop is done
cap.release()
cv2.destroyAllWindows()