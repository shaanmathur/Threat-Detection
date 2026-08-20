import cv2
import time
import os
import base64
import smtplib
import numpy as np
import json
import asyncio
from dotenv import load_dotenv
from email.message import EmailMessage
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect, Form, Depends, HTTPException, status
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO
import uvicorn

load_dotenv()

APP_USERNAME = os.getenv("APP_USERNAME", "admin")
APP_PASSWORD = os.getenv("APP_PASSWORD", "supersecretpassword123")
SENDER_EMAIL = os.getenv("SENDER_EMAIL")
SENDER_PASSWORD = os.getenv("SENDER_PASSWORD")
RECEIVER_EMAIL = os.getenv("RECEIVER_EMAIL")

app = FastAPI()

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Initialize YOLO Models
model_weapons = YOLO('weapons.pt')
try:
    model_accidents = YOLO('accidents.pt')
    print("✅ Dual-Brain Architecture Active (Weapons + Accidents)")
except Exception:
    model_accidents = None
    print("⚠️ Single-Brain Architecture Active (Weapons only). accidents.pt not found.")

last_alert_time = 0

def send_alert_email(image_data_bytes):
    print("📧 Attempting to send emergency email...")
    try:
        msg = EmailMessage()
        msg['Subject'] = '🚨 URGENT: THREAT DETECTED 🚨'
        msg['From'] = SENDER_EMAIL
        msg['To'] = RECEIVER_EMAIL
        msg.set_content("A threat was detected by the security camera! See attached evidence.")

        msg.add_attachment(image_data_bytes, maintype='image', subtype='jpeg', filename='threat.jpg')

        with smtplib.SMTP_SSL('smtp.gmail.com', 465) as smtp:
            smtp.login(SENDER_EMAIL, SENDER_PASSWORD)
            smtp.send_message(msg)
            
        print("✅ Email sent successfully!")
    except Exception as e:
        print(f"❌ Failed to send email: {e}")

@app.get("/", response_class=HTMLResponse)
async def login_page(request: Request):
    return templates.TemplateResponse(request=request, name="login.html")

@app.post("/login")
async def login(request: Request, username: str = Form(...), password: str = Form(...)):
    if username == APP_USERNAME and password == APP_PASSWORD:
        response = RedirectResponse(url="/dashboard", status_code=303)
        response.set_cookie(key="auth", value="true", httponly=True)
        return response
    return templates.TemplateResponse(request=request, name="login.html", context={"error": "Invalid credentials"})

@app.post("/logout")
async def logout():
    response = RedirectResponse(url="/", status_code=303)
    response.delete_cookie("auth")
    return response

@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard(request: Request):
    if request.cookies.get("auth") != "true":
        return RedirectResponse(url="/")
    return templates.TemplateResponse(request=request, name="dashboard.html")

@app.websocket("/ws/video")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    global last_alert_time
    try:
        while True:
            data = await websocket.receive_text()
            
            img_data = base64.b64decode(data)
            nparr = np.frombuffer(img_data, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if frame is None:
                continue

            # Run YOLO inference on Brain 1 (Weapons)
            results_weapons = await asyncio.to_thread(
                model_weapons, frame, stream=False, verbose=False, conf=0.80
            )
            
            # Run YOLO inference on Brain 2 (Accidents) if available
            results_accidents = None
            if model_accidents is not None:
                results_accidents = await asyncio.to_thread(
                    model_accidents, frame, stream=False, verbose=False, conf=0.85, imgsz=320
                )
            
            alert_triggered = False
            message = ""
            annotated_frame = frame.copy()
            
            # Helper function to process detections
            def process_results(results, target_classes, min_conf):
                nonlocal annotated_frame, alert_triggered, message
                global last_alert_time
                for r in results:
                    annotated_frame = r.plot(img=annotated_frame)
                    for box in r.boxes:
                        class_id = int(box.cls[0])
                        class_name = r.names[class_id]
                        confidence = float(box.conf[0])
                        
                        if class_name in target_classes and confidence > min_conf:
                            current_time = time.time()
                            if (current_time - last_alert_time) > 10:
                                alert_triggered = True
                                message = f"{class_name.upper()} ({confidence:.2f})"
                                last_alert_time = current_time
                                
                                _, buffer = cv2.imencode('.jpg', annotated_frame)
                                send_alert_email(buffer.tobytes())

            # Check for weapons (Using high-confidence Production AI)
            process_results(results_weapons, ['pistol', 'knife'], 0.80)
            
            # Check for accidents
            if results_accidents:
                # Find the exact class names used by the accident dataset
                accident_classes = [name for name in model_accidents.names.values() if 'accident' in name.lower() or 'crash' in name.lower()]
                if not accident_classes:
                    accident_classes = list(model_accidents.names.values())
                
                # Exclude injuries per user request
                accident_classes = [name for name in accident_classes if 'injury' not in name.lower()]
                
                # Accidents (Pre-trained HuggingFace AI is very strong, use 85% confidence)
                process_results(results_accidents, accident_classes, 0.85)
                            
            _, buffer = cv2.imencode('.jpg', annotated_frame)
            processed_base64 = base64.b64encode(buffer).decode('utf-8')
            
            await websocket.send_text(json.dumps({
                "image": processed_base64,
                "alert": alert_triggered,
                "message": message
            }))

    except WebSocketDisconnect:
        print("Client disconnected")
    except Exception as e:
        print(f"Error in websocket: {e}")

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
