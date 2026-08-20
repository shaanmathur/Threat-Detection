# Antigravity Threat Detection System 🛡️

A production-ready, dual-model AI surveillance web application built with **FastAPI**, **YOLOv8**, and **WebSockets**.

This system actively monitors a video feed to detect weapons (handguns and knives) and traffic accidents in real-time, instantly dispatching an automated emergency email alert to the operator when a threat crosses a strict confidence threshold.

## Features
- **Dual-Brain Architecture**: Runs two separate YOLO models concurrently. A strict 80% confidence model for weapons, and a massive pre-trained `YOLOv8x` model for traffic accidents.
- **Zero-Latency WebSockets**: Bypasses traditional HTTP polling. Uses a persistent WebSocket connection with dynamic frame pacing to stream video frames smoothly without overloading the server.
- **Automated Incident Response**: Asynchronously captures a frame of the threat and dispatches a secure email alert using `smtplib` without blocking the main event loop.
- **Glassmorphism Dashboard**: A premium, authenticated operator dashboard with live event logging.

## Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/antigravity-threat-detection.git
   cd antigravity-threat-detection
   ```

2. **Create a Virtual Environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   pip install huggingface_hub
   ```

4. **Download the AI Models**
   Because the AI models are large, they are not stored in this repository. Run the setup script to download them directly from HuggingFace:
   ```bash
   python download_model.py
   ```

5. **Set up Environment Variables**
   Create a `.env` file in the root directory and add the following credentials:
   ```env
   # Dashboard Login
   DASHBOARD_USER=admin
   DASHBOARD_PASS=supersecretpassword123

   # Emergency Email Alerts
   EMAIL_SENDER=your-email@gmail.com
   EMAIL_PASSWORD=your-app-password
   EMAIL_RECEIVER=emergency-contact@gmail.com
   ```

## Running the System

Start the FastAPI server using Python:
```bash
python app.py
```
Open your browser and navigate to `http://localhost:8000`. Log in with your dashboard credentials to access the live camera feed and system logs.

## Technologies Used
* **Python 3**
* **FastAPI** (Backend framework)
* **Ultralytics** (YOLOv8 Computer Vision)
* **OpenCV** (Image processing)
* **Asyncio** (Concurrency & Non-blocking math)
* **HTML/CSS/JavaScript** (Frontend Dashboard)
