from ultralytics import YOLO

if __name__ == '__main__':
    
    # 1. Load the pre-trained 'nano' model to act as our starting point
    model = YOLO('yolov8n.pt')

    print("Starting training... This might take a while!")
    
    # 2. Train the model using the Apple M1 GPU (device='mps')
    model.train(
        data='/Users/shaanmathur/Desktop/dataset_merged/data.yaml', 
        epochs=3,          
        imgsz=640, 
        device='mps'       
    )
    
    print("Training complete! Your new custom brain has been saved.")