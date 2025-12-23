from fastapi import FastAPI, WebSocket, File, UploadFile, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, JSONResponse
import asyncio
import queue
import threading
import torch
import pandas as pd
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset
from backend.engine.models.ngn_1d import NeuroGlialNet1D
from backend.engine.training.trainer import NeuroTrainer
from backend.compiler.transpiler import export_to_cpp

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global State for MVP
class TrainingSession:
    def __init__(self):
        self.model = NeuroGlialNet1D(1, 2)
        self.msg_queue = queue.Queue()
        self.is_running = False
        self.thread = None
        self.custom_dataset = None  # Store uploaded dataset

session = TrainingSession()

# Create datasets directory
DATASETS_DIR = Path("datasets")
DATASETS_DIR.mkdir(exist_ok=True)

def validate_dataset(df):
    """Validate uploaded dataset format"""
    # Check if we have at least 129 columns (128 features + 1 label)
    if df.shape[1] < 129:
        return False, f"Expected at least 129 columns (128 features + label), got {df.shape[1]}"
    
    # Check for minimum samples
    if len(df) < 10:
        return False, f"Need at least 10 samples, got {len(df)}"
    
    # Check labels are 0 or 1
    labels = df.iloc[:, -1].unique()
    if not all(label in [0, 1] for label in labels):
        return False, f"Labels must be 0 or 1, found: {labels}"
    
    # Check for NaN values
    if df.isnull().any().any():
        return False, "Dataset contains missing values (NaN)"
    
    # Check value ranges (should be normalized 0-1)
    features = df.iloc[:, :-1]
    if features.min().min() < 0 or features.max().max() > 1:
        return False, "Feature values should be normalized between 0 and 1"
    
    return True, "Dataset is valid"

@app.post("/api/upload-dataset")
async def upload_dataset(file: UploadFile = File(...)):
    """Upload and validate a custom dataset CSV"""
    try:
        # Read CSV
        contents = await file.read()
        
        # Try to parse as CSV
        try:
            df = pd.read_csv(pd.io.common.BytesIO(contents), header=None)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {str(e)}")
        
        # Validate
        is_valid, message = validate_dataset(df)
        if not is_valid:
            raise HTTPException(status_code=400, detail=message)
        
        # Save to session
        session.custom_dataset = df
        
        # Also save to disk
        dataset_path = DATASETS_DIR / "uploaded_dataset.csv"
        df.to_csv(dataset_path, index=False, header=False)
        
        # Return statistics
        num_samples = len(df)
        num_class_0 = (df.iloc[:, -1] == 0).sum()
        num_class_1 = (df.iloc[:, -1] == 1).sum()
        
        return JSONResponse({
            "status": "success",
            "message": "Dataset uploaded successfully",
            "stats": {
                "total_samples": int(num_samples),
                "class_0_samples": int(num_class_0),
                "class_1_samples": int(num_class_1),
                "features": 128
            }
        })
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")

def training_worker(config, msg_queue):
    # Check if custom dataset is available
    if session.custom_dataset is not None:
        # Use uploaded dataset
        df = session.custom_dataset
        X = df.iloc[:, :-1].values  # All columns except last
        y = df.iloc[:, -1].values   # Last column (labels)
        
        # Convert to PyTorch tensors
        x_tensor = torch.FloatTensor(X).unsqueeze(1)  # Add channel dimension
        y_tensor = torch.LongTensor(y)
        
        msg_queue.put({
            "status": "INFO",
            "message": f"Using custom dataset: {len(X)} samples"
        })
    else:
        # Use synthetic data (original behavior)
        x_data = []
        y_data = []
        for _ in range(100):
            t = torch.linspace(0, 10, 128)
            signal = torch.sin(t) + torch.randn(128) * 0.5
            x_data.append(signal.unsqueeze(0))
            y_data.append(1 if torch.rand(1) > 0.5 else 0)
        
        x_tensor = torch.stack(x_data)
        y_tensor = torch.tensor(y_data)
        
        msg_queue.put({
            "status": "INFO",
            "message": "Using synthetic dataset: 100 samples"
        })
    
    dataset = TensorDataset(x_tensor, y_tensor)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)
    
    trainer = NeuroTrainer(session.model)
    
    def on_batch(stats):
        msg_queue.put(stats)
        
    epochs = 5
    for e in range(epochs):
        trainer.train_epoch(dataloader, e, on_batch_end=on_batch)
    
    msg_queue.put({"status": "DONE"})

@app.websocket("/api/ws/train")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    
    # Receive Config
    data = await websocket.receive_json() # { memoryBeta: 0.95, ... }
    
    # Start Training Thread
    if session.thread and session.thread.is_alive():
        # Stop existing? For MVP just ignore or restart
        pass
        
    # Reset Session
    session.msg_queue = queue.Queue()
    session.is_running = True
    session.thread = threading.Thread(target=training_worker, args=(data, session.msg_queue))
    session.thread.start()
    
    try:
        while True:
            # Non-blocking get from queue?
            # We need to await inside the loop to yield to event loop
            try:
                # We check queue in a non-blocking way or await asyncio.sleep
                while session.msg_queue.empty():
                    await asyncio.sleep(0.1)
                    if not session.thread.is_alive() and session.msg_queue.empty():
                        break
                
                if not session.msg_queue.empty():
                    msg = session.msg_queue.get()
                    await websocket.send_json(msg)
                    if msg.get("status") == "DONE":
                        break
            except Exception as e:
                break
    except Exception as e:
        print(f"WS Error: {e}")
    finally:
        session.is_running = False

@app.get("/api/export")
def export_model():
    cpp_code = export_to_cpp(session.model)
    
    # Wrap in header guards? transpiler does it.
    return PlainTextResponse(cpp_code, media_type="text/plain")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
