from fastapi import APIRouter, WebSocket, WebSocketDisconnect, Depends
from sqlalchemy.orm import Session
from typing import Dict, List
import json
import uuid
from datetime import datetime

from app.database.connection import get_db, SessionLocal
from app.database.models import ChatMessage

router = APIRouter(tags=["chat"])


# Store active WebSocket connections
class ConnectionManager:
    def __init__(self):
        self.active_connections: Dict[str, WebSocket] = {}
    
    async def connect(self, websocket: WebSocket, session_id: str):
        await websocket.accept()
        self.active_connections[session_id] = websocket
    
    def disconnect(self, session_id: str):
        if session_id in self.active_connections:
            del self.active_connections[session_id]
    
    async def send_message(self, session_id: str, message: dict):
        if session_id in self.active_connections:
            await self.active_connections[session_id].send_json(message)


manager = ConnectionManager()


# Chat intent patterns for basic understanding
INTENT_PATTERNS = {
    "classification": ["predict", "classify", "churn", "fraud", "spam", "sentiment", "category", "class"],
    "regression": ["forecast", "predict price", "estimate", "sales", "revenue", "predict value", "how much"],
    "clustering": ["group", "segment", "cluster", "similar", "patterns"],
    "time_series": ["forecast", "time series", "temporal", "trend", "future", "next month", "predict over time"],
    "anomaly": ["detect anomaly", "outlier", "fraud", "unusual", "abnormal", "detect fraud"],
    "help": ["help", "how to", "what can", "guide", "tutorial", "explain"],
    "upload": ["upload", "import", "load data", "add dataset"],
    "train": ["train", "build model", "create model", "run model"],
}


def detect_intent(message: str) -> str:
    """Simple keyword-based intent detection."""
    msg_lower = message.lower()
    
    for intent, keywords in INTENT_PATTERNS.items():
        if any(kw in msg_lower for kw in keywords):
            return intent
    
    return "general"


def generate_response(user_message: str, intent: str) -> str:
    """Generate bot response based on intent."""
    responses = {
        "help": """👋 Welcome to AI For AI! Here's what I can help you with:

1. **Upload Data**: Drag and drop your CSV, JSON, or Parquet file
2. **Analyze**: I'll automatically detect column types and data quality issues
3. **Train Models**: Tell me what you want to predict, and I'll recommend the best models
4. **Diagnose**: After training, I'll explain why your model performs the way it does

Try saying: "I want to predict customer churn" or "Help me forecast sales" """,

        "upload": """📁 To upload your dataset:

1. Go to the **Upload** page
2. Drag and drop your file (CSV, JSON, or Parquet)
3. I'll analyze it automatically and show you a preview

Once uploaded, tell me what you'd like to predict!""",

        "classification": """🎯 Sounds like a **classification** problem! I can help you predict categories.

Common algorithms I recommend:
- **Logistic Regression** - Great baseline for binary classification
- **Random Forest** - Handles complex patterns well
- **XGBoost/LightGBM** - Best for large datasets

Upload your data and I'll suggest the best model for your specific case.""",

        "regression": """📈 This sounds like a **regression** problem - predicting continuous values.

I recommend:
- **Linear/Ridge Regression** - Simple, interpretable baseline
- **Random Forest Regressor** - Good for non-linear relationships
- **XGBoost Regressor** - Best accuracy for complex datasets

Upload your data to get started!""",

        "clustering": """🔮 You're looking for **clustering** - finding natural groups in your data.

Available algorithms:
- **KMeans** - Fast, works well with spherical clusters
- **DBSCAN** - Finds clusters of any shape, handles outliers
- **Agglomerative** - Creates hierarchical cluster structure

No labels needed - just upload your data!""",

        "time_series": """📅 Time series forecasting! I can help predict future values.

I'll use **Prophet** for this - it handles:
- Seasonality (daily, weekly, yearly patterns)
- Holidays and special events
- Trend changes

Make sure your data has a datetime column!""",

        "anomaly": """🔍 Anomaly detection - finding unusual patterns or outliers.

I recommend **Isolation Forest** which:
- Works well with high-dimensional data
- Doesn't require labeled anomalies
- Handles large datasets efficiently

Upload your data and I'll help identify outliers!""",

        "train": """🚀 Ready to train a model? Here's the process:

1. **Upload** your dataset (if you haven't already)
2. **Select** the target column (what you want to predict)
3. **Choose** a model (or let me recommend one)
4. **Train** and watch real-time metrics
5. **Diagnose** to understand performance

What would you like to predict?""",

        "general": """I'm your ML assistant! I can help you:

• 📁 Upload and analyze datasets
• 🎯 Choose the right ML model
• 🚀 Train models with early stopping
• 🔍 Diagnose performance issues
• 💡 Get actionable improvement suggestions

What would you like to do? Try: "I want to predict..." or "Help me understand..." """
    }
    
    return responses.get(intent, responses["general"])


@router.websocket("/ws/chat")
async def websocket_chat(websocket: WebSocket):
    """WebSocket endpoint for real-time chat."""
    session_id = str(uuid.uuid4())
    await manager.connect(websocket, session_id)
    
    # Send welcome message
    await manager.send_message(session_id, {
        "type": "bot",
        "content": generate_response("help", "help"),
        "timestamp": datetime.now().isoformat()
    })
    
    try:
        while True:
            # Receive message from client
            data = await websocket.receive_text()
            message_data = json.loads(data)
            user_message = message_data.get("content", "")
            
            # Detect intent and generate response
            intent = detect_intent(user_message)
            bot_response = generate_response(user_message, intent)
            
            # Save to database
            db = SessionLocal()
            try:
                chat_message = ChatMessage(
                    session_id=session_id,
                    user_message=user_message,
                    bot_response=bot_response,
                    intent=intent
                )
                db.add(chat_message)
                db.commit()
            finally:
                db.close()
            
            # Send response
            await manager.send_message(session_id, {
                "type": "bot",
                "content": bot_response,
                "intent": intent,
                "timestamp": datetime.now().isoformat()
            })
    
    except WebSocketDisconnect:
        manager.disconnect(session_id)


@router.get("/api/chat/history/{session_id}")
async def get_chat_history(
    session_id: str,
    db: Session = Depends(get_db)
):
    """Get chat history for a session."""
    messages = db.query(ChatMessage).filter(
        ChatMessage.session_id == session_id
    ).order_by(ChatMessage.timestamp).all()
    
    return {
        "session_id": session_id,
        "messages": [
            {
                "user": msg.user_message,
                "bot": msg.bot_response,
                "intent": msg.intent,
                "timestamp": msg.timestamp.isoformat() if msg.timestamp else None
            }
            for msg in messages
        ]
    }
