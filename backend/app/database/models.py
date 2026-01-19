from sqlalchemy import Column, Integer, String, Text, DateTime, Float, JSON, ForeignKey, ARRAY
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from app.database.connection import Base


class Dataset(Base):
    """Dataset table to store uploaded dataset metadata."""
    __tablename__ = "datasets"
    
    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String(255), nullable=False)
    file_path = Column(Text, nullable=False)
    file_size = Column(Integer)  # Size in bytes
    structure_type = Column(String(50))  # structured, semi-structured, unstructured
    column_metadata = Column(JSON)  # {col_name: {type: ..., missing_pct: ..., cardinality: ...}}
    row_count = Column(Integer)
    column_count = Column(Integer)
    problem_type = Column(String(50))  # classification, regression, clustering, etc.
    target_column = Column(String(255))
    upload_time = Column(DateTime(timezone=True), server_default=func.now())
    
    # Relationships
    experiments = relationship("Experiment", back_populates="dataset")


class Experiment(Base):
    """Experiment table to track model training runs."""
    __tablename__ = "experiments"
    
    id = Column(Integer, primary_key=True, index=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id"), nullable=False)
    model_name = Column(String(100), nullable=False)
    problem_type = Column(String(50))
    hyperparameters = Column(JSON)
    preprocessing_pipeline = Column(JSON)
    train_metrics = Column(JSON)  # {accuracy: ..., f1: ..., loss: ...}
    val_metrics = Column(JSON)
    training_time_seconds = Column(Float)
    mlflow_run_id = Column(String(255))
    status = Column(String(50), default="pending")  # pending, running, completed, failed
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    tags = Column(JSON)  # ['baseline', 'tuned', 'production']
    
    # Relationships
    dataset = relationship("Dataset", back_populates="experiments")


class ChatMessage(Base):
    """Chat messages table for conversation history."""
    __tablename__ = "chat_messages"
    
    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String(255), nullable=False, index=True)
    user_message = Column(Text)
    bot_response = Column(Text)
    intent = Column(String(50))
    timestamp = Column(DateTime(timezone=True), server_default=func.now())
