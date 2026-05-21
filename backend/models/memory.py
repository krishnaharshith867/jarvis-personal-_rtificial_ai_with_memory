import uuid
from sqlalchemy import Column, String, Text, DateTime, Float, Boolean, Date, ARRAY
from sqlalchemy.dialects.postgresql import UUID, JSONB
from database.connection import Base
from datetime import datetime

class Memory(Base):
    __tablename__ = "memories"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    raw_content = Column(Text)
    extracted_text = Column(Text)
    image_description = Column(Text, nullable=True)
    summary = Column(Text)
    memory_type = Column(String(50))
    source_type = Column(String(50))
    context_date = Column(Date)
    upload_date = Column(DateTime, default=datetime.utcnow)
    entities = Column(JSONB, default={})
    tags = Column(ARRAY(String), default=[])
    embedding_id = Column(String(100))
    connections = Column(ARRAY(UUID(as_uuid=True)), default=[])
    relevance_score = Column(Float, default=1.0)
    is_archived = Column(Boolean, default=False)
    file_path = Column(String(500))
    source_metadata = Column(JSONB, default={})