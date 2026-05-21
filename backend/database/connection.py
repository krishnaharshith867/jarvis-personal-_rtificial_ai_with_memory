from sqlalchemy import create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from config import DATABASE_URL

# This creates the connection to PostgreSQL
engine = create_engine(DATABASE_URL)

# Every database operation happens inside a session
# Think of it like opening and closing a conversation with the database
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Base class that all our models (tables) will inherit from
Base = declarative_base()

# This function gives us a database session when we need one
# and automatically closes it when done
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()