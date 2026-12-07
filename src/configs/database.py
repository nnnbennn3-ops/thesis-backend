from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from src.configs.config import settings

engine = create_engine(
    settings.DATABASE_URL,
    pool_pre_ping=True,
    echo=False,
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()


def get_db():
    """Dependency session database untuk FastAPI endpoint."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
