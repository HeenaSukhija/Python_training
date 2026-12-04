from typing import Annotated
from fastapi import Depends
from sqlmodel import SQLModel, Field, Session, create_engine

class MenuItemDB(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    name: str = Field(index=True)
    price: float
    available: bool = True

engine = create_engine(
    "sqlite:///database.db",
    connect_args={"check_same_thread": False}
)

def get_session():
    with Session(engine) as session:
        yield session

SessionDep = Annotated[Session, Depends(get_session)]