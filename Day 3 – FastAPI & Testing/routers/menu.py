from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from sqlmodel import select
from database import MenuItemDB, SessionDep

router = APIRouter(prefix="/db-menu", tags=["menu"])

class MenuItem(BaseModel):
    name: str
    price: float
    available: bool = True

@router.post("/", status_code=201)          # POST   /db-menu/
def create_item(item: MenuItem, session: SessionDep):
    db_item = MenuItemDB(**item.model_dump())
    session.add(db_item)
    session.commit()
    session.refresh(db_item)
    return db_item

@router.get("/")                            # GET    /db-menu/
def list_items(session: SessionDep, limit: int = 10):
    return session.exec(select(MenuItemDB).limit(limit)).all()

@router.get("/{item_id}")                   # GET    /db-menu/1
def read_item(item_id: int, session: SessionDep):
    item = session.get(MenuItemDB, item_id)
    if not item:
        raise HTTPException(status_code=404, detail="Menu Item not found")
    return item

@router.delete("/{item_id}")                # DELETE /db-menu/1
def delete_item(item_id: int, session: SessionDep):
    item = session.get(MenuItemDB, item_id)
    if not item:
        raise HTTPException(status_code=404, detail="Menu Item not found")
    session.delete(item)
    session.commit()
    return {"message": "Menu Item deleted successfully"}