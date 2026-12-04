import asyncio
import time
from contextlib import asynccontextmanager
from enum import Enum
from typing import Annotated

from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    HTTPException,
    Query,
    Request,
    status,
)
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pydantic import BaseModel, Field
from sqlmodel import SQLModel

from database import engine          # shared database setup (database.py)
from routers import menu             # menu router (routers/menu.py)


#################### App + startup
@asynccontextmanager
async def lifespan(app: FastAPI):
    SQLModel.metadata.create_all(engine)   # create tables on startup
    yield


app = FastAPI(title="Sweet Crumbs API", lifespan=lifespan)


#################### Middleware: add X-Process-Time header to every response
@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)          # lowercase "request"
    duration = time.perf_counter() - start
    response.headers["X-Process-Time"] = f"{duration:.3f}"
    return response


#################### Basic routes
@app.get("/")
def read_root():
    return {"message": "welcome to sweet crumbs"}


@app.get("/receipts/{file_path:path}")
def read_receipt(file_path: str):
    return {"file_path": file_path}


#################### Orders (in memory)
orders = {
    1001: {"order_id": 1001, "item": "Chocolate_cake", "status": "baking"},
    1002: {"order_id": 1002, "item": "Vanilla Cake", "status": "ready"},
    1003: {"order_id": 1003, "item": "Red Velvet cake", "status": "delivered"},
}


@app.get("/orders/latest")
def latest_order():
    latest_id = max(orders.keys())
    return orders[latest_id]


@app.get("/orders/{order_id}")
def read_order(order_id: int):
    return orders.get(order_id, {"Error": "order not found"})


#################### Menu by category (path + query parameters)
class Category(str, Enum):
    cakes = "cakes"
    bread = "bread"
    drinks = "drinks"


menu_by_category = {
    "cakes": ["Chocolate_cake", "Red Velvet Cake", "carrot cake"],
    "bread": ["garlic bread", "dough bread"],
    "drinks": ["Coffee", "Hot Chocolate", "Cold drinks"],
}


# http://127.0.0.1:8000/menu/category/cakes?skip=1&limit=2
@app.get("/menu/category/{category}")
def read_menu(category: Category, skip: int = 0, limit: int = 2):
    items = menu_by_category[category]
    return {"category": category, "items": items[skip: skip + limit]}


#################### Search
products = [
    {"name": "Chocolate Cake", "category": "cakes", "price": 20.0, "vegan": False},
    {"name": "Carrot Cake", "category": "cakes", "price": 18.0, "vegan": True},
    {"name": "Garlic Bread", "category": "bread", "price": 8.0, "vegan": True},
    {"name": "Coffee", "category": "drinks", "price": 5.0, "vegan": True},
    {"name": "Hot Chocolate", "category": "drinks", "price": 6.0, "vegan": False},
]


@app.get("/search")
def search_menu(
    q: str | None = None,
    category: str | None = None,
    max_price: float = 100,
    vegan: bool = False,
):
    results = products
    if q:
        results = [item for item in results if q.lower() in item["name"].lower()]
    if category:
        results = [item for item in results if item["category"] == category]
    results = [item for item in results if item["price"] <= max_price]
    if vegan:
        results = [item for item in results if item["vegan"] is True]
    return {"query": q, "results": results}


# Same idea with validation rules on the query parameters
@app.get("/search-validated")
def search_validated(
    q: Annotated[str | None, Query(min_length=3, max_length=30)] = None,
    max_price: Annotated[float, Query(gt=0, le=100)] = 100,
):
    return {"query": q, "max_price": max_price}


#################### Customer places an order (request body)
class OrderItem(BaseModel):
    name: str
    quantity: int = Field(ge=1, le=20)


class Customer(BaseModel):
    name: str = Field(min_length=2)
    phone: str | None = None


class Order(BaseModel):
    customer: Customer
    items: list[OrderItem]
    pickup_time: str = "as soon as possible"
    note: str | None = None


@app.post("/orders")
def create_order(order: Order):
    return {"message": "Order created successfully", "order": order}


#################### Background task: send confirmation after responding
def send_confirmation(email: str):
    time.sleep(2)
    with open("emails.log", "a") as log:
        log.write(f"confirmation sent to {email}\n")


@app.post("/orders/{order_id}/confirm")
def confirm_order(order_id: int, email: str, background: BackgroundTasks):
    background.add_task(send_confirmation, email)
    return {"order_id": order_id, "message": "Confirmation will be sent shortly"}


#################### Response model (hides the password)
class CustomerIn(BaseModel):
    name: str
    email: str
    password: str = Field(min_length=8)


class CustomerOut(BaseModel):
    id: int
    name: str
    email: str


@app.post("/customers/", response_model=CustomerOut, status_code=status.HTTP_201_CREATED)
def create_customer(customer: CustomerIn):
    saved = {"id": 7, **customer.model_dump()}
    return saved


#################### In-memory menu CRUD (GET / PUT / PATCH / DELETE)
class MenuItem(BaseModel):
    name: str
    price: float
    available: bool = True


class MenuItemUpdate(BaseModel):
    name: str | None = None
    price: float | None = None
    available: bool | None = None


memory_menu: dict[int, MenuItem] = {
    1: MenuItem(name="Chocolate Cake", price=18.0),
    2: MenuItem(name="Vanilla Cake", price=7.0),
}


@app.get("/menu/item/")
def list_memory_items():
    return memory_menu


@app.get("/menu/item/{item_id}")
def read_memory_item(item_id: int):
    if item_id not in memory_menu:
        raise HTTPException(status_code=404, detail="Menu Item not found")
    return memory_menu[item_id]


# PUT replaces the whole item
@app.put("/menu/item/{item_id}")
def replace_memory_item(item_id: int, item: MenuItem):
    if item_id not in memory_menu:
        raise HTTPException(status_code=404, detail="Menu Item not found")
    memory_menu[item_id] = item
    return memory_menu[item_id]


# PATCH changes only the fields you send
@app.patch("/menu/item/{item_id}")
def update_memory_item(item_id: int, changes: MenuItemUpdate):
    if item_id not in memory_menu:
        raise HTTPException(status_code=404, detail="Menu Item not found")
    memory_menu[item_id] = memory_menu[item_id].model_copy(
        update=changes.model_dump(exclude_unset=True)
    )
    return memory_menu[item_id]


@app.delete("/menu/item/{item_id}")
def delete_memory_item(item_id: int):
    if item_id not in memory_menu:
        raise HTTPException(status_code=404, detail="Menu Item not found")
    deleted_item = memory_menu.pop(item_id)
    return {"message": "Menu Item deleted successfully", "item": deleted_item}


#################### Dependencies
def pagination(skip: int = 0, limit: int = 2):
    return {"skip": skip, "limit": limit}


@app.get("/menu-paged")
def list_menu_paged(page: dict = Depends(pagination)):
    items = ["Chocolate Cake", "Vanilla Cake", "Coffee", "Garlic Bread", "Hot Chocolate"]
    return items[page["skip"]: page["skip"] + page["limit"]]


# Dependency with yield (setup -> route runs -> cleanup)
def get_fake_db():
    print("opening database")
    db = {"connected": True}
    try:
        yield db
    finally:
        print("closing connection")


@app.get("/menu-db")
def menu_with_db(db=Depends(get_fake_db)):
    return {"message": "menu returned", "db": db}


#################### Authentication (OAuth2 password flow, demo only)
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")

USERS = {
    "heena": {"username": "heena", "password": "Password123"},
}


@app.post("/token")
def login(form: Annotated[OAuth2PasswordRequestForm, Depends()]):
    user = USERS.get(form.username)
    if not user or form.password != user["password"]:
        raise HTTPException(status_code=401, detail="Invalid credentials")
    return {"access_token": "abc123", "token_type": "bearer"}


def get_current_user(token: Annotated[str, Depends(oauth2_scheme)]):
    return USERS.get("heena")


@app.get("/profile")
def profile(current_user=Depends(get_current_user)):
    return current_user


#################### Async demo
@app.get("/oven")
async def oven():
    await asyncio.sleep(1)       # waits without blocking other requests
    return {"baked": True}


#################### Routers
app.include_router(menu.router)   # adds /db-menu/ routes from routers/menu.py



# from fastapi import FastAPI,status,HTTPException,Depends
# from enum import Enum
# from typing import Annotated
# from fastapi import FastAPI, Query
# from pydantic import BaseModel,Field
# from fastapi.security import OAuth2PasswordRequestForm
# from fastapi.security import OAuth2PasswordBearer
# import jwt
# from datetime import datetime, timedelta
# from sqlmodel import SQLModel, Field
# from sqlmodel import Session, create_engine
# from contextlib import asynccontextmanager

# @asynccontextmanager
# async def lifespan(app: FastAPI):
#     SQLModel.metadata.create_all(engine)
#     yield

# app = FastAPI(title="Sweet Crumbs API", lifespan=lifespan)
# orders={
#     1001:{"order_id":1001, "item":"Chocolate_cake","status":"baking"},
#     1002:{"order_id":1002, "item":"Vanilla Cake","status":"ready"},
#     1003:{"order_id":1003, "item":"Red Velvet cake","status":"delivered"}
# }

# class category(str,Enum):
#     cakes="cakes"
#     bread="bread"
#     drinks="drinks"

# menu={
#     "cakes":["Chocolate_cake","Red Valvel Cake","carrot cake"],
#     "bread":["garlic bread","dough bread"],
#     "drinks":["Coffee","Hot Chocoate","Cold drinks"]
# }
# @app.get("/receipts/{file_path:path}")
# def read_receipt(file_path:str):
#     return("file_path:",file_path)

# @app.get("/")
# def read_root():
#     return {"message": "welcome to sweet crumbs"}

# @app.get("/menu/{category}")
# # def read_menu(category:category):
# #     return{
# #         "category":category,
# #         "items":menu[category]
# #     }
#     ## query parameter http://127.0.0.1:8000/menu/cakes?skip=1&limit=2
# def read_menu(category:category,skip:int=0,limit:int=2):
#     items=menu[category]
#     return{
#         "category":category,
#         ##"items":menu[category]
#         "items":items[skip:skip+limit]
#     }
# @app.get("/orders/latest")
# def latest_order():
#     latest_id=max(orders.keys())
#     return orders[latest_id]

# @app.get("/orders/{order_id}")
# def read_order(order_id: int):
#     return orders.get(order_id,{"Error": "order not found"}) 

# ### when slash menu then it return first three items
# @app.get("/menu")
# def get_list_menu(skip:int=0,limit:int=3):
#     all_items=(
#         menu["bread"],
#         menu["cakes"],
#         menu["drinks"]
#     )
#     return all_items[skip:skip+limit]

# ## serach menu
# products = [
#     {"name": "Chocolate Cake", "category": "cakes", "price": 20.0, "vegan": False},
#     {"name": "Carrot Cake", "category": "cakes", "price": 18.0, "vegan": True},
#     {"name": "Garlic Bread", "category": "bread", "price": 8.0, "vegan": True},
#     {"name": "Coffee", "category": "drinks", "price": 5.0, "vegan": True},
#     {"name": "Hot Chocolate", "category": "drinks", "price": 6.0, "vegan": False},
# ]
# @app.get("/search")
# def search_menu(
#     q: str | None = None,
#     category: str | None = None,
#     max_price: float = 100,
#     vegan: bool = False
# ):
#     results = products

#     if q:
#         results = [
#             item for item in results
#             if q.lower() in item["name"].lower()
#         ]

#     if category:
#         results = [
#             item for item in results
#             if item["category"] == category
#         ]

#     results = [
#         item for item in results
#         if item["price"] <= max_price
#     ]

#     if vegan:
#         results = [
#             item for item in results
#             if item["vegan"] is True
#         ]

#     return {
#         "query": q,
#         "results": results
#     }




# @app.get("/search")
# def searchmenu(
#     q: Annotated[str |None,Query(min_length=3,max_length=30)]=None,
#     max_price:Annotated[float,Query(gt=0,le=100)]=100,
# ):
#     return{"query":q,"max_price":max_price}


# ###### customer place a order
    
# class orderItem(BaseModel):
#     name:str
#     quantity:int=Field(ge=1,le=20)

# class customer(BaseModel):
#     name:str =Field(min_length=2)
#     phone:str | None=None

# class order(BaseModel):
#     customer:customer
#     items:list[orderItem]
#     pickup_time:str="as soon as possible"
#     note:str | None=None

# @app.post("/orders")
# def create_order(order:order):
#     return{
#         "message":"Order created successfully",
#         "order":order
#     }


# ### Response Model

# class customerIn(BaseModel):
#     name:str
#     email:str
#     password:str=Field(min_length=8)

# class customerOut(BaseModel):
#     id:int
#     name:str
#     email:str

# @app.post(
#     "/customers/",
#     response_model=customerOut,
#     status_code=status.HTTP_201_CREATED
# )
# def create_customer(customer:customerIn):
#     saved={"id":7, **customer.model_dump()}
#     return saved


# ###### create a model and place to store it

# class MenuItem(BaseModel):
#     name:str
#     price:float
#     available:bool =True

# menu:dict[int,MenuItem]={
#     1:MenuItem(name="chocolate Cake",price=18.0),
#     2:MenuItem(name="vanila Cake",price=7.0),
# }

# ### read Item
# @app.get("/menu/")
# def List_item():
#     return menu

# @app.get("/menu/item/{item_id}")
# def read_item(item_id:int):
#     if item_id not in menu:
#         raise HTTPException(status_code=404,detail="Menu Item not found")
#     return menu[item_id]

# #### put & patch ## put replace the whole item
# @app.put("/menu/item/{item_id}")
# def replace_item(item_id:int, item:MenuItem):
#     if item_id not in menu:
#         raise HTTPException(status_code=404,detail="Menu item not found")
#     menu[item_id]=item
#     return menu[item_id]

# ### pathch replce the particular item
# class MenuItemUpdate(BaseModel):
#     name: str | None = None
#     price: float | None = None
#     available: bool | None = None
# @app.patch("/menu/item/{item_id}")
# def update_item(item_id: int, changes: MenuItemUpdate):

#     if item_id not in menu:
#         raise HTTPException(
#             status_code=404,
#             detail="Menu Item not found"
#         )

#     menu[item_id] = menu[item_id].model_copy(
#         update=changes.model_dump(exclude_unset=True)
#     )

#     return menu[item_id]

# ##### delete 
# @app.delete("/menu/item/{item_id}")
# def delete_item(item_id: int):

#     if item_id not in menu:
#         raise HTTPException(
#             status_code=404,
#             detail="Menu Item not found"
#         )

#     deleted_item = menu.pop(item_id)

#     return {
#         "message": "Menu Item deleted successfully",
#         "item": deleted_item
#     }

# #### fastapi dependancy
# def pagination(skip: int = 0, limit: int = 2):
#     return {
#         "skip": skip,
#         "limit": limit
#     }

# @app.get("/menu")
# def list_menu(page: dict = Depends(pagination)):
#     items = [
#         "Chocolate Cake",
#         "Vanilla Cake",
#         "Coffee",
#         "Garlic Bread",
#         "Hot Chocolate"
#     ]

#     return items[
#         page["skip"] : page["skip"] + page["limit"]
#     ]

# ### yield
# def getdb():
#     print("opening database")
#     db={"connected":True}
#     try:
#         yield db
#     finally:
#         print("clossing connection")

# @app.get("/menu-db")
# def list_menu(db=Depends(getdb)):
#     return{
#         "message":"menu returned",
#         "db":db
#     }

# #### authentication  login
# ### usig auth2 authentication password

# oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")
# USERS={
#     "heena":{
#         "username":"heena",
#         "password":"Password123"
#     }
# }
# @app.post("/token")
# def login(
#     form:Annotated[OAuth2PasswordRequestForm,
#         Depends()]
# ):
#     user=USERS.get(form.username)
#     if not user:
#         raise HTTPException(
#             status_code=404,detail="Invalid Credentials"
#         )
#     if form.password!=user["password"]:
#         raise HTTPException(status_code=404,detail="invalid credentials")
    
#     return {
#         "access_token": "abc123",
#         "token_type": "bearer"
#     }
    
#     ######  return token when user get
# def get_current_user(
#     token: Annotated[str, Depends(oauth2_scheme)]):
#         return USERS.get("heena")
# @app.get("/profile")
# def profile(
#         current_user=Depends(get_current_user)
#     ):
#         return current_user




# ##################Database
# from sqlmodel import select

# class MenuItemDB(SQLModel, table=True):
#     id: int | None = Field(default=None, primary_key=True)
#     name: str = Field(index=True)
#     price: float
#     available: bool = True

# engine = create_engine(
#     "sqlite:///database.db",
#     connect_args={"check_same_thread": False}
# )

# def get_session():
#     with Session(engine) as session:
#         yield session

# SessionDep = Annotated[Session, Depends(get_session)]

# @app.post("/menu-item-database/", status_code=201)
# def create_db_item(item: MenuItem, session: SessionDep):
#     db_item = MenuItemDB(**item.model_dump())   # Pydantic model -> table model
#     session.add(db_item)
#     session.commit()
#     session.refresh(db_item)
#     return db_item

# @app.get("/menu-database/")
# def list_db_items(session: SessionDep, limit: int = 10):
#     return session.exec(select(MenuItemDB).limit(limit)).all()

# @app.get("/get-menu-database/{item_id}")
# def read_db_item(item_id: int, session: SessionDep):
#     item = session.get(MenuItemDB, item_id)
#     if not item:
#         raise HTTPException(status_code=404, detail="Menu Item not found")
#     return item

# @app.delete("/delete-menu-database/{item_id}")
# def delete_db_item(item_id: int, session: SessionDep):
#     item = session.get(MenuItemDB, item_id)
#     if not item:
#         raise HTTPException(status_code=404, detail="Menu Item not found")
#     session.delete(item)
#     session.commit()
#     return {"message": "Menu Item deleted successfully"}

# #### Async function
# import asyncio
# import time
# from fastapi import Request
# @app.get("/oven")
# async def oven():
#     await asyncio.sleep(1)
#     return{"baked":True}

# @app.middleware("http")
# async def add_process_time_header(request:Request,call_next):
#     start=time.perf_counter()
#     response=await call_next(Request)
#     duration=time.perf_counter()-start
#     response.headers["X-Process-Time"]=f"{duration:.3f}"
#     return response