from typing import Annotated
from fastapi import FastAPI, Query

app=FastAPI()

@app.get("/search")
def searchmenu(
    q: Annotated[str |None,Query(min_length=3,max_length=30)]=None,
    max_price:Annotated[float,Query(gt=0,le=100)]=100,
):
    return{"query":q,"max_price":max_price}
    
