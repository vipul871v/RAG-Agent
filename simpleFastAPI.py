from fastapi import FastAPI
from pydantic import BaseModel

class rootSchema(BaseModel):
    name: str
    userID: int

app = FastAPI()

@app.get('/test')
def root(requestData: rootSchema):
    return {"message: hello"}