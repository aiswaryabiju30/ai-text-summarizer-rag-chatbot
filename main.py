import os
import shutil
from fastapi import UploadFile, File
from rag import load_pdf, answer_question
from fastapi import FastAPI
from pydantic import BaseModel
from model import summarize

app = FastAPI()

class TextInput(BaseModel):
    text: str

@app.get("/")
def home():
    return {"message": "Text Summarizer is Running!"}

@app.post("/summarize")
def get_summary(input: TextInput):
    summary = summarize(input.text)
    return {"summary": summary}

@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    temp_path = f"temp_{file.filename}"
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    chunks = load_pdf(temp_path)
    os.remove(temp_path)
    return {"message": f"PDF uploaded! {chunks} chunks created."}

class Question(BaseModel):
    question: str

@app.post("/ask")
def ask_question(input: Question):
    answer = answer_question(input.question)
    return {"answer": answer}