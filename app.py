import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from pymongo import MongoClient
from datetime import datetime
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Load environment variables
load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")
mongo_uri = os.getenv("MONGODB_URI")

# MongoDB Connection
client = MongoClient(mongo_uri)
db = client["chatbot"]
collection = db["users"]

app = FastAPI()

class ChatRequest(BaseModel):
    user_id: str
    question: str

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True
)

# Prompt Template
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a diet specialist. Give diet and nutrition advice only."),
        MessagesPlaceholder(variable_name="history"),
        ("user", "{question}")
    ]
)

# LLM Setup
llm = ChatGroq(
    api_key=groq_api_key,
    model="openai/gpt-oss-20b"
)

chain = prompt | llm


# Function to get last 6 messages (memory)
def get_history(user_id):
    chats = collection.find(
        {"user_id": user_id}
    ).sort("timestamp", -1).limit(6)

    history = []

    # Reverse to maintain correct chronological order
    for chat in reversed(list(chats)):
        history.append({
            "role": chat["role"],
            "content": chat["message"]
        })

    return history  # Always returns list

@app.get("/") #root route
def home():
    return {"message": "welcome to Diet Specialist Chatbot API!"}

@app.post("/chatbot")
def chatbot(request: ChatRequest):
    history = get_history(request.user_id)

    # Generate response
    response = chain.invoke({
        "history": history,
        "question": request.question
    })

    # Store user message
    collection.insert_one({
        "user_id":request.user_id,
        "role": "user",
        "message": request.question,
        "timestamp": datetime.utcnow()
    })

    # Store assistant message
    collection.insert_one({
        "user_id": request.user_id,
        "role": "assistant",
        "message": response.content,
        "timestamp": datetime.utcnow()
    })

    return {"response": response.content}

