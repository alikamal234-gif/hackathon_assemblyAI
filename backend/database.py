from motor.motor_asyncio import AsyncIOMotorClient
import os

MONGODB_URL = os.getenv("MONGODB_URL", "mongodb://localhost:27017")
MONGO_DB_NAME = os.getenv("MONGO_DB_NAME", "interview_db")

class Database:
    client: AsyncIOMotorClient = None
    db = None

db_instance = Database()

async def connect_to_mongo():
    print(f"Connecting to MongoDB at {MONGODB_URL}...")
    db_instance.client = AsyncIOMotorClient(MONGODB_URL)
    db_instance.db = db_instance.client[MONGO_DB_NAME]
    print("Connected to MongoDB!")

async def close_mongo_connection():
    if db_instance.client is not None:
        db_instance.client.close()
        print("MongoDB connection closed.")

def get_db():
    return db_instance.db
