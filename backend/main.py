from services.cv_parser import process_cv_file
from fastapi import FastAPI, UploadFile, File, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import json
from database import connect_to_mongo, close_mongo_connection, get_db

# Lifespan events alternative or on_event (using on_event for simplicity here)
app = FastAPI(title="AI Voice Interviewer API", version="1.0")

@app.on_event("startup")
async def startup_db_client():
    await connect_to_mongo()

@app.on_event("shutdown")
async def shutdown_db_client():
    await close_mongo_connection()

# CORS for Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    return {"message": "AI Voice Interviewer API is running"}

@app.post("/jobs")
async def create_job(job_data: dict):
    db = get_db()
    result = await db["jobs"].insert_one(job_data)
    # convert ObjectId to string for JSON serialization
    job_data["_id"] = str(result.inserted_id)
    return {"status": "success", "job": job_data}

@app.post("/candidates/cv")
async def upload_cv(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Seuls les fichiers PDF sont acceptés (Max 10 Mo).")
    
    # Read file bytes
    content = await file.read()
    
    # Process CV
    try:
        profile = process_cv_file(content)
        return {"status": "success", "profile": profile.model_dump()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

from services.orchestrator import InterviewSession, InterviewState

# Store active sessions in memory (for MVP demo purposes)
active_sessions: dict[str, InterviewSession] = {}

@app.websocket("/sessions/{session_id}/audio")
async def websocket_endpoint(websocket: WebSocket, session_id: str):
    await websocket.accept()
    
    # Init session
    if session_id not in active_sessions:
        active_sessions[session_id] = InterviewSession(
            session_id=session_id, 
            job_id="dummy_job_id", 
            candidate_id="dummy_candidate_id"
        )
    
    session = active_sessions[session_id]
    
    try:
        while True:
            # In reality, this would receive audio bytes and pass to ASR
            data = await websocket.receive_text() # Changed to text for easy MVP testing if needed, or keep bytes
            
            # Simulated ASR output
            transcription = data if data else "..." 
            
            # State Machine progression
            next_state = session.next_action(candidate_response=transcription)
            llm_prompt = session.generate_prompt()
            
            # TODO: Call Qwen3.5-9B with llm_prompt
            # TODO: Call Qwen3-TTS with LLM response
            
            response = {
                "type": "orchestration",
                "state": next_state.value,
                "transcription": transcription,
                "llm_instruction": llm_prompt
            }
            await websocket.send_text(json.dumps(response))
            
            if next_state == InterviewState.FINISH:
                await websocket.close()
                break
                
    except WebSocketDisconnect:
        print(f"Session {session_id} disconnected")

@app.get("/sessions/{session_id}/report")
def get_report(session_id: str):
    # TODO: Generate report from LLM extraction
    return {"session_id": session_id, "status": "completed", "report": {}}

@app.delete("/sessions/{session_id}")
def delete_session(session_id: str):
    # TODO: Delete data for privacy compliance
    return {"status": "deleted"}

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
