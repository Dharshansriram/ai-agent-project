from fastapi import FastAPI, HTTPException, Request
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from agent import run_agent
import uvicorn

app = FastAPI()
templates = Jinja2Templates(directory="templates")

# Workaround for Python 3.14 + Jinja2 LRU cache incompatibility
# Jinja2's LRUCache uses tuples as dict keys which Python 3.14 disallows.
# Replace it with a no-op cache that always returns None (cache miss).
class _NoCache:
    def get(self, key): return None
    def setdefault(self, key, value): return value
    def __contains__(self, key): return False
    def __setitem__(self, key, value): pass
    def __getitem__(self, key): return None

templates.env.cache = _NoCache()


class AgentRequest(BaseModel):
    prompt: str

class AgentResponse(BaseModel):
    response: str


@app.get("/")
async def mainpage(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


@app.post("/agent", response_model=AgentResponse)
async def invoke_agent(request: AgentRequest):
    try:
        if not request.prompt.strip():
            raise HTTPException(status_code=400, detail="Prompt cannot be empty")

        result = run_agent(request.prompt)

        return AgentResponse(response=result)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error invoking agent: {str(e)}")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=5000)
