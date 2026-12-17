from pathlib import Path

path = Path("backend/api.py")

content = path.read_text(encoding="utf-8")

# Add FileResponse import
if "from fastapi.responses import FileResponse" not in content:
    content = content.replace(
        "from fastapi import FastAPI, HTTPException",
        "from fastapi import FastAPI, HTTPException\nfrom fastapi.responses import FileResponse"
    )

# Add dashboard route
if '@app.get("/dashboard")' not in content:
    content += '''

@app.get("/dashboard")
def dashboard():
    return FileResponse("frontend/index.html")
'''

path.write_text(content, encoding="utf-8")

print("Dashboard connected successfully!")
