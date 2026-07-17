from fastapi import FastAPI

app = FastAPI(title=`"Credit Decision API`")

@app.get(`"/`")
def health_check():
    return {`"status`": `"active`", `"model`": `"credit_approval`"}