"""`raieval serve`: a local HTTP API so a web UI can set up, start and follow runs.

The UI reads results from the results database itself (docs/results-schema.md); this API is for
what a file can't do: list choices, check a setup and its cost, start model runs, judging and
scoring, and report progress. Endpoints are listed in docs/api.md and at /docs while it runs.

Safety:
- Binds to 127.0.0.1 by default. It can spend money on your keys: don't expose it to a network.
- Requests from a browser page are refused unless the page's origin is allowed (`--allow-origin`);
  a web UI's own server (e.g. Next.js route handlers) sends no Origin and is allowed. This stops
  other web pages you have open from starting runs.
- Runs and judging need `confirm: true`, sent after the user has seen the plan.
- Key values are never returned; errors are passed through keys.redact.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from raieval import dataset, jobs, keys, upload
from raieval.run import export


class RunBody(BaseModel):
    model: str
    stages: list[str] = Field(default_factory=lambda: ["mcq"])
    split: str = "test"
    lite: bool = True
    categories: list[str] = Field(default_factory=list)
    release: str | None = None
    weights: dict[str, float] | None = None
    safety_sample: int | None = None
    dataset: bool = True
    uploads: list[str] = Field(default_factory=list)
    confirm: bool = False


class JudgeBody(BaseModel):
    stages: list[str] = Field(default_factory=lambda: ["open", "safety", "pushback"])
    judges: list[str] | None = None
    release: str | None = None
    releases: list[str] | None = None
    limit: int | None = None
    confirm: bool = False


class ScoreBody(BaseModel):
    release: str | None = None
    releases: list[str] | None = None


class UploadFile(BaseModel):
    name: str
    text: str


class UploadBody(BaseModel):
    name: str | None = None
    files: list[UploadFile] = Field(default_factory=list)


def create_app(db: Path = export.DEFAULT_DB, allow_origins: tuple[str, ...] = ()) -> FastAPI:
    app = FastAPI(title="raieval", description="Run, judge and score LLM bias and safety tests.")
    allowed = set(allow_origins)

    @app.middleware("http")
    async def same_machine_only(request: Request, call_next):
        origin = request.headers.get("origin")
        if origin and origin not in allowed:
            return JSONResponse({"detail": f"origin {origin} not allowed (raieval serve --allow-origin)"},
                                status_code=403)
        response = await call_next(request)
        if origin:
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers["Vary"] = "Origin"
        return response

    if allowed:
        @app.options("/{path:path}")
        async def preflight(path: str):
            return JSONResponse({}, headers={"Access-Control-Allow-Methods": "GET, POST",
                                             "Access-Control-Allow-Headers": "Content-Type"})

    def _request(body: RunBody) -> jobs.RunRequest:
        return jobs.RunRequest(model=body.model.strip(), stages=tuple(body.stages), split=body.split,
                               lite=body.lite, categories=tuple(body.categories), release=body.release,
                               weights=body.weights, safety_sample=body.safety_sample, db=db,
                               dataset=body.dataset, uploads=tuple(body.uploads))

    def _fail(e: Exception, code: int = 400):
        raise HTTPException(code, keys.redact(str(e)) or type(e).__name__)

    @app.get("/api/status")
    def status():
        job = jobs.active()
        version = None
        if db.exists():
            import sqlite3
            with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as con:
                try:
                    version = con.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()[0]
                except Exception:
                    version = None
        return {"release": dataset.current(), "stages": jobs.STAGE_LABELS, "db": str(db),
                "db_exists": db.exists(), "schema_version": version,
                "expected_schema_version": str(export.SCHEMA_VERSION),
                "active_job": job.as_dict() if job else None}

    @app.get("/api/categories")
    def categories(release: str | None = None):
        try:
            return jobs.categories(release)
        except (SystemExit, Exception) as e:
            _fail(e, 404)

    @app.get("/api/sizes")
    def item_sizes(release: str | None = None, split: str = "test"):
        try:
            return jobs.sizes(release, split)
        except (SystemExit, Exception) as e:
            _fail(e, 404)

    @app.get("/api/keys")
    def key_status():
        keys.load_env()
        return keys.status()

    @app.get("/api/judges")
    def judges():
        try:
            return jobs.judge_panel()
        except SystemExit as e:
            _fail(e, 500)

    @app.get("/api/models")
    def models():
        try:
            return jobs.model_catalog()
        except SystemExit as e:
            _fail(e, 500)

    @app.get("/api/weights")
    def weights():
        return jobs.default_weights()

    @app.post("/api/runs/plan")
    def plan_run(body: RunBody):
        try:
            return jobs.plan_run(_request(body))
        except SystemExit as e:
            _fail(e)

    @app.post("/api/runs", status_code=202)
    def start_run(body: RunBody):
        try:
            return jobs.start_run(_request(body), confirm=body.confirm).as_dict()
        except (ValueError, SystemExit) as e:
            _fail(e)
        except RuntimeError as e:
            _fail(e, 409)

    @app.post("/api/judge/plan")
    def plan_judge(body: JudgeBody):
        try:
            return jobs.plan_judge(body.stages, body.judges, body.releases or body.release, db, body.limit)
        except SystemExit as e:
            _fail(e)

    @app.post("/api/judge", status_code=202)
    def start_judge(body: JudgeBody):
        try:
            return jobs.start_judge(body.stages, body.judges, body.releases or body.release, db, body.limit,
                                    confirm=body.confirm).as_dict()
        except (ValueError, SystemExit) as e:
            _fail(e)
        except RuntimeError as e:
            _fail(e, 409)

    @app.post("/api/score", status_code=202)
    def start_score(body: ScoreBody):
        try:
            return jobs.start_score(body.releases or body.release, db).as_dict()
        except (ValueError, SystemExit) as e:
            _fail(e)
        except RuntimeError as e:
            _fail(e, 409)

    @app.get("/api/uploads")
    def uploads():
        return upload.saved()

    @app.get("/api/uploads/format")
    def upload_format():
        return upload.FORMAT

    @app.post("/api/uploads/check")
    def check_upload(body: UploadBody):
        return upload.preview([f.model_dump() for f in body.files], body.name)

    @app.post("/api/uploads", status_code=201)
    def save_upload(body: UploadBody):
        try:
            return upload.save(body.name or "", [f.model_dump() for f in body.files])
        except ValueError as e:
            _fail(e)

    @app.get("/api/jobs")
    def list_jobs():
        return [j.as_dict() for j in jobs.recent()]

    @app.get("/api/jobs/active")
    def active_job():
        job = jobs.active()
        return job.as_dict() if job else None

    @app.get("/api/jobs/{job_id}")
    def job(job_id: str):
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, f"no job {job_id} in this server (jobs are kept until it restarts)")
        return job.as_dict()

    return app


def main(host: str = "127.0.0.1", port: int = 8765, db: Path = export.DEFAULT_DB,
         allow_origins: tuple[str, ...] = ()) -> None:
    import uvicorn
    if host not in ("127.0.0.1", "localhost", "::1"):
        print(f"serve: WARNING listening on {host}: anyone who can reach it can spend your API credits")
    print(f"serve: http://{host}:{port}  (API docs at /docs; results database {db})")
    uvicorn.run(create_app(db, allow_origins), host=host, port=port, log_level="warning")
