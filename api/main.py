"""HTTP API and demo page.

uvicorn api.main:app --port 8000
POST /extract        multipart image -> ExtractionResult JSON
POST /extract/debug  same, plus OCR word boxes and entity spans (used by the demo page)
POST /ask            question about the prescription store -> answer with Rx-N citations (M7)
GET  /patients       patients in the store
POST /prescriptions  save an extraction result for a new or existing patient (if writes are on)
GET  /prescriptions/{id}  one stored prescription
GET  /health         engine/extractor info
GET  /               demo page (app/static/index.html)
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

from rxparse import __version__
from rxparse.bot import QueryBot
from rxparse.config import Settings, load_settings
from rxparse.pipeline import Pipeline, PipelineRun
from rxparse.schema import ExtractionResult
from rxparse.store import add_patient, connect, init_db, list_patients, save_result

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
Upload = Annotated[UploadFile, File(description="Prescription image (JPEG, PNG, WebP, BMP)")]
STATIC_DIR = Path(__file__).resolve().parent.parent / "app" / "static"
DISCLAIMER = (
    "Portfolio/research project. Not a medical device; outputs must not be used for dispensing "
    "or clinical decisions."
)


class Health(BaseModel):
    status: str
    version: str
    ocr_engine: str
    extractor: str
    lexicon_size: int
    store_writes: bool  # whether POST /prescriptions is enabled


class DebugWord(BaseModel):
    text: str
    box: tuple[int, int, int, int]
    confidence: float


class DebugEntity(BaseModel):
    label: str
    start: int
    end: int
    text: str


class DebugResult(BaseModel):
    result: ExtractionResult
    words: list[DebugWord]
    entities: list[DebugEntity]
    image_width: int  # size of the preprocessed image the boxes refer to
    image_height: int


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)


class AskResponse(BaseModel):
    answer: str
    refused: bool
    citations: list[str]
    unverified_citations: list[str]
    tool_calls: int
    ms: float


class NewPatient(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    date_of_birth: date | None = None
    sex: Literal["F", "M", "X"] | None = None


class SaveRequest(BaseModel):
    """Store an extraction result. Give either patient_id or new_patient."""

    patient_id: int | None = None
    new_patient: NewPatient | None = None
    prescribed_on: date
    doctor: str | None = Field(None, max_length=100)
    source_image: str | None = Field(None, max_length=200)
    result: ExtractionResult

    @model_validator(mode="after")
    def _one_patient(self) -> SaveRequest:
        if (self.patient_id is None) == (self.new_patient is None):
            raise ValueError("Give exactly one of patient_id or new_patient")
        if self.new_patient and not self.new_patient.name.strip():
            raise ValueError("Patient name is empty")
        if not self.result.medications:
            raise ValueError("Nothing to save: no medications")
        return self


class SaveResponse(BaseModel):
    prescription_id: str
    patient_id: int
    patient: str


def create_app(
    pipeline: Pipeline | None = None,
    bot: QueryBot | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    """Build the app. Models load once at startup; tests can pass a ready-made pipeline."""
    state: dict = {"bot": bot}
    cfg = settings or load_settings()
    db_path = cfg.paths.db_path

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        state["pipeline"] = pipeline or Pipeline(load_settings())
        yield
        state.pop("pipeline", None)

    app = FastAPI(
        title="Prescription Reader", version=__version__, description=DISCLAIMER, lifespan=lifespan
    )

    def run(image: UploadFile) -> PipelineRun:
        data = image.file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "Image larger than 10 MB")
        if not data:
            raise HTTPException(400, "Empty upload")
        try:
            return state["pipeline"].run_detailed(data)
        except ValueError as exc:
            raise HTTPException(400, f"Could not read image: {exc}") from exc

    @app.get("/health", response_model=Health)
    def health() -> Health:
        p = state["pipeline"]
        return Health(
            status="ok",
            version=__version__,
            ocr_engine=p.engine.name,
            extractor=p.extractor.name,
            lexicon_size=len(p.lexicon) if p.lexicon else 0,
            store_writes=cfg.store.allow_writes,
        )

    # Plain `def` endpoints: FastAPI runs them in a thread pool, so CPU-bound OCR doesn't block
    # the event loop.
    @app.post("/extract", response_model=ExtractionResult)
    def extract(image: Upload) -> ExtractionResult:
        return run(image).result

    @app.post("/extract/debug", response_model=DebugResult)
    def extract_debug(image: Upload) -> DebugResult:
        r = run(image)
        h, w = r.image.shape[:2]
        return DebugResult(
            result=r.result,
            # LLM engines give no word boxes (empty placeholders), so there is nothing to draw.
            words=[
                DebugWord(text=x.text, box=x.box, confidence=x.confidence)
                for x in r.ocr.words
                if x.box[2] > x.box[0] and x.box[3] > x.box[1]
            ],
            entities=[DebugEntity(**vars(e)) for e in r.entities],
            image_width=w,
            image_height=h,
        )

    def get_bot() -> QueryBot:
        if state["bot"] is None:
            try:  # built on first use: needs the seeded database and GEMINI_API_KEY
                state["bot"] = QueryBot.from_settings(load_settings())
            except FileNotFoundError as exc:
                raise HTTPException(503, str(exc)) from exc
            except Exception as exc:  # e.g. no API key
                raise HTTPException(503, f"Query bot unavailable: {exc}") from exc
        return state["bot"]

    @app.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest) -> AskResponse:
        try:
            a = get_bot().ask(req.question)
        except RuntimeError as exc:  # every model busy or out of quota
            raise HTTPException(503, str(exc)) from exc
        return AskResponse(
            answer=a.answer,
            refused=a.refused,
            citations=[f"Rx-{i}" for i in a.citations],
            unverified_citations=[f"Rx-{i}" for i in a.unverified_citations],
            tool_calls=len(a.tool_calls),
            ms=a.ms,
        )

    @app.get("/patients")
    def patients() -> list[dict]:
        if not db_path.exists():
            return []
        return list_patients(connect(db_path, read_only=True))

    @app.post("/prescriptions", response_model=SaveResponse, status_code=201)
    def save_prescription(req: SaveRequest) -> SaveResponse:
        if not cfg.store.allow_writes:
            raise HTTPException(403, "Saving is turned off on this server (store.allow_writes)")
        conn = connect(db_path)
        try:
            init_db(conn)
            if req.new_patient:
                p = req.new_patient
                dob = p.date_of_birth.isoformat() if p.date_of_birth else None
                patient_id, name = add_patient(conn, p.name.strip(), dob, p.sex), p.name.strip()
            else:
                row = conn.execute(
                    "SELECT id, name FROM patients WHERE id = ?", (req.patient_id,)
                ).fetchone()
                if row is None:
                    raise HTTPException(404, f"No patient {req.patient_id}")
                patient_id, name = row["id"], row["name"]
            used = state["pipeline"].settings
            rx_id = save_result(
                conn,
                req.result,
                patient_id=patient_id,
                prescribed_on=req.prescribed_on.isoformat(),
                doctor=(req.doctor or "").strip() or None,
                source_image=req.source_image,
                ocr_engine=used.ocr.engine,
                extractor=used.ner.extractor,
            )
        finally:
            conn.close()
        return SaveResponse(prescription_id=f"Rx-{rx_id}", patient_id=patient_id, patient=name)

    @app.get("/prescriptions/{prescription_id}")
    def prescription(prescription_id: str) -> dict:
        """One stored prescription (read-only), for showing a cited Rx-N in the demo."""
        result = get_bot().tools.call("get_prescription", {"prescription_id": prescription_id})
        if "error" in result:
            raise HTTPException(404, result["error"])
        return result

    if STATIC_DIR.exists():
        app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="demo")
    return app


app = create_app()
