"""FastAPI推理服务"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from mes_mold.config.settings import AppConfig
from mes_mold.inference.generator import InferenceEngine

logger = logging.getLogger(__name__)


class RouteRequest(BaseModel):
    mold_type: str = Field(..., description="模具类型")
    cavity: str = Field(..., description="模腔数")
    material: str = Field(..., description="材质")


class RouteResponse(BaseModel):
    route: str
    hours: dict


class HoursRequest(BaseModel):
    mold_type: str = Field(..., description="模具类型")
    process: str = Field(..., description="工序名称")


class HoursResponse(BaseModel):
    hours: str


class IssueRequest(BaseModel):
    symptom: str = Field(..., description="异常现象")
    mold_type: Optional[str] = Field(None, description="模具类型")
    process: Optional[str] = Field(None, description="工序名称")


class IssueResponse(BaseModel):
    cause: str
    solution: str


class GenerateResponse(BaseModel):
    prompt: str
    generated: str
    finish_reason: str
    usage: dict


class TermMapRequest(BaseModel):
    text: str
    domain: Optional[str] = None


class TermMapResponse(BaseModel):
    original: str
    standardized: str


class HealthResponse(BaseModel):
    status: str
    device: str
    model_loaded: bool


class MESApiServer:
    """MES模型API服务"""

    def __init__(self, config: AppConfig):
        self.config = config
        self.engine = InferenceEngine(config)
        self.term_mapping: dict = {}
        self.app = FastAPI(
            title="模具MES微缩Transformer模型 API",
            description="提供工艺路线生成、工时估算、异常分析等推理服务",
            version="1.0.0",
        )
        self._load_resources()
        self._setup_routes()

    def _load_resources(self):
        term_map_path = Path(self.config.paths.model_save).parent.parent / "configs" / "term_mapping.json"
        if term_map_path.exists():
            self.term_mapping = json.loads(term_map_path.read_text(encoding="utf-8"))
            logger.info("术语映射表加载完成")

        try:
            self.engine.load()
        except FileNotFoundError:
            logger.warning("模型文件不存在，服务启动但推理不可用")

    def _setup_routes(self):
        app = self.app

        @app.get("/health", response_model=HealthResponse)
        async def health():
            return HealthResponse(
                status="ok",
                device=str(self.engine.device),
                model_loaded=self.engine.model is not None,
            )

        def _predict(prompt: str) -> str:
            if self.engine.generator is None:
                raise HTTPException(status_code=503, detail="模型未加载")
            return self.engine.predict(
                prompt=prompt,
                max_new_tokens=80,
                temperature=0.3,
                top_k=3,
                repetition_penalty=1.3,
            )

        @app.post("/route", response_model=RouteResponse)
        async def route(req: RouteRequest):
            prompt = f"|task|route|{req.mold_type}|{req.cavity}|{req.material}|output|"
            text = _predict(prompt)
            text = text.replace(prompt, "").strip()
            parts = text.split("|end|")
            route_str = parts[0] if parts else ""
            return RouteResponse(route=route_str, hours={})

        @app.post("/hours", response_model=HoursResponse)
        async def hours(req: HoursRequest):
            prompt = f"|task|hours|{req.mold_type}|{req.process}|output|"
            text = _predict(prompt)
            text = text.replace(prompt, "").strip()
            parts = text.split("|end|")
            hours_str = parts[0] if parts else ""
            return HoursResponse(hours=hours_str)

        @app.post("/issue", response_model=IssueResponse)
        async def issue(req: IssueRequest):
            mold_or_proc = req.mold_type or req.process or ""
            prompt = f"|task|issue|{req.symptom}|{mold_or_proc}|output|"
            text = _predict(prompt)
            text = text.replace(prompt, "").strip()
            parts = text.split("|end|")
            content = parts[0] if parts else ""
            cause, _, solution = content.partition("|处理建议|")
            return IssueResponse(cause=cause, solution=solution)

        @app.post("/generate", response_model=GenerateResponse)
        async def generate(req: GenerateRequest):
            try:
                text = _predict(req.prompt)
                return GenerateResponse(
                    prompt=req.prompt,
                    generated=text,
                    finish_reason="stop",
                    usage={"prompt_tokens": len(req.prompt), "completion_tokens": len(text)},
                )
            except Exception as e:
                logger.exception("推理失败")
                raise HTTPException(status_code=500, detail=str(e))

        @app.post("/map-terms", response_model=TermMapResponse)
        async def map_terms(req: TermMapRequest):
            standardized = self._standardize(req.text, req.domain)
            return TermMapResponse(original=req.text, standardized=standardized)

    def _standardize(self, text: str, domain: Optional[str] = None) -> str:
        if not self.term_mapping:
            return text

        result = text
        for category, mapping in self.term_mapping.items():
            if domain and not category.startswith(domain):
                continue
            for alias, standard in mapping.items():
                result = result.replace(alias, standard)
        return result
