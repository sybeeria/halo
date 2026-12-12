"""HTTP workbench. Only short-lived server-side programs can be edited or repaired."""

import json
import secrets
import time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from competition.cad.drawing import extend_report
from competition.demo.parameters import parameters, revise
from competition.demo.protocol import MAX_BODY_BYTES, validate_request
from competition.demo.revision import EXPLANATIONS, feedback, needs_repair, rank, repair_messages, review

HERE = Path(__file__).resolve().parent
ARCHIVES = {row["id"]: row for row in json.loads((HERE / "archives.json").read_text())}
SESSION_SECONDS = 20 * 60
MAX_SESSIONS = 128


def assess(spec, code, build):
    return extend_report(spec, build.get("metrics"), review(spec, code, build))


def _improves(candidate, previous):
    if rank(candidate) <= rank(previous):
        return False

    # Losing a measurement is not evidence of fixing it. Keep the study's frozen rank unchanged.
    def evidence(report):
        checks = [row for row in report["checks"] if row["status"] != "unknown"]
        return Counter(c["feature"] for c in checks), Counter(c["feature"] for c in checks if c["status"] == "match")

    measured, matched = evidence(previous)
    new_measured, new_matched = evidence(candidate)
    return measured <= new_measured and matched <= new_matched


class RequestError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


@dataclass
class Session:
    spec: str
    code: str | None
    report: dict
    origin: str
    expires: float
    repairable: bool
    edits: int = 0


class Workbench:
    """One event loop owns the sessions. Inference has a separate shared quota."""

    def __init__(self, build, generate=None, *, clock=time.monotonic):
        self.build = build
        self.generate = generate
        self.clock = clock
        self.sessions = {}
        self.recent = deque()

    def _admit(self):
        now = self.clock()
        while self.recent and self.recent[0] <= now - 60:
            self.recent.popleft()
        if len(self.recent) >= 60:
            raise RequestError(429, "Too many rebuilds. Wait a minute and try again.")
        self.recent.append(now)
        for token in list(self.sessions):
            if self.sessions[token].expires <= now:
                del self.sessions[token]

    def _session(self, token):
        job = self.sessions.get(token) if isinstance(token, str) else None
        if not job:
            raise RequestError(410, "The editing session expired. Load the example again or generate a new part.")
        return job

    def _save(self, spec, code, build, origin, *, allow_repair=True):
        if len(self.sessions) >= MAX_SESSIONS:
            del self.sessions[next(iter(self.sessions))]
        token = secrets.token_urlsafe(24)
        report = assess(spec, code, build)
        self.sessions[token] = Session(
            spec,
            code,
            report,
            origin,
            self.clock() + SESSION_SECONDS,
            bool(allow_repair and self.generate and needs_repair(report)),
        )
        return token

    def _result(self, token, build, *, edit=None, values=None, note=None):
        job = self._session(token)
        code = edit if edit is not None else job.code
        report = assess(job.spec, code, build) if edit is not None else job.report
        controls = parameters(job.code) if not build.get("error") else []
        changes = []
        for control in controls:
            name = control["name"]
            if values and name in values and values[name] != control["value"]:
                changes.append(
                    {"name": name, "before": control["value"], "after": values[name], "unit": control["unit"]}
                )
                control["value"] = values[name]
        data = {
            **build,
            **report,
            "origin": "edited" if edit is not None else job.origin,
            "token": token,
            "spec": job.spec,
            "code": code,
            "parameters": controls,
            "changes": changes,
            "can_repair": job.repairable and edit is None,
        }
        if note:
            data["repair_note"] = note
        if report.get("error"):
            data["error"] = EXPLANATIONS[report["error"]]
        return data

    async def _repair(self, token, *, first=None):
        job = self._session(token)
        if not self.generate or not job.repairable:
            raise RequestError(409, "There is no repair available for this result.")
        # Consume before awaiting the GPU. Concurrent requests cannot buy a second attempt.
        job.repairable = False
        messages = repair_messages(job.spec, job.code, job.report)
        try:
            attempt = await self.generate(job.spec, messages)
        except Exception as error:
            # Only a rejected reservation is known not to have consumed a generation.
            job.repairable = isinstance(error, RequestError) and error.status == 429
            note = str(error) if job.repairable else "The repair service did not respond. Kept the original program."
            return self._result(token, first or await self._original(job), note=note)
        candidate = assess(job.spec, attempt.get("code"), attempt)
        if _improves(candidate, job.report):
            revised = self._save(job.spec, attempt.get("code"), attempt, "repaired", allow_repair=False)
            return self._result(
                revised,
                attempt,
                note="Before repair\n" + feedback(job.report),
            )
        return self._result(
            token,
            first or await self._original(job),
            note="Kept the first program. The repair did not improve the partial checks.",
        )

    async def _original(self, job):
        return {"error": job.report["error"]} if job.report.get("error") else await self.build(job.code)

    async def run(self, action, payload):
        fields = {
            "example": {"id"},
            "generate": {"spec", "auto_repair", "samples"},
            "edit": {"token", "values"},
            "repair": {"token"},
        }
        if action not in fields or not isinstance(payload, dict) or payload.keys() - fields[action]:
            raise RequestError(422, "Unexpected fields. Send a description or use the displayed controls.")
        self._admit()
        if action == "example":
            ident = payload.get("id")
            item = ARCHIVES.get(ident) if isinstance(ident, str) else None
            if not item:
                raise RequestError(404, "Unknown example.")
            output = await self.build(item["code"])
            token = self._save(item["spec"], item["code"], output, "archive")
            note = None
            if item["original_grade"] != "ok":
                note = "The archived program failed the full reference comparison. Its pocket and slot overlap."
            return self._result(token, output, note=note)
        if action == "edit":
            token = payload.get("token")
            job = self._session(token)
            if job.edits >= 60:
                raise RequestError(429, "Edit limit reached. Start a new session.")
            if not job.code or job.report.get("error") or not payload.get("values"):
                raise RequestError(422, "Edit a parameter of a successfully built part.")
            try:
                code = revise(job.code, payload["values"])
            except ValueError as error:
                raise RequestError(422, str(error)) from error
            job.edits += 1
            return self._result(token, await self.build(code), edit=code, values=payload["values"])
        if not self.generate:
            raise RequestError(403, "This preview only rebuilds recorded programs.")
        if action == "repair":
            return await self._repair(payload.get("token"))
        auto = payload.get("auto_repair", False)
        if type(auto) is not bool:
            raise RequestError(422, "Set automatic repair to true or false.")
        try:
            spec, _ = validate_request({"spec": payload.get("spec")})
        except ValueError as error:
            raise RequestError(422, str(error)) from error
        samples = payload.get("samples", 1)
        if type(samples) is not int or samples not in (1, 4):
            raise RequestError(422, "Choose one or four candidates.")
        programs = []
        limited = False
        for _ in range(samples):
            try:
                programs.append(await self.generate(spec, None))
            except Exception as error:
                if not programs:
                    raise
                limited = isinstance(error, RequestError) and error.status == 429
                break
        reports = [assess(spec, program.get("code"), program) for program in programs]
        index = 0
        for i in range(1, len(reports)):
            if _improves(reports[i], reports[index]):
                index = i
        output = programs[index]
        token = self._save(spec, output.get("code"), output, "generated")
        if auto and len(programs) == samples and self.sessions[token].repairable:
            result = await self._repair(token, first=output)
        else:
            result = self._result(token, output)
        if samples > 1:
            result["selection"] = {"count": len(programs), "selected": index + 1, "limited": limited}
            if not limited and len(programs) < samples:
                result["selection"]["interrupted"] = True
        return result


def mount_editor(web: FastAPI, workbench: Workbench):
    editor = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @editor.get("/examples")
    async def examples():
        return {
            "live": workbench.generate is not None,
            "examples": [{key: row[key] for key in ("id", "label", "spec")} for row in ARCHIVES.values()],
        }

    # The GPU may take minutes to start. Keep both the ticket and the source off access logs.
    pending = {}
    private = {"Cache-Control": "no-store"}

    async def execute(action, payload):
        try:
            data = await workbench.run(action, payload)
            return JSONResponse(data, headers=private)
        except RequestError as error:
            return JSONResponse({"error": str(error)}, status_code=error.status, headers=private)
        except Exception:
            return JSONResponse(
                {"error": "CAD service unavailable. Check your connection and try again."},
                status_code=503,
                headers=private,
            )

    async def finish(ticket, action, payload):
        response = await execute(action, payload)
        pending[ticket] = (workbench.clock() + 180, response)

    @editor.post("/{action}")
    async def command(action: str, request: Request, background: BackgroundTasks):
        if request.headers.get("content-type", "").partition(";")[0].strip().lower() != "application/json":
            return JSONResponse({"error": "JSON required."}, status_code=415)
        if request.headers.get("sec-fetch-site") == "cross-site":
            return JSONResponse({"error": "Open the editor to build a part."}, status_code=403)
        try:
            raw = bytearray()
            async for chunk in request.stream():
                if len(raw) + len(chunk) > MAX_BODY_BYTES:
                    raise RequestError(413, "Request is too large.")
                raw.extend(chunk)
            payload = json.loads(raw)
        except (ValueError, RecursionError):
            return JSONResponse({"error": "Invalid JSON."}, status_code=400)
        except RequestError as error:
            return JSONResponse({"error": str(error)}, status_code=error.status)
        now = workbench.clock()
        for key, (expiry, _) in list(pending.items()):
            if expiry <= now:
                del pending[key]
        if action == "poll":
            ticket = payload.get("ticket") if isinstance(payload, dict) else None
            if not isinstance(ticket, str) or ticket not in pending:
                return JSONResponse({"error": "Request expired. Open a new part."}, status_code=410, headers=private)
            _, response = pending[ticket]
            if response is None:
                return JSONResponse({"ticket": ticket}, status_code=202, headers=private)
            del pending[ticket]
            return response
        if action in ("generate", "repair") and request.headers.get("prefer") == "respond-async":
            if len(pending) >= 8 or sum(r is None for _, r in pending.values()) >= 4:
                return JSONResponse(
                    {"error": "The editor is busy. Try again in a minute."}, status_code=429, headers=private
                )
            ticket = secrets.token_urlsafe(24)
            pending[ticket] = (now + SESSION_SECONDS, None)
            background.add_task(finish, ticket, action, payload)
            return JSONResponse({"ticket": ticket}, status_code=202, headers=private)
        return await execute(action, payload)

    editor.mount("/", StaticFiles(directory=HERE / "editor", html=True))
    web.mount("/editor", editor)
    return web
