import re
import shlex
import subprocess
import time
from typing import TypedDict, List, Dict, Any, Literal

import requests   
from fastapi import FastAPI, Request
from langgraph.graph import StateGraph, END
from google import genai

from dotenv import load_dotenv
import os

# =========================
# 설정
# =========================

load_dotenv()  # 현재 디렉토리의 .env 로드
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

PROM_URL = "http://prometheus.jcloud.store"
LOKI_URL = "http://loki.jcloud.store"  # 너 환경에 맞게

client = genai.Client(api_key=GEMINI_API_KEY)
app = FastAPI(title="K8s Alert Diagnose API")


# =========================
# kubectl 안전장치
# =========================
READ_ALLOWED = ("kubectl get", "kubectl describe", "kubectl logs")
BLOCKED = [
    r"\bkubectl\s+apply\b", r"\bkubectl\s+delete\b", r"\bkubectl\s+patch\b",
    r"\bkubectl\s+edit\b", r"\bkubectl\s+exec\b", r"\bkubectl\s+scale\b",
]

def safe_cmd(cmd: str) -> bool:
    if not cmd.startswith("kubectl "):
        return False
    if not any(cmd.startswith(p) for p in READ_ALLOWED):
        return False
    if any(re.search(p, cmd) for p in BLOCKED):
        return False
    return True

def run(cmd: str) -> Dict[str, str]:
    args = shlex.split(cmd)
    p = subprocess.run(args, capture_output=True, text=True, timeout=20)
    return {
        "cmd": cmd,
        "rc": str(p.returncode),
        "stdout": (p.stdout or "")[-15000:],
        "stderr": (p.stderr or "")[-15000:],
    }


# =========================
# Gemini
# =========================
def gemini(prompt: str, max_tokens=600) -> str:
    r = client.models.generate_content(
        model="gemini-2.0-flash-lite",
        contents=prompt,
        config={"max_output_tokens": max_tokens, "temperature": 0.2},
    )
    return (r.text or "").strip()


# =========================
# Prometheus
# =========================
def prom_query(q: str) -> Dict[str, Any]:
    r = requests.get(f"{PROM_URL}/api/v1/query", params={"query": q}, timeout=10)
    r.raise_for_status()
    return r.json()

# ========================
# loki 
# =========================
def loki_query_range(query: str, minutes: int = 10, limit: int = 2000) -> str:
    """
    최근 N분 로그를 Loki에서 가져와서 한 덩어리 문자열로 반환.
    """
    end_ns = int(time.time() * 1e9)
    start_ns = end_ns - int(minutes * 60 * 1e9)

    params = {
        "query": query,
        "start": start_ns,
        "end": end_ns,
        "limit": limit,
        "direction": "backward",
    }

    r = requests.get(f"{LOKI_URL}/loki/api/v1/query_range", params=params, timeout=10)
    r.raise_for_status()
    data = r.json()

    # Loki 응답 -> lines로 변환
    lines = []
    for stream in data.get("data", {}).get("result", []):
        for ts, line in stream.get("values", []):
            lines.append(line)

    return "\n".join(lines[-200:])  # 너무 길면 마지막 200줄만

# =========================
# LangGraph State
# =========================
Phase = Literal[
    "inspect", "logs", "metrics", "analyze", "report"
]

class State(TypedDict, total=False):
    alert: Dict[str, Any]
    target: Dict[str, str]
    results: List[Dict[str, str]]
    logs: str
    loki_logs: str   # ✅ 추가
    metrics: Dict[str, Any]
    report: str


# =========================
# Graph Nodes
# =========================
def extract(alert: Dict[str, Any]) -> Dict[str, str]:
    labels = alert.get("labels", {})
    return {
        "namespace": labels.get("namespace", "default"),
        "pod": labels.get("pod", ""),
        "alertname": labels.get("alertname", "UNKNOWN"),
    }


def inspect(state: State) -> State:
    t = state["target"]
    ns, pod = t["namespace"], t["pod"]
    results = []

    if pod:
        for c in [
            f"kubectl -n {ns} get pod {pod} -o wide",
            f"kubectl -n {ns} describe pod {pod}",
        ]:
            if safe_cmd(c):
                results.append(run(c))

    return {"results": results}


def logs_node(state: State) -> State:
    t = state["target"]
    ns, pod = t["namespace"], t["pod"]

    k8s_logs = ""
    loki_logs = ""

    # 1) kubectl logs (기존)
    if pod:
        c = f"kubectl -n {ns} logs {pod} --all-containers --tail=200"
        if safe_cmd(c):
            r = run(c)
            k8s_logs = r["stdout"] or r["stderr"]
            state["results"].append(r)

    # 2) Loki logs (추가)
    # ⚠️ 라벨은 네 Loki/Alloy/Promtail 설정에 따라 다를 수 있음
    # 보통 namespace/pod 라벨이 들어가게 만들어둠
    if pod:
        loki_query = f'{{namespace="{ns}", pod="{pod}"}}'
        try:
            loki_logs = loki_query_range(loki_query, minutes=10, limit=2000)
        except Exception as e:
            loki_logs = f"[LOKI_QUERY_ERROR] {e}"

    # 3) logs 필드에는 기존처럼 kubectl logs를 넣고,
    # loki_logs는 별도 필드로 넣는 게 제일 깔끔
    return {"logs": k8s_logs, "loki_logs": loki_logs}

def metrics_node(state: State) -> State:
    t = state["target"]
    ns, pod = t["namespace"], t["pod"]

    if not pod:
        return {"metrics": {}}

    q = f'sum(container_memory_working_set_bytes{{namespace="{ns}",pod="{pod}"}})'
    return {"metrics": prom_query(q)}


def analyze(state: State) -> State:
    prompt = f"""
너는 Kubernetes SRE다.

Alert:
{state['alert']}

kubectl 결과:
{state['results']}

Logs:
{state['logs']}

Loki Logs:
{state.get('loki_logs', '')}

Prometheus metrics:
{state['metrics']}

1) 원인
2) 근거
3) 해결 방안
4) 현재 상태 요약

한국어로 작성해라.
"""
    return {"report": gemini(prompt)}


# =========================
# Graph Build
# =========================
def build_graph():
    g = StateGraph(State)
    g.add_node("inspect", inspect)
    g.add_node("logs", logs_node)
    g.add_node("metrics", metrics_node)
    g.add_node("analyze", analyze)

    g.set_entry_point("inspect")
    g.add_edge("inspect", "logs")
    g.add_edge("logs", "metrics")
    g.add_edge("metrics", "analyze")
    g.add_edge("analyze", END)
    return g.compile()


graph = build_graph()


# =========================
# FastAPI Endpoint
# =========================
@app.post("/alert")
async def receive_alert(req: Request):
    body = await req.json()

    # Alertmanager 기본 포맷 대응 (alerts 배열)
    alert = body["alerts"][0] if "alerts" in body else body
    target = extract(alert)

    out = graph.invoke({
        "alert": alert,
        "target": target,
        "results": [],
    })

    return {
        "status": "ok",
        "alertname": target["alertname"],
        "namespace": target["namespace"],
        "pod": target["pod"],
        "report": out["report"],
    }
