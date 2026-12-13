"""LLM features: report summarization and retrieval-augmented Q&A.

Works with any OpenAI-compatible endpoint (OpenAI, Groq, or a free local model
via Ollama). With no LLM configured, a rule-based writer produces the same
report structure, so the app always runs.
"""
from .config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL
from .data import SENSOR_NAMES

SYSTEM_PROMPT = (
    "You are a maintenance analyst for an aircraft engine fleet. "
    "Write for engineering managers: short, factual, no speculation beyond the data. "
    "Always cite maintenance log IDs like [log 12] when you use them. "
    "If the data does not answer the question, say so."
)


def llm_enabled() -> bool:
    return bool(LLM_API_KEY or LLM_BASE_URL)


def _chat(prompt: str) -> str:
    from openai import OpenAI
    client = OpenAI(api_key=LLM_API_KEY or "ollama", base_url=LLM_BASE_URL or None)
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=0.2,
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": prompt}],
    )
    return resp.choices[0].message.content.strip()


def _fmt_logs(logs):
    return "\n".join(f"[log {l['log_id']}] engine {l['unit']}, cycle {l['cycle']}, "
                     f"{l['log_date']}: {l['text']}" for l in logs) or "(none)"


def engine_report(engine: dict, logs: list, drifting: list) -> dict:
    """Summarise one engine's health into a short report."""
    drift_txt = ", ".join(f"{SENSOR_NAMES.get(s, s)} ({d:+.1f}%)" for s, d in drifting) or "none"
    prompt = f"""Write a health report for engine {engine['unit']} with exactly these sections:
Status, Key evidence, Recommended action. Max 120 words.

Data:
- Status: {engine['status']}
- Predicted remaining useful life: {engine['predicted_rul']} cycles
- Cycles flown: {engine['last_cycle']}
- Anomalous readings in last 20 cycles: {engine['anomalies_recent']}
- Sensors drifting most from this engine's early baseline: {drift_txt}

Maintenance logs:
{_fmt_logs(logs[-4:])}"""
    if llm_enabled():
        try:
            return {"text": _chat(prompt), "generated_by": f"LLM ({LLM_MODEL})"}
        except Exception as e:  # network/key problems should not break the dashboard
            fallback = _rule_engine_report(engine, logs, drifting)
            return {"text": fallback, "generated_by": f"rules (LLM error: {type(e).__name__})"}
    return {"text": _rule_engine_report(engine, logs, drifting), "generated_by": "rules"}


def _rule_engine_report(engine, logs, drifting):
    action = {
        "critical": "Plan engine removal and shop visit within the next "
                    f"{max(int(engine['predicted_rul']) - 5, 1)} cycles; place on daily watch.",
        "warning": "Schedule a borescope inspection at the next A-check and "
                   "review trend data weekly.",
        "healthy": "No action needed beyond routine maintenance.",
    }[engine["status"]]
    evidence = [f"Predicted remaining useful life is {engine['predicted_rul']:.0f} cycles "
                f"after {engine['last_cycle']} cycles flown."]
    if drifting:
        s, d = drifting[0]
        evidence.append(f"Largest drift: {SENSOR_NAMES.get(s, s)} ({d:+.1f}% vs early life).")
    if engine["anomalies_recent"]:
        evidence.append(f"{engine['anomalies_recent']} anomalous readings in the last 20 cycles.")
    if logs:
        l = logs[-1]
        evidence.append(f"Latest log [log {l['log_id']}]: {l['text']}")
    return (f"Status: {engine['status'].upper()}\n\n"
            f"Key evidence:\n- " + "\n- ".join(evidence) +
            f"\n\nRecommended action: {action}")


def fleet_report(kpis: dict, worst: list) -> dict:
    worst_txt = "\n".join(f"- engine {e['unit']}: {e['predicted_rul']} cycles left, "
                          f"{e['anomalies_recent']} recent anomalies" for e in worst)
    prompt = f"""Write a weekly fleet health summary for management in under 150 words,
with a one-line headline, then 3 bullets, then the top priority.

KPIs: {kpis}
Engines closest to failure:
{worst_txt}"""
    if llm_enabled():
        try:
            return {"text": _chat(prompt), "generated_by": f"LLM ({LLM_MODEL})"}
        except Exception as e:
            pass
    k = kpis
    text = (f"Headline: {k['fleet_health_pct']}% of the fleet is healthy; "
            f"{k['critical']} engines need action now.\n\n"
            f"- {k['total_engines']} engines monitored, average remaining life "
            f"{k['avg_rul']} cycles.\n"
            f"- {k['critical']} critical, {k['warning']} on warning, {k['healthy']} healthy.\n"
            f"- {k['anomalies_recent']} anomalous sensor readings across the fleet "
            f"in the last 20 cycles.\n\n"
            f"Top priority: engines {', '.join(str(e['unit']) for e in worst[:3])} "
            f"have the shortest remaining life; schedule their shop visits first.")
    return {"text": text, "generated_by": "rules"}


def answer(question: str, hits: list) -> dict:
    """Retrieval-augmented answer: the LLM only sees the retrieved logs."""
    if not hits:
        return {"text": "No maintenance logs matched that question.", "sources": [],
                "generated_by": "rules"}
    prompt = (f"Question: {question}\n\nRelevant maintenance logs:\n{_fmt_logs(hits)}\n\n"
              "Answer in 2-4 sentences using only these logs, citing log IDs.")
    if llm_enabled():
        try:
            return {"text": _chat(prompt), "sources": hits, "generated_by": f"LLM ({LLM_MODEL})"}
        except Exception:
            pass
    units = sorted({h["unit"] for h in hits})
    text = (f"The most relevant logs involve engine(s) {', '.join(map(str, units))}. "
            f"Best match [log {hits[0]['log_id']}] (engine {hits[0]['unit']}): {hits[0]['text']}")
    return {"text": text, "sources": hits, "generated_by": "rules (retrieval only)"}
