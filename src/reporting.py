"""Grounded, rule-based maintenance report, no external AI API required."""
from datetime import datetime
from .core import FAULTS

def maintenance_report(data, result, model, identifier="Machine"):
    suspects=", ".join(FAULTS[f] for f in result["faults"]) or "No modeled fault flag passed its threshold"
    lines=[f"MAINTAI | Maintenance assessment", f"Generated: {datetime.now().astimezone().isoformat(timespec='minutes')}",
        f"Asset / record: {identifier}", f"Model: {model}", f"Failure model score: {result['score']:.1%}",
        f"Risk tier: {result['level']}", f"Suspected failure type(s): {suspects}", "",
        "Sensor readings:"]
    lines += [f"  {k}: {v}" for k,v in data.items()]
    lines += ["","Suggested review actions:"] + [f"  - {x}" for x in result["recommendations"]]
    lines += ["","LIMITATIONS: Research prototype using synthetic AI4I data. Model scores are not calibrated failure probabilities.",
              "Not a future time-to-failure forecast. Random failures are not modeled. Do not use this report to control equipment or replace qualified inspection."]
    return "\n".join(lines)
