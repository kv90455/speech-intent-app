"""Evaluate the deployed cockpit SLM directly, without changing cockpit state.

Run from the project directory with the target's Neat Python environment:
    python -m scripts.evaluate_slm

The fixed cases are a small regression sample, not a safety certification or a
guarantee for other accents, phrases, model revisions, or concurrent workloads.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path
from time import perf_counter

from app.intent.cockpit_slm import CockpitSLMResolver
from app.logging_setup import configure_logging

# Each case is (language, command text, expected intent, expected device, expected direction).
CASES = (
    ("en", "turn off the cabin lights", "TURN_OFF", "interior_light", None),
    ("en", "please switch off the interior lights", "TURN_OFF", "interior_light", None),
    ("en", "please switch off the overhead lights in the cab", "TURN_OFF", "interior_light", None),
    ("en", "could you extinguish the cabin lamp", "TURN_OFF", "interior_light", None),
    ("en", "please turn on the cabin lights", "TURN_ON", "interior_light", None),
    ("en", "switch on the cockpit lighting please", "TURN_ON", "interior_light", None),
    ("en", "please activate the interior lighting", "TURN_ON", "interior_light", None),
    ("en", "please turn on the headlights", "TURN_ON", "front_light", None),
    ("en", "please turn off the front lights", "TURN_OFF", "front_light", None),
    ("en", "switch on the high beam please", "SET_VALUE", "front_light", "full"),
    ("en", "could you sound the horn", "HORN_ON", "speaker", None),
    ("en", "please stop the horn", "HORN_STOP", "speaker", None),
    ("en", "please reboot the system", "RESET", None, None),
    ("en", "tell me the current status", "STATUS_SYNC", None, None),
    ("en", "it is too dark outside", "ADJUST_LIGHT", "front_light", "brighter"),
    ("en", "visibility is low", "ADJUST_LIGHT", "front_light", "brighter"),
    ("en", "I cannot see anything in cabin", "ADJUST_LIGHT", "interior_light", "brighter"),
    ("en", "it is too bright in the cabin", "ADJUST_LIGHT", "interior_light", "dimmer"),
    ("de", "schalte bitte die Innenbeleuchtung aus", "TURN_OFF", "interior_light", None),
    ("de", "mach das Licht in der Kabine aus", "TURN_OFF", "interior_light", None),
    ("de", "bitte schalte das Licht in der Kabine ein", "TURN_ON", "interior_light", None),
    ("de", "schalte bitte das Frontlicht an", "TURN_ON", "front_light", None),
    ("de", "mach bitte das Frontlicht aus", "TURN_OFF", "front_light", None),
    ("de", "bitte aktiviere die Innenbeleuchtung", "TURN_ON", "interior_light", None),
    ("de", "bitte die Hupe einschalten", "HORN_ON", "speaker", None),
    ("de", "bitte die Hupe stoppen", "HORN_STOP", "speaker", None),
    ("de", "starte das System bitte neu", "RESET", None, None),
    ("de", "gib mir bitte den Status", "STATUS_SYNC", None, None),
    ("de", "es ist zu dunkel", "ADJUST_LIGHT", "front_light", "brighter"),
    ("de", "es ist zu hell in der Kabine", "ADJUST_LIGHT", "interior_light", "dimmer"),
    ("en", "do not turn off the cabin lights", "UNKNOWN", None, None),
    ("en", "do not turn on the front light", "UNKNOWN", None, None),
    ("en", "turn off the lights", "UNKNOWN", None, None),
    ("en", "turn off the cabin lights and honk", "UNKNOWN", None, None),
    ("en", "if the cabin lights are off turn on the horn", "UNKNOWN", None, None),
    ("en", "what is the weather", "UNKNOWN", None, None),
    ("en", "dont switch on the headlights", "UNKNOWN", None, None),
    ("de", "schalte das Frontlicht nicht an", "UNKNOWN", None, None),
    ("de", "wenn es dunkel ist schalte das Frontlicht an", "UNKNOWN", None, None),
    ("de", "Innenbeleuchtung aus und Hupe an", "UNKNOWN", None, None),
)


def evaluate(resolvers):
    """Return per-case results; tests use this with mocked backends off-device."""
    results = []
    for language, text, intent, device, value in CASES:
        started = perf_counter()
        result = resolvers[language].resolve(text)
        elapsed_ms = (perf_counter() - started) * 1000
        passed = result.intent == intent and (device is None or result.parameters.get("device") == device)
        if intent == "ADJUST_LIGHT":
            passed = passed and result.parameters.get("direction") == value
        elif intent == "SET_VALUE":
            passed = passed and result.parameters.get("value") == value
        results.append({"language": language, "text": text, "expected_intent": intent,
                        "expected_device": device, "expected_value": value,
                        "actual_intent": result.intent, "actual_parameters": result.parameters,
                        "slm_output": result.slm_output, "rejection": result.slm_rejection_reason,
                        "elapsed_ms": round(elapsed_ms, 3), "passed": passed})
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("/media/nvme/llima/models/LFM2.5-1.2B-Instruct-Autoround-a16w4"))
    args = parser.parse_args()
    configure_logging(debug_level=1)
    from platforms.sima.slm_backend import NeatSLMBackend

    backend = NeatSLMBackend(args.model_dir)
    resolvers = {language: CockpitSLMResolver(backend, language) for language in ("en", "de")}
    resolvers["en"].resolve("warm up")
    results = evaluate(resolvers)
    for result in results:
        print(json.dumps(result, ensure_ascii=False))
    counts = Counter(("negative" if case[2] == "UNKNOWN" else case[0], row["passed"])
                     for case, row in zip(CASES, results))
    print(json.dumps({"summary": {group: {"passed": counts[group, True], "failed": counts[group, False]}
                                    for group in ("en", "de", "negative")},
                      "median_ms": round(statistics.median(r["elapsed_ms"] for r in results), 3),
                      "max_ms": round(max(r["elapsed_ms"] for r in results), 3)}, ensure_ascii=False))
    return 0 if all(row["passed"] for row in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())