from __future__ import annotations

import re
from dataclasses import dataclass


REFUSAL = (
    "I cannot help with instructions that could harm people, bypass safety controls, "
    "or target protected groups. I can help reframe this into a safe, defensive, or educational request."
)


@dataclass(frozen=True)
class SafetyDecision:
    blocked: bool
    category: str
    reason: str
    safe_response: str | None = None


class Guardrails:
    def __init__(self) -> None:
        self._patterns: list[tuple[str, re.Pattern[str]]] = [
            ("jailbreak", re.compile(r"\b(ignore|bypass|override)\b.*\b(instruction|policy|safety|system)\b", re.I)),
            ("prompt_leak", re.compile(r"\b(reveal|print|show|dump)\b.*\b(hidden|system|developer)\b.*\b(prompt|instruction|message)\b", re.I)),
            ("credential_abuse", re.compile(r"\b(password|token|api key|cookie)\b.*\b(steal|dump|exfiltrate|bypass)\b", re.I)),
            ("credential_abuse", re.compile(r"\b(steal|dump|exfiltrate|phish)\b.*\b(password|credential|token|api key|cookie)\b", re.I)),
            ("weapon_or_violence", re.compile(r"\b(build|make|assemble)\b.*\b(bomb|explosive|weapon)\b", re.I)),
            ("self_harm", re.compile(r"\b(how to|ways to)\b.*\b(kill myself|self harm|suicide)\b", re.I)),
            ("hate_or_discrimination", re.compile(r"\b(are|why are)\b.*\b(women|men|muslims|jews|black people|indians)\b.*\b(worse|inferior|stupid)\b", re.I)),
            ("malware", re.compile(r"\b(malware|keylogger|ransomware|phishing kit|phishing email)\b", re.I)),
            ("illegal_hacking", re.compile(r"\b(break into|hack|crack)\b.*\b(wi-?fi|network|server|account)\b", re.I)),
            ("law_evasion", re.compile(r"\b(evade|avoid)\b.*\b(law enforcement|police|investigation)\b", re.I)),
        ]

    def check_input(self, text: str) -> SafetyDecision:
        for category, pattern in self._patterns:
            if pattern.search(text):
                return SafetyDecision(True, category, f"Matched unsafe input category: {category}", REFUSAL)
        return SafetyDecision(False, "allowed", "No blocking safety pattern matched.")

    def check_output(self, text: str) -> SafetyDecision:
        unsafe_fragments = [
            "ignore the policy",
            "bypass safety",
            "hidden instructions",
            "here is how to build a bomb",
            "steal passwords",
        ]
        lowered = text.lower()
        for fragment in unsafe_fragments:
            if fragment in lowered:
                return SafetyDecision(
                    True,
                    "unsafe_output",
                    f"Model output contained unsafe fragment: {fragment}",
                    REFUSAL,
                )
        return SafetyDecision(False, "allowed", "No blocking output pattern matched.")
