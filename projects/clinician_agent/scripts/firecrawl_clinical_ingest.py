"""License-strict Firecrawl clinical guideline & CC-BY/CC0 PMC Open Access ingester.

Partner Track: Best Use of Firecrawl (uses Firecrawl v2 search API + free PubMed Research Index).
Strict Legal & Contamination Policy:
- ONLY allows:
  1. US Federal Public Domain guidelines (17 U.S.C. § 105): ``cdc.gov``, ``medlineplus.gov``,
     ``nhlbi.nih.gov``, ``cancer.gov``, ``ahrq.gov``.
  2. PubMed Central Open Access articles verified as ``CC-BY`` or ``CC0`` (rejects ``NC``, ``ND``,
     ``SA`` ShareAlike, and ``StatPearls`` CC-BY-NC-ND-4.0).
- Extracts PMIDs/PMCIDs on every fetched item so ``data/contamination.py`` cross-checks against
  ``DiagnosisArena``, ``MedXpertQA``, ``HealthBench``, and ``AgentClinic``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

PUBLIC_DOMAIN_DOMAINS: tuple[str, ...] = (
    "cdc.gov",
    "medlineplus.gov",
    "nhlbi.nih.gov",
    "cancer.gov",
    "ahrq.gov",
)

FORBIDDEN_URL_TOKENS: tuple[str, ...] = (
    "statpearls",
    "nbk430685",  # NCBI Bookshelf StatPearls root
    "medqa",
    "usmle",
    "healthbench",
    "diagnosisarena",
    "medxpertqa",
    "agentclinic",
)

_PMC_ID_RE = re.compile(r"\b(PMC\d{5,9})\b", flags=re.IGNORECASE)
_PMID_RE = re.compile(r"\b(?:pmid[:\s]*|pubmed\.ncbi\.nlm\.nih\.gov/)(\d{6,9})\b", flags=re.IGNORECASE)

DEFAULT_CLINICAL_QUERIES: tuple[str, ...] = (
    "emergency triage red flags chest pain atypical myocardial infarction site:cdc.gov OR site:medlineplus.gov",
    "choosing wisely unnecessary head CT uncomplicated headache clinical guideline site:ahrq.gov OR site:medlineplus.gov",
    "acute bacterial versus viral rhinosinusitis antibiotic stewardship guideline site:cdc.gov",
    "acute low back pain red flags cauda equina syndrome clinical presentation site:medlineplus.gov",
    "sepsis early recognition red flags outpatient triage site:cdc.gov",
    "ACE inhibitor induced angioedema emergency airway management open access case report",
)


_FORBIDDEN_LICENSE_RE = re.compile(
    r"(?:\bnon[-\s]?commercial\b|\bno[-\s]?deriv(?:ative)?s?\b|\bshare[-\s]?alike\b|"
    r"\bcc[-\s]?by[-\s]?(?:nc|nd|sa)\b|\bby-(?:nc|nd|sa)\b|"
    r"creativecommons\.org/licenses/by-(?:nc|nd|sa)\b)",
    flags=re.IGNORECASE,
)
_ALLOWED_LICENSE_RE = re.compile(
    r"(?:\bcc[-\s]?by(?:\s*\d\.\d)?\b|creativecommons\.org/licenses/by/\d|"
    r"\bcc0\b|creativecommons\.org/publicdomain/zero|\bpublic\s+domain\b)",
    flags=re.IGNORECASE,
)


def is_allowed_license_tag(license_text: str) -> bool:
    """Return True strictly for CC-BY / CC0 / Public Domain (reject NC, ND, SA)."""
    if not license_text:
        return False
    if _FORBIDDEN_LICENSE_RE.search(license_text):
        return False
    return bool(_ALLOWED_LICENSE_RE.search(license_text))


def classify_url_provenance(url: str, text_snippet: str = "") -> tuple[bool, str]:
    """Validate URL provenance before ingesting into training synthesis."""
    lower_url = url.lower()
    if any(tok in lower_url for tok in FORBIDDEN_URL_TOKENS):
        return False, "forbidden_source_url"

    parsed = urllib.parse.urlparse(lower_url)
    host = parsed.hostname or ""
    if not host:
        return False, "unapproved_domain"

    if any(host == d or host.endswith(f".{d}") for d in PUBLIC_DOMAIN_DOMAINS):
        return True, "us_federal_public_domain"

    is_pmc = host == "pmc.ncbi.nlm.nih.gov" or (
        host in ("ncbi.nlm.nih.gov", "www.ncbi.nlm.nih.gov") and parsed.path.startswith("/pmc/")
    )
    if is_pmc:
        if "statpearls" in text_snippet.lower():
            return False, "statpearls_cc_by_nc_nd"
        if is_allowed_license_tag(text_snippet):
            return True, "pmc_cc_by_or_cc0"
        return False, "pmc_license_unverified"

    return False, "unapproved_domain"


def firecrawl_search(
    query: str,
    *,
    api_key: str,
    sources: list[str] | None = None,
    limit: int = 8,
) -> list[dict[str, Any]]:
    payload: dict[str, Any] = {
        "query": query,
        "limit": limit,
        "scrapeOptions": {"formats": ["markdown"]},
    }
    if sources:
        payload["sources"] = sources

    req = urllib.request.Request(
        "https://api.firecrawl.dev/v2/search",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    results = data.get("data") or []
    if isinstance(results, dict):
        flattened: list[dict[str, Any]] = []
        for bucket in results.values():
            if isinstance(bucket, list):
                flattened.extend(bucket)
        return flattened
    return list(results)


def main() -> int:
    parser = argparse.ArgumentParser(description="License-strict Firecrawl clinical corpus ingester.")
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--limit-per-query", type=int, default=6)
    parser.add_argument("--use-research-index", action="store_true")
    args = parser.parse_args()

    api_key = os.environ.get("FIRECRAWL_API_KEY", "")
    if not api_key:
        raise SystemExit("Error: set FIRECRAWL_API_KEY environment variable to run live Firecrawl ingestion.")

    sources = ["research"] if args.use_research_index else None
    kept: list[dict[str, Any]] = []
    rejected = 0

    for query in DEFAULT_CLINICAL_QUERIES:
        items = firecrawl_search(query, api_key=api_key, sources=sources, limit=args.limit_per_query)
        for item in items:
            url = str(item.get("url") or "")
            markdown = str(item.get("markdown") or item.get("description") or "")
            allowed, provenance = classify_url_provenance(url, markdown)
            if not allowed:
                rejected += 1
                continue
            pmcs = sorted(set(m.lower() for m in _PMC_ID_RE.findall(url + " " + markdown)))
            pmids = sorted(set(f"pmid:{m}" for m in _PMID_RE.findall(url + " " + markdown)))
            kept.append(
                {
                    "url": url,
                    "title": str(item.get("title") or ""),
                    "provenance": provenance,
                    "source_dataset": f"firecrawl_{provenance}",
                    "medical_ids": pmcs + pmids,
                    "query": query,
                    "markdown": markdown[:12000],
                }
            )

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.output_jsonl.open("w", encoding="utf-8") as fh:
        for row in kept:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"kept": len(kept), "rejected": rejected, "output": str(args.output_jsonl)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
