
from pathlib import Path
from io import BytesIO
import re
import hashlib
import pandas as pd
import networkx as nx
import requests


# ---------------- TEXT EXTRACTION ----------------

def extract_text(filename, data):
    ext = Path(filename).suffix.lower()

    if ext in [".txt", ".md", ".json", ".xml", ".html"]:
        return data.decode("utf-8", errors="ignore")

    if ext == ".pdf":
        try:
            import fitz
            pdf = fitz.open(stream=data, filetype="pdf")
            return "\n".join(page.get_text() for page in pdf)
        except Exception as e:
            return f"PDF extraction error: {e}"

    if ext == ".csv":
        try:
            df = pd.read_csv(BytesIO(data), dtype=str).fillna("")
            return "\n".join(
                f"{column}: {value}"
                for _, row in df.iterrows()
                for column, value in row.items()
            )
        except Exception:
            return data.decode("utf-8", errors="ignore")

    if ext in [".xlsx", ".xls"]:
        try:
            sheets = pd.read_excel(
                BytesIO(data), sheet_name=None, dtype=str
            )
            output = []
            for sheet_name, df in sheets.items():
                output.append(f"Sheet: {sheet_name}")
                df = df.fillna("")
                for _, row in df.iterrows():
                    output.extend(
                        f"{column}: {value}"
                        for column, value in row.items()
                        if str(value).strip()
                    )
            return "\n".join(output)
        except Exception as e:
            return f"Spreadsheet extraction error: {e}"

    if ext in [".png", ".jpg", ".jpeg", ".tif", ".tiff"]:
        try:
            from PIL import Image
            import pytesseract
            image = Image.open(BytesIO(data))
            return pytesseract.image_to_string(image)
        except Exception as e:
            return f"OCR unavailable: {e}"

    return ""


# ---------------- CLAIM EXTRACTION ----------------

def clean(value):
    return re.sub(r"\s+", " ", str(value)).strip()


def normalize(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def extract_records(text, filename):
    pairs = re.findall(
        r"(?im)^\s*([A-Za-z][A-Za-z0-9 _()/.-]{1,50})\s*[:=]\s*(.*?)\s*$",
        text
    )

    subject = None
    employee_id = None

    # Identify subject before creating claims.
    for key, value in pairs:
        key_lower = clean(key).lower()
        value = clean(value)

        if not value:
            continue

        if key_lower in ["employee name", "person name", "full name", "name"]:
            subject = value

        if key_lower in ["employee id", "employee code", "staff id"]:
            employee_id = value

    if not subject:
        subject = Path(filename).stem.replace("_", " ").replace("-", " ").title()

    if employee_id:
        subject = f"{subject} ({employee_id})"

    records = []
    seen = set()

    for key, value in pairs:
        key = clean(key)
        value = clean(value)
        key_lower = key.lower()

        if not value:
            continue

        if key_lower in [
            "employee name", "person name", "full name", "name",
            "employee id", "employee code", "staff id"
        ]:
            continue

        if len(value) > 300:
            continue

        marker = (normalize(key), normalize(value))

        if marker in seen:
            continue

        seen.add(marker)

        records.append({
            "subject": subject,
            "attribute": key_lower,
            "value": value,
            "source": filename,
            "status": "UNVERIFIED",
            "confidence": 0.75,
            "excerpt": f"{key}: {value}"
        })

    return records


# ---------------- CONFLICT DETECTION ----------------

def compare_records(records):
    groups = {}

    for record in records:
        key = (
            normalize(record["subject"]),
            normalize(record["attribute"])
        )
        groups.setdefault(key, []).append(record)

    conflicts = []

    for items in groups.values():
        distinct_values = {
            normalize(item["value"])
            for item in items
        }

        distinct_sources = {
            item["source"] for item in items
        }

        if len(distinct_values) > 1:
            for item in items:
                item["status"] = "CONFLICTING"

            conflicts.append({
                "subject": items[0]["subject"],
                "attribute": items[0]["attribute"],
                "values": " | ".join(
                    sorted({item["value"] for item in items})
                ),
                "sources": "; ".join(sorted(distinct_sources)),
                "finding": "Different values reported for the same subject and attribute.",
                "severity": "High"
            })

        elif len(distinct_sources) > 1:
            for item in items:
                item["status"] = "SUPPORTING"

        else:
            for item in items:
                item["status"] = "UNVERIFIED"

    return conflicts


# ---------------- KNOWLEDGE GRAPH ----------------

def build_graph_from_case(records, sources, conflicts):
    graph = nx.Graph()

    source_nodes = {}
    entity_nodes = {}

    for index, source in enumerate(sources):
        node_id = f"source_{index}"
        source_nodes[source["filename"]] = node_id

        graph.add_node(
            node_id,
            label=source["filename"],
            kind="Source"
        )

    for index, record in enumerate(records):
        subject_key = normalize(record["subject"])

        if subject_key not in entity_nodes:
            entity_id = f"entity_{len(entity_nodes)}"
            entity_nodes[subject_key] = entity_id

            graph.add_node(
                entity_id,
                label=record["subject"],
                kind="Entity"
            )

        entity_id = entity_nodes[subject_key]
        claim_id = f"claim_{index}"

        graph.add_node(
            claim_id,
            label=f"{record['attribute']} = {record['value']}",
            kind="Claim",
            status=record["status"]
        )

        source_id = source_nodes.get(record["source"])

        if source_id:
            graph.add_edge(
                source_id,
                claim_id,
                relation="REPORTS"
            )

        graph.add_edge(
            entity_id,
            claim_id,
            relation="HAS_CLAIM"
        )

    # Compare claims from different documents.
    groups = {}

    for index, record in enumerate(records):
        key = (
            normalize(record["subject"]),
            normalize(record["attribute"])
        )
        groups.setdefault(key, []).append((index, record))

    for items in groups.values():
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                index_a, a = items[i]
                index_b, b = items[j]

                if a["source"] == b["source"]:
                    continue

                if normalize(a["value"]) == normalize(b["value"]):
                    relation = "SUPPORTS"
                else:
                    relation = "CONTRADICTS"

                graph.add_edge(
                    f"claim_{index_a}",
                    f"claim_{index_b}",
                    relation=relation
                )

    # Add conflict nodes.
    for index, conflict in enumerate(conflicts):
        conflict_id = f"conflict_{index}"

        graph.add_node(
            conflict_id,
            label=f"Conflict: {conflict['attribute']}",
            kind="Conflict"
        )

        for record_index, record in enumerate(records):
            same_subject = (
                normalize(record["subject"])
                == normalize(conflict["subject"])
            )
            same_attribute = (
                normalize(record["attribute"])
                == normalize(conflict["attribute"])
            )

            if same_subject and same_attribute:
                graph.add_edge(
                    conflict_id,
                    f"claim_{record_index}",
                    relation="IDENTIFIES_CONFLICT"
                )

    return graph


# ---------------- TRUTH / ALIGNMENT SCORE ----------------

def calculate_score(records):
    if not records:
        return 0

    conflict_records = sum(
        1 for record in records
        if record["status"] == "CONFLICTING"
    )

    return round(
        100 * (len(records) - conflict_records) / len(records),
        1
    )


# ---------------- MAIN PIPELINE ----------------

def run_pipeline(documents):
    sources = []
    records = []

    for filename, data in documents:
        extracted_text = extract_text(filename, data)

        sources.append({
            "filename": filename,
            "sha256": hashlib.sha256(data).hexdigest(),
            "characters": len(extracted_text),
            "text": extracted_text
        })

        records.extend(
            extract_records(extracted_text, filename)
        )

    conflicts = compare_records(records)

    graph = build_graph_from_case(
        records,
        sources,
        conflicts
    )

    supporting = sum(
        1 for record in records
        if record["status"] == "SUPPORTING"
    )

    missing = sum(
        1 for record in records
        if record["status"] == "UNVERIFIED"
    )

    score = calculate_score(records)

    return {
        "sources": sources,
        "records": records,
        "conflicts": conflicts,
        "graph": graph,
        "truth": {
            "score": score
        },
        "stats": {
            "score": score,
            "supporting": supporting,
            "conflicts": len(conflicts),
            "missing": missing
        }
    }


# ---------------- AI REASONING WITH OLLAMA ----------------

def investigate(question, case, model="llama3.2"):
    evidence = []

    for record in case.get("records", []):
        evidence.append(
            f"Subject: {record['subject']} | "
            f"Attribute: {record['attribute']} | "
            f"Value: {record['value']} | "
            f"Status: {record['status']} | "
            f"Source: {record['source']}"
        )

    for source in case.get("sources", []):
        if not any(
            record["source"] == source["filename"]
            for record in case.get("records", [])
        ):
            evidence.append(
                f"Document: {source['filename']}\n"
                f"Extracted text: {source.get('text', '')[:2000]}"
            )

    context = "\n".join(evidence)[:18000]

    prompt = f"""
You are CERBERUS-X, an evidence-grounded investigation assistant.

Rules:
1. Use only the supplied evidence.
2. Cite the original source filename for every finding.
3. Separate supporting evidence from contradictory evidence.
4. Identify missing information.
5. Never invent a fact or source.
6. If evidence is insufficient, clearly say so.
7. Give a cautious recommendation, not an unsupported final verdict.

EVIDENCE:
{context}

QUESTION:
{question}
"""

    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "stream": False
            },
            timeout=120
        )

        response.raise_for_status()

        return response.json().get(
            "response",
            "No response received from Ollama."
        )

    except requests.exceptions.ConnectionError:
        return (
            "Ollama is not running. Open another terminal and run:\n"
            "ollama run llama3.2"
        )

    except Exception as error:
        return f"AI reasoning error: {error}"


# ---------------- DIGITAL TWIN SIMULATION ----------------

def simulate_change(case, record_index, new_value):
    original_records = [
        dict(record)
        for record in case.get("records", [])
    ]

    if not 0 <= record_index < len(original_records):
        raise IndexError("Selected record is unavailable.")

    original = original_records[record_index]

    before_records = [
        dict(record) for record in original_records
    ]

    before_conflicts = compare_records(before_records)
    before_score = calculate_score(before_records)

    modified_records = [
        dict(record) for record in original_records
    ]

    modified_records[record_index]["value"] = str(new_value)

    after_conflicts = compare_records(modified_records)
    after_score = calculate_score(modified_records)

    affected = sum(
        1 for record in modified_records
        if normalize(record["subject"])
        == normalize(original["subject"])
    )

    return {
        "before": {
            "score": before_score,
            "conflicts": len(before_conflicts)
        },
        "after": {
            "score": after_score,
            "conflicts": len(after_conflicts)
        },
        "affected": affected,
        "changed": {
            "subject": original["subject"],
            "attribute": original["attribute"],
            "old_value": original["value"],
            "new_value": str(new_value)
        },
        "explanation": (
            "The changed claim was compared again against the other "
            "records for the same subject and attribute. The simulation "
            "shows how the evidence alignment and conflict count change. "
            "Original documents have not been modified."
        )
    }
