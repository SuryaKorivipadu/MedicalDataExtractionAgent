"""LangGraph starter for extracting a diagnosis and ICD-10 code from a note."""

import logging
import re
from pathlib import Path
from typing import Literal, TypedDict

import ollama
from langgraph.graph import END, START, StateGraph


# Step 1: Keep two sample notes available so either routing path can be tested.
SAMPLE_PATIENT_NOTE_WITH_ICD_10 = "The patient reported persistent headaches and dizziness during today's visit. After reviewing the symptoms and elevated blood pressure, the physician diagnosed the patient with essential hypertension. The corresponding ICD-10-CM code: I10."

SAMPLE_PATIENT_NOTE_WITHOUT_ICD_10 = "The patient came in reporting persistent thirst, fatigue, and frequent urination. The physician diagnosed the patient with type 2 diabetes mellitus. Lifestyle counseling was recommended at follow-up."


# Step 2: Configure logging and define the graph state and demo code catalog.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

GRAPH_IMAGE_PATH = Path(__file__).with_name("langgraph_flow.png")

# This small local mapping keeps the example runnable without an external service. Replace it with an authoritative, licensed ICD-10 source for production use.
DEMO_ICD10_CATALOG = {
    "type 2 diabetes mellitus": "E11.9",
    "essential hypertension": "I10",
    "acute bronchitis": "J20.9",
    "chronic obstructive pulmonary disease": "J44.9",
    "asthma": "J45.909",
    "acute myocardial infarction": "I21.9"
}


class PatientRecordState(TypedDict, total=False):
    """Data passed between LangGraph nodes."""

    input: str
    diagnosis_name: str
    supporting_evidence: str
    icd_10_code: str


def extract_patient_data(state: PatientRecordState) -> PatientRecordState:
    """Use Qwen through Ollama to extract the diagnosis, evidence, and code."""
    try:
        patient_note = state.get("input", "").strip()
        if not patient_note:
            raise ValueError("The patient record input must not be empty.")

        # extract the diagnosis and supporting evidence from the patient note using Qwen through Ollama
        prompt = (
            "Extract the diagnosis details from the patient note below. Return exactly these three lines and no additional text:\n"
            "diagnosis_name=the diagnosis name\n"
            "supporting_evidence=a brief exact or faithful quote from the note\n"
            f"<patient_note>\n{patient_note}\n</patient_note>"
        )
        response = ollama.chat(
            model="qwen2.5vl:3b",
            messages=[{"role": "user", "content": prompt}],
        )
        response_text = response.message.content
        if not response_text:
            raise ValueError("The language model returned an empty response.")

        extracted_fields: dict[str, str] = {}
        for field_name in ("diagnosis_name","supporting_evidence"):
            field_match = re.search(
                rf"^\s*{field_name}\s*=\s*(.*?)\s*$",
                response_text,
                re.IGNORECASE | re.MULTILINE,
            )
            extracted_fields[field_name] = (
                field_match.group(1).strip() if field_match else ""
            )

        diagnosis_name = extracted_fields["diagnosis_name"]
        supporting_evidence = extracted_fields["supporting_evidence"]
        
        # Extract an ICD-10 code directly from text such as "ICD-10-CM code: I10."
        icd_10_code_match =  re.search(r".*ICD-10-CM\s+code:(.*)",patient_note,re.IGNORECASE)
        icd_10_code = icd_10_code_match.group(1).upper() if icd_10_code_match else ""

        logger.info(
            "Extracted diagnosis=%r, supporting evidence=%r, and ICD-10 code=%r",
            diagnosis_name,
            supporting_evidence,
            icd_10_code,
        )
        return {
            "diagnosis_name": diagnosis_name,
            "supporting_evidence": supporting_evidence,
            "icd_10_code": icd_10_code,
        }
    except Exception:
        logger.exception("Patient record extraction with Ollama failed.")
        raise


def data_validation_node(
    state: PatientRecordState,
) -> Literal["icd10_code_fetch", "__end__"]:
    """Validate extracted fields and choose the conditional graph route."""
    diagnosis_name = state.get("diagnosis_name", "").strip()
    if not diagnosis_name:
        raise ValueError("A diagnosis is required before continuing.")

    icd_10_code = state.get("icd_10_code", "").strip()
    if icd_10_code != "" and icd_10_code.lower() != "blank":
        logger.info("A documented ICD-10 code is present; ending the flow.")
        return "end"

    logger.info("No ICD-10 code was documented; routing to the code lookup node.")
    return "icd10_fetch"


def fetch_icd10_code(state: PatientRecordState) -> PatientRecordState:
    """Look up a missing code in the local demo catalog."""
    try:
        diagnosis_name = state.get("diagnosis_name", "").strip()
        if not diagnosis_name:
            raise ValueError("Cannot look up an ICD-10 code without a diagnosis.")

        icd_10_code = DEMO_ICD10_CATALOG.get(diagnosis_name.lower())
        if icd_10_code is None:
            raise ValueError(
                f"No demo ICD-10 mapping is configured for {diagnosis_name!r}."
            )

        logger.info(
            "Found demo ICD-10 code %s for diagnosis %r",
            icd_10_code,
            diagnosis_name,
        )
        return {"icd_10_code": icd_10_code}
    except ValueError:
        logger.exception("ICD-10 code lookup failed.")
        raise


# Step 3: Build the graph, using data validation as the conditional router.
def build_patient_record_graph():
    graph_builder = StateGraph(PatientRecordState)
    graph_builder.add_node("data_extraction", extract_patient_data)
    graph_builder.add_node("icd10_fetch", fetch_icd10_code)

    graph_builder.add_edge(START, "data_extraction")
    graph_builder.add_conditional_edges(
        "data_extraction", 
        data_validation_node,
        {
            "icd10_fetch": "icd10_fetch",
            "end": END,
        },
    )
    graph_builder.add_edge("icd10_fetch", END)
    return graph_builder.compile()


# Step 4: Render and save a graph image, then display it when running in IPython.
def display_graph_image(graph) -> None:
    try:
        image_bytes = graph.get_graph().draw_mermaid_png()
        GRAPH_IMAGE_PATH.write_bytes(image_bytes)
        logger.info("Saved the LangGraph diagram to %s", GRAPH_IMAGE_PATH)

        try:
            from IPython import get_ipython
            from IPython.display import Image, display
        except ImportError:
            print(f"Graph image saved to: {GRAPH_IMAGE_PATH}")
            return

        if get_ipython() is None:
            print(f"Graph image saved to: {GRAPH_IMAGE_PATH}")
            return

        display(Image(data=image_bytes))
    except Exception:
        logger.exception(
            "Could not render the graph image; printing its Mermaid definition instead."
        )
        print(graph.get_graph().draw_mermaid())


# Step 5: Invoke one sample note and print the extracted result.
def main() -> None:
    try:
        patient_record_graph = build_patient_record_graph()
        display_graph_image(patient_record_graph)

        # Switch to SAMPLE_PATIENT_NOTE_WITH_ICD_10 to exercise the other route.
        result = patient_record_graph.invoke(
            {"input": SAMPLE_PATIENT_NOTE_WITH_ICD_10}
        )
        print(f"diagnosis_name={result.get('diagnosis_name', '')}")
        print(f"supporting_evidence={result.get('supporting_evidence', '')}")
        print(f"icd_10_code={result.get('icd_10_code', '')}")
    except Exception:
        logger.exception("Patient record graph execution failed.")
        raise


if __name__ == "__main__":
    main()