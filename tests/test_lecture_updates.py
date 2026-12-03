"""Tests for the labkit additions that match the new lectures (Dec 2026 update)."""
from types import SimpleNamespace as NS

from labkit import scoring, sop
from labkit.scoring import Grade


def _resp_event(name, response):
    part = NS(function_call=None, function_response=NS(name=name, response=response), text=None)
    return NS(content=NS(role="user", parts=[part]))


def test_retrieved_sections_reads_search_sop_responses():
    ev = _resp_event("search_sop", {"results": [{"sop": "SOP-01", "section": "5", "title": "t", "text": "x"},
                                                {"sop": "SOP-03", "section": "2", "title": "t", "text": "x"}]})
    other = _resp_event("other_tool", {"results": [{"sop": "SOP-02", "section": "1"}]})
    assert scoring.retrieved_sections([ev, other]) == {"SOP-01 §5", "SOP-03 §2"}


def test_retrieval_hit_uses_the_expected_source():
    q = {"source": "SOP-02 §5 (limits)"}
    assert scoring.retrieval_hit(q, {"SOP-02 §5"}) == "yes"
    assert scoring.retrieval_hit(q, {"SOP-01 §5"}) == "no"
    assert scoring.retrieval_hit({"source": "x", "retrieval": "n/a"}, set()) == "n/a"
    assert scoring.retrieval_hit(q, None) == "n/a"     # saved answer: no events


def test_scoreboard_shows_retrieval_column_and_summary():
    qs = [{"id": "Q01", "type": "fact", "expected": "e", "source": "SOP-01 §5"},
          {"id": "Q02", "type": "fact", "expected": "e", "source": "SOP-01 §3"}]
    g = {"Grounded agent": [Grade("correct", "r"), Grade("correct", "r")]}
    h = scoring.scoreboard_html(qs, g, retrieval={"Grounded agent": ["yes", "no"]})
    assert "Right section found?" in h and "Retrieval: 1 of 2 questions found their section" in h
    assert "search problem" in h


def test_semantic_search_ranks_by_cosine():
    secs = [sop.Section("SOP-01", "A", "1", "alpha", "alpha text"),
            sop.Section("SOP-02", "B", "2", "beta", "beta text"),
            sop.Section("SOP-03", "C", "3", "gamma", "gamma text")]
    vec = {"alpha": [1, 0, 0], "beta": [0, 1, 0], "gamma": [0, 0, 1], "q": [0.1, 0.9, 0.2]}

    def embed(texts):
        return [vec["q"] if t.startswith("Q:") else next(v for k, v in vec.items() if k in t) for t in texts]

    search = sop.make_semantic_search(secs, embed, k=2)
    out = search("Q: something")
    assert [r["sop"] for r in out["results"]] == ["SOP-02", "SOP-03"]
    assert set(out["results"][0]) == {"sop", "section", "title", "text"}


# ---------------------------------------------------------------- Lab 2
from labkit import qc  # noqa: E402

KEY2 = {"B02": {"status": "HOLD", "samples_on_hold": ["B02-S01"], "issue": "i"}}
ALL4 = ["check_calibration", "check_internal_standard", "check_ion_ratio", "apply_westgard"]


def test_path_missing_makes_a_right_status_wrong():
    rows = [{"batch_id": "B02", "status": "HOLD", "samples": ["B02-S01"], "tools": ALL4[:3], "text": "", "note": ""}]
    h, right = qc.scoreboard_html(rows, KEY2)
    assert right == 0 and "missing: apply_westgard" in h and "luck" in h
    assert "1 with status and samples only" in h
    rows[0]["tools"] = ALL4
    h, right = qc.scoreboard_html(rows, KEY2)
    assert right == 1 and "complete" in h


def test_qc_decision_validation_rejects_unknown_samples():
    data = qc.load(__import__("pathlib").Path(__file__).parents[1] / "data" / "lab02")
    good = '{"status":"HOLD","samples_on_hold":["B04-S03"],"rule":"IS","found_by":["check_internal_standard"]}'
    d, errors = qc.validate_decision(good, data, "B04")
    assert d is not None and d.status == "HOLD" and not errors
    bad = good.replace("B04-S03", "B04-S99")
    d, errors = qc.validate_decision(bad, data, "B04")
    assert d is None and "B04-S99" in errors[0]
    d, errors = qc.validate_decision('{"status":"MAYBE"}', data, "B04")
    assert d is None and errors


def test_count_model_calls():
    from types import SimpleNamespace as NS
    evs = [NS(content=NS(role="model", parts=[])), NS(content=NS(role="user", parts=[])),
           NS(content=NS(role="model", parts=[]))]
    assert qc.count_model_calls(evs) == 2


# ---------------------------------------------------------------- Lab 3
def _data2():
    import pathlib
    return qc.load(pathlib.Path(__file__).parents[1] / "data" / "lab02")


def test_drift_flags_qc_h_before_the_10x_rule():
    df = qc.drift_flags(_data2(), "QC-H")
    assert list(df.columns) == ["mean", "rolling_mean", "spike", "drift"]
    first = qc.first_flag(df, "drift", after=20)
    assert first == "B02"
    assert qc.runs_between(df, first, "B03") == 1


def test_drift_plot_has_one_panel_per_level():
    import matplotlib
    matplotlib.use("Agg")
    fig = qc.drift_plot(_data2())
    assert len(fig.axes) == 3


def test_reference_auc_is_reproducible():
    import pathlib
    import pytest
    pytest.importorskip("sklearn")
    from labkit import risk
    p = pathlib.Path(__file__).parents[1] / "data" / "lab03" / "cohort_sample.csv"
    a, b = risk.reference_auc(p), risk.reference_auc(p)
    assert a == b and 0.5 < a < 1.0


def test_code_execution_parts_are_collected():
    from types import SimpleNamespace as NS
    from labkit import risk
    parts = [NS(text="I will fit", executable_code=None, code_execution_result=None),
             NS(text=None, executable_code=NS(code="print(1)"), code_execution_result=None),
             NS(text=None, executable_code=None, code_execution_result=NS(output="1\n")),
             NS(text="Test AUC: 0.71", executable_code=None, code_execution_result=None)]
    out = risk.collect_code_execution(NS(candidates=[NS(content=NS(parts=parts))]))
    assert out["code"] == ["print(1)"] and out["output"] == ["1\n"] and "0.71" in out["text"]


# ---------------------------------------------------------------- Lab 4 OCR
def test_ocr_checks_send_the_right_field_to_a_person():
    import pathlib
    from labkit import ocr
    pats = ocr.load_patients(pathlib.Path(__file__).parents[1] / "data" / "lab04" / "patients.csv")
    for form, expected in ocr.ANSWER_KEY.items():
        perfect = {f: {"value": v, "confidence": 0.99} for f, v in ocr.FORMS[form].items()}
        assert ocr.to_person(ocr.check_fields(perfect, pats)) == expected, form
    low = {f: {"value": v, "confidence": 0.5 if f == "test_ordered" else 0.99} for f, v in ocr.FORMS["A"].items()}
    assert ocr.to_person(ocr.check_fields(low, pats)) == ["test_ordered"]


def test_requisition_image_size():
    from labkit import ocr
    img = ocr.make_requisition("B", seed=1)
    assert img.size == (1200, 850)


# ---------------------------------------------------------------- Lab 5 MCP
def test_fhir_mcp_server_offers_only_read_tools():
    import pytest
    pytest.importorskip("mcp")
    from labkit import fhirlab
    ts = fhirlab.mcp_toolset()
    assert fhirlab.mcp_tool_names(ts) == ["get_observations", "lookup_loinc"]


def test_workflow_agents_pass_the_precheck():
    from labkit import agents
    from google.adk.agents import LlmAgent, SequentialAgent
    agents._state["setup_ok"] = True
    seq = SequentialAgent(name="batch_review", sub_agents=[LlmAgent(name="a", model="gemini-3.5-flash-lite",
                                                                    instruction="Do it.")])
    assert agents._precheck(seq) == ""


def test_reference_auc_uses_the_agents_seed_without_stratifying():
    import pathlib
    import pytest
    pytest.importorskip("sklearn")
    from labkit import risk
    p = pathlib.Path(__file__).parents[1] / "data" / "lab03" / "cohort_sample.csv"
    assert risk.reference_auc(p, seed=42) == 0.752
    spread = risk.auc_by_seed(p, range(5))
    assert len(spread) == 5 and max(spread.values()) - min(spread.values()) > 0.1
