import pytest

from fsai_agents.modules.github_automation.doc_checker import check_adr, check_asf

ASF_LINES = {
    "platform": "AI compute platform: Jetson Orin.",
    "structure": "Software structure: perception, planning, control.",
    "sensors": "Sensors: camera and lidar.",
    "learned": "Learned data is removed before each autocross run.",
}

ADR_LINES = {
    "computer": "The AI computer is a Jetson Orin.",
    "sensors": "We selected a camera and a lidar as sensors.",
    "software": "The software performs the dynamic driving task in four modules.",
}


def asf_pages(without=None):
    lines = [text for name, text in ASF_LINES.items() if name != without]
    return ["\n".join(lines)]


def adr_pages(without=None, diagram=True):
    lines = [text for name, text in ADR_LINES.items() if name != without]
    if diagram:
        lines.append("Figure 1: overview")
    return ["\n".join(lines)]


SEEDED_ASF_ERRORS = [
    (asf_pages() + ["filler"] * 8, "ASF body is 9 pages, the limit is 8"),
    (asf_pages("platform"), "ASF is missing: AI compute platform description"),
    (asf_pages("structure"), "ASF is missing: high-level software structure"),
    (asf_pages("sensors"), "ASF is missing: details of all sensors"),
    (asf_pages("learned"), "ASF is missing: removal of learned data"),
]

SEEDED_ADR_ERRORS = [
    (adr_pages() + ["filler"] * 5, "ADR is 6 pages, the limit is 5"),
    (adr_pages("computer"), "ADR is missing: AI computer description"),
    (adr_pages("sensors"), "ADR is missing: selected sensors"),
    (adr_pages("software"), "ADR is missing: software for the dynamic driving task"),
    (adr_pages(diagram=False), "ADR is missing: high-level software structure diagram"),
]


def test_a_correct_asf_and_adr_have_no_problems():
    assert check_asf(asf_pages()) == []
    assert check_adr(adr_pages(), image_count=0) == []


@pytest.mark.parametrize(("document", "expected"), SEEDED_ASF_ERRORS)
def test_every_seeded_asf_error_is_found(document, expected):
    assert check_asf(document) == [expected]


@pytest.mark.parametrize(("document", "expected"), SEEDED_ADR_ERRORS)
def test_every_seeded_adr_error_is_found(document, expected):
    assert check_adr(document, image_count=0) == [expected]
