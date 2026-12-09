from pypdf import PdfWriter

from fsai_agents.modules.github_automation.doc_checker import (
    check_adr,
    check_adr_diagram,
    check_adr_items,
    check_adr_length,
    check_asf,
    check_asf_items,
    check_asf_length,
    load_pdf,
)


def pages(count, text="text"):  # fake pages
    return [text] * count


def test_asf_body_of_eight_pages_is_fine():
    assert check_asf_length(pages(8)) == []


def test_asf_body_of_nine_pages_is_too_long():
    assert check_asf_length(pages(9)) == ["ASF body is 9 pages, the limit is 8"]


def test_Asf_appendix_pages_do_not_count():
    document = pages(8) + ["Appendix A\ndatasheet"] * 3

    assert check_asf_length(document) == []


def test_asf_body_over_the_limit_Still_fails_when_an_appendix_follows():
    document = pages(9) + ["Appendix A\ndatasheet"]

    assert check_asf_length(document) == ["ASF body is 9 pages, the limit is 8"]


def test_adr_of_five_pages_is_fine():
    assert check_adr_length(pages(5)) == []


def test_adr_of_six_pages_is_too_long():
    assert check_adr_length(pages(6)) == ["ADR is 6 pages, the limit is 5"]


ASF_TEXT = (
    "AI compute platform: Jetson Orin.\n"
    "Software structure: perception, planning, control.\n"
    "Sensors: camera and lidar details.\n"
    "Learned data is removed before each autocross run."
)

ADR_TEXT = (
    "The AI computer is a Jetson Orin.\n"
    "We selected a camera and a lidar as sensors.\n"
    "The software performs the dynamic driving task in four modules."
)


def test_asf_with_every_required_item_has_no_problems():
    assert check_asf_items([ASF_TEXT]) == []


def test_asf_reports_each_missing_item_by_name():
    text = "AI compute platform: Jetson Orin.\nSensors: camera."

    assert check_asf_items([text]) == [
        "ASF is missing: high-level software structure",
        "ASF is missing: removal of learned data",
    ]


def test_asf_item_search_ignores_capital_letters():
    assert check_asf_items([ASF_TEXT.upper()]) == []


def test_asf_items_can_be_spread_over_pages():
    page_list = ASF_TEXT.split("\n")

    assert check_asf_items(page_list) == []


def test_adr_with_every_required_item_has_no_problems():
    assert check_adr_items([ADR_TEXT]) == []


def test_adr_reports_each_missing_item_by_name():
    assert check_adr_items(["The AI computer is a Jetson Orin."]) == [
        "ADR is missing: selected sensors",
        "ADR is missing: software for the dynamic driving task",
    ]


def test_adr_with_an_image_has_a_diagram():
    assert check_adr_diagram(["text"], image_count=1) == []


def test_adr_with_a_figure_caption_has_a_diagram():
    assert check_adr_diagram(["Figure 1: software structure"], image_count=0) == []


def test_adr_without_image_or_caption_is_missing_a_diagram():
    assert check_adr_diagram(["only text"], image_count=0) == [
        "ADR is missing: high-level software structure diagram"
    ]


def test_the_word_configure_is_not_a_figure_caption():
    assert check_adr_diagram(["We configure the nodes"], image_count=0) == [
        "ADR is missing: high-level software structure diagram"
    ]


def make_pdf(path, page_count):
    writer = PdfWriter()
    for _ in range(page_count):
        writer.add_blank_page(width=200, height=200)
    with open(path, "wb") as file:
        writer.write(file)


def test_load_pdf_gives_one_text_per_page_and_the_image_count(tmp_path):
    path = tmp_path / "doc.pdf"
    make_pdf(path, 3)

    pages, image_count = load_pdf(path)

    assert len(pages) == 3
    assert image_count == 0


def test_check_asf_combines_the_length_and_item_checks():
    document = ["text"] * 9

    assert check_asf(document) == [
        "ASF body is 9 pages, the limit is 8",
        "ASF is missing: AI compute platform description",
        "ASF is missing: high-level software structure",
        "ASF is missing: details of all sensors",
        "ASF is missing: removal of learned data",
    ]


def test_check_adr_combines_length_items_and_diagram():
    document = ["text"] * 6

    assert check_adr(document, image_count=0) == [
        "ADR is 6 pages, the limit is 5",
        "ADR is missing: AI computer description",
        "ADR is missing: selected sensors",
        "ADR is missing: software for the dynamic driving task",
        "ADR is missing: high-level software structure diagram",
    ]
