import re

from pypdf import PdfReader

ASF_BODY_LIMIT = 8
ADR_LIMIT = 5


def body_page_count(pages):
    for number, text in enumerate(pages):
        lines = text.strip().splitlines()
        if lines and lines[0].strip().lower().startswith("appendix"):
            return number
    return len(pages)


def check_asf_length(pages):
    body = body_page_count(pages)
    if body > ASF_BODY_LIMIT:
        return [f"ASF body is {body} pages, the limit is {ASF_BODY_LIMIT}"]
    return []


def check_adr_length(pages):
    if len(pages) > ADR_LIMIT:
        return [f"ADR is {len(pages)} pages, the limit is {ADR_LIMIT}"]
    return []


ASF_ITEMS = {
    "AI compute platform description": ("compute platform", "ai computer"),
    "high-level software structure": ("software structure", "software architecture"),
    "details of all sensors": ("sensor",),
    "removal of learned data": ("learned data",),
}

ADR_ITEMS = {
    "AI computer description": ("compute platform", "ai computer"),
    "selected sensors": ("sensor",),
    "software for the dynamic driving task": ("software", "dynamic driving task"),
}


def missing_items(pages, items):
    text = "\n".join(pages).lower()
    return [name for name, keywords in items.items() if not any(word in text for word in keywords)]


def check_asf_items(pages):
    return [f"ASF is missing: {name}" for name in missing_items(pages, ASF_ITEMS)]


def check_adr_items(pages):
    return [f"ADR is missing: {name}" for name in missing_items(pages, ADR_ITEMS)]


CAPTION = re.compile(r"\bfig(?:ure|\.)")


def check_adr_diagram(pages, image_count):
    text = "\n".join(pages).lower()
    if image_count > 0 or CAPTION.search(text):
        return []
    return ["ADR is missing: high-level software structure diagram"]


def check_asf(pages):
    return check_asf_length(pages) + check_asf_items(pages)


def check_adr(pages, image_count):
    return check_adr_length(pages) + check_adr_items(pages) + check_adr_diagram(pages, image_count)


def load_pdf(path):
    reader = PdfReader(path)
    pages = [page.extract_text() or "" for page in reader.pages]
    image_count = sum(len(page.images) for page in reader.pages)
    return pages, image_count
