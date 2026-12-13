import re


def parse_structured_document(file_path):
    """
    Parse a structured Telugu document.

    Expected format:

    # గ్రంథం: పేరు
    ## అధ్యాయం: సంఖ్య
    ### విభాగం: పేరు

    Content...
    """

    with open(file_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    grantha = None
    chapter = None
    section = None

    sections = []
    current_text = []

    def save_section():
        """Save current section before metadata changes."""

        nonlocal current_text

        text = "\n".join(current_text).strip()

        if text:
            sections.append({
                "source": file_path.split("\\")[-1],
                "grantha": grantha,
                "chapter": chapter,
                "section": section,
                "document_type": "structured",
                "text": text
            })

        current_text = []

    for line in lines:

        line = line.strip()

        if not line:
            continue

        # Grantha
        match = re.match(r"^#\s*గ్రంథం\s*:\s*(.+)", line)

        if match:
            save_section()
            grantha = match.group(1).strip()
            continue

        # Chapter
        match = re.match(r"^##\s*అధ్యాయం\s*:\s*(.+)", line)

        if match:
            save_section()
            chapter = match.group(1).strip()
            section = None
            continue

        # Section
        match = re.match(r"^###\s*విభాగం\s*:\s*(.+)", line)

        if match:
            save_section()
            section = match.group(1).strip()
            continue

        # Normal text
        current_text.append(line)

    # Save final section
    save_section()

    return sections
