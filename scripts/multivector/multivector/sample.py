import hashlib
from pathlib import Path


def _text(x, y, size, value, color="0.13 0.22 0.34"):
    escaped = value.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    return f"{color} rg BT /F1 {size} Tf 1 0 0 1 {x} {y} Tm ({escaped}) Tj ET\n"


def create_sample_pdf(path):
    path = Path(path).expanduser().resolve()
    if path.exists():
        raise FileExistsError(f"Refuse to overwrite an existing sample path: {path}")
    first = _text(
        48, 744, 10, "NORTHSTAR LEARNING FUND / SYNTHETIC SAMPLE", "0.18 0.38 0.72"
    )
    first += _text(48, 697, 28, "Annual programme update") + _text(
        48, 669, 12, "Participation grew throughout the year."
    )
    first += _text(48, 615, 15, "Participants by quarter")
    for index, (quarter, value) in enumerate(
        [("Q1", 14), ("Q2", 19), ("Q3", 23), ("Q4", 31)]
    ):
        x = 70 + index * 125
        height = value * 8
        first += f"0.18 0.38 0.72 rg {x} 270 65 {height} re f\n"
        first += _text(x + 18, 248, 12, quarter) + _text(
            x + 15, 280 + height, 12, f"{value},000"
        )
    first += _text(
        48, 193, 11, "The chart reports participant counts, not financial allocations."
    )
    first += _text(
        48, 52, 9, "Fictional data for software demonstration. No real-world claims."
    ) + _text(550, 52, 10, "1")
    second = _text(
        48, 744, 10, "NORTHSTAR LEARNING FUND / SYNTHETIC SAMPLE", "0.18 0.38 0.72"
    )
    second += _text(48, 697, 28, "Programme funding") + _text(
        48, 668, 12, "Approved allocations for the current year"
    )
    second += "0.93 0.96 1 rg 48 572 516 44 re f\n"
    second += _text(65, 590, 12, "Programme") + _text(370, 590, 12, "Allocation")
    for y, name, amount in [
        (548, "Health education", "EUR 12 million"),
        (497, "Digital skills", "EUR 18 million"),
        (446, "Climate adaptation", "EUR 9 million"),
    ]:
        second += _text(65, y, 13, name) + _text(370, y, 13, amount)
        second += f"0.84 0.88 0.93 RG 48 {y - 17} m 564 {y - 17} l S\n"
    second += _text(
        48, 358, 12, "Digital skills received the largest allocation: EUR 18 million."
    )
    second += _text(
        48,
        330,
        11,
        "Funding allocations are independent of the participant counts on page 1.",
    )
    second += _text(
        48, 52, 9, "Fictional data for software demonstration. No real-world claims."
    ) + _text(550, 52, 10, "2")
    streams = [first.encode("ascii"), second.encode("ascii")]
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R 5 0 R] /Count 2 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 7 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length "
        + str(len(streams[0])).encode()
        + b" >>\nstream\n"
        + streams[0]
        + b"endstream",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 7 0 R >> >> /Contents 6 0 R >>",
        b"<< /Length "
        + str(len(streams[1])).encode()
        + b" >>\nstream\n"
        + streams[1]
        + b"endstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    data = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for index, value in enumerate(objects, 1):
        offsets.append(len(data))
        data.extend(f"{index} 0 obj\n".encode() + value + b"\nendobj\n")
    xref = len(data)
    data.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for offset in offsets[1:]:
        data.extend(f"{offset:010d} 00000 n \n".encode())
    data.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)
    return {
        "path": str(path),
        "pages": 2,
        "sha256": hashlib.sha256(data).hexdigest(),
        "question": "Which programme received the largest allocation, and how much was allocated?",
        "expected_page": 2,
        "expected_answer": "Digital skills, EUR 18 million",
        "scope": "Synthetic quickstart fixture; not a retrieval benchmark",
    }
