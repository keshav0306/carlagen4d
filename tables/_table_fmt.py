"""Small helpers shared by the map / trajectory table scripts: Markdown table printing."""


def fmt(v, nd=2, pct=False, na="n/a"):
    if v is None:
        return na
    if pct:
        return f"{100 * v:.1f}%"
    if isinstance(v, int):
        return str(v)
    return f"{v:.{nd}f}"


def ci(m, lo_hi, nd=3):
    if m is None:
        return "--"
    if not lo_hi:
        return f"{m:.{nd}f}"
    return f"{m:.{nd}f} [{lo_hi[0]:.2f}, {lo_hi[1]:.2f}]"


def print_md(header, rows):
    print("| " + " | ".join(header) + " |")
    print("|" + "|".join("---" for _ in header) + "|")
    for r in rows:
        print("| " + " | ".join(str(c) for c in r) + " |")
