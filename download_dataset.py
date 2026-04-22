import html
import re
from pathlib import Path

import requests

URLS = [
    "http://az.lib.ru/t/tolstoj_lew_nikolaewich/text_0039.shtml",
    "http://az.lib.ru/t/tolstoj_lew_nikolaewich/text_0040.shtml",
    "http://az.lib.ru/t/tolstoj_lew_nikolaewich/text_0050.shtml",
    "http://az.lib.ru/t/tolstoj_lew_nikolaewich/text_0060.shtml",
    "http://az.lib.ru/t/tolstoj_lew_nikolaewich/text_0070.shtml",
    "http://az.lib.ru/t/tolstoj_lew_nikolaewich/text_0080.shtml",
    "http://az.lib.ru/t/tolstoj_lew_nikolaewich/text_0090.shtml",
    "http://az.lib.ru/t/tolstoj_lew_nikolaewich/text_1860_dekabristy.shtml",
]

STRIPTAGS_RE = re.compile(r"(<!--.*?-->|<[^>]*>)", re.S)


def download(url: str) -> str:
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    response.encoding = response.apparent_encoding
    return response.text


def to_text(s: str) -> str:
    return html.unescape(STRIPTAGS_RE.sub("", s))


def beautify(s: str) -> str:
    lines = [x.strip() for x in s.split("\n") if x.strip()]
    cut_idx = None
    for i in range(min(100, len(lines))):
        if lines[i] == "-->":
            cut_idx = i
            break
    if cut_idx is not None:
        lines = lines[cut_idx + 1 :]
    return "\n".join(lines)


def main():
    out_dir = Path("data")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "dataset.txt"

    with out_path.open("w", encoding="utf-8") as f:
        for url in URLS:
            print(f"Downloading: {url}")
            text = beautify(to_text(download(url)))
            f.write(text)
            f.write("\n\n")

    print(f"Saved to {out_path.resolve()}")


if __name__ == "__main__":
    main()