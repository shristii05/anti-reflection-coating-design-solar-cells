"""Download ASTM G173 spreadsheet and refractiveindex.info optical-constants database."""
from pathlib import Path
import requests
import zipfile

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

# Current NLR spreadsheet URL. The query string is included in the current download link.
NLR_URLS = [
    "https://www.nlr.gov/media/docs/libraries/grid/astmg173.xls?sfvrsn=d186dec0_1",
    "https://www.nrel.gov/grid/solar-resource/assets/data/astmg173.xls",
]
RII_URL = "https://codeload.github.com/polyanskiy/refractiveindex.info-database/zip/refs/heads/main"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36",
    "Referer": "https://www.nlr.gov/grid/solar-resource/spectra-am1.5",
}

def download_first_working(urls, destination):
    last_error = None
    for url in urls:
        try:
            print(f"Trying: {url}")
            response = requests.get(url, headers=HEADERS, timeout=120)
            response.raise_for_status()
            # Prevent saving an HTML error page under an .xls filename.
            if len(response.content) < 10_000:
                raise RuntimeError(f"Response unexpectedly small ({len(response.content)} bytes).")
            destination.write_bytes(response.content)
            print(f"Saved {destination.name} ({len(response.content):,} bytes)")
            return
        except Exception as exc:
            last_error = exc
            print(f"Download attempt failed: {exc}")
    raise RuntimeError(
        "Could not download ASTM G173 from the official endpoints. "
        "Do not substitute a blackbody spectrum; tell me the error output."
    ) from last_error

def download(url, destination):
    print(f"Downloading {url}")
    response = requests.get(url, headers=HEADERS, timeout=180)
    response.raise_for_status()
    destination.write_bytes(response.content)
    print(f"Saved {destination.name} ({len(response.content):,} bytes)")

def main():
    # Official NLR/NREL ASTM G173 spreadsheet, not the old ZIP endpoint.
    download_first_working(NLR_URLS, RAW / "astmg173.xls")

    # Refractiveindex.info database archive.
    rii_zip = RAW / "refractiveindex-database-main.zip"
    download(RII_URL, rii_zip)

    candidates = {
        "silicon_green_2008": ("/Si/", "Green-2008.yml"),
        "silica_malitson": ("/SiO2/", "Malitson.yml"),
        "mgf2_dodge_o": ("/MgF2/", "Dodge-o.yml"),
        "silicon_nitride_luke": ("/Si3N4/", "Luke.yml"),
    }

    with zipfile.ZipFile(rii_zip) as zf:
        names = zf.namelist()
        for key, (folder_hint, basename) in candidates.items():
            matches = [
                name for name in names
                if name.endswith("/" + basename) and folder_hint in name
            ]
            if not matches:
                print(f"WARNING: Could not find candidate {key} ({basename})")
                continue
            # Save all matching exact records if the archive contains duplicates.
            for index, member in enumerate(matches, start=1):
                suffix = "" if len(matches) == 1 else f"_{index}"
                out = RAW / f"{key}{suffix}.yml"
                out.write_bytes(zf.read(member))
                print(f"Extracted {member} -> {out.name}")

    print("\nDownload step complete.")
    print("Next run: python src\\prepare_data.py")

if __name__ == "__main__":
    main()
