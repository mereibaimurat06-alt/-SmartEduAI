from pathlib import Path
from gettext import GNUTranslations

from babel.messages.catalog import Catalog
from babel.messages.mofile import write_mo
from babel.messages.pofile import write_po

root = Path(__file__).resolve().parent
entries = [row.split("|") for row in (root / "interface.tsv").read_text(encoding="utf-8").splitlines()]
for index, locale in [(1, "kk"), (2, "ru"), (0, "en")]:
    folder = root / locale / "LC_MESSAGES"
    folder.mkdir(parents=True, exist_ok=True)
    catalog = Catalog(locale=locale, project="SmartEdu", charset="utf-8")
    for entry in entries:
        catalog.add(entry[0], entry[index])
    with (folder / "messages.po").open("wb") as stream:
        write_po(stream, catalog, sort_output=True)
    with (folder / "messages.mo").open("wb") as stream:
        write_mo(stream, catalog)
