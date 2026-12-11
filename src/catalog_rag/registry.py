"""The registered PDF converters, selected by name.

It is its own module because it imports every implementation, and each
implementation imports the shared types from `convert`.
"""

from catalog_rag.convert import Converter
from catalog_rag.docling_converter import DoclingConverter
from catalog_rag.pymupdf4llm_converter import PyMuPdf4LlmConverter

CONVERTERS: dict[str, Converter] = {
    "docling": DoclingConverter(),
    "pymupdf4llm": PyMuPdf4LlmConverter(),
}

# Docling reads each half of a two-up spread page in order, pymupdf4llm
# interleaves them.
DEFAULT_CONVERTER = "docling"
