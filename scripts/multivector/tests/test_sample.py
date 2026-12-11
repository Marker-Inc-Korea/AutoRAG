import tempfile
import unittest
from pathlib import Path

from multivector.ingest import collect_source_records
from multivector.sample import create_sample_pdf


class SampleTests(unittest.TestCase):
    def test_generated_pdf_has_two_renderable_pages_and_exact_evidence(self):
        import pypdfium2 as pdfium

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.pdf"
            report = create_sample_pdf(path)
            document = pdfium.PdfDocument(path)
            try:
                self.assertEqual(len(document), 2)
                page = document[1]
                text = page.get_textpage()
                try:
                    content = text.get_text_range()
                    self.assertIn("Digital skills", content)
                    self.assertIn("EUR 18 million", content)
                finally:
                    text.close()
                    page.close()
            finally:
                document.close()
            rows, coverage = collect_source_records(
                [path], "colqwen2", Path(directory) / "images", render_width=128
            )
            self.assertEqual([row["page_number_1based"] for row in rows], [1, 2])
            self.assertTrue(coverage[0]["all_pages_processed"])
            self.assertEqual(report["expected_page"], 2)

    def test_sample_generation_refuses_existing_user_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.pdf"
            path.write_bytes(b"user data")
            with self.assertRaises(FileExistsError):
                create_sample_pdf(path)
            self.assertEqual(path.read_bytes(), b"user data")


if __name__ == "__main__":
    unittest.main()
