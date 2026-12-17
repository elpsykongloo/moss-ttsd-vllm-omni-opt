import unittest
from pathlib import Path

from src.tts_align_chunks import (
    alignment_to_record,
    project_alignment,
    repair_alignment,
)


class AlignmentProjectionTests(unittest.TestCase):
    def test_rejects_many_units_collapsed_on_one_onset(self):
        with self.assertRaisesRegex(ValueError, "eight"):
            repair_alignment(
                [{"text": "a", "start_time": 0.2, "end_time": 0.3} for _ in range(8)],
                1.0,
            )

    def test_rejects_excessive_zero_duration_units(self):
        with self.assertRaisesRegex(ValueError, "excessive"):
            repair_alignment(
                [
                    {"text": "a", "start_time": index * 0.1, "end_time": index * 0.1}
                    for index in range(16)
                ],
                2.0,
            )

    def test_repairs_local_inversion_using_both_neighbors(self):
        repaired, changes = repair_alignment(
            [
                {"text": "a", "start_time": 0.30, "end_time": 0.40},
                {"text": "b", "start_time": 0.28, "end_time": 0.38},
                {"text": "c", "start_time": 0.70, "end_time": 0.80},
            ],
            1.0,
        )
        self.assertAlmostEqual(repaired[0]["start_time"], 0.29)
        self.assertEqual(len(changes), 2)
        self.assertAlmostEqual(repaired[1]["start_time"], 0.29)

    def test_repairs_small_audio_boundary_overflow(self):
        repaired, _ = repair_alignment(
            [
                {"text": "a", "start_time": -0.02, "end_time": 0.2},
                {"text": "b", "start_time": 0.8, "end_time": 1.03},
            ],
            1.0,
        )
        self.assertEqual(
            (repaired[0]["start_time"], repaired[1]["end_time"]), (0.0, 1.0)
        )

    def test_refuses_large_text_audio_mismatch(self):
        with self.assertRaisesRegex(ValueError, "320 ms"):
            repair_alignment(
                [{"text": "a", "start_time": 21.5, "end_time": 103.0}], 21.44
            )

    def test_repairs_end_before_start(self):
        repaired, _ = repair_alignment(
            [{"text": "a", "start_time": 0.4, "end_time": 0.39}], 1.0
        )
        self.assertEqual(repaired[0]["end_time"], 0.4)

    def test_boundary_uses_onset_with_80ms_shift(self):
        chunks = project_alignment(
            "你好啊",
            [
                {"text": "你", "start_time": 0.239, "end_time": 0.5},
                {"text": "好", "start_time": 0.24, "end_time": 0.6},
                {"text": "啊", "start_time": 0.56, "end_time": 0.7},
            ],
            0.8,
        )
        self.assertEqual(chunks, ["你", "好", "啊"])

    def test_preserves_original_punctuation_and_spacing(self):
        chunks = project_alignment(
            "Hello, world!",
            [
                {"text": "Hello", "start_time": 0.0, "end_time": 0.3},
                {"text": "world", "start_time": 0.5, "end_time": 0.7},
            ],
            0.8,
        )
        self.assertEqual("".join(chunks), "Hello, world!")
        self.assertEqual(chunks[:2], ["Hello, ", "world!"])

    def test_missing_word_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "coverage"):
            project_alignment(
                "Hello world",
                [{"text": "Hello", "start_time": 0.0, "end_time": 0.2}],
                1.0,
            )

    def test_preserves_speaker_text_and_dense_silence(self):
        source = {
            "id": "sample",
            "people": [{"people_id": 0}, {"people_id": 1}],
            "complete_content": [
                {"people_id": 0, "text": "Hello!"},
                {"people_id": 1, "text": "Hi."},
                {"people_id": 0, "text": "OK?"},
            ],
        }
        exported = alignment_to_record(
            source,
            [
                {"text": "Hello", "start_time": 0.0, "end_time": 0.3},
                {"text": "Hi", "start_time": 0.56, "end_time": 0.7},
                {"text": "OK", "start_time": 1.2, "end_time": 1.3},
            ],
            1.4,
            Path("test.wav"),
        )
        self.assertEqual(
            [chunk["content"] for chunk in exported["chunkwised_content"]],
            [
                {"person_0": "Hello!", "person_1": ""},
                {"person_0": "", "person_1": ""},
                {"person_0": "", "person_1": "Hi."},
                {"person_0": "", "person_1": ""},
                {"person_0": "OK?", "person_1": ""},
            ],
        )

    def test_rejects_alignment_unit_crossing_messages(self):
        source = {
            "id": "sample",
            "people": [{}, {}],
            "complete_content": [
                {"people_id": 0, "text": "a"},
                {"people_id": 1, "text": "b"},
            ],
        }
        with self.assertRaisesRegex(ValueError, "boundary"):
            alignment_to_record(
                source,
                [
                    {"text": "ab", "start_time": 0.0, "end_time": 0.2},
                ],
                0.32,
                Path("test.wav"),
            )


if __name__ == "__main__":
    unittest.main()
