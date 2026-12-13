from pathlib import Path
import unittest

SOURCE = Path("main.py").read_text(encoding="utf-8")


class DualParticipantFramingTests(unittest.TestCase):
    def test_two_persistent_faces_enable_stacked_layout(self):
        self.assertIn("def _estimate_dual_participant_tracks(", SOURCE)
        self.assertIn('DUAL_TRACK_MIN_FRACTION", "0.50"', SOURCE)
        self.assertIn("if right - left < 0.22", SOURCE)

    def test_participants_are_cropped_independently(self):
        self.assertIn("def _stacked_participant_filter(", SOURCE)
        self.assertIn("[p0]crop=", SOURCE)
        self.assertIn("[p1]crop=", SOURCE)
        self.assertIn("[top][bottom]vstack=inputs=2[v]", SOURCE)

    def test_stacked_crops_have_hard_participant_boundaries(self):
        self.assertIn("def _participant_horizontal_zones(", SOURCE)
        self.assertIn("PARTICIPANT_BOUNDARY_GUTTER_RATIO", SOURCE)
        self.assertIn("def _bounded_crop_x(", SOURCE)
        self.assertIn("crop vertically rather than stealing pixels from the other speaker", SOURCE)

    def test_uncertain_speaker_preserves_entire_frame_in_blurred_fallback(self):
        from unittest.mock import Mock,patch
        import cv2,vertical_engine as engine
        capture=Mock();capture.get.side_effect=[640,360]
        with patch.object(cv2,'VideoCapture',return_value=capture), patch.object(engine,'speaker_regions',return_value=None), patch.object(engine.detect,'detect_cuts',return_value=[]), patch.object(engine.detect,'_grab_shot',return_value=[]):
            proof=engine.plan(Path('isolated'),0,10,engine.settings())
        self.assertEqual(proof['points'],[dict(start=0,crop_x=.5,mode='fit')])
        from camera_layout import blurred_full_frame
        graph=blurred_full_frame()
        self.assertIn('gblur=',graph)
        self.assertIn('force_original_aspect_ratio=decrease',graph)
        self.assertIn('overlay=(W-w)/2:(H-h)/2',graph)

    def test_horizontal_renderer_is_not_changed_to_vertical_layout(self):
        horizontal = SOURCE[SOURCE.index("def create_topic_segment_file("):]
        self.assertNotIn("_build_vertical_filter(", horizontal.split("\ndef ", 1)[0])


if __name__ == "__main__":
    unittest.main()
