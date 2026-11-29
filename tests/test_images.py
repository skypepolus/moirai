"""moirai/images.py: markers for pictures and videos, their placeholders and what they cost a window."""
import hashlib
import unittest

from moirai import images


class MarkerTests(unittest.TestCase):
    def test_a_videos_name_starts_with_v_and_a_pictures_does_not(self):
        movie, picture = b"\x00\x00\x00\x18ftypmp42" + b"x" * 40, b"\x89PNG\r\n\x1a\n" + b"x" * 40
        video_marker, picture_marker = images.add(movie, video=True), images.add(picture)
        (video_name,), (picture_name,) = images.names(video_marker), images.names(picture_marker)
        self.assertEqual(video_name, "v" + hashlib.sha256(movie).hexdigest()[:31])
        self.assertEqual(picture_name, hashlib.sha256(picture).hexdigest()[:32])
        self.assertTrue(images.is_video_name(video_name))
        self.assertFalse(images.is_video_name(picture_name))
        self.assertEqual(images.get(video_name), movie)

    def test_placeholders_and_costs_tell_them_apart(self):
        video = images.add(b"\x00\x00\x00\x18ftypmp42" + b"y" * 40, video=True)
        picture = images.add(b"\xff\xd8\xff" + b"y" * 40)
        text = "a " + video + " b " + picture + " c " + picture
        self.assertEqual(images.placeholder(text), "a [video] b [picture] c [picture]")
        self.assertEqual(images.without_pictures(text),
                         ("a  b  c ", images.VIDEO_TOKENS + 2 * images.IMAGE_TOKENS))

    def test_only_movies_are_videos(self):
        for head in (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip"):
            self.assertTrue(images.is_video(b"\x00\x00\x00\x18" + head + b"\x00" * 20))
        self.assertFalse(images.is_video(b"\x89PNG\r\n\x1a\n" + b"\x00" * 20))
        self.assertFalse(images.is_video(b"\x00\x00\x00\x18ftyp"))

    def test_a_forged_marker_is_not_made_by_text(self):
        forged = images.OPEN + "v" + "0" * 31 + images.CLOSE
        self.assertEqual(images.clean(forged), "v" + "0" * 31)

    def test_urls_of_the_wrong_kind_are_refused(self):
        with self.assertRaisesRegex(images.ImageError, "data:video/"):
            images.decode_video_url("data:image/png;base64,AAAA")
        with self.assertRaisesRegex(images.ImageError, "data:image/"):
            images.decode_url("data:video/mp4;base64,AAAA")
        with self.assertRaisesRegex(images.ImageError, "not an MP4"):
            images.decode_video_url("data:video/mp4;base64,iVBORw0KGgoAAAAN")


if __name__ == "__main__":
    unittest.main()
