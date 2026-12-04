import copy
import unittest
from unittest.mock import Mock, patch

from update_descriptions import replacement_snippet, verified_readback, verify_update
from upload_videos import SetupError


class DescriptionTests(unittest.TestCase):
    def setUp(self):
        self.video = {'id': 'abcdefghijk', 'snippet': {
            'channelId': 'channel', 'title': 'Keep this title | 4K', 'description': 'Old text',
            'categoryId': '27', 'tags': ['MNIST', 'neural network'],
            'defaultLanguage': 'en', 'defaultAudioLanguage': 'en',
            'thumbnails': {'default': {'url': 'unchanged'}}, 'publishedAt': '2026-12-03'},
            'status': {'privacyStatus': 'public', 'selfDeclaredMadeForKids': False}}

    def test_preserve_writable_metadata_without_readonly_fields(self):
        snippet = replacement_snippet(self.video, 'Shorter text')
        self.assertEqual(snippet['title'], self.video['snippet']['title'])
        self.assertEqual(snippet['tags'], self.video['snippet']['tags'])
        self.assertEqual(snippet['defaultAudioLanguage'], 'en')
        self.assertEqual(snippet['description'], 'Shorter text')
        self.assertNotIn('channelId', snippet)
        self.assertNotIn('thumbnails', snippet)
        self.assertNotIn('status', snippet)
        self.assertEqual(self.video['snippet']['description'], 'Old text')

    def test_description_only_readback(self):
        after = copy.deepcopy(self.video)
        after['snippet']['description'] = 'New'
        verify_update(self.video, after, 'New')

    def test_detect_visibility_title_or_tag_change(self):
        for part, field, value in [('status', 'privacyStatus', 'private'),
                                   ('snippet', 'title', 'Different'), ('snippet', 'tags', [])]:
            after = copy.deepcopy(self.video)
            after['snippet']['description'] = 'New'
            after[part][field] = value
            with self.assertRaises(SetupError):
                verify_update(self.video, after, 'New')

    def test_invalid_descriptions_and_missing_category(self):
        for description in ['', '<invalid>', 'x' * 5001]:
            with self.assertRaises(SetupError):
                replacement_snippet(self.video, description)
        del self.video['snippet']['categoryId']
        with self.assertRaises(SetupError):
            replacement_snippet(self.video, 'New')

    def test_retry_stale_readback_without_repeating_write(self):
        client = Mock()
        after = copy.deepcopy(self.video)
        after['snippet']['description'] = 'New'
        request = client.videos.return_value.list.return_value
        request.execute.side_effect = [{'items': [self.video]}, {'items': [self.video]}, {'items': [after]}]
        with patch('update_descriptions.time.sleep') as sleep:
            self.assertEqual(verified_readback(client, self.video, 'New'), after)
        self.assertEqual(request.execute.call_count, 3)
        self.assertEqual(sleep.call_count, 2)
        client.videos.return_value.update.assert_not_called()

    def test_readback_stops_immediately_if_visibility_changes(self):
        client = Mock()
        after = copy.deepcopy(self.video)
        after['status']['privacyStatus'] = 'private'
        client.videos.return_value.list.return_value.execute.return_value = {'items': [after]}
        with patch('update_descriptions.time.sleep') as sleep, self.assertRaises(SetupError):
            verified_readback(client, self.video, 'New')
        sleep.assert_not_called()

    def test_stale_readback_has_a_finite_retry_limit(self):
        client = Mock()
        request = client.videos.return_value.list.return_value
        request.execute.return_value = {'items': [self.video]}
        with patch('update_descriptions.time.sleep'), self.assertRaises(SetupError):
            verified_readback(client, self.video, 'New')
        self.assertEqual(request.execute.call_count, 6)


if __name__ == '__main__':
    unittest.main()
