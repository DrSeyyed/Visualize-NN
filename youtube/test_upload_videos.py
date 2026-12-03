"""Offline tests only: all Google calls are faked and network sockets are blocked."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import upload_videos as uploader


CHANNEL = "UC" + "a" * 22
OTHER_CHANNEL = "UC" + "b" * 22
VIDEO_ID = "AbCdEf012_-"


class Fixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="youtube-uploader-tests-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.video = self.root / "video.mp4"
        self.video.write_bytes(b"fake video bytes; not an upload")
        (self.root / "title.txt").write_text("A Simple Neural Network", encoding="utf-8")
        (self.root / "description.txt").write_text("Offline test description", encoding="utf-8")
        self.plan = {
            "version": 1, "privacy_status": "private", "expected_channel_id": None,
            "category_id": "27", "language": "en", "made_for_kids": False, "tags": ["MNIST"],
            "episodes": [{"episode": 1, "video": "video.mp4", "title_file": "title.txt",
                          "description_file": "description.txt"}],
        }
        self.plan_path = self.root / "plan.json"
        self.save_plan()
        self.private_dir = self.root / "private"
        self.ledger_path = self.private_dir / "uploads.json"
        self.stdout, self.stderr = io.StringIO(), io.StringIO()
        self.out_context, self.err_context = redirect_stdout(self.stdout), redirect_stderr(self.stderr)
        self.out_context.__enter__()
        self.err_context.__enter__()
        self.addCleanup(self.out_context.__exit__, None, None, None)
        self.addCleanup(self.err_context.__exit__, None, None, None)
        self.network = patch.object(socket, "socket", side_effect=AssertionError("NETWORK IS FORBIDDEN IN TESTS"))
        self.network.start()
        self.addCleanup(self.network.stop)

    def save_plan(self):
        self.plan_path.write_text(json.dumps(self.plan), encoding="utf-8")

    def jobs(self):
        return uploader.load_plan(self.plan_path, root=self.root)[1]

    def client(self):
        client = MagicMock()
        client.channels.return_value.list.return_value.execute.return_value = {
            "items": [{"id": CHANNEL, "snippet": {"title": "Test channel"}}]}
        client.videos.return_value.insert.return_value.next_chunk.return_value = (None, {"id": VIDEO_ID})
        client.videos.return_value.list.return_value.execute.return_value = {
            "items": [{"id": VIDEO_ID, "snippet": {"channelId": CHANNEL},
                       "status": {"privacyStatus": "private", "uploadStatus": "uploaded"},
                       "processingDetails": {"processingStatus": "processing"}}]}
        return client

    def media_factory(self):
        media = MagicMock()
        media.stream.return_value = io.BytesIO(b"fake stream")
        return MagicMock(return_value=media)


class PlanTests(Fixture):
    def test_valid_plan_reads_current_metadata_and_hashes(self):
        job = self.jobs()[0]
        self.assertEqual(job.title, "A Simple Neural Network")
        self.assertEqual(job.description, "Offline test description")
        self.assertEqual(job.sha256, uploader.sha256_file(self.video))
        self.assertEqual(job.body["status"]["privacyStatus"], "private")
        self.assertFalse(job.body["status"]["selfDeclaredMadeForKids"])

    def test_nonprivate_plan_is_rejected(self):
        for privacy in ("public", "unlisted", "", None):
            self.plan["privacy_status"] = privacy
            self.save_plan()
            with self.assertRaises(uploader.SetupError):
                self.jobs()

    def test_title_limits(self):
        for title in ("", "a" * 101, "bad<title", "two\nlines"):
            (self.root / "title.txt").write_text(title, encoding="utf-8")
            with self.assertRaises(uploader.SetupError):
                self.jobs()

    def test_description_limit_is_bytes_not_characters(self):
        (self.root / "description.txt").write_text("\u00e9" * 2501, encoding="utf-8")
        with self.assertRaises(uploader.SetupError):
            self.jobs()

    def test_path_escape_is_rejected(self):
        self.plan["episodes"][0]["video"] = "../outside.mp4"
        self.save_plan()
        with self.assertRaises(uploader.SetupError):
            self.jobs()

    def test_duplicates_and_missing_selection_are_rejected(self):
        second = dict(self.plan["episodes"][0], episode=2)
        self.plan["episodes"].append(second)
        self.save_plan()
        with self.assertRaises(uploader.SetupError):
            self.jobs()
        self.plan["episodes"].pop()
        self.save_plan()
        with self.assertRaises(uploader.SetupError):
            uploader.load_plan(self.plan_path, root=self.root, episodes=[9])


class UploadTests(Fixture):
    def test_private_upload_is_read_back_and_recorded(self):
        client, factory = self.client(), self.media_factory()
        uploader.upload_jobs(client, self.jobs(), CHANNEL, self.ledger_path, factory)
        arguments = client.videos.return_value.insert.call_args.kwargs
        self.assertFalse(arguments["notifySubscribers"])
        self.assertEqual(arguments["body"]["status"]["privacyStatus"], "private")
        self.assertTrue(factory.call_args.kwargs["resumable"])
        self.assertEqual(factory.call_args.kwargs["chunksize"], 8 * 1024 * 1024)
        self.assertTrue(factory.return_value.stream.return_value.closed)
        record = next(iter(uploader.load_ledger(self.ledger_path)["uploads"].values()))
        self.assertEqual(record["state"], "uploaded")
        self.assertEqual(record["video_id"], VIDEO_ID)
        self.assertEqual(record["processing"], "processing")

    def test_changed_metadata_does_not_duplicate_completed_upload(self):
        client = self.client()
        uploader.upload_jobs(client, self.jobs(), CHANNEL, self.ledger_path, self.media_factory())
        (self.root / "title.txt").write_text("Updated local title", encoding="utf-8")
        uploader.upload_jobs(client, self.jobs(), CHANNEL, self.ledger_path, self.media_factory())
        self.assertEqual(client.videos.return_value.insert.call_count, 1)
        self.assertIn("NOT reuploaded", self.stdout.getvalue())

    def test_wrong_channel_never_inserts_or_writes_ledger(self):
        client = self.client()
        with self.assertRaises(uploader.SetupError):
            uploader.upload_jobs(client, self.jobs(), OTHER_CHANNEL, self.ledger_path, self.media_factory())
        client.videos.return_value.insert.assert_not_called()
        self.assertFalse(self.ledger_path.exists())

    def test_uncertain_attempt_blocks_blind_retry_and_sanitizes_errors(self):
        client = self.client()
        client.videos.return_value.insert.return_value.next_chunk.side_effect = ConnectionError("SECRET_TOKEN_IN_URL")
        with self.assertRaises(ConnectionError):
            uploader.upload_jobs(client, self.jobs(), CHANNEL, self.ledger_path, self.media_factory())
        self.assertNotIn("SECRET_TOKEN_IN_URL", self.ledger_path.read_text(encoding="utf-8"))
        with self.assertRaises(uploader.SetupError):
            uploader.upload_jobs(client, self.jobs(), CHANNEL, self.ledger_path, self.media_factory())
        self.assertEqual(client.videos.return_value.insert.call_count, 1)

    def test_returned_id_survives_readback_failure(self):
        client = self.client()
        client.videos.return_value.list.return_value.execute.side_effect = TimeoutError("PRIVATE_REQUEST_URL")
        with self.assertRaises(TimeoutError):
            uploader.upload_jobs(client, self.jobs(), CHANNEL, self.ledger_path, self.media_factory())
        record = next(iter(uploader.load_ledger(self.ledger_path)["uploads"].values()))
        self.assertEqual(record["state"], "verify_pending")
        self.assertEqual(record["video_id"], VIDEO_ID)
        client.videos.return_value.list.return_value.execute.side_effect = None
        uploader.upload_jobs(client, self.jobs(), CHANNEL, self.ledger_path, self.media_factory())
        self.assertEqual(client.videos.return_value.insert.call_count, 1)
        self.assertEqual(next(iter(uploader.load_ledger(self.ledger_path)["uploads"].values()))["state"], "uploaded")

    def test_nonprivate_direct_job_body_is_rejected(self):
        jobs = self.jobs()
        jobs[0].body["status"]["privacyStatus"] = "public"
        client = self.client()
        with self.assertRaises(uploader.SetupError):
            uploader.upload_jobs(client, jobs, CHANNEL, self.ledger_path, self.media_factory())
        client.videos.return_value.insert.assert_not_called()

    def test_changed_local_file_is_rejected_before_insert(self):
        jobs, client = self.jobs(), self.client()
        self.video.write_bytes(b"different movie")
        with self.assertRaises(uploader.SetupError):
            uploader.upload_jobs(client, jobs, CHANNEL, self.ledger_path, self.media_factory())
        client.videos.return_value.insert.assert_not_called()

    def test_wrong_visibility_readback_is_not_marked_successful(self):
        client = self.client()
        client.videos.return_value.list.return_value.execute.return_value["items"][0]["status"]["privacyStatus"] = "unlisted"
        with self.assertRaises(uploader.SetupError):
            uploader.upload_jobs(client, self.jobs(), CHANNEL, self.ledger_path, self.media_factory())
        self.assertEqual(next(iter(uploader.load_ledger(self.ledger_path)["uploads"].values()))["state"], "verify_pending")

    def test_manual_recovery_only_records_existing_private_video(self):
        client, job = self.client(), self.jobs()[0]
        key = f"{CHANNEL}:{job.sha256}"
        uploader.atomic_json(self.ledger_path, {"version": 1, "uploads": {key: {"state": "uncertain"}}})
        uploader.record_existing(client, job, VIDEO_ID, CHANNEL, self.ledger_path)
        client.videos.return_value.insert.assert_not_called()
        self.assertEqual(uploader.load_ledger(self.ledger_path)["uploads"][key]["video_id"], VIDEO_ID)


class SetupTests(Fixture):
    def test_default_mode_is_offline_and_does_not_create_private_dir(self):
        real_loader = uploader.load_plan
        with patch.object(uploader, "load_plan", side_effect=lambda path, episodes=None: real_loader(path, root=self.root, episodes=episodes)), \
                patch.object(uploader, "authorize") as auth, patch.object(uploader, "cached_credentials") as cached:
            result = uploader.main(["--plan", str(self.plan_path), "--private-dir", str(self.private_dir)])
        self.assertEqual(result, 0)
        auth.assert_not_called()
        cached.assert_not_called()
        self.assertFalse(self.private_dir.exists())

    def test_upload_without_confirmed_channel_fails_before_auth_or_directory_creation(self):
        real_loader = uploader.load_plan
        with patch.object(uploader, "load_plan", side_effect=lambda path, episodes=None: real_loader(path, root=self.root, episodes=episodes)), \
                patch.object(uploader, "cached_credentials") as cached:
            result = uploader.main(["--upload", "--plan", str(self.plan_path), "--private-dir", str(self.private_dir)])
        self.assertEqual(result, 1)
        cached.assert_not_called()
        self.assertFalse(self.private_dir.exists())

    def test_malicious_client_endpoints_are_rejected(self):
        config = {"installed": {"client_id": "fake.apps.googleusercontent.com", "client_secret": "TEST_ONLY_NOT_A_SECRET",
                                "auth_uri": "https://accounts.google.com/o/oauth2/auth",
                                "token_uri": "https://attacker.invalid/token"}}
        path = self.root / "fake_oauth.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        with self.assertRaises(uploader.SetupError):
            uploader.validated_client_config(path)
        config["installed"]["token_uri"] = "https://oauth2.googleapis.com/token"
        path.write_text(json.dumps(config), encoding="utf-8")
        self.assertEqual(uploader.validated_client_config(path), config)

    def test_nonblocking_process_lock(self):
        with uploader.upload_lock(self.private_dir):
            with self.assertRaises(uploader.SetupError):
                with uploader.upload_lock(self.private_dir):
                    self.fail("Second concurrent uploader acquired the lock")


if __name__ == "__main__":
    unittest.main()
