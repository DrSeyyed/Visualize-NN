"""Private-only YouTube uploader. No arguments means an offline dry run."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
SCOPES = (
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
)
CHANNEL_PATTERN = re.compile(r"UC[A-Za-z0-9_-]{22}\Z")
VIDEO_PATTERN = re.compile(r"[A-Za-z0-9_-]{11}\Z")


class SetupError(ValueError):
    """Safe-to-display configuration or account mismatch message."""


@dataclass(frozen=True)
class Job:
    episode: int
    video: Path
    title: str
    description: str
    body: dict
    sha256: str
    metadata_sha256: str
    size: int
    mtime_ns: int


def sha256_file(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def default_private_dir():
    base = Path(os.environ["LOCALAPPDATA"]) if os.environ.get("LOCALAPPDATA") else Path.home() / ".local" / "share"
    return base / "VisualizeNN" / "YouTube"


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".youtube-", suffix=".tmp", delete=False) as output:
            temporary = Path(output.name)
            if os.name != "nt":
                os.chmod(temporary, 0o600)
            json.dump(data, output, indent=2, sort_keys=True)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


@contextmanager
def upload_lock(private_dir):
    """OS lock releases on a crash; a second uploader must not create duplicates."""
    private_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (private_dir / "uploads.lock").open("a+b") as handle:
        handle.seek(0, 2)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise SetupError("Another uploader is using this private directory. Stop it before retrying.") from error
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def project_file(root, value):
    if not isinstance(value, str) or not value:
        raise SetupError("Every video/title/description path must be a nonempty string.")
    path = (root / value).resolve()
    if not path.is_relative_to(root.resolve()):
        raise SetupError("Upload inputs must stay inside this repository.")
    if not path.is_file():
        raise SetupError(f"Missing input file: {path}")
    return path


def load_plan(path, root=ROOT, episodes=None):
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    if plan.get("version") != 1 or plan.get("privacy_status") != "private":
        raise SetupError("Only version-1 plans with privacy_status=private are supported.")
    if not isinstance(plan.get("made_for_kids"), bool):
        raise SetupError("Review and set the made_for_kids boolean in the plan.")
    category = plan.get("category_id")
    if not isinstance(category, str) or not category.isdigit():
        raise SetupError("category_id must be a numeric string.")
    language = plan.get("language", "en")
    if not isinstance(language, str) or not re.fullmatch(r"[A-Za-z]{2,3}(?:-[A-Za-z0-9]+)*", language):
        raise SetupError("Set a valid language code.")
    entries = plan.get("episodes")
    if not isinstance(entries, list) or not entries:
        raise SetupError("The plan needs at least one episode.")
    jobs, seen_episodes, seen_files = [], set(), set()
    for item in entries:
        number = item.get("episode")
        if type(number) is not int or number < 1 or number in seen_episodes:
            raise SetupError("Episode numbers must be unique positive integers.")
        seen_episodes.add(number)
        video = project_file(root, item.get("video"))
        if video.suffix.lower() != ".mp4":
            raise SetupError("Only MP4 episode files are accepted.")
        title = project_file(root, item.get("title_file")).read_text(encoding="utf-8").strip()
        description = project_file(root, item.get("description_file")).read_text(encoding="utf-8").strip()
        if not title or len(title) > 100 or any(c in title for c in "<>\n\r"):
            raise SetupError(f"Episode {number}: title must be a single line of 1--100 characters, without angle brackets.")
        if len(description.encode("utf-8")) > 5000 or any(c in description for c in "<>"):
            raise SetupError(f"Episode {number}: description exceeds YouTube's size/character limits.")
        tags = item.get("tags", plan.get("tags", []))
        if not isinstance(tags, list) or any(not isinstance(tag, str) or not tag.strip() for tag in tags):
            raise SetupError("Tags must be nonempty strings.")
        if sum(len(tag) + (2 if " " in tag else 0) for tag in tags) + max(0, len(tags)-1) > 500:
            raise SetupError("Tags exceed YouTube's 500-character accounting limit.")
        body = {
            "snippet": {"title": title, "description": description, "categoryId": category,
                        "defaultLanguage": language, "defaultAudioLanguage": language, "tags": tags},
            "status": {"privacyStatus": "private", "selfDeclaredMadeForKids": plan["made_for_kids"]},
        }
        before = video.stat()
        fingerprint = sha256_file(video)
        after = video.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns) or before.st_size == 0:
            raise SetupError(f"Episode {number}: video is empty or changing; finish rendering first.")
        if fingerprint in seen_files:
            raise SetupError("The plan contains the same video content more than once.")
        seen_files.add(fingerprint)
        metadata_hash = hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()
        if episodes is None or number in episodes:
            jobs.append(Job(number, video, title, description, body, fingerprint, metadata_hash,
                            after.st_size, after.st_mtime_ns))
    if episodes is not None and not set(episodes).issubset(seen_episodes):
        raise SetupError("Requested episode is missing from the plan.")
    return plan, jobs


def require_channel_id(value):
    if not isinstance(value, str) or not CHANNEL_PATTERN.fullmatch(value):
        raise SetupError("Set expected_channel_id in the plan to the confirmed UC... channel ID, or pass --channel-id.")
    return value


def validated_client_config(path):
    if not path.is_file():
        raise SetupError(f"Download a Desktop-app OAuth JSON file and save it as: {path}")
    config = json.loads(path.read_text(encoding="utf-8"))
    installed = config.get("installed", {})
    if (not isinstance(installed.get("client_id"), str) or
            not installed["client_id"].endswith(".apps.googleusercontent.com") or
            not installed.get("client_secret")):
        raise SetupError("Expected Google's Desktop-app OAuth client JSON, not an API key or service-account file.")
    if installed.get("auth_uri") not in ("https://accounts.google.com/o/oauth2/auth", "https://accounts.google.com/o/oauth2/v2/auth"):
        raise SetupError("OAuth authorization endpoint must be Google's official HTTPS endpoint.")
    if installed.get("token_uri") != "https://oauth2.googleapis.com/token":
        raise SetupError("OAuth token endpoint must be Google's official HTTPS endpoint.")
    return config


def authorize(private_dir):
    config = validated_client_config(private_dir / "client_secret.json")
    from google_auth_oauthlib.flow import InstalledAppFlow

    flow = InstalledAppFlow.from_client_config(config, scopes=SCOPES, autogenerate_code_verifier=True)
    print("Authorize upload + read-only YouTube access in your browser. Select the intended channel.", flush=True)
    credentials = flow.run_local_server(
        host="127.0.0.1", port=0, open_browser=True, timeout_seconds=300,
        access_type="offline", prompt="consent",
        authorization_prompt_message="Browser authorization opened; no video upload is happening.",
        success_message="Authorization received. Return to VS Code; no videos have been uploaded.",
    )
    granted = set(credentials.granted_scopes or credentials.scopes or ())
    if not set(SCOPES).issubset(granted) or not credentials.refresh_token:
        raise SetupError("Both requested permissions and offline access are needed. No token was saved.")
    atomic_json(private_dir / "token.json", json.loads(credentials.to_json()))
    return credentials


def cached_credentials(private_dir):
    path = private_dir / "token.json"
    if not path.is_file():
        raise SetupError("No authorization token. Complete --authorize first; --upload never opens a sign-in browser.")
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials

    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("token_uri") != "https://oauth2.googleapis.com/token":
        raise SetupError("Cached token endpoint is not Google's official token endpoint.")
    if not set(SCOPES).issubset(set(data.get("scopes", []))):
        raise SetupError("Cached authorization lacks required scopes. Run --authorize again.")
    credentials = Credentials.from_authorized_user_info(data)
    if not credentials.valid:
        if not credentials.refresh_token:
            raise SetupError("Offline authorization is missing. Run --authorize again.")
        credentials.refresh(Request())
        atomic_json(path, json.loads(credentials.to_json()))
    return credentials


def youtube_client(credentials):
    from googleapiclient.discovery import build

    return build("youtube", "v3", credentials=credentials, cache_discovery=False, static_discovery=True)


def authorized_channel(client, expected=None):
    items = client.channels().list(part="id,snippet", mine=True).execute(num_retries=3).get("items", [])
    if len(items) != 1:
        raise SetupError("Authorization must identify exactly one channel. Reauthorize the intended account/Brand Account.")
    channel = items[0]
    if expected is not None and channel["id"] != expected:
        raise SetupError(f'Channel mismatch: authorized {channel["id"]}; expected {expected}. Nothing was uploaded.')
    print(f'Authorized channel: {channel["snippet"]["title"]} ({channel["id"]})', flush=True)
    return channel["id"]


def load_ledger(path):
    if not path.exists():
        return {"version": 1, "uploads": {}}
    ledger = json.loads(path.read_text(encoding="utf-8"))
    if ledger.get("version") != 1 or not isinstance(ledger.get("uploads"), dict):
        raise SetupError("Upload ledger is invalid. Review it; do not delete it to retry blindly.")
    return ledger


def verify_uploaded(client, video_id, channel_id):
    if not isinstance(video_id, str) or not VIDEO_PATTERN.fullmatch(video_id):
        raise SetupError("YouTube did not return a valid video ID.")
    items = client.videos().list(part="snippet,status,processingDetails", id=video_id).execute(num_retries=3).get("items", [])
    if len(items) != 1:
        raise SetupError("Could not read the uploaded video back. Do not upload it again blindly.")
    video = items[0]
    if video["snippet"].get("channelId") != channel_id or video["status"].get("privacyStatus") != "private":
        raise SetupError("Readback channel/privacy mismatch. Check YouTube Studio; no further uploads will run.")
    if (video["status"].get("uploadStatus") in ("failed", "rejected", "deleted") or
            video.get("processingDetails", {}).get("processingStatus") in ("failed", "terminated")):
        raise SetupError("YouTube reports a failed/rejected/deleted upload. Review it in Studio before retrying.")
    return video.get("processingDetails", {}).get("processingStatus", "not reported")


def safe_error(error):
    """Never print request URLs, OAuth codes, refresh tokens or raw SDK errors."""
    if isinstance(error, SetupError):
        return str(error)
    status = getattr(getattr(error, "resp", None), "status", None)
    return f"{type(error).__name__}" + (f" (HTTP {status})" if status is not None else "")


def upload_jobs(client, jobs, expected_channel_id, ledger_path, media_factory=None):
    channel_id = authorized_channel(client, require_channel_id(expected_channel_id))
    ledger = load_ledger(ledger_path)
    if media_factory is None:
        from googleapiclient.http import MediaFileUpload
        media_factory = MediaFileUpload
    for job in jobs:
        if (job.body.get("status", {}).get("privacyStatus") != "private" or
                "publishAt" in job.body.get("status", {})):
            raise SetupError("Only immediate Private uploads are allowed; public/unlisted/scheduled bodies are rejected.")
        key = f"{channel_id}:{job.sha256}"
        record = ledger["uploads"].get(key)
        if record:
            if record.get("state") == "uploaded":
                print(f'Episode {job.episode}: already uploaded, skipped: https://youtu.be/{record["video_id"]}', flush=True)
                if record.get("metadata_sha256") != job.metadata_sha256:
                    print("  Local metadata changed; it was NOT reuploaded or remotely edited.", flush=True)
                continue
            if record.get("video_id"):
                processing = verify_uploaded(client, record["video_id"], channel_id)
                record.update(state="uploaded", processing=processing)
                atomic_json(ledger_path, ledger)
                print(f'Episode {job.episode}: recovered existing private upload {record["video_id"]}.', flush=True)
                continue
            raise SetupError(f"Episode {job.episode} has an uncertain/interrupted attempt. Check Studio and use --record-upload; no automatic duplicate will be created.")
        current = job.video.stat()
        if ((current.st_size, current.st_mtime_ns) != (job.size, job.mtime_ns) or
                sha256_file(job.video) != job.sha256):
            raise SetupError(f"Episode {job.episode}: file changed after the dry-run plan was built.")
        record = {
            "episode": job.episode, "title": job.title, "sha256": job.sha256,
            "metadata_sha256": job.metadata_sha256, "channel_id": channel_id,
            "state": "attempting", "started_utc": datetime.now(timezone.utc).isoformat(),
        }
        ledger["uploads"][key] = record
        atomic_json(ledger_path, ledger)  # Persist intent BEFORE the first upload request.
        try:
            media = media_factory(str(job.video), mimetype="video/mp4", chunksize=8 * 1024 * 1024, resumable=True)
            try:
                request = client.videos().insert(part="snippet,status", body=job.body,
                                                 media_body=media, notifySubscribers=False)
                response, previous_percent = None, -1
                while response is None:
                    progress, response = request.next_chunk(num_retries=5)
                    if progress is not None:
                        percent = int(progress.progress() * 100)
                        if percent != previous_percent:
                            print(f"Episode {job.episode}: {percent}%", flush=True)
                            previous_percent = percent
            finally:
                stream = media.stream() if callable(getattr(media, "stream", None)) else None
                if stream is not None:
                    stream.close()
            video_id = response.get("id")
            if not isinstance(video_id, str) or not VIDEO_PATTERN.fullmatch(video_id):
                raise SetupError("Upload response lacks a valid ID; inspect Studio before retrying.")
            record.update(video_id=video_id, state="verify_pending")
            atomic_json(ledger_path, ledger)  # Keep returned ID even if readback/network fails.
            processing = verify_uploaded(client, video_id, channel_id)
            after = job.video.stat()
            if (after.st_size, after.st_mtime_ns) != (job.size, job.mtime_ns):
                raise SetupError("The local video changed while uploading. Review the private upload.")
            record.update(state="uploaded", processing=processing, privacy="private")
            atomic_json(ledger_path, ledger)
            print(f"PRIVATE episode {job.episode}: https://youtu.be/{video_id} (processing: {processing})", flush=True)
        except Exception as error:
            record.update(state="verify_pending" if record.get("video_id") else "uncertain", error=safe_error(error))
            atomic_json(ledger_path, ledger)
            raise


def record_existing(client, job, video_id, expected_channel_id, ledger_path):
    channel_id = authorized_channel(client, require_channel_id(expected_channel_id))
    ledger = load_ledger(ledger_path)
    key = f"{channel_id}:{job.sha256}"
    record = ledger["uploads"].get(key)
    if not record or record.get("state") == "uploaded":
        raise SetupError("Recovery only accepts an existing incomplete attempt; no history was changed.")
    if record.get("video_id") and record["video_id"] != video_id:
        raise SetupError("This attempt already has a returned video ID; do not replace it with another video.")
    processing = verify_uploaded(client, video_id, channel_id)
    record.update(video_id=video_id, state="uploaded", processing=processing, privacy="private")
    atomic_json(ledger_path, ledger)
    print(f"Recorded existing private upload: https://youtu.be/{video_id}; no video was uploaded.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true", help="Offline preview; default mode.")
    modes.add_argument("--authorize", action="store_true", help="Open Google consent and identify channel; no upload.")
    modes.add_argument("--upload", action="store_true", help="Actually send the selected videos, always Private.")
    modes.add_argument("--record-upload", nargs=2, metavar=("EPISODE", "VIDEO_ID"), help="Record an existing private upload after manually reviewing an interrupted attempt.")
    parser.add_argument("--plan", type=Path, default=Path(__file__).with_name("upload_plan.json"))
    parser.add_argument("--episodes", type=int, nargs="+", help="Select episodes, e.g. --episodes 1.")
    parser.add_argument("--channel-id", help="Confirmed destination UC... ID; overrides plan's expected_channel_id.")
    parser.add_argument("--private-dir", type=Path, default=default_private_dir())
    args = parser.parse_args(argv)
    try:
        selected = args.episodes
        if args.record_upload:
            selected = [int(args.record_upload[0])]
        plan, jobs = load_plan(args.plan, episodes=selected)
        expected = args.channel_id or plan.get("expected_channel_id")
        print(f"Plan: {len(jobs)} video(s), PRIVATE only; audience flag made_for_kids={plan['made_for_kids']}.")
        for job in jobs:
            print(f"  {job.episode:02d}. {job.title}\n      {job.video} ({job.size / 1024**2:.1f} MiB)")
        if not (args.authorize or args.upload or args.record_upload):
            print("OFFLINE DRY RUN: no Google calls, no authorization, no upload, no credential files written.")
            print(f"Private setup directory: {args.private_dir}")
            return 0
        if not args.authorize:
            expected = require_channel_id(expected)  # Fail BEFORE authorization or network use.
        private_dir = args.private_dir.resolve()
        with upload_lock(private_dir):
            if args.authorize:
                client = youtube_client(authorize(private_dir))
                channel_id = authorized_channel(client, expected)
                print(f"No uploads performed. Confirm this channel, then set expected_channel_id to {channel_id} in the plan.")
            else:
                client = youtube_client(cached_credentials(private_dir))
                if args.record_upload:
                    record_existing(client, jobs[0], args.record_upload[1], expected, private_dir / "uploads.json")
                else:
                    upload_jobs(client, jobs, expected, private_dir / "uploads.json")
        return 0
    except KeyboardInterrupt:
        print("Stopped. Review any incomplete attempt in Studio before retrying; the ledger prevents blind duplicates.", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"STOPPED: {safe_error(error)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
