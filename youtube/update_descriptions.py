"""Update descriptions of existing, ledger-identified uploads; never upload/delete/publish."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import upload_videos as uploader

EDIT_SCOPE = 'https://www.googleapis.com/auth/youtube.force-ssl'
SCOPES = (EDIT_SCOPE, 'https://www.googleapis.com/auth/youtube.readonly')
WRITABLE = ('title', 'description', 'tags', 'categoryId', 'defaultLanguage', 'defaultAudioLanguage')


def replacement_snippet(video, description):
    if not description.strip() or len(description.encode('utf-8')) > 5000 or any(c in description for c in '<>'):
        raise uploader.SetupError('Description is empty or exceeds size/character limits.')
    snippet = {name: video['snippet'][name] for name in WRITABLE if name in video['snippet']}
    if not snippet.get('title') or not snippet.get('categoryId'):
        raise uploader.SetupError('Live title/category missing; refusing an incomplete metadata update.')
    snippet['description'] = description
    return snippet


def verify_update(before, after, description):
    expected = replacement_snippet(before, description)
    actual = {name: after['snippet'][name] for name in WRITABLE if name in after['snippet']}
    if (after['id'] != before['id'] or actual != expected or
            after['snippet'].get('channelId') != before['snippet'].get('channelId') or
            after['status'] != before['status']):
        raise uploader.SetupError('Readback differs from the description-only update. Stop and review the backup.')


def verified_readback(client, before, description):
    """Retry stale description reads only; never repeat the metadata write."""
    for attempt in range(6):
        items = client.videos().list(part='snippet,status', id=before['id']).execute(num_retries=3).get('items', [])
        if len(items) != 1:
            raise uploader.SetupError('Updated video could not be read back; stop and review the backup.')
        after = items[0]
        try:
            verify_update(before, after, description)
            return after
        except uploader.SetupError:
            # A title/tag/language/visibility change must stop immediately, not be
            # hidden by a retry. Only an unchanged previous description may lag.
            same_metadata = (
                after['id'] == before['id'] and after['status'] == before['status']
                and after['snippet'].get('channelId') == before['snippet'].get('channelId')
                and all(after['snippet'].get(key) == before['snippet'].get(key)
                        for key in WRITABLE if key != 'description')
                and after['snippet'].get('description') == before['snippet'].get('description')
            )
            if not same_metadata or attempt == 5:
                raise
            time.sleep(min(.5 * 2 ** attempt, 4))


def edit_credentials(private_dir, authorize=False, expected=None):
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials

    path = private_dir / 'token_descriptions.json'
    if authorize:
        from google_auth_oauthlib.flow import InstalledAppFlow
        config = uploader.validated_client_config(private_dir / 'client_secret.json')
        flow = InstalledAppFlow.from_client_config(config, scopes=SCOPES, autogenerate_code_verifier=True)
        print('Approve YouTube editing access in your browser. This helper only edits descriptions.', flush=True)
        credentials = flow.run_local_server(host='127.0.0.1', port=0, open_browser=True,
            timeout_seconds=300, access_type='offline', prompt='consent',
            authorization_prompt_message='Google consent opened; no videos are being changed.',
            success_message='Editing access received. Return to VS Code; descriptions have not changed yet.')
        granted = set(credentials.granted_scopes or credentials.scopes or ())
        if not set(SCOPES).issubset(granted) or not credentials.refresh_token:
            raise uploader.SetupError('Editing/read permissions and offline access were not granted.')
        uploader.authorized_channel(uploader.youtube_client(credentials), expected)
        uploader.atomic_json(path, json.loads(credentials.to_json()))
        return credentials
    if not path.is_file():
        raise uploader.SetupError('Editing authorization is missing. Run --authorize first; no descriptions changed.')
    data = json.loads(path.read_text(encoding='utf-8'))
    if data.get('token_uri') != 'https://oauth2.googleapis.com/token' or not set(SCOPES).issubset(set(data.get('scopes', []))):
        raise uploader.SetupError('Editing token has invalid endpoint/scopes; reauthorize.')
    credentials = Credentials.from_authorized_user_info(data)
    if not credentials.valid:
        credentials.refresh(Request())
        uploader.atomic_json(path, json.loads(credentials.to_json()))
    return credentials


def sync(client, private_dir, expected, apply=False):
    uploader.authorized_channel(client, expected)
    plan = json.loads((Path(__file__).with_name('upload_plan.json')).read_text(encoding='utf-8'))
    descriptions = {entry['episode']: uploader.project_file(uploader.ROOT, entry['description_file']).read_text(
        encoding='utf-8').strip() for entry in plan['episodes']}
    ledger = uploader.load_ledger(private_dir / 'uploads.json')
    targets = {}
    for record in ledger['uploads'].values():
        if record.get('channel_id') == expected and record.get('video_id'):
            video_id, episode = record['video_id'], record['episode']
            if not uploader.VIDEO_PATTERN.fullmatch(video_id) or episode not in descriptions:
                raise uploader.SetupError('Invalid upload-ledger target.')
            if video_id in targets and targets[video_id] != episode:
                raise uploader.SetupError('Conflicting episode mapping in upload ledger.')
            targets[video_id] = episode
    if not targets:
        raise uploader.SetupError('No previously uploaded videos were identified; nothing changed.')
    items = client.videos().list(part='snippet,status', id=','.join(targets)).execute(num_retries=3).get('items', [])
    for video in items:
        if video['snippet'].get('channelId') != expected:
            raise uploader.SetupError('Video belongs to a different channel; nothing changed.')
        replacement_snippet(video, descriptions[targets[video['id']]])
    if len(items) != len(targets):
        print(f'{len(targets)-len(items)} older ledger entries no longer return a video; skipped.', flush=True)
    if apply:
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        backup = private_dir / 'description-backups' / (stamp + '.json')
        uploader.atomic_json(backup, {'channel_id': expected, 'before': items,
                                    'descriptions': {v['id']: descriptions[targets[v['id']]] for v in items}})
    for before in items:
        video_id, episode = before['id'], targets[before['id']]
        description = descriptions[episode]
        if before['snippet'].get('description') == description:
            print(f'Episode {episode}: already matches: https://youtu.be/{video_id}', flush=True)
            continue
        print(f'Episode {episode}: {len(before["snippet"].get("description", ""))} -> {len(description)} characters; '
              f'title and {before["status"]["privacyStatus"]} visibility preserved: https://youtu.be/{video_id}', flush=True)
        if not apply:
            continue
        live = client.videos().list(part='snippet,status', id=video_id).execute(num_retries=3)['items'][0]
        if live['snippet'] != before['snippet'] or live['status'] != before['status']:
            raise uploader.SetupError('Video changed since the preview; stop and review before updating.')
        client.videos().update(part='snippet', body={'id': video_id,
            'snippet': replacement_snippet(live, description)}).execute(num_retries=3)
        verified_readback(client, before, description)
        print(f'VERIFIED description updated: https://youtu.be/{video_id}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--authorize', action='store_true')
    mode.add_argument('--apply', action='store_true')
    parser.add_argument('--channel-id', required=True)
    args = parser.parse_args()
    try:
        expected = uploader.require_channel_id(args.channel_id)
        private_dir = uploader.default_private_dir()
        if args.authorize or args.apply:
            with uploader.upload_lock(private_dir):
                credentials = edit_credentials(private_dir, args.authorize, expected)
                if args.authorize:
                    print('Editing authorization saved separately. No remote descriptions changed.', flush=True)
                else:
                    sync(uploader.youtube_client(credentials), private_dir, expected, apply=True)
        else:
            sync(uploader.youtube_client(uploader.cached_credentials(private_dir)), private_dir, expected)
            print('READ-ONLY PREVIEW: no remote changes.', flush=True)
        return 0
    except KeyboardInterrupt:
        print('Stopped. Review any completed description updates before continuing.', flush=True)
        return 130
    except Exception as error:
        print('STOPPED: ' + uploader.safe_error(error), flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
