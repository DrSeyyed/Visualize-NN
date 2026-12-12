# Private YouTube uploads

The local uploader is prepared for the nine native `_4k_ambient_unique.mp4` production films, using each episode's current title (ending in 4K) and description files. Episode08 selects the new masked-diffusion film, not the earlier Gaussian-diffusion movie. Episode09 selects the verified neural-cellular-automaton repair film with its original soundtrack. Render them with the [4K workflow](../rendering/README.md) first. No arguments means an entirely offline preview; live access requires your own Google authorization.

This tool only creates **Private** videos. It does not publish, schedule releases, send subscriber notifications, delete videos or edit existing uploads. It verifies the authorized channel against an explicitly confirmed channel ID before sending media.

## One-time Google setup: user action required

1. Sign into the Google account that owns/manages the intended channel, and open the [Google Cloud Console](https://console.cloud.google.com/). Create or select a project, then enable **YouTube Data API v3** in its API Library.
2. Configure the Google Auth Platform audience for your own account. If you use **External / Testing**, add your Google account as a test user. For a new single-owner app Google may also offer **Personal** mode; that audience is tied to the creator and cannot later be switched to another audience type. Choose it only if that matches your intended account/channel setup. See [Google's audience guide](https://support.google.com/cloud/answer/15549945?hl=en).
3. Create an OAuth client of type **Desktop app**, not an API key, web client or service account. Download its JSON file. These steps follow Google's [Desktop OAuth instructions](https://developers.google.com/identity/protocols/oauth2/native-app) and [YouTube upload guide](https://developers.google.com/youtube/data/guides/uploading_a_video).
4. Save the downloaded file as **client_secret.json** in `%LOCALAPPDATA%\VisualizeNN\YouTube\`. Do not paste credentials, authorization codes, refresh tokens or passwords into chat, and do not commit them.

The default private directory is outside the repository. It contains the OAuth client file, token.json, uploads.json and a process-lock file. Protect that directory like an account credential; the token JSON is local plaintext, not an encrypted vault. On non-Windows systems the helper uses `~/.local/share/VisualizeNN/YouTube/` and restricts new token files to owner access. An explicit `--private-dir` overrides the default; use an appropriately protected location.

No Google Cloud project, OAuth client, billing configuration or account permission has been created automatically. You review and grant access yourself.

## Run from the repository root

Install the dependencies in your selected virtual environment:

~~~powershell
& '.\.venv\Scripts\python.exe' -m pip install -r '.\youtube\requirements.txt'
~~~

### 1. Preview: no Google calls

~~~powershell
& '.\.venv\Scripts\python.exe' '.\youtube\upload_videos.py' --dry-run
~~~

Review [upload_plan.json](upload_plan.json), all title/description files, category 27 (Education), and the audience declaration. The current general-purpose technical videos are configured with `made_for_kids: false`; verify that this is appropriate for the actual intended audience before uploading. The helper validates YouTube's [title/description limits](https://developers.google.com/youtube/data/reference/rest/v3/videos), input paths and file hashes.

The prepared descriptions identify the GitHub repository, episode folder and notebook in plain text, so viewers can find the code even when YouTube does not enable clickable external links. Confirm that the named source is available before publishing anything later. The uploader does not commit or push source code.

### 2. Authorize: no uploads

~~~powershell
& '.\.venv\Scripts\python.exe' '.\youtube\upload_videos.py' --authorize
~~~

Your normal browser opens Google's consent flow, so Firefox can still be used manually. Select the correct Google account and, if applicable, the correct YouTube/Brand channel. The helper requests `youtube.upload` plus `youtube.readonly` for channel and upload verification. It uses a loopback callback bound to 127.0.0.1 and PKCE, and waits up to five minutes for your consent. It does not handle your password.

Afterward it prints the channel name and `UC...` ID without uploading a video. **Confirm that identity**, then set `expected_channel_id` in [upload_plan.json](upload_plan.json). The checked-in plan targets the public Calming AI channel; if you reuse or fork this project, set your own confirmed channel ID rather than assuming that destination is yours. A `--channel-id UC...` argument can override the plan, but do not guess the ID.

Offline access allows token refresh without another browser step while authorization remains valid. Revocation, account policies or token expiry can still require reauthorization. Google's [OAuth documentation](https://developers.google.com/identity/protocols/oauth2) notes that External / Testing refresh tokens for these scopes expire after seven days. Do not assume the first consent lasts forever. The uploader stops on authorization errors rather than silently opening a login flow in unattended mode.

### 3. Upload one Private test, then the remaining episodes

~~~powershell
& '.\.venv\Scripts\python.exe' '.\youtube\upload_videos.py' --upload --episodes 1
& '.\.venv\Scripts\python.exe' '.\youtube\upload_videos.py' --upload
~~~

To upload only Episode 07 without touching earlier episodes:

~~~powershell
& '.\.venv\Scripts\python.exe' '.\youtube\upload_videos.py' --upload --episodes 7
~~~

For the approved masked-diffusion Episode08, use `--episodes 8`. The plan points
to `mnist_masked_diffusion_connections_100s_4k_ambient_unique.mp4`, the verified
100-second sound version. Only this selected episode is sent; older uploads are
not deleted, replaced, published or reuploaded.

For Episode09 alone, use `--episodes 9`. The plan selects
`mnist_nca_repair_100s_4k_ambient_unique.mp4`, the verified native 4K, 100-second
repair film with the original *Where Light Returns* soundtrack. Earlier episodes
are not modified by this command.

`--upload` is the explicit authorization to transmit the selected files to the confirmed channel. It uses 8 MiB resumable chunks and bounded client-library retries. Each returned video ID is saved before metadata readback. The helper verifies the channel, Private visibility and upload/processing status, then prints its YouTube link. YouTube processing may still be in progress; the link is not a promise that transcoding has finished. API quotas, channel upload limits and platform checks still apply; consult the [current API reference](https://developers.google.com/youtube/data/reference/rest/v3/videos/insert) rather than relying on a fixed quota estimate.

The uploaded-file ledger skips already completed content for the same channel, even if a local title changes. It does **not** silently update that video's metadata or upload a second copy. One OS-level lock prevents two local upload processes using the same private directory from racing.

## Update existing descriptions

The separate [description helper](update_descriptions.py) changes only descriptions
of existing uploads identified by the private upload ledger. Its read-only preview
checks the live channel and preserves current titles, tags, languages and visibility:

~~~powershell
& '.\.venv\Scripts\python.exe' '.\youtube\update_descriptions.py' --channel-id UCtI6UERI8D1DAF1T2rX9Q1w
~~~

Editing requires Google's `youtube.force-ssl` management permission, which the
upload/read-only token does not grant. Authorize it explicitly in your browser:

~~~powershell
& '.\.venv\Scripts\python.exe' '.\youtube\update_descriptions.py' --authorize --channel-id UCtI6UERI8D1DAF1T2rX9Q1w
~~~

The editing token is saved separately outside the repository. Authorization alone
does not change videos. Then apply the local description files:

~~~powershell
& '.\.venv\Scripts\python.exe' '.\youtube\update_descriptions.py' --apply --channel-id UCtI6UERI8D1DAF1T2rX9Q1w
~~~

The helper backs up live metadata privately before updating, sends only the
`snippet` part, and reads every changed video back. It never uploads, deletes,
publishes or changes visibility. Older ledger IDs no longer returned by YouTube
are skipped, not recreated. Google grants broader management capability than
description-only editing; this helper uses it only for the described operation.

## Interrupted uploads and duplicate protection

Resumable retries operate within the running process. This helper does not restore an unfinished resumable session across process restarts. Instead, it saves intent before uploading and refuses a blind retry if completion is uncertain. This is conservative duplicate protection, not an exactly-once guarantee from YouTube.

- If YouTube returned an ID but readback failed, the next run verifies that saved ID instead of uploading again.
- If no ID was received, inspect Studio yourself. If the video is present and is the correct complete Private upload, record its ID without uploading any media:

~~~powershell
& '.\.venv\Scripts\python.exe' '.\youtube\upload_videos.py' --record-upload 1 YOUR_VIDEO_ID
~~~

Recovery checks ownership and Private visibility but cannot compare remote video bytes against the local file. Only supply the ID after reviewing the video. If the upload really never arrived, review the single affected ledger entry before deliberately clearing that incomplete attempt; do not delete the entire ledger to make an error disappear. Changing computers or losing the ledger also loses local duplicate history.

## Verification performed here

The nine-file offline preview validates current local films and metadata. Nineteen offline tests use fake Google responses and block network sockets; they cover Private-only requests, account mismatch, changed files, duplicate runs, title/description/path validation, pending-ID recovery, uncertain-response blocking, sanitized errors, malicious OAuth endpoints and concurrent-process locking. They do **not** claim to verify your Google account or a live upload.

~~~powershell
& '.\.venv\Scripts\python.exe' -m unittest discover -s youtube -p 'test_upload_videos.py' -v
~~~
