# Stage 7.5E — Live YouTube Studio Verification Notes

**Date:** 2026-12-04  
**Workspace:** `/home/joel-smith/spark_cli`  
**Mode:** Visible Chromium (`--show`) using saved `default` profile, English UI (`hl=en`)  
**Commit:** `6911dc3` (Studio Content verification, Shadow DOM URL extraction, SPA hydration settle, and regression mocks)

> **Safety & Privacy Scope:** Uploaded only synthetic 3-second dummy video(s) generated via `ffmpeg` titled `"Spark Test - Delete Me"` with visibility `Private` and `--made-for-kids no`. Real user videos, channel settings, monetization, and comments settings were never modified or deleted. Debug captures stay locally in `~/.spark/debug/7.5e/`.

---

## Target Checklist (`a` – `j`)

| Item | Requirement | Status | Observed Evidence |
| --- | --- | --- | --- |
| **a** | Open Studio and `Create > Upload videos` dialog | **PASS** | `ffmpeg -version` (`8.0.1`) and `spark inspect https://studio.youtube.com` verified authenticated Creator Studio session. `upload_single_video_in_studio` opened `Create` -> `Upload videos` on attempt 1 (`youtube-_20261204_094932_2e9189`). |
| **b** | Attach file via Playwright file input (no OS dialog) | **PASS** | Attached 3s dummy `.mp4` (`6.3 KB`, `0:03`) via `input[type="file"].set_input_files(...)` without invoking any OS file picker. |
| **c** | Title and description set; audience set to `"not made for kids"` | **PASS** (note) | Title `"Spark Test - Delete Me"` and `"No, it's not made for kids"` applied cleanly on live YouTube Studio (`youtube-_20261204_094932_2e9189`). (`--test` leaves `description=""`; non-empty description filling is verified on mock pages.) |
| **d** | Advance through Details / Video elements / Checks steps | **PASS** | Clicked `"Next"` deterministically through Details -> Video elements -> Checks -> Visibility without entering any fallback agent loop. |
| **e** | Visibility set to `Private` | **PASS** | Selected `"Private"` visibility radio (`private` default; never public or unlisted). |
| **f** | Wait for upload and processing/checks to finish | **PASS** | Upload progress & checks completion poll finished cleanly within single job execution (`49.871s` total job duration). |
| **g** | Save, then read video URL | **PASS** | Clicked `"Save"` and recorded `https://www.youtube.com/watch?v=p-a83P3FPC4` cleanly in `queue.json` and `~/.spark/outputs/youtube/2026-12-04.csv`. |
| **h** | Verification: video appears in Studio Content with right title and `Private` visibility | **PASS** | Fixed `_verify_video_in_studio_content` to click `menuitem "Content"` (routing from Dashboard to `/videos/upload`) and pierce Polymer Shadow DOM; verified `"Spark Test - Delete Me"` + `"Private"` on attempt 1 (`attempts=1`, `0` retries). |
| **i** | Re-run on same folder: file skipped as already uploaded (hash record) | **PASS** | Re-ran `spark upload-youtube` with regenerated identical dummy file (`sha256=474fb2df...`); preview showed `SKIP (already uploaded)` and queue completed in `2.3s` (`0 uploaded, 1 skipped, 0 failed`, `20261204_095410_91f390`). |
| **j** | Stop-condition handling on mock pages (`daily limit`, `verification`, `captcha`, `policy`, `2x upload failed`) | **PASS** | All 9 tests in `tests/test_youtube_upload.py` passed (`test_stop_conditions_halt_queue_cleanly` including `/studio/limit`, `/studio/verify`, `/studio/policy`, `/studio/fail`, and `/captcha`). |

---

## Real YouTube Studio UI Findings Addressed

1. **Polymer SPA hydration delay:** Navigating to `https://studio.youtube.com/?hl=en` lands on an empty DOM skeleton briefly before Web Components render `Create`. `_ensure_studio_ready` now waits up to ~4.2s for `button "Create"` (or a stop condition) before interacting.
2. **Dashboard vs. Content navigation:** Closing the upload modal leaves Studio on **Channel dashboard** (`/`), where new Private uploads do not show in the dashboard metrics card. `_verify_video_in_studio_content` now clicks sidebar `menuitem "Content"` (with `/channel/<id>/videos/upload` URL fallback) and polls up to 8s for `<ytcp-video-row>` containing matching title and `Private` visibility.
3. **Open Shadow DOM links & `/video/<id>/edit` fallback:** Studio upload dialogs and `<ytcp-video-row>` elements wrap anchors inside open `shadowRoot` trees and use `/video/<id>/edit` links in Studio Content. `_extract_video_url_from_page` and `_verify_video_in_studio_content` traverse open shadow roots and extract canonical `https://youtu.be/<id>` / `https://www.youtube.com/watch?v=...` URLs.
4. **Regression mock alignment:** Updated `/studio`, `/studio/content`, and `/captcha` handling in `spark_cli/browser/test_page.py` so automated tests reproduce Studio's Dashboard -> Content navigation, Shadow DOM video link host, `/video/<id>/edit` rows, and `?hl=en` query strings on `/captcha`.

---

## Known Limitations

- Requires an already-authenticated `"default"` Chrome profile with an existing YouTube channel (`spark inspect https://studio.youtube.com`). Spark never enters credentials or creates channels automatically.
- `spark upload-youtube --test` passes an empty description (`""`); non-empty `description_template` input is tested via the local mock Studio server.
- Daily upload quota limits, phone verification prompts, CAPTCHA challenges, and copyright/policy blocks intentionally halt the entire queue immediately and require user resolution in the browser before running `spark queue resume <queue_id>`.
