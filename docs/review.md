# Review a render with timed comments

The review page is where you watch a render, on your computer or your phone, and leave
comments pinned to a frame or a range. In the workspace, the agent opens it for you and answers
each comment in the next version.

## Open a review

```console
yap-studio review final-v3.mp4
```

Your browser opens a page on 127.0.0.1 with the video, a scrubber, and a frame readout.
The link has a token for this run, and nothing leaves your machine. The command runs until
Ctrl-C. Your browser must be able to play the file; H.264 MP4 plays in every current browser.

The video map sits below the scrubber on the same time axis. Its lanes show the saved
version's story pieces and joins, caption phrases, titles and Text hook, cards, B-roll and
backgrounds, Moments, music and sounds. On a computer, empty lanes are hidden except
Story and Captions. A story cut shows only Story and Captions. Tap a block to jump to its
start and open a comment with its target selected and label quoted. An open draft stays
as it is. Blocks cannot be dragged or edited. On a phone,
tap the one-line Video map summary to open or close the lanes.

Uncertain joins appear under Flagged by the checks as “Listen to this join”; tap Listen to hear about 1.5 seconds on each side.
Joins whose source edges no longer meet in the reviewed version are left out.

## Reviewing covers

When a video finishes, `run` and `versions save` make three cover options from your chosen text
hook (option 1 is the current pick) and show them in the video's Cover section in
`yap-studio review --versions DIR`. Turn this off with `yap-studio auto-covers off` (or
`YAP_STUDIO_NO_AUTO_COVERS=1`). Approving a cover option records it against that video.

For a file review, pass each video followed by its cover images (PNG, JPG, JPEG or WebP).

```console
yap-studio review first.mp4 first-a.png first-b.png second.mp4 second-a.png
```

This opens two projects. Each Cover section shows the video's title and a frame from it.
Tap an option to see the large preview, feed mockups and any mix-and-match controls.
Approving one option completes the cover step for that project. Use **Change** to revisit
the choice. The latest cover decision appears in the summary. Pass images explicitly.
A video directory still expands to videos only.

To review each cover independently, run `yap-studio review --covers covers/` or pass a
list of image files with `--covers`. The grid keeps every option in place. Approve, Scrap
and Send notes each open the next undecided cover. Check **Stay on this item** before
deciding to keep the current page open. At the end, **All done here** links to the next
waiting review when one is listed in the shared `--tabs FILE` with a positive waiting count.
Use `--tab ID --publish-tab` with that file to publish this review's link and waiting count.

A cover page says "Review this cover", hides video playback controls and timestamps, and shows
the cover large inside a 9:16 phone frame. Tap or click anywhere on the cover to open a note
pinned to that spot, or press Comment for a general note. Open pinned notes appear as numbered
markers (1, 2, 3) over the image and on their matching comment rows; clicking a marker selects
its note, and you can drag or remove a draft pin before saving. Copied and sent cover notes
start with `Feedback on <name> (cover)`, omit timestamps, and list each pin as `(x%, y%)`.

For `option.png`, name feed mockups `option-feed-1.png`, `option-feed-2.png`,
`option-feed-3.png` and `option-grid.png`. PNG, JPG and JPEG mockups work. Put them in
`feed-mockups/` beside the cover, or directly beside it; `feed-mockups/` takes priority.
The **In your feed** strip appears under the phone frame and opens each mockup full size in a
new tab. Offline downloads include the cover and its mockups. Mockup links keep their view if
another mockup is removed; a missing view returns 404.

Approve, scrap, undo or send notes on a cover just as you would for an edit. Cover notes have
no time range. These decisions become pending covers taste proposals. Review them with
`yap-studio taste show --scope covers`, accept a rule with `yap-studio taste approve ID`,
then check future options with `yap-studio taste check-covers IMAGE...`.
Approved and scrapped examples include a short content ID, so same-named images stay separate.
Only unconditional cover checks are enforced automatically. `check-covers` lists conditional
checks as skipped for judgement; they also do not block cover generation. Coral share counts
pixels with alpha at least 128 against all pixels; repeated-shot checks composite over white.

### Mix and match covers

To choose a visual style and headline separately, put `option.parts.json` beside
`option.png` (also works with JPG, JPEG and WebP covers). Missing sidecars leave
the usual flat-image review unchanged. An invalid sidecar falls back to that
review and prints one warning to stderr.

```json
{
  "schema": "yap-studio/cover-parts@1",
  "looks": [
    {"id": "a", "label": "Bold boxes", "template": "looks/a.html", "words": "w1"}
  ],
  "words": [{"id": "w1", "lines": ["A better way", "to get started"]}],
  "feed": [{"image": "feed/feed-1.png", "tile": [403, 980, 802, 1515]}],
  "selected": {"look": "a", "words": "w1"}
}
```

Use 1–40 looks and 1–80 wordings. IDs contain 1–64 letters, digits, `.`, `_` or
`-` and are unique in each list. Each look has a non-empty label of at most
80 characters, an existing `.html` template, and optionally a default words ID.
Each wording has 1–4 non-empty lines, trimmed to at most 80 characters each,
without control characters. `selected` is optional and names a look and wording;
otherwise the first look uses its default wording or the first words entry.

Templates are HTML pages designed at 1080×1920 with exactly one element bearing
`data-cover-words`. The composer replaces its contents with one text span per
line, separated by line breaks. It reduces the computed font size in 3% steps,
down to 24px, until no line wraps and every line fits `data-fit-width` (integer
pixels, default 960), and the headline fits optional `data-fit-height`.
A base URL pointing to the template's
directory makes relative assets work. Template and feed paths can be absolute
or relative to the sidecar's directory. Use trusted local HTML templates.

Rendering needs Chrome or Chromium. Set `YAP_STUDIO_CHROME` to its executable
if it is not in a standard location. Font fitting runs immediately and after
web fonts load, with a 5-second virtual-time budget. Each render has a 60-second timeout;
the server caches 1080×1920 PNGs under its data directory's `cover-parts/`
folder and runs at most two Chrome processes at once.
Mix and match needs a live connection; offline downloads keep the flat cover.

Pick a look, then a wording, or type up to four lines and press **Use these
words**. The large preview and Discover tiles update together after rendering;
an error keeps the previous image visible. The optional `feed` list has at most
six existing PNG/JPG/JPEG images. Its `tile` is `[x0, y0, x1, y1]`, an integer
pixel box fully inside the image. New notes include the displayed look and
words as a prefix; existing notes keep their text.

Approving saves the exact combination to
`option.picks/<look-id>--<16-character-image-hash>.png` and a centred 1080×1080
crop named `...-square.png`, hashed from the rendered portrait so a revised look
saves new files and saved picks are never overwritten. The approval's
`cover_choice` records `look`, `look_label`, `words` (null for custom lines),
`lines`, and absolute `png` and `square` paths. Approved hook events include
this object; other events keep their existing shape. An empty approval request
still approves the original flat image without a choice. Reloading a choice
approval restores its selection.

Choice approvals queue separate visual-style and wording taste proposals,
with `cover_part: "look"` and `look_id`, or `cover_part: "words"` and `lines`
on their decision sources.

### Discover library

Keep a few Discover screenshots on this computer so cover previews show more than one
person's feed. Add them once:

```console
yap-studio discover add IMG_1.png IMG_2.png --person sam
yap-studio discover list
yap-studio discover remove sam/IMG_1.png
```

The library lives in the config folder under `discover/` (`YAP_STUDIO_CONFIG` overrides
the folder), with an optional sub-folder per person. Use PNG or JPG screenshots of the
3-column Discover grid. `add` finds one cover-sized tile in each screenshot and saves the
box in a small `.tile.json` file beside the copy. If it cannot find the grid, it skips that
screenshot and says why. Pass `--tile X0,Y0,X1,Y1` to set the box yourself; adding the
same file again replaces its copy and box.

A cover with no feed of its own shows up to three library screenshots with the cover in
the tile: the Discover tiles in mix and match, and the **In your feed** strip for a
single image. Each cover gets its own pick, and the same pick after a reload. A cover's own
`feed` entries or feed mockups always win. Library screenshots stay on this computer: they
are not copied into projects, offline downloads, workspace zips or feedback exports.

## Several videos

Pass several files or a directory to review them on one server:

```console
yap-studio review first.mp4 second.mov
yap-studio review renders/ --no-open --json
```

A directory expands to `.mp4`, `.mov`, `.m4v`, `.mkv` and `.webm` files directly inside it,
in name order, ignoring case on the extension. Files and expanded directories keep their
argument order. Duplicate contents are refused, even under different names. With several
videos, the command opens and prints a private list link with thumbnails, names and durations, then
prints each video's link. Each video has its own token and comments; sharing one video's
link grants access to that video and its attached options. The list link grants access to all projects in this run.
One video keeps its existing page and printed output.

The playback speed menu under the video offers 1×, 1.5× and 2×. Your choice follows you
to the next video in the same browser tab; note timestamps still refer to the original video.

### Approve or send notes, then the next video

Every video in a file review has an Approve this video button under the player. It
records an approval for that exact file content (its SHA-256), with your reviewer name and
the time, in the same store as comments. Send notes, next to it, marks the notes on that
video as sent; it needs at least one Fix note. On a phone both are full-width buttons.

Each project has one row with the status of its video, hook and cover when present.
**Start reviewing** opens the first undecided step. After **Approve**, **Scrap** or
**Send notes**, you move through Video, Text hook and Cover in order, then to the next
unfinished project. A note in progress keeps you on the page. Finished steps collapse
to a summary, such as “Cover: option 3 picked”, even after a reload. Choose **Change**
to reopen one. When the list is complete, you return to it.

Sending Fix notes on an approved video clears its approval.

If the file changes after you approve it, the approval stays with the earlier content. The
new version starts as Not reviewed, and the page says an earlier version was approved.
Project reviews (`--versions`) keep their own Approve this version and download flow.

The JSON export API returns `approved` (`{approved_at, reviewer}` or `null`) and
`notes_sent` (`{sent_at, fixes, comments}` or `null`) for a file review. Each sent comment
lists its `id`, the `revision` that was sent and its `kind`. Editing a sent Fix lets you
send it again. In `--json`
output, each video has `approved`, also `null` until it is approved.

## Versions

Use `--versions` to put successive renders under one link, oldest first, with a version
picker, a side by side comparison, and replies to earlier comments. In a project, save
each version with `versions save`, then review the folder; saved word occurrences match
story moments even when their playback times change. Without `--media`, `versions save`
saves the verified final with its caption and card windows, as `run` does, when it was
made from the current cut, captions and graphics. Otherwise it saves `cut/cut.mp4` and
says when it left a final out.

Open **Final video** by the approval button to see repeated warnings or failures grouped
by check. Select the time to jump to the first example. Warnings allow approval. Failed
checks block it. After approval, **Download check report** includes every finding, the
saved video's SHA-256 and separate cut checks for the joins. Older finals with only cut
checks keep their original evidence and approvals. They cannot receive a new approval
without matching final checks.

A Fix note about Whole video can be replied `changed` in a later saved version,
even if its pinned frame did not change. The note's own version is refused.
Notes about a moment still need a measured change or recorded edit at that moment.

Under the version picker, each saved version shows a What changed list in plain words,
building a chain from version 1 onward. Each change links to the note that asked for it
(tapping a note opens it beside the current version) or says "no note". Run
`yap-studio versions changes DIR` to print the same list in the terminal.
Caption corrections show the old and new wording. Tap the time to jump to the phrase
in the selected version. A correction links to a note only when the saved words,
the applied request and the moment agree.

To go back to an earlier version, press Roll back under the version picker or run
`yap-studio versions rollback DIR vK`. It restores that version's cut, graphics, style,
captions, text hook, music and grade. The brief stays as it is now. A version saved before
a setting was recorded leaves that setting as it is and says so. Run `yap-studio run DIR`
to render it again.

To mix parts of two versions, name the version for each part you want from it, for example
version 2's cut with version 4's captions:

```console
yap-studio versions mix my-video --cut v2 --captions v4
yap-studio run my-video
```

The parts are `--cut` (the words and cuts), `--captions` (the caption look from the style),
`--graphics` (cards, B-roll, zooms and sounds), `--style`, `--text-hook`, `--music` and
`--grade`. A part you leave out stays as the project has it now. Mix renders nothing; `run`
renders the new version, and its What changed list starts with a line such as
"Mixed: cut from v2, captions from v4". When graphics are anchored to words the chosen cut
removed, mix refuses and names them; `--allow-dropped` leaves those graphics out. Captions
mix only between versions that saved a style file.

```console
yap-studio review --versions first.mp4 second.mp4
yap-studio versions save my-video --note "Ready for review"
yap-studio review --versions my-video
```

## Text hook

For a file review, place `first.mp4.text-hook.json` beside `first.mp4`. The shorter
`first.text-hook.json` also works. Use the same format as `plans/text-hook.json`.

```json
{
  "schema": "yap-studio/text-hook@1",
  "ideas": ["Look closer", "Start here", "Play it back"],
  "chosen": "Look closer",
  "source": "idea"
}
```

The panel starts with the current hook. Tap an idea, edit the text inline or replace it,
then choose **Approve hook**. You can also **Scrap** it or write a note and **Send notes**.
The decision file and JSON export include `text_hook` with `state`, the exact `text`,
`source`, `reviewer` and `decided_at`. Sending a hook note saves the note in `text`.
The sidecar and video approval stay unchanged. Replacing the ideas or current wording
reopens just the hook step. A missing or invalid sidecar skips the step.

With `--versions`, the panel above the comments still uses **Use this** to update the
plan and add a note for your editor. Short labels must fit on one line or two balanced lines.

## Keep it running

Use `--detach` to keep the page serving after the command returns. A new detached review
of the same videos replaces the earlier one. Stop all background reviews with `--stop`,
or name a video or project folder to stop only its review:

```console
yap-studio review --versions my-video --phone --detach
yap-studio review --stop
yap-studio review --stop my-video
```

`--json` prints one JSON object on one line before serving, with `list` and `videos` keys.
`list` is the list URL, or `null` for one video; each video has `name`, `sha256`, `url` and
`approved`.

## Run a command when you decide

`yap-studio hooks watch` runs a local command or sends a local webhook when someone
approves a video in a project review (Yap Studio home) or presses **Approve this video**
or **Send notes** in a file review. One watcher covers every review that shares the same
data folder, including reviews already running. Approving again at a later time sends
another event. Scrapping a video or clearing its approval sends no event.

Create `hooks.json` in the [review data folder](#where-reviews-are-stored). Include
`command`, `webhook`, or both. Give the command as a list with the program first and
each argument as a separate string. Optional `timeout_s` sets the command timeout in
whole seconds (default 120). The webhook must use HTTP or HTTPS on a loopback
address such as `127.0.0.1`, `localhost`, or `[::1]`.

```json
{
  "on_decision": {
    "command": ["/absolute/path/to/program", "optional-arg"],
    "webhook": "http://127.0.0.1:8799/yap"
  }
}
```

The command reads JSON from standard input. It also gets `YAP_DECISION`, `YAP_SHA`,
`YAP_TITLE`, and `YAP_PATH`. The webhook gets the same JSON in an HTTP POST.

```json
{
  "schema": "yap-studio/decision-event@1",
  "id": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa:approved:2026-12-09T19:20:01Z",
  "sha": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  "title": "final-v3",
  "decision": "approved",
  "path": "/absolute/path/to/final-v3.mp4",
  "at": "2026-12-09T19:20:01Z",
  "reviewer": "Lee",
  "fixes": null
}
```

For `notes`, `reviewer` is `null` and `fixes` counts the Fix notes sent. If no path
is recorded, `path` is `null`, `YAP_PATH` is empty, and the title is the first 12
characters of `sha`.

Start with `yap-studio hooks watch`. The first run records existing decisions and sends
nothing. Later starts pick up new decisions still in the store. `hooks watch --once`
scans and delivers due events once. `hooks show` prints the config path, config, and
counts. Both commands accept `--data-dir PATH` if you use a different review data folder.

The watcher reads the latest saved decision, so several changes between scans can produce
one event. Read the review's current notes when handling a notes event, since each send
includes every open note.

The command succeeds with exit code 0. The webhook succeeds with a 2xx response.
Each failed target retries on its own after 15, 30, and 60 seconds, then every two
minutes for up to 24 hours. Retries survive restarts. A crash just after delivery
can repeat an event. Use its `id` if your receiver needs to deduplicate it.

On macOS, save this as `~/Library/LaunchAgents/local.yap-studio.hooks.plist`. Replace
the executable and log paths with absolute paths on your Mac.

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>local.yap-studio.hooks</string>
  <key>ProgramArguments</key>
  <array>
    <string>/absolute/path/to/yap-studio</string>
    <string>hooks</string>
    <string>watch</string>
  </array>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>StandardErrorPath</key><string>/absolute/path/to/yap-studio-hooks.log</string>
</dict>
</plist>
```

```console
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/local.yap-studio.hooks.plist
```

## After you approve

While `yap-studio hooks watch` is running, `yap-studio hooks youtube-draft` runs when
you approve a video in Yap Studio home (project review) or press **Approve this video**
in a file review. Approving with `yap-studio versions approve` does not run the hook,
because only review page approvals do. For a horizontal video, it uploads the file to
your own YouTube channel as a private video, titled with the project name and with the
chapter list as its description. It never makes a video public or schedules it; you
check it in YouTube Studio and publish it yourself. Vertical and square videos go to a
scheduler command you choose instead. Notes and covers do nothing.

Set up once in Google Cloud: create a project, enable YouTube Data API v3, configure
the OAuth consent screen, add yourself as a test user, create an OAuth client of type
"Desktop app", and download its JSON. Then run:

```console
yap-studio hooks youtube-draft --login ~/Downloads/client_secret.json
```

It opens Google sign-in in your browser and saves the credentials to `youtube-oauth.json`
in the config folder (`~/Library/Application Support/yap-studio` on macOS, or
`YAP_STUDIO_CONFIG`), readable only by you.

Two Google limits apply:

- While the consent screen's publishing status is Testing, Google expires the sign-in
  after 7 days. Run `--login` again, or move the app to In production.
- Google keeps videos uploaded through an API project that has not passed its YouTube
  API audit private (this applies to projects created after 28 July 2020). Publishing
  them needs the [YouTube API audit](https://developers.google.com/youtube/v3/guides/quota_and_compliance_audits);
  otherwise upload the approved file from YouTube Studio by hand.

Add the hook to `hooks.json` with absolute paths. Set `timeout_s` because an upload can
take longer than the 120 second default; the watcher handles one delivery at a time:

```json
{
  "on_decision": {
    "command": ["/absolute/path/to/yap-studio", "hooks", "youtube-draft",
                "--vertical", "/absolute/path/to/your-scheduler", "--draft"],
    "timeout_s": 3600
  }
}
```

Then run `yap-studio hooks watch` as in the section above.

Everything after `--vertical` is your scheduler command. It runs with the approved file's
path added as its last argument and the decision event JSON on standard input, with the
same `YAP_*` variables. Its exit code becomes the hook's result, so a failure is retried.
It runs again for each retried or repeated approval, so use the event `id` to skip one
you already handled. Leave out `--vertical` and vertical videos are skipped.

Before sending or running your scheduler, the hook checks that the file still matches what
was approved and sends nothing if it changed. The upload session is saved before sending,
so a failed or timed out upload resumes on the next retry. Each file is uploaded once: the
handler remembers uploaded files in `youtube-drafts.json` in the
[review data folder](#where-reviews-are-stored), and approving the same file again prints
the existing link. Each watcher passes its review data folder to the command, and two
uploads at once wait and retry instead of overwriting each other's records. Exit codes: 0
done or skipped, 1 a network or YouTube error (retried),
2 a setup problem such as missing credentials (nothing uploaded).

The title comes from a saved version's project name or from `project.json` next to
`final/`, otherwise the file name. Titles are cut to 100 characters and `<` and `>` are
removed. The description is the chapter list from `<video>.chapters.txt` or the saved
version's report, so only videos with chapters get one.

## On your phone

To review on your phone, add `--phone`. It prints one link:

```console
yap-studio review --versions my-video --phone
```

Phone links are labeled "Encrypted (Tailscale)" for HTTPS or "Not encrypted (same Wi-Fi)" for plain HTTP.

- When Tailscale is connected on this computer, the link is a tailnet-only HTTPS address.
  Yap Studio finds or starts a `tailscale serve` mapping to the review port. It opens on
  any device signed in to your tailnet, wherever it is. The mapping is removed when the
  review stops; one that was already there is left alone.
- Otherwise the server listens on this computer's Wi-Fi address and the link carries a
  private token. It opens only on the same network. Anyone on that network who has the link
  can open the review, so share it only with people you trust. The Wi-Fi link uses plain HTTP,
  so someone watching that network could see the link and the review; Tailscale links are encrypted.
- If the Tailscale mapping cannot be made, it says why and uses the Wi-Fi link instead.
- With no Wi-Fi and no Tailscale, it exits 2 and says how to fix it.

`--phone` cannot be combined with `--public-base`. With `--json`, a `phone` key holds `via`
(`tailscale` or `wifi`) and `url`.

### Review with no connection

A Tailscale link can be saved on the phone, so you can watch and leave notes with no
signal. Do this while the phone still reaches the computer:

1. Open the link in Safari and choose Share, then Add to Home Screen.
2. Open the review from the new Home Screen icon. On iPhone, the icon keeps its own
   storage, separate from Safari, so download from the icon and not from a Safari tab.
3. Press Download all for offline on the list, or Download for offline on a video. The
   page shows progress, the size of each video and Ready offline when it is done.

With no connection, the saved pages and videos still open and play. A note you add then
is kept on the phone and marked as waiting. It saves to the review when the phone
reaches the computer again and the page is open; a retried note is never saved twice.
Keep the review running until then, because a restarted review gets a new link and the
phone cannot send to it. Remove downloads frees the space.

Downloading needs a secure page, so it is offered on Tailscale (HTTPS) links only, and
on phones and tablets. Download light review copies; each video is stored whole.

## Behind your own proxy

For another setup, run a trusted reverse proxy on the same machine and forward it to
the review server's local port. Use `--public-base https://box.example.net:8443` to print and
open the token link on that origin and allow its Host header; the URL must have no path,
query or fragment. Add other trusted hosts with repeatable `--allow-host NAME[:PORT]`:
`NAME` allows that exact name with any port or no port, while `NAME:PORT` allows only that
port. Names match without regard to case. The server still binds only to 127.0.0.1, and
the token is still required for media and comments. All printed links, including the list
and `--json` links, use the `--public-base` origin.

## Keys and comments

| Key | Action |
| --- | --- |
| `C` | Pause and comment at the frame on screen, or on the marked range. |
| `I` / `O` | Mark the range start and end. |
| `X` | Clear the range. |
| Left / Right | Step one frame. |
| Space | Play or pause. |
| Enter / Shift-Enter | Save a comment or add a line in the comment box. |
| Option-L | Switch between Fix and Keep in the comment box. |
| Option-I / Option-O | Move the range edges in the comment box. |
| Esc | Cancel a comment. |

You can also Shift-drag on the scrubber to mark a range, then drag its edges to adjust it.
With a range marked, `C` comments on the whole range. Comments default to Fix. Pick Fix or
Keep, then optionally tap Story, Speech, Caption, Graphic or Whole video in About. Tap the
selected target again to clear it. A keep protects only its target over the comment's range.
A keep with no target protects the story: the same words in the same order.
Change the kind or target from the comment row. Click a comment to go to its frame; Play range
stops on the last frame. Edit or delete comments in the list.

Pause and tap a caption or choose Fix caption, then choose a word, type the right text and Save.
For a phrase, tap its first and last words. Save creates a spelling note. Send notes applies
the correction wherever the phrase appears in this project. You can also fill in Shown as
and Should be in a Caption comment and save it without typing a separate explanation.
Use Every time for a repeated heard word, Undo caption fix to remove a draft change, and Copy notes or Send notes to pass it on.

Tap the playing picture to pause it. Tap elsewhere on the paused picture to drop a pin there and open
the comment box, ready to type. Comment opens a note without a pin. With the box open, tap
the picture or drag the pin to move it, or tap Remove pin. The comment row says where the pin
is, and selecting the note shows the pin on its saved frame.

On a phone or without a keyboard, tap Mark start and Mark end at the playhead, then drag
the range edges. The range shows its length and the spoken words inside it. Play range
plays just that part. Cut this saves one Fix note about the story with a cut request:
the range and its words. Text in the open comment box goes with it as a note. Cut this
needs a project review (`review --versions` on a project folder), because the words come
from the project.

## Voice fixes

Voice fixes use clean words from your own recordings first, with an instant clone as the
fallback. Recorded words cost 0 credits and need no clone consent or account.
Before using the clone, Yap Studio asks for this agreement:

"This is my own voice. I agree to Yap Studio making an ElevenLabs voice from my
recordings and using it to re-say words I misspoke in my videos."

Open a project with `yap-studio review --versions DIR`. Ready voice fixes appear near
Rules for future videos. Each shows what you said, the proposed words and the time in
the video. Listen to Before and After. Read the checks and the ElevenLabs credit cost.
The card says "From your own recording at 3:28" or "Re-said by your ElevenLabs voice".
Recorded fixes show 0 credits. Clone costs say whether they were charged or estimated.

The clone recipe is `voice/recipe.json` in the creator's Yap Studio data folder
(`YAP_STUDIO_DATA_DIR`), schema `yap-studio/voice-recipe@1`. It can set `voice_name`,
`model_id`, `voice_settings`, `tag`, `strong_tag`, `strong_tag_words`, `context`, `pace`
(`fit` or `off`) and `pronunciations` (`word`, `type`: `ipa` or `alias`, `value`).
Example: `{"schema":"yap-studio/voice-recipe@1","tag":"[test accent]"}`.
Missing settings are neutral. Tags and respellings never appear on the card or in captions.
If a respelled fix warns, the next step is `voice make --plain`.

Choose **Use the fix** or **Keep my original**. You can change your choice.
Only fixes you approve go into the next version. This does not change a saved video.
Projects without voice fixes show no Voice fixes section.

## Copy and export feedback

Pinned notes add `(pinned ...)` to the text export and a `pin` field to JSON.

The header has one Copy notes button that copies all draft and sent notes for the current version in one click:

```
Feedback on final-v3.mp4 (0:58.6, 29.97 fps)
From Alex Reviewer, 2026-09-29
4 comments: 3 fixes, 1 keep

0:00.0-0:03.2 [Fix] Cut this. Open on "here's the thing".
0:14.9 [Fix: caption] Caption covers my face here.
       Move it up or drop it for this line.
0:32.2 [Keep: graphic] This zoom lands. Keep it.
0:44.1-0:51.3 [Fix] Music is louder than my voice through this bit.
```

Earlier versions appear as one summary line.

Times use the video's timeline and round down to a tenth. The JSON export API returns version 2
with each comment's kind and optional target. Old review files still load: `like` becomes
`keep` and `change` becomes `fix`, with no target.
Comments save as you go and match the file by content, so renaming or moving it keeps them.
If the file changes, the page shows how many comments belong to the earlier version and lets
you view or copy them. Nothing is written next to the video.

## Where reviews are stored

Reviews are stored in `~/Library/Application Support/yap-studio` on macOS,
`%APPDATA%\yap-studio` on Windows, and `~/.local/share/yap-studio` elsewhere
(or `$XDG_DATA_HOME/yap-studio`). `YAP_STUDIO_DATA_DIR` overrides this location.

## Other options

- `--port N` sets the local port.
- `--no-open` leaves the page for you to open yourself.
- `--reviewer "Name"` adds a From line to the export and remembers the name for later runs.
