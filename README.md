<div align="center">

# Yap Studio

**The video editor you never have to learn.**

For people with more to say than time to edit. 30 card types. Every cut checked. No timeline.

Drop in your raw takes, stumbles and all. An agent in Claude Code, the Claude app's Code tab,
Codex or Cursor cuts the dead air and the
restarts, adds your captions, cards, B-roll and music, and checks the video before you see it.
You leave notes on your computer or your phone, and the next version follows them.

<p>
<a href="https://github.com/cathrynlavery/yap-studio/stargazers"><img alt="GitHub stars" src="https://img.shields.io/github/stars/cathrynlavery/yap-studio?style=flat&color=2f3bff"></a>
<a href="https://github.com/cathrynlavery/yap-studio/blob/main/LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-2f3bff"></a>
<img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-2f3bff">
<img alt="macOS only" src="https://img.shields.io/badge/platform-macOS%20only-2f3bff">
</p>

**[Website](https://yapstudio.app) · [Changelog](https://github.com/cathrynlavery/yap-studio/blob/main/CHANGELOG.md) · [Discussions](https://github.com/cathrynlavery/yap-studio/discussions)**

</div>

<p align="center"><img src="https://github.com/cathrynlavery/yap-studio/raw/refs/heads/main/docs/images/demo.gif" alt="A scroll through Yap Studio with a generated sample presenter: a take with the restarts and dead air struck out, cards and captions timed to the words, approved notes becoming taste rules, and the checks every render passes before you see it." width="720"></p>

<p align="center">You talk. The agent edits. You comment.</p>

<p align="center">If it saves you an evening of editing, star the repo so other creators can find it.</p>

Yap Studio is an open-source add-on for [HyperFrames](https://www.npmjs.com/package/hyperframes)
that edits vertical and horizontal videos on your own computer. It is for people who talk to a
camera and would rather not spend the evening in an editor. There is no timeline to drag. A page
in your browser walks you through each video, and the notes you approve become taste rules, so
the next video starts closer to how you like it.

Your video files stay on your computer. Still frames from pinned notes and contact sheets of
your clips go to Anthropic in Claude Code and the Claude app's Code tab, or OpenAI in Codex,
along with the transcript, your notes, the project files your agent reads and command output,
as part of your agent session. On personal ChatGPT plans, OpenAI may train on it unless
"Improve the model for everyone" is off. In Cursor, the same data goes to Cursor (Anysphere)
and the company running your chosen model; Privacy Mode stops training.
ElevenLabs, WaveSpeed and Pexels get only what they need, and only if you turn them on.
Notes about problems with the tool stay on your computer until you agree to share them.

If you build software, the engine is Python with a command line. Skip to
[For developers](#for-developers).

## Three steps, then you talk

You need a Mac with macOS 14 or newer and about 10 GB free on a local disk.
Your agent runs setup one step at a time and asks before each install. On a Mac, it uses Homebrew
and offers to install Homebrew first if needed.

1. Download `yap-studio-workspace-<version>.zip` from the
   [latest release](https://github.com/cathrynlavery/yap-studio/releases/latest) and unzip it
   into a local folder, not a synced one.
2. Open that folder in one of the apps below and say "set me up". The first setup downloads the speech
   model (about 2.5 GB) and the video renderer, then opens Yap Studio home in your browser.
3. Choose what you're making, add your footage, pick your look on a still from your own take,
   and press Make my video.

- [Claude Code in Terminal](https://code.claude.com/docs/en/quickstart): change to the
  unzipped folder, run `claude`, and sign in once with `/login`.
- [The Claude app](https://claude.com/download): click Code, choose Local, then Open folder
  and pick the workspace. Sign in on a paid plan.
- [Codex in the ChatGPT app](https://chatgpt.com/download): choose Codex, add a project,
  then Use an existing folder. Trust the folder once. Or install the
  [Terminal CLI](https://developers.openai.com/codex/quickstart), run `codex` in this folder,
  and choose Trust and continue.
- [Cursor](https://cursor.com/download): File > Open Folder, then Cmd+I. Use Agent mode
  on this Mac, not a cloud agent. Privacy Mode is suggested.

In your chosen app, type `set me up`. Chat apps (Claude Chat, Cowork, ChatGPT chat)
can't edit these videos.

In Codex and Cursor, press the button on the page, then tell the agent in chat so it can
check for your choice. Claude Code can listen in the background.

After that, you watch the story cut and then the finished video, leave notes on any moment, and
approve the version you keep. [docs/home.md](https://github.com/cathrynlavery/yap-studio/blob/main/docs/home.md) explains how the page and the agent
work together.

## You talk. The agent edits. You comment.

These are real screens from a full run on synthetic footage: a photo of a generated sample
presenter with a slow push, reading a short script in the Mac's built-in voice.

<table>
<tr>
<td width="50%"><img src="https://github.com/cathrynlavery/yap-studio/raw/refs/heads/main/docs/images/journey/1-start-here.jpg" alt="Start here page: what you need, and the phrase to type in Claude Code"><br>
<b>1. Start here.</b> The workspace opens with a page that lists what you need and the one
phrase to type in your agent app. The agent asks before it installs anything.</td>
<td width="50%"><img src="https://github.com/cathrynlavery/yap-studio/raw/refs/heads/main/docs/images/journey/2-what.jpg" alt="What are you making: talking head or voiceover, and whether there is anything to show on top"><br>
<b>2. What you're making.</b> Talking head or voiceover. A talking head asks whether you have
anything to show on top before asking where it is.</td>
</tr>
<tr>
<td><img src="https://github.com/cathrynlavery/yap-studio/raw/refs/heads/main/docs/images/journey/3-footage.jpg" alt="Your footage: drop zone and the take in the inbox with its thumbnail"><br>
<b>3. Your footage.</b> Drag takes in from Finder or choose files. Yap Studio copies them into
the inbox and never changes the originals.</td>
<td><img src="https://github.com/cathrynlavery/yap-studio/raw/refs/heads/main/docs/images/journey/4-look.jpg" alt="Style page: looks shown on a still from the creator's own take"><br>
<b>4. Your look.</b> Tap a look on a still from your own take, or fine-tune it.</td>
</tr>
<tr>
<td><img src="https://github.com/cathrynlavery/yap-studio/raw/refs/heads/main/docs/images/journey/5-make.jpg" alt="Make it: a summary of the choices and the Make my video button"><br>
<b>5. Make it.</b> Press Make my video. In Codex and Cursor, tell the agent you pressed it.</td>
<td><img src="https://github.com/cathrynlavery/yap-studio/raw/refs/heads/main/docs/images/journey/6-progress.jpg" alt="Progress while your agent works, with its notes on the version"><br>
<b>6. While your agent works.</b> The page shows each step as it happens. Your agent's notes say what
each version changed, and you can message your agent from the page.</td>
</tr>
<tr>
<td><img src="https://github.com/cathrynlavery/yap-studio/raw/refs/heads/main/docs/images/journey/7-review.jpg" alt="Review page with a marked stretch, a note box, and Cut this, Change this and Keep this"><br>
<b>7. Watch and comment.</b> Mark a stretch and say Cut this, Change this or Keep this, with a
note. When the story is right, press Make the final video.</td>
<td><img src="https://github.com/cathrynlavery/yap-studio/raw/refs/heads/main/docs/images/journey/8-done.jpg" alt="Your video is ready: Open, Show in Finder and Download, and your agent's reply to a question"><br>
<b>8. Done.</b> Approve the final, then open it on your Mac, show it in Finder, or download it.</td>
</tr>
</table>

<p align="center"><img src="https://github.com/cathrynlavery/yap-studio/raw/refs/heads/main/docs/images/journey/9-phone.jpg" alt="The finished video, the video type question and the footage step on a phone" width="100%"></p>

Everything happens in your computer's browser. The same pages also work on a phone over the
same Wi-Fi or Tailscale, if you'd rather review there. Anything paid, such as
generated music, still goes through your agent in chat, and your agent asks first.

## Made with Yap Studio

- [How I use Tailscale](https://x.com/cathrynlavery/status/2105099276225307134): a talking-head
  video, edited end to end by the agent.
- [A cold plunge build](https://x.com/cathrynlavery/status/2110819344745923004): the first
  voiceover test, made from footage that sat in a camera roll since 2023.
- [The launch teaser](https://x.com/cathrynlavery/status/2108720117635022887).

Made something with it? Share it in [Discussions](https://github.com/cathrynlavery/yap-studio/discussions).

## What goes into the edit

- A short brief before the first cut: the point, who it's for, the hook and the ask. You
  approve it, and it sits at the top of every review.
- A story cut from your own words. Fillers, restarts and long pauses come out, and every join
  is checked for clicks and clipped words.
- Captions in your look: font, colours, highlight, one word at a time or whole phrases.
- Titles and more than two dozen kinds of cards (stats, quotes, checklists, steps, charts), each
  timed to the words it is about.
- Big words behind your head, cut around your outline, or a page, screenshot or clip behind
  you for a stretch (macOS).
- B-roll from your own photos and clips, cut in while you talk about them. Stock clips only if
  you turn them on, and only the ones you approve.
- Music from your own track, or composed with your
  [ElevenLabs](https://littlemight.com/recommend/elevenlabs) account (affiliate link) once
  you approve it.
- Sound effects on cuts, cards and counts, kept under your voice. They are made on your
  computer with no account, or come from your own ElevenLabs kit.
- Captions and cards that stay off your face. When faces were measured, a final that covers
  them fails its check. Otherwise, verify reports face clearance as "not measured".
- Hook treatments if you want them: text in a box, words behind you, or a cutout reveal over
  your video.
- Covers and YouTube thumbnails, reviewed under the video they belong to. On a vertical cover,
  take the look from one option and the words from another, or type your own, and see it in a
  Discover feed (yours, or screenshots you add of other people's) before you approve it.
- Review in your browser with comments pinned to a frame, a range or a spot on the picture,
  versions side by side with earlier comments carried over, and Approve or Send notes when
  you're done. On a phone, a review can be saved for watching with no connection.

## Every version, and what it was for

- Every saved version is kept with the notes it answered. Under the version picker, What
  changed lists each change in plain words and links it to the note that asked for it.
- Verify checks each final against the brief and says what is missing: the length, a line you
  had to say, the ask.
- Go back to any version, or mix parts of two: the cut from one, the captions or the look from
  another.
- See which footage your videos used, which you never touched, and where a clip ended up, even
  after it was moved or renamed.
- See how much disk each project takes, clear what can be rebuilt, and archive a finished
  project to restore later. The archive leaves your raw takes out, so keep them where they are.

[Versions](https://github.com/cathrynlavery/yap-studio/blob/main/docs/review.md#versions),
[brief checks](https://github.com/cathrynlavery/yap-studio/blob/main/docs/verify.md#brief-checks),
[footage library](https://github.com/cathrynlavery/yap-studio/blob/main/docs/editing.md#footage-library) and
[disk and archive](https://github.com/cathrynlavery/yap-studio/blob/main/docs/editing.md#free-disk-space-and-archive)
have the details.

## Your notes become your taste

After each round, the agent suggests rules from your notes. You approve, edit or reject each one.
Yap Studio enforces some of those rules itself. The agent follows the rest:

- **Yap Studio applies and checks:** how captions, titles, cards, B-roll and music look, and
  keeping text off your face. These apply to every later video unless you ask for something
  different on one video, and the final's checks measure the ones they can.
- **The agent follows, unchecked:** pacing, filler words and anything written as free text.
  The agent reads them when it plans the edit. Nothing changes the cut automatically, and
  nothing checks that it followed them.

It can also learn a style from videos you already posted.
[Styles and taste rules](https://github.com/cathrynlavery/yap-studio/blob/main/docs/styles.md#taste-rules) has the details.

## It gets better from real use

When the agent struggles, it writes a one-line note about the tool: a step that failed, a doc
that was wrong, a check that missed something. With your OK, those notes become issues on this
repo, and that is how Yap Studio gets better.

Nothing private is shared. A note carries the agent's sentence, the step, the error code and the
Yap Studio and macOS versions, never your footage, your words, names, file names or paths. You
can read every note before it goes, or turn sharing off. [Feedback](https://github.com/cathrynlavery/yap-studio/blob/main/docs/feedback.md) has the
details.

## Checked before you see it

Every render is checked before anyone watches it. Verify looks at every join for clicks, gaps,
broken words and wrong frames, and at picture and sound sync, frame and sample counts, loudness,
black or frozen picture, and the published rules for YouTube, Shorts, TikTok and Reels.

Source comparisons for sync, joins and expected frame and sample counts need an edit list
(`--edl`); platform rules need `--platform`. Checks that listen for words at joins or compare
captions with heard speech need a speech engine.

It works without the editor too. Point it at any finished video:

```console
yap-studio verify final.mp4
yap-studio verify final.mp4 --edl edits/cut.json --platform youtube
```

On its own, verify needs only ffmpeg 6.1 or newer. Findings, fixes, exit codes and the JSON
report are in [docs/verify.md](https://github.com/cathrynlavery/yap-studio/blob/main/docs/verify.md).

## How it works

<p align="center">
<img src="https://github.com/cathrynlavery/yap-studio/raw/refs/heads/main/docs/images/how-it-works.svg" alt="How Yap Studio works: your footage is transcribed on your computer, the agent plans the story, Yap Studio cuts it, builds the picture, assembles and verifies it, and you review on your Mac or your phone. Comments make the next version; approved notes become taste rules for the next video." width="100%">
</p>

Your speech is transcribed on your computer, word by word. The agent reads the transcript and
picks the story. It keeps your words and your meaning and makes nothing up. HyperFrames draws
the captions, titles and cards, and Yap Studio assembles and verifies the video before you see
it. Each round of comments makes a new version.

## Four kinds of video

The home page asks for a talking head or a voiceover. For the other two, tell your agent in chat.

- Talking head, from one or more takes to camera. That is the quick start above.
- Voiceover, from a voice memo and your own photos and clips of a project or a day. This one
  is early and still being built. See [docs/recipes/voiceover.md](https://github.com/cathrynlavery/yap-studio/blob/main/docs/recipes/voiceover.md)
  and [the first test](https://x.com/cathrynlavery/status/2110819344745923004).
- Green screen, with you cut out over a page, screenshot, photo or clip that fills the frame
  (macOS). You can sit full size, along the bottom or in a corner. See
  [the workspace guide](https://github.com/cathrynlavery/yap-studio/blob/main/workspace/AGENTS.md#what-are-you-making).
- Screen recording, with your screen as the picture and your voice recorded with it or in a
  separate memo. To put you in a corner over the screen, add your webcam recording with
  `--webcam FILE`; see [the editing guide](https://github.com/cathrynlavery/yap-studio/blob/main/docs/editing.md#webcam-in-a-corner).

## For developers

Yap Studio is a Python engine with a command line, so any agent that runs shell commands, Codex
included, can drive it. Every stage writes a receipt.

Install the released version from PyPI:

```console
brew install uv ffmpeg node@22
uv tool install 'yap-studio[asr,mcp]'
yap-studio renderer install
yap-studio speech download
yap-studio doctor --edit
```

Upgrade a PyPI install with `uv tool upgrade yap-studio`.
Or install from a source checkout:

```console
git clone https://github.com/cathrynlavery/yap-studio.git
cd yap-studio
brew install uv ffmpeg node@22
uv tool install '.[asr,mcp]'
yap-studio renderer install
yap-studio speech download
yap-studio doctor --edit
```

You need Python 3.11 or newer, [uv](https://docs.astral.sh/uv/), ffmpeg 6.1 or newer and
Node.js 22.19 or newer.
To build the workspace zip from a checkout, run `uv run python scripts/build_workspace.py`. It
writes `dist/yap-studio-workspace-<version>.zip`. [docs/install.md](https://github.com/cathrynlavery/yap-studio/blob/main/docs/install.md) has the full
requirements, the zip builder, and plugins for Claude Code, Codex and Claude Desktop. To run each
step yourself, see [docs/editing.md](https://github.com/cathrynlavery/yap-studio/blob/main/docs/editing.md).

## Version 1 limits

- Vertical 9:16 at 1080 by 1920 stays the default. Horizontal talking-head videos at
  1920 by 1080 support hard cuts, audio/music, captions, opening titles, chapter cards, name tags,
  floating cards, full-frame or boxed B-roll, Film and Eyedropper colour grades and YouTube
  thumbnails; use platform `youtube` or `none`.
  Punches, slow pushes, the opening push and punch, smooth or step-in jump cuts are framed
  for the wide picture.
  Start with `init DIR --take FILE --shape horizontal`.
  Whip pan, cinematic zoom and light leak transitions fill the wide picture.
  Split B-roll, video letters, person effects, before/after grade comparisons,
  applied taste preferences, 3D captions and studio export are refused.
- The filler and restart rules are English only. For other languages, `fillers` proposes
  pauses only.
- Person cutouts, face detection and backgrounds behind you need macOS with the Xcode command
  line tools.

The full list, including card and layout limits and what Yap Studio never judges, is in
[docs/limits.md](https://github.com/cathrynlavery/yap-studio/blob/main/docs/limits.md).

## After you approve

Approving a horizontal video can upload it to your own YouTube channel as a private video with
its chapter list, ready for you to check and publish in YouTube Studio. Vertical and square
videos can be handed to your own scheduler command instead. See
[After you approve](https://github.com/cathrynlavery/yap-studio/blob/main/docs/review.md#after-you-approve)
for setup and Google's upload limits.

## Docs

- [Install](https://github.com/cathrynlavery/yap-studio/blob/main/docs/install.md): requirements, PyPI and source installs, the workspace zip, plugins, updates.
- [Yap Studio home](https://github.com/cathrynlavery/yap-studio/blob/main/docs/home.md): the guided page, and how its buttons reach the agent.
- [Edit from the command line](https://github.com/cathrynlavery/yap-studio/blob/main/docs/editing.md): the steps the agent runs, by hand.
- [Commands](https://github.com/cathrynlavery/yap-studio/blob/main/docs/commands.md): every command, the project commands and timeline lanes.
- [Captions, titles and cards](https://github.com/cathrynlavery/yap-studio/blob/main/docs/captions-and-cards.md)
- [Music, sound effects and loudness](https://github.com/cathrynlavery/yap-studio/blob/main/docs/audio.md)
- [Styles and taste rules](https://github.com/cathrynlavery/yap-studio/blob/main/docs/styles.md)
- [The style page](https://github.com/cathrynlavery/yap-studio/blob/main/docs/style-page.md): each screen, saving, and learning a style from videos
  you already posted.
- [Review](https://github.com/cathrynlavery/yap-studio/blob/main/docs/review.md): the review page, phone links, keys and exported feedback.
- [Feedback](https://github.com/cathrynlavery/yap-studio/blob/main/docs/feedback.md): local product notes, consent and sharing.
- [Verify](https://github.com/cathrynlavery/yap-studio/blob/main/docs/verify.md): what it checks, findings, the JSON report and exit codes.
- [Edit lists](https://github.com/cathrynlavery/yap-studio/blob/main/docs/edit-lists.md): the formats verify reads.
- [Limits](https://github.com/cathrynlavery/yap-studio/blob/main/docs/limits.md)
- [How it works](https://github.com/cathrynlavery/yap-studio/blob/main/docs/how-it-works.md): the engine, receipts and a map of the code.
- [Changelog](https://github.com/cathrynlavery/yap-studio/blob/main/CHANGELOG.md)

Website: [yapstudio.app](https://yapstudio.app). Source and deploy instructions are in [site/](https://github.com/cathrynlavery/yap-studio/blob/main/site/README.md).

## Contributing

Pull requests are welcome. [CONTRIBUTING.md](https://github.com/cathrynlavery/yap-studio/blob/main/CONTRIBUTING.md) lists the local checks to run
first. Report security issues privately through [SECURITY.md](https://github.com/cathrynlavery/yap-studio/blob/main/SECURITY.md), and follow the
[code of conduct](https://github.com/cathrynlavery/yap-studio/blob/main/CODE_OF_CONDUCT.md).

## License

Copyright 2026 Cathryn Lavery.

Yap Studio is licensed under the Apache License 2.0; see [LICENSE](https://github.com/cathrynlavery/yap-studio/blob/main/LICENSE). Bundled
third-party code and fonts keep their own licenses, listed in [NOTICE](https://github.com/cathrynlavery/yap-studio/blob/main/NOTICE) and
[LICENSES/](https://github.com/cathrynlavery/yap-studio/tree/main/LICENSES).
